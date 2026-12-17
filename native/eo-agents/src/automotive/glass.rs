//! (CM5 of Docs/CAR-MATERIALS-PLAN.md, `--car-glass-master`) The cars' window glass:
//! how much light each window passes by its position and the body's type, and what each
//! body's panes are, for agents_draw.wgsl's `// sf:CAR_GLASS+` blocks.
//!
//! The numbers are records in CM2's shape, `eo-agents/data/car-glass.json` (compiled in;
//! eo-render `car_records` sets the shader's constants from its `wgsl` parameters through
//! `records::SHADER_SETS`). The shader classes each fragment of a window by its normal and
//! its place in the body: side glass at or ahead of the B-pillar is a front side window,
//! side glass behind it is behind the front doors; other glass facing forward is the
//! windscreen, facing back the rear window. What it cannot see per fragment comes per
//! model from [`frames`] (group 2 binding 21):
//!
//! - the B-pillar: the rearmost point of the driver's door glass (the cooked door's part,
//!   `PART_DRIVER_DOOR`). The fleet's front-door glass ends 0.3 to 12 cm ahead of the next
//!   glass back, and no rule of the wheelbase or the hinge finds that gap on every body
//!   (cm5/tools/door_hinges.py), so it is read from the mesh;
//! - the glass's top, which tells a passenger car from a multipurpose vehicle (privacy glass
//!   allowed behind the front doors) and a bus;
//! - whether the body draws each pane as two faces (the outer facing out, the inner in, a
//!   few millimetres apart: the fleet-v3 and most fleet-v4 bodies) or one (the studio cars,
//!   fleet-v4 compactSuv, patrolSuv and coupe). Two faces each drawn as a whole pane pass
//!   the light twice through the glass; the shader takes the face toward the eye as the
//!   pane's first surface and the other as its second.
//!
//! A frame's w is left for CM11's broken glass.

use crate::library::Library;
use crate::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH, PART_DRIVER_DOOR};
use anyhow::{Context, Result, ensure};
use eo_assets::material_record::RecordSet;

/// The records, under `native/`.
pub const PATH: &str = "eo-agents/data/car-glass.json";
/// The records as this binary has them (a join of the shared engine carries the file).
pub const TEXT: &str = include_str!("../../data/car-glass.json");

/// The records' text (`records::SHADER_SETS`).
pub fn text() -> &'static str {
    TEXT
}

/// The frames' texture is this many models wide (agents_draw.wgsl `ag_cg_frame`).
pub const FRAMES_WIDE: u32 = 256;

/// The checked records.
pub fn records() -> Result<RecordSet> {
    let set = RecordSet::parse(TEXT)?;
    ensure!(set.set == "car-glass", "car glass records: the set is {:?}", set.set);
    Ok(set)
}

fn number(set: &RecordSet, id: &str, name: &str) -> Result<f64> {
    set.get(id).with_context(|| format!("car glass records: no {id}"))?.param(name)?.number()
}

/// What [`frames`] reads from the records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameRules {
    /// Without a hinged driver's door: the B-pillar this share of the wheelbase behind the front axle.
    pub wheelbase_share: f32,
    /// Inward-facing glass over outward-facing glass, by area, above which a body's panes are two faces.
    pub double_share: f32,
}

impl FrameRules {
    pub fn from_records() -> Result<Self> {
        let set = records()?;
        Ok(Self {
            wheelbase_share: number(&set, "car-glass/body/split", "wheelbase_share")? as f32,
            double_share: number(&set, "car-glass/body/split", "double_share")? as f32,
        })
    }
}

/// A pane's luminous transmittance seen `nv` (the cosine of the angle between the eye and
/// the pane's normal) off its normal, given `t0` at normal incidence and the glass's index
/// `n`: both faces reflect Schlick's Fresnel of F0 = ((n - 1) / (n + 1))^2 (look_light's
/// `glass_schlick`, power 5), and the light's path through the glass grows as 1 / cos of
/// the refracted angle. The shader does the same (agents_draw.wgsl `ag_cg_pane`).
pub fn seen(t0: f64, nv: f64, n: f64) -> f64 {
    let f0 = ((n - 1.0) / (n + 1.0)).powi(2);
    let ti = (t0 / (1.0 - f0).powi(2)).min(1.0);
    let fv = f0 + (1.0 - f0) * (1.0 - nv).powi(5);
    let ct = (1.0 - (1.0 - nv * nv) / (n * n)).max(1e-8).sqrt();
    (1.0 - fv).powi(2) * ti.powf(1.0 / ct)
}

/// The glass frame of every model (non-vehicles zero), in model order, for the frames'
/// texture: x the B-pillar's z (the front doors' glass from here forward), y the top of
/// the glass, z 1 for a body whose panes are two faces, w 0 (CM11).
pub fn frames(lib: &Library, rules: FrameRules) -> Vec<[f32; 4]> {
    lib.models.iter().map(|m| frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)).collect()
}

/// The frame of one model from its finest level's glass (materials with the glass or tint
/// role: a library cooked with `--car-materials`).
pub fn frame(m: &GpuModel, meshes: &[GpuMesh], indices: &[u32], vertices: &[AgentVertex], materials: &[AgentMaterial], rules: FrameRules) -> [f32; 4] {
    use crate::vehicles::{ROLE_GLASS, ROLE_GLASS_TINT, role_of_flags, unpack_normal_fine};
    let fallback_split = m.wheel[0][2] - rules.wheelbase_share * (m.wheel[0][2] - m.wheel[2][2]);
    if m.class != CLASS_VEHICLE || m.meshes[0] == NO_MESH {
        return [0.0; 4];
    }
    let Some(mesh) = meshes.get(m.meshes[0] as usize) else { return [0.0; 4] };
    let first = mesh.glass_first as usize;
    let Some(tris) = indices.get(first..first + mesh.glass_count as usize) else { return [0.0; 4] };
    let vertex = |i: u32| vertices.get((mesh.base_vertex + i as i32) as usize);
    let (cy, cz) = (m.center[1], m.center[2]);
    let (mut split, mut top) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut outward, mut inward) = (0f64, 0f64);
    for t in tris.chunks_exact(3) {
        let (Some(a), Some(b), Some(c)) = (vertex(t[0]), vertex(t[1]), vertex(t[2])) else { continue };
        let glass = |v: &AgentVertex| materials.get((v.tag & 0xffff) as usize).is_some_and(|mat| matches!(role_of_flags(mat.flags), ROLE_GLASS | ROLE_GLASS_TINT));
        if !glass(a) {
            continue;
        }
        let p = [a, b, c].map(|v| glam::Vec3::from(v.pos));
        for (v, q) in [a, b, c].iter().zip(p) {
            top = top.max(q.y);
            if (v.tag >> 16) & 0xff == PART_DRIVER_DOOR {
                split = split.min(q.z);
            }
        }
        let area = 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).length() as f64;
        let n = [a, b, c].iter().map(|v| unpack_normal_fine(v.normal)).sum::<glam::Vec3>();
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        if n.dot(centre - glam::Vec3::new(0.0, cy, cz)) >= 0.0 {
            outward += area;
        } else {
            inward += area;
        }
    }
    if !top.is_finite() {
        return [0.0; 4];
    }
    let split = if split.is_finite() { split } else { fallback_split };
    let double = outward > 0.0 && inward > rules.double_share as f64 * outward;
    [split, top, if double { 1.0 } else { 0.0 }, 0.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::{M_ROLE_SHIFT, ROLE_GLASS, pack_normal_fine};
    use glam::Vec3;

    #[test]
    fn car_glass_records_load() {
        let set = records().unwrap();
        assert_eq!(std::fs::read_to_string(eo_data::native_dir().join(PATH)).unwrap(), TEXT, "the compiled-in records are the file's");
        assert!(set.shader_constants().count() >= 15);
        let r = FrameRules::from_records().unwrap();
        assert!(r.wheelbase_share > 0.4 && r.double_share > 0.0);
    }

    /// The optics against NHTSA's worked example (63 FR 37821): a windscreen of 73 % at
    /// normal incidence passes about 65 % at a 60 degree rake.
    #[test]
    fn car_glass_optics_match_the_rake_example() {
        let set = records().unwrap();
        let n = number(&set, "car-glass/optics", "n").unwrap();
        let t0 = number(&set, "car-glass/position/windscreen", "transmittance").unwrap();
        let deg = number(&set, "car-glass/optics", "rake_check_deg").unwrap();
        let want = number(&set, "car-glass/optics", "rake_check_t").unwrap();
        let got = seen(t0, deg.to_radians().cos(), n);
        assert!((got - want).abs() < 0.005, "{t0} at {deg} degrees: {got:.4}, the example {want}");
        assert!((seen(t0, 1.0, n) - t0).abs() < 1e-9, "head-on the stated value");
        assert!(seen(t0, 0.2, n) < seen(t0, 0.5, n), "less at a grazing angle");
    }

    /// One pane as one face or two; the B-pillar from the driver's door glass, else the wheelbase.
    #[test]
    fn car_glass_frame_reads_the_door_and_the_faces() {
        let glass = AgentMaterial { flags: ROLE_GLASS << M_ROLE_SHIFT, ..Default::default() };
        let rules = FrameRules { wheelbase_share: 0.6, double_share: 0.25 };
        // a side pane at x = 0.8 (z from -0.5 to 0.5, y 0.9 to 1.3); the part tag on its front half
        let quad = |x: f32, out: bool, door_from: f32| -> Vec<AgentVertex> {
            let n = pack_normal_fine(Vec3::new(if out { x.signum() } else { -x.signum() }, 0.0, 0.0));
            [(-0.5, 0.9), (0.5, 0.9), (0.5, 1.3), (-0.5, 1.3)]
                .map(|(z, y)| AgentVertex { pos: [x, y, z], normal: n, tag: if z >= door_from { PART_DRIVER_DOOR << 16 } else { 0 }, ..Default::default() })
                .to_vec()
        };
        let model = GpuModel { meshes: [0; 4], wheel: [[0.8, 0.3, 1.4, 0.0], [-0.8, 0.3, 1.4, 0.0], [0.8, 0.3, -1.3, 0.0], [-0.8, 0.3, -1.3, 0.0]], center: [0.0, 0.7, 0.0], class: CLASS_VEHICLE, ..Default::default() };
        let one = |vertices: Vec<AgentVertex>| {
            let quads = vertices.len() as u32 / 4;
            let indices: Vec<u32> = (0..quads).flat_map(|q| [0, 1, 2, 0, 2, 3].map(|i| q * 4 + i)).collect();
            let mesh = GpuMesh { glass_first: 0, glass_count: indices.len() as u32, ..Default::default() };
            frame(&model, &[mesh], &indices, &vertices, &[glass], rules)
        };
        let f = one(quad(0.8, true, 0.5));
        assert_eq!(f, [0.5, 1.3, 0.0, 0.0], "one face; the door's glass from z 0.5");
        let f = one([quad(0.8, true, 9.0), quad(0.797, false, 9.0)].concat());
        assert_eq!(f[2], 1.0, "two faces");
        assert!((f[0] - (1.4 - 0.6 * 2.7)).abs() < 1e-6, "no door: the wheelbase's share, {}", f[0]);
        let person = GpuModel { class: crate::CLASS_PERSON, ..model };
        assert_eq!(frame(&person, &[], &[], &[], &[], rules), [0.0; 4]);
    }
}
