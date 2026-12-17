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
//! With `--car-glass-master` on, [`tag_vertices`] also classifies each connected glass pane
//! of every vehicle mesh from its own geometry (outward mean normal, centroid and z extent)
//! into a windscreen, front side, rear side or rear window class, and packs the class into
//! the unused vertex tag bits 24..27 of the draw's vertex copy. The shader reads that class
//! directly, so a wrapped windscreen or rear-window edge, a quarter pane that slightly
//! overlaps the B-pillar or a body whose driver's window straddles the front door's glass
//! is classified by its pane rather than by each fragment's normal and z. The off path
//! leaves the vertices untouched (bits 0, the shader's normal/split fallback).
//!
//! A frame's w is left for CM11's broken glass.

use crate::library::Library;
use crate::vehicles::{ROLE_GLASS, ROLE_GLASS_TINT, role_of_flags, unpack_normal_fine};
use crate::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuMesh, GpuModel, NO_MESH, PART_DRIVER_DOOR};
use anyhow::{Context, Result, ensure};
use eo_assets::material_record::RecordSet;
use std::collections::HashMap;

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

/// The vertex-tag field [`tag_vertices`] writes while the switch is on: bits 24..27, the
/// role field people's vertices use and vehicle vertices leave zero. 1 windscreen, 2 front
/// side, 3 rear side, 4 rear window; 0 leaves the shader's normal/split fallback.
const PANE_SHIFT: u32 = 24;
const PANE_MASK: u32 = 0xf << PANE_SHIFT;

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        parent[rb] = ra;
    }
}

struct PaneTri {
    corners: [usize; 3],
    weld: usize,
    area: f64,
    normal: glam::Vec3,
    centroid: glam::Vec3,
    zmin: f32,
    zmax: f32,
}

struct PaneComp {
    normal: glam::Vec3,
    area: f64,
    centroid: glam::Vec3,
    zmin: f32,
    zmax: f32,
}

/// Classify each connected glass pane of every vehicle mesh and pack the class into its
/// vertices' tag bits 24..27 (see [`PANE_SHIFT`]). The connected components are welded by
/// position within one material, part and cooked index block (so adjacent primitives that
/// meet along a seam keep their own panes); a pane's class comes from its whole geometry,
/// not a single fragment: side panes are those whose outward mean normal leans more out
/// than fore-aft, and they are behind the B-pillar unless their centroid is ahead of the
/// split or (a bus's driver window) they span the tagged front-door glass's z range.
pub fn tag_vertices(vertices: &mut [AgentVertex], lib: &Library, rules: FrameRules) {
    for m in &lib.models {
        if m.class != CLASS_VEHICLE || m.skeleton != 0 || m.meshes[0] == NO_MESH {
            continue;
        }
        let f = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules);
        if !f[0].is_finite() || f[1] <= 0.0 {
            continue;
        }
        let mut seen = [NO_MESH; 4];
        for (slot, &mi) in m.meshes.iter().enumerate() {
            if mi == NO_MESH || seen[..slot].contains(&mi) {
                continue;
            }
            seen[slot] = mi;
            let Some(mesh) = lib.meshes.get(mi as usize) else { continue };
            tag_mesh_glass(vertices, mesh, f[0], m.center, &lib.indices, &lib.materials);
        }
    }
}

fn tag_mesh_glass(vertices: &mut [AgentVertex], mesh: &GpuMesh, split: f32, center: [f32; 3], indices: &[u32], materials: &[AgentMaterial]) {
    let first = mesh.glass_first as usize;
    let Some(tris) = indices.get(first..first + mesh.glass_count as usize) else { return };
    let glass = |v: &AgentVertex| materials.get((v.tag & 0xffff) as usize).is_some_and(|mat| matches!(role_of_flags(mat.flags), ROLE_GLASS | ROLE_GLASS_TINT));
    let (cy, cz) = (center[1], center[2]);
    // The cooked index list keeps each glTF primitive's triangles together, its vertices in
    // one contiguous, ascending index block. A split where every earlier triangle's largest
    // index is below every later triangle's smallest therefore never cuts a primitive (an
    // internal split only separates double faces or panes inside one body primitive), and
    // keeps two primitives that meet along a seam (a door and the body's rear glass) from
    // welding into one pane. `seg` is the resulting block id per triangle.
    let tri_count = tris.len() / 3;
    let mut pref = Vec::with_capacity(tri_count);
    let mut mx = 0u32;
    for t in tris.chunks_exact(3) {
        mx = mx.max(t[0].max(t[1]).max(t[2]));
        pref.push(mx);
    }
    let mut suf = vec![0u32; tri_count];
    let mut mn = u32::MAX;
    for i in (0..tri_count).rev() {
        let t = &tris[i * 3..i * 3 + 3];
        mn = mn.min(t[0].min(t[1]).min(t[2]));
        suf[i] = mn;
    }
    let mut seg_at = vec![0u32; tri_count];
    let mut seg = 0u32;
    for i in 0..tri_count {
        seg_at[i] = seg;
        if i + 1 < tri_count && pref[i] < suf[i + 1] {
            seg += 1;
        }
    }
    let mut parent: Vec<usize> = Vec::new();
    let mut welds: HashMap<(i64, i64, i64, u64), usize> = HashMap::new();
    let mut out: Vec<PaneTri> = Vec::new();
    let mut door: Option<(f32, f32)> = None;
    for (ti, t) in tris.chunks_exact(3).enumerate() {
        let mut corners = [0usize; 3];
        let mut valid = true;
        for (k, &raw) in t.iter().enumerate() {
            match usize::try_from(mesh.base_vertex + raw as i32).ok().filter(|&i| i < vertices.len()) {
                Some(i) => corners[k] = i,
                None => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid || !glass(&vertices[corners[0]]) {
            continue;
        }
        let v = corners.map(|i| vertices[i]);
        let p = v.map(|v| glam::Vec3::from(v.pos));
        let mut normal = (p[1] - p[0]).cross(p[2] - p[0]);
        let area = 0.5 * normal.length() as f64;
        if area <= 1e-10 {
            continue;
        }
        let centroid = (p[0] + p[1] + p[2]) / 3.0;
        if normal.dot(centroid - glam::Vec3::new(0.0, cy, cz)) < 0.0 {
            normal = -normal;
        }
        let mut ids = [0usize; 3];
        for k in 0..3 {
            let vk = v[k];
            let pos = vk.pos;
            let quant = |x: f32| (x * 1e4).round() as i64;
            let id = (vk.tag & 0xffff) | (((vk.tag >> 16) & 0xff) << 16);
            let key = (quant(pos[0]), quant(pos[1]), quant(pos[2]), (u64::from(seg_at[ti]) << 32) | u64::from(id));
            ids[k] = *welds.entry(key).or_insert_with(|| {
                let id = parent.len();
                parent.push(id);
                id
            });
            if (vk.tag >> 16) & 0xff == PART_DRIVER_DOOR {
                door = Some(door.map_or((pos[2], pos[2]), |(lo, hi)| (lo.min(pos[2]), hi.max(pos[2]))));
            }
        }
        union(&mut parent, ids[0], ids[1]);
        union(&mut parent, ids[0], ids[2]);
        let zmin = p[0].z.min(p[1].z).min(p[2].z);
        let zmax = p[0].z.max(p[1].z).max(p[2].z);
        out.push(PaneTri { corners, weld: ids[0], area, normal, centroid, zmin, zmax });
    }
    if out.is_empty() {
        return;
    }
    let mut roots: HashMap<usize, usize> = HashMap::new();
    let mut comps: Vec<PaneComp> = Vec::new();
    for tri in &out {
        let root = find(&mut parent, tri.weld);
        let ci = *roots.entry(root).or_insert_with(|| {
            let ci = comps.len();
            comps.push(PaneComp { normal: glam::Vec3::ZERO, area: 0.0, centroid: glam::Vec3::ZERO, zmin: f32::INFINITY, zmax: f32::NEG_INFINITY });
            ci
        });
        let c = &mut comps[ci];
        c.normal += tri.normal;
        c.area += tri.area;
        c.centroid += tri.centroid * tri.area as f32;
        c.zmin = c.zmin.min(tri.zmin);
        c.zmax = c.zmax.max(tri.zmax);
    }
    let mut classes: HashMap<usize, u32> = HashMap::new();
    for (&root, &ci) in &roots {
        let c = &comps[ci];
        if c.normal.length_squared() == 0.0 {
            continue;
        }
        let n = c.normal.normalize();
        let centroid = c.centroid / c.area as f32;
        let side = n.x.abs() > n.z.abs();
        let cls = if side {
            let front = centroid.z >= split || door.is_some_and(|(lo, hi)| c.zmin <= lo && c.zmax >= hi);
            if front { 1 } else { 2 }
        } else if n.z > 0.0 {
            0
        } else {
            3
        };
        classes.insert(root, cls);
    }
    for tri in &out {
        let root = find(&mut parent, tri.weld);
        let Some(&cls) = classes.get(&root) else { continue };
        let code = (cls + 1) << PANE_SHIFT;
        for &i in &tri.corners {
            if let Some(v) = vertices.get_mut(i) {
                v.tag = (v.tag & !PANE_MASK) | code;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::{M_ROLE_SHIFT, pack_normal_fine};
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

    fn push_pane(vertices: &mut Vec<AgentVertex>, indices: &mut Vec<u32>, pts: &[[f32; 3]], tris: &[[u32; 3]], part: u32) -> usize {
        let base = vertices.len() as u32;
        vertices.extend(pts.iter().map(|p| AgentVertex { pos: *p, tag: part << 16, ..Default::default() }));
        indices.extend(tris.iter().flatten().map(|i| base + *i));
        base as usize
    }

    /// Each connected pane is tagged as a whole from its geometry, so wrapped edges, a
    /// quarter pane that overlaps the split, a tumblehome quarter and a bus driver window
    /// straddling its front door's z range keep their pane's class; two panes meeting at a
    /// seam (separate cooked primitives) stay distinct.
    #[test]
    fn car_glass_tags_panes_as_whole_components() {
        let glass = AgentMaterial { flags: ROLE_GLASS << M_ROLE_SHIFT, ..Default::default() };
        let mut vertices: Vec<AgentVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        // a windscreen whose wrapped edge turns to the side (same connected pane)
        let screen = push_pane(&mut vertices, &mut indices,
            &[[-0.4, 1.1, 0.8], [0.4, 1.1, 0.8], [0.4, 1.4, 0.7], [-0.4, 1.4, 0.7], [0.8, 1.1, 0.5], [0.8, 1.4, 0.45]],
            &[[0, 1, 2], [0, 2, 3], [1, 2, 5], [1, 5, 4]], 0);
        // the minivan's front quarter ahead of the split, leaning inward
        let quarter = push_pane(&mut vertices, &mut indices,
            &[[0.75, 1.1, 0.9], [0.75, 1.1, 1.1], [0.75, 1.4, 1.1], [0.75, 1.4, 0.9]],
            &[[0, 1, 2], [0, 2, 3]], 0);
        // the coupe's quarter: its front 2 cm cross the split, the pane's centroid is behind
        let coupe = push_pane(&mut vertices, &mut indices,
            &[[0.75, 1.0, -0.9], [0.75, 1.0, -0.18], [0.75, 1.3, -0.18], [0.75, 1.3, -0.9]],
            &[[0, 1, 2], [0, 2, 3]], 0);
        // two seam-sharing side panes, each its own cooked block: front ahead, rear behind
        let front = push_pane(&mut vertices, &mut indices,
            &[[0.8, 0.9, -0.2], [0.8, 0.9, 0.8], [0.8, 1.2, 0.8], [0.8, 1.2, -0.2]],
            &[[0, 1, 2], [0, 2, 3]], 0);
        let rear = push_pane(&mut vertices, &mut indices,
            &[[0.8, 0.9, -0.8], [0.8, 0.9, -0.2], [0.8, 1.2, -0.2], [0.8, 1.2, -0.8]],
            &[[0, 1, 2], [0, 2, 3]], 0);
        let car_indices = indices.len() as u32;
        // the city bus: its driver window spans the tagged front-door glass range
        let bus_driver = push_pane(&mut vertices, &mut indices,
            &[[1.25, 1.2, 4.8], [1.25, 1.2, 5.7], [1.25, 2.3, 5.7], [1.25, 2.3, 4.8]],
            &[[0, 1, 2], [0, 2, 3]], 0);
        let bus_door = push_pane(&mut vertices, &mut indices,
            &[[-1.26, 0.5, 5.258], [-1.26, 0.5, 5.59], [-1.26, 2.2, 5.59], [-1.26, 2.2, 5.258]],
            &[[0, 1, 2], [0, 2, 3]], PART_DRIVER_DOOR);
        let mesh = GpuMesh { glass_first: 0, glass_count: indices.len() as u32, ..Default::default() };
        // the bus panes live far ahead, so classify them with the bus's split; the rest with -0.2
        let code = |vertices: &[AgentVertex], base: usize, n: usize| vertices[base..base + n].iter().map(|v| (v.tag >> 24) & 0xf).collect::<Vec<_>>();
        let mut car = vertices.clone();
        let car_mesh = GpuMesh { glass_first: 0, glass_count: car_indices, ..mesh };
        tag_mesh_glass(&mut car, &car_mesh, -0.2, [0.0, 0.7, 0.0], &indices, &[glass]);
        assert!(code(&car, screen, 6).iter().all(|&c| c == 1), "wrapped windscreen edge stays windscreen: {:?}", code(&car, screen, 6));
        assert!(code(&car, quarter, 4).iter().all(|&c| c == 2), "tumblehome quarter is front side: {:?}", code(&car, quarter, 4));
        assert!(code(&car, coupe, 4).iter().all(|&c| c == 3), "quarter crossing the split is whole rear side: {:?}", code(&car, coupe, 4));
        assert!(code(&car, front, 4).iter().all(|&c| c == 2), "front side: {:?}", code(&car, front, 4));
        assert!(code(&car, rear, 4).iter().all(|&c| c == 3), "seam-sharing rear side stays behind: {:?}", code(&car, rear, 4));
        assert!(vertices[bus_driver..bus_driver + 4].iter().all(|v| ((v.tag >> 24) & 0xf) == 0), "off path: untagged");
        tag_mesh_glass(&mut car, &mesh, 5.258, [0.0, 1.7, 0.0], &indices, &[glass]);
        assert!(code(&car, bus_driver, 4).iter().all(|&c| c == 2), "bus driver window contains the door glass's z range: {:?}", code(&car, bus_driver, 4));
        assert!(code(&car, bus_door, 4).iter().all(|&c| c == 2), "tagged front door is front side: {:?}", code(&car, bus_door, 4));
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
