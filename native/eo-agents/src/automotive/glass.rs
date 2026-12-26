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
//!
//! With `--car-day-glass` on, [`tag_cabin`] also marks what stands inside each body's cabin
//! (the same tag bits, on the opaque vertices), found from the body's own windows
//! ([`Cabin`]): those surfaces are lit only by what comes in through the glass.

use crate::library::Library;
use crate::vehicles::{ROLE_GLASS, ROLE_GLASS_TINT, ROLE_LIVERY, role_of_flags, unpack_normal_fine};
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
    /// A body whose glass reaches above this height is a bus, m.
    pub bus_top: f32,
    /// A bus without a hinged driver's door: its passengers' windows begin this far ahead of the front axle, m.
    pub bus_ahead_m: f32,
    /// Inward-facing glass over outward-facing glass, by area, above which a body's panes are two faces.
    pub double_share: f32,
}

impl FrameRules {
    pub fn from_records() -> Result<Self> {
        let set = records()?;
        Ok(Self {
            wheelbase_share: number(&set, "car-glass/body/split", "wheelbase_share")? as f32,
            bus_top: number(&set, "car-glass/body/type", "bus_top")? as f32,
            bus_ahead_m: number(&set, "car-glass/body/split", "bus_ahead_m")? as f32,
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

/// The shares of the light a pane of [`seen`]'s glass sends back, both its faces together, and passes:
/// the first face's Fresnel (exact: Schlick's is a fifth under it at 60 degrees) and the
/// second's seen through the glass both ways, with what bounces between them, for each
/// polarisation and their mean. The shader's day glass does the same (agents_draw.wgsl
/// `ag_dg_optics`).
pub fn pane(t0: f64, nv: f64, n: f64) -> [f64; 2] {
    let f0 = ((n - 1.0) / (n + 1.0)).powi(2);
    let ti = (t0 / (1.0 - f0).powi(2)).min(1.0);
    let ct = (1.0 - (1.0 - nv * nv) / (n * n)).max(1e-8).sqrt();
    let t = ti.powf(1.0 / ct);
    let both = |r: f64| {
        let f = r * r;
        let once = (1.0 - f).powi(2) / (1.0 - f * f * t * t);
        [f + once * f * t * t, once * t]
    };
    let (s, p) = (both((nv - n * ct) / (nv + n * ct)), both((n * nv - ct) / (n * nv + ct)));
    [0.5 * (s[0] + p[0]), 0.5 * (s[1] + p[1])]
}

/// The glass frame of every model (non-vehicles zero), in model order, for the frames'
/// texture: x the B-pillar's z (the front doors' glass from here forward), y the top of
/// the glass, z 1 for a body whose panes are two faces, w the windscreen's foot (the glass
/// furthest forward).
pub fn frames(lib: &Library, rules: FrameRules) -> Vec<[f32; 4]> {
    lib.models.iter().map(|m| frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)).collect()
}

/// The frame of one model from its finest level's glass (materials with the glass or tint
/// role: a library cooked with `--car-materials`).
pub fn frame(m: &GpuModel, meshes: &[GpuMesh], indices: &[u32], vertices: &[AgentVertex], materials: &[AgentMaterial], rules: FrameRules) -> [f32; 4] {
    if m.class != CLASS_VEHICLE || m.meshes[0] == NO_MESH {
        return [0.0; 4];
    }
    let Some(mesh) = meshes.get(m.meshes[0] as usize) else { return [0.0; 4] };
    let first = mesh.glass_first as usize;
    let Some(tris) = indices.get(first..first + mesh.glass_count as usize) else { return [0.0; 4] };
    let vertex = |i: u32| vertices.get((mesh.base_vertex + i as i32) as usize);
    let (cy, cz) = (m.center[1], m.center[2]);
    let (mut split, mut top, mut ahead) = (f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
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
            ahead = ahead.max(q.z);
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
    let split = if split.is_finite() {
        split
    } else if top > rules.bus_top {
        m.wheel[0][2] + rules.bus_ahead_m
    } else {
        m.wheel[0][2] - rules.wheelbase_share * (m.wheel[0][2] - m.wheel[2][2])
    };
    let double = outward > 0.0 && inward > rules.double_share as f64 * outward;
    [split, top, if double { 1.0 } else { 0.0 }, ahead]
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

/// One mesh's glass triangles with the pane each belongs to, the panes, and the z range of the
/// driver's door glass: the connected components [`tag_vertices`] classes.
type Panes = (Vec<(PaneTri, usize)>, Vec<PaneComp>, Option<(f32, f32)>);

fn panes(vertices: &[AgentVertex], mesh: &GpuMesh, center: [f32; 3], indices: &[u32], materials: &[AgentMaterial]) -> Panes {
    let first = mesh.glass_first as usize;
    let Some(tris) = indices.get(first..first + mesh.glass_count as usize) else { return Default::default() };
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
    let mut roots: HashMap<usize, usize> = HashMap::new();
    let mut comps: Vec<PaneComp> = Vec::new();
    let mut of = Vec::with_capacity(out.len());
    for tri in &out {
        let root = find(&mut parent, tri.weld);
        let ci = *roots.entry(root).or_insert_with(|| {
            let ci = comps.len();
            comps.push(PaneComp { normal: glam::Vec3::ZERO, area: 0.0, centroid: glam::Vec3::ZERO, zmin: f32::INFINITY, zmax: f32::NEG_INFINITY });
            ci
        });
        of.push(ci);
        let c = &mut comps[ci];
        c.normal += tri.normal;
        c.area += tri.area;
        c.centroid += tri.centroid * tri.area as f32;
        c.zmin = c.zmin.min(tri.zmin);
        c.zmax = c.zmax.max(tri.zmax);
    }
    (out.into_iter().zip(of).collect(), comps, door)
}

fn tag_mesh_glass(vertices: &mut [AgentVertex], mesh: &GpuMesh, split: f32, center: [f32; 3], indices: &[u32], materials: &[AgentMaterial]) {
    let (tris, comps, door) = panes(vertices, mesh, center, indices, materials);
    let class = |c: &PaneComp| {
        if c.normal.length_squared() == 0.0 {
            return None;
        }
        let n = c.normal.normalize();
        let centroid = c.centroid / c.area as f32;
        Some(if n.x.abs() > n.z.abs() {
            let front = centroid.z >= split || door.is_some_and(|(lo, hi)| c.zmin <= lo && c.zmax >= hi);
            if front { 1 } else { 2 }
        } else if n.z > 0.0 {
            0
        } else {
            3
        })
    };
    let classes: Vec<Option<u32>> = comps.iter().map(class).collect();
    for (tri, pane) in &tris {
        let Some(cls) = classes[*pane] else { continue };
        for &i in &tri.corners {
            if let Some(v) = vertices.get_mut(i) {
                v.tag = (v.tag & !PANE_MASK) | (cls + 1) << PANE_SHIFT;
            }
        }
    }
}

/// How [`smooth_sheets`] reads a pane, from the records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheetRules {
    /// The sheet is a surface of the lowest order (two to four) this near the pane, m (rms).
    pub order_rms_m: f64,
    /// A vertex this near the sheet takes its normal; at twice as far it keeps the mesh's, m.
    pub follow_m: f64,
}

impl SheetRules {
    pub fn from_records() -> Result<Self> {
        let set = records()?;
        let get = |name| number(&set, "car-glass/sheet", name);
        Ok(Self { order_rms_m: get("order_rms_m")?, follow_m: get("follow_m")? })
    }
}

/// A surface's height over a plane, up to the fourth order in `x` and `y`.
#[derive(Clone, Copy)]
struct Sheet([f64; 15]);

impl Sheet {
    const POWERS: [(i32, i32); 15] = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4)];

    /// The nearest surface with `N` terms to the points (x, y, height, weight).
    fn of<const N: usize>(points: &[[f64; 4]]) -> Option<Self> {
        let rows: Vec<_> = points.iter().map(|&[x, y, h, w]| (std::array::from_fn(|i| x.powi(Self::POWERS[i].0) * y.powi(Self::POWERS[i].1)), h, w)).collect();
        fit::<N>(&rows).map(|k| Self(std::array::from_fn(|i| k.get(i).copied().unwrap_or(0.0))))
    }

    fn height(&self, x: f64, y: f64) -> f64 {
        self.0.iter().zip(Self::POWERS).map(|(k, (i, j))| k * x.powi(i) * y.powi(j)).sum()
    }

    fn slope(&self, x: f64, y: f64) -> [f64; 2] {
        self.0.iter().zip(Self::POWERS).fold([0.0; 2], |[a, b], (k, (i, j))| {
            let dx = if i > 0 { k * f64::from(i) * x.powi(i - 1) * y.powi(j) } else { 0.0 };
            let dy = if j > 0 { k * f64::from(j) * x.powi(i) * y.powi(j - 1) } else { 0.0 };
            [a + dx, b + dy]
        })
    }

    fn rms(&self, points: &[[f64; 4]]) -> f64 {
        let (e, w) = points.iter().fold((0.0, 0.0), |(e, a), &[x, y, h, w]| (e + w * (self.height(x, y) - h).powi(2), a + w));
        (e / w).sqrt()
    }
}

/// (`--car-sharp-reflections`) Give each window pane the normals of one smooth sheet. A car's
/// window is a single sheet of glass bent once, and mirrors the street without a ripple. A
/// body's mesh follows that sheet to a few millimetres, but its normals stray from it by up to
/// 14 degrees (rms), and a mirror doubles that: a straight wall came back as waves. The sheet is
/// fitted to the pane's own vertices, each face and each level by itself; no vertex moves, and a
/// wrapped edge the sheet does not follow keeps the mesh's normal. `vertices` is the draw's copy.
pub fn smooth_sheets(vertices: &mut [AgentVertex], lib: &Library, rules: SheetRules) {
    let mut seen = std::collections::HashSet::new();
    for m in lib.models.iter().filter(|m| m.class == CLASS_VEHICLE && m.skeleton == 0) {
        for &mi in m.meshes.iter().filter(|&&mi| mi != NO_MESH) {
            let Some(mesh) = lib.meshes.get(mi as usize).filter(|_| seen.insert(mi)) else { continue };
            smooth_mesh_glass(vertices, mesh, m.center, lib, rules);
        }
    }
}

fn smooth_mesh_glass(vertices: &mut [AgentVertex], mesh: &GpuMesh, center: [f32; 3], lib: &Library, rules: SheetRules) {
    let (tris, comps, _) = panes(&lib.vertices, mesh, center, &lib.indices, &lib.materials);
    let mut weights: Vec<std::collections::BTreeMap<usize, f64>> = vec![Default::default(); comps.len()];
    for (tri, pane) in &tris {
        for i in tri.corners {
            *weights[*pane].entry(i).or_default() += tri.area / 3.0;
        }
    }
    for (c, weights) in comps.iter().zip(&weights) {
        let n = c.normal.normalize_or_zero();
        if n == glam::Vec3::ZERO {
            continue;
        }
        let (u, w) = n.any_orthonormal_pair();
        let mid = c.centroid / c.area as f32;
        // the outer face's vertices, then the inner face's; an edge's between them stay as they are
        for sign in [1.0f32, -1.0] {
            let face: Vec<(usize, [f64; 4])> = weights
                .iter()
                .filter(|(i, _)| unpack_normal_fine(lib.vertices[**i].normal).dot(n) * sign > 0.5)
                .map(|(&i, &area)| {
                    let d = glam::Vec3::from(lib.vertices[i].pos) - mid;
                    (i, [f64::from(d.dot(u)), f64::from(d.dot(w)), f64::from(d.dot(n)), area])
                })
                .collect();
            let points: Vec<[f64; 4]> = face.iter().map(|f| f.1).collect();
            if points.len() < 6 {
                continue;
            }
            let orders = [Sheet::of::<6>(&points), if points.len() >= 20 { Sheet::of::<10>(&points) } else { None }, if points.len() >= 30 { Sheet::of::<15>(&points) } else { None }];
            let near = |s: &&Sheet| s.rms(&points) <= rules.order_rms_m;
            let Some(sheet) = orders.iter().flatten().find(near).or_else(|| orders.iter().flatten().last()) else { continue };
            for (i, [x, y, h, _]) in face {
                let kept = (((sheet.height(x, y) - h).abs() / rules.follow_m) - 1.0).clamp(0.0, 1.0) as f32;
                let [dx, dy] = sheet.slope(x, y);
                let smooth = (n - u * dx as f32 - w * dy as f32).normalize() * sign;
                let own = unpack_normal_fine(lib.vertices[i].normal);
                if let Some(v) = vertices.get_mut(i) {
                    v.normal = crate::vehicles::pack_normal_fine(smooth.lerp(own, kept));
                }
            }
        }
    }
}

/// The tag code (bits 24..27) of an opaque vertex inside the cabin ([`tag_cabin`]).
pub const CABIN_CODE: u32 = 8;
/// Added to a pane's class where its mesh draws the pane as one face and the body's finest
/// level draws it as two (the shader's frame speaks for the finest level).
pub const ONE_FACE: u32 = 8;

/// How [`Cabin`] is read, from the records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CabinRules {
    /// This far inside the windows' own surfaces and the roof the cabin starts, m.
    pub margin_m: f32,
    /// A surface facing down is the headlining to this far over the side windows' top, m.
    pub lining_m: f32,
    /// A bus's ceiling stands this far over its side windows' top, m.
    pub bus_rise_m: f32,
    /// Under the windscreen's and the rear window's foot the cabin starts this far inside it, m.
    pub under_m: f32,
    /// The cabin reaches this far under the side windows' lower edge, m.
    pub depth_m: f32,
    /// Nothing nearer a wheel's axle than this many wheel radii is cabin (the arch's lining).
    pub arch: f32,
}

impl CabinRules {
    pub fn from_records() -> Result<Self> {
        let set = records()?;
        let get = |name| number(&set, "car-glass/cabin/space", name).map(|v| v as f32);
        Ok(Self { margin_m: get("margin_m")?, lining_m: get("lining_m")?, bus_rise_m: get("bus_rise_m")?, under_m: get("under_m")?, depth_m: get("depth_m")?, arch: get("arch")? })
    }
}

/// Weighted least squares of `y` over `N` terms; None where the points do not settle them.
fn fit<const N: usize>(rows: &[([f64; N], f64, f64)]) -> Option<[f64; N]> {
    // (a little of each term held toward zero, so a flat pane's square term stays small)
    let mut m = [[0f64; N]; N];
    let mut r = [0f64; N];
    for (x, y, w) in rows {
        for i in 0..N {
            r[i] += w * x[i] * y;
            for j in 0..N {
                m[i][j] += w * x[i] * x[j];
            }
        }
    }
    let scale = m[0][0];
    if scale <= 1e-6 {
        return None;
    }
    for (i, row) in m.iter_mut().enumerate().skip(1) {
        row[i] += 1e-5 * scale;
    }
    for i in 0..N {
        let p = (i..N).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        m.swap(i, p);
        r.swap(i, p);
        if m[i][i].abs() < 1e-12 * scale {
            return None;
        }
        for k in i + 1..N {
            let f = m[k][i] / m[i][i];
            for j in i..N {
                m[k][j] -= f * m[i][j];
            }
            r[k] -= f * r[i];
        }
    }
    let mut out = [0f64; N];
    for i in (0..N).rev() {
        out[i] = (r[i] - (i + 1..N).map(|j| m[i][j] * out[j]).sum::<f64>()) / m[i][i];
    }
    Some(out)
}

/// The space inside a body's windows, in its own frame: between the side windows (their
/// half width over height and length), behind the windscreen and ahead of the rear window
/// (their z over height and width), from a little under the side windows' lower edge to the
/// glass's top. Read from the finest level's glass, so every level of a body has the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cabin {
    side: [f64; 5],
    front: Option<[f64; 3]>,
    rear: Option<[f64; 3]>,
    /// The side windows' height and length, the windscreen's and the rear window's foot.
    y: [f64; 2],
    z: [f64; 2],
    foot: [f64; 2],
    wheels: [[f32; 4]; 4],
    wheel_radius: f32,
    bus: bool,
}

impl Cabin {
    /// None for a model without side windows (no cabin is found, and nothing is marked).
    pub fn of(m: &GpuModel, lib: &Library, rules: FrameRules) -> Option<Self> {
        let f = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules);
        if f[1] <= 0.0 {
            return None;
        }
        let mesh = lib.meshes.get(m.meshes[0] as usize)?;
        let first = mesh.glass_first as usize;
        let tris = lib.indices.get(first..first + mesh.glass_count as usize)?;
        let (mut side, mut front, mut rear) = (vec![], vec![], vec![]);
        for t in tris.chunks_exact(3) {
            let Some(v) = corners(t, mesh, &lib.vertices) else { continue };
            if !lib.materials.get((v[0].tag & 0xffff) as usize).is_some_and(|mat| matches!(role_of_flags(mat.flags), ROLE_GLASS | ROLE_GLASS_TINT)) {
                continue;
            }
            let p = v.map(|v| glam::Vec3::from(v.pos));
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            let c = (p[0] + p[1] + p[2]) / 3.0;
            let n = cross.normalize_or_zero() * cross.dot(c - glam::Vec3::new(0.0, m.center[1], m.center[2])).signum();
            let w = 0.5 * f64::from(cross.length()) / 3.0;
            for q in p.map(|q| q.as_dvec3()) {
                if n.x.abs() > n.z.abs() {
                    side.push(([1.0, q.y, q.y * q.y, q.z, q.z * q.z], q.x.abs(), w));
                } else if n.z > 0.0 {
                    front.push(([1.0, q.y, q.x * q.x], q.z, w));
                } else {
                    rear.push(([1.0, q.y, q.x * q.x], q.z, w));
                }
            }
        }
        let span = |lo: f64, hi: f64, v: f64| (lo.min(v), hi.max(v));
        let (mut y, mut z) = ((f64::MAX, f64::MIN), (f64::MAX, f64::MIN));
        for (x, ..) in &side {
            y = span(y.0, y.1, x[1]);
            z = span(z.0, z.1, x[3]);
        }
        let foot = |rows: &[([f64; 3], f64, f64)]| rows.iter().map(|r| r.0[1]).fold(f64::MAX, f64::min);
        Some(Self {
            side: fit(&side)?,
            foot: [foot(&front), foot(&rear)],
            front: fit(&front),
            rear: fit(&rear),
            y: [y.0, y.1],
            z: [z.0, z.1],
            wheels: m.wheel,
            wheel_radius: m.wheel_radius,
            bus: f[1] > rules.bus_top,
        })
    }

    /// Whether a triangle of the body is inside: its middle at least the margin inside every
    /// wall of the space (the windows, the roof over them), or nearer or a little past it and
    /// facing back into the cabin (a door card, the headlining, a cab's back wall). The body's
    /// own skin (`skin`: paint and livery) is inside only where it faces the cabin's middle or
    /// stands `under_m` inside every wall, so no outer panel is ever taken for a lining.
    pub fn holds(&self, v: [&AgentVertex; 3], skin: bool, rules: CabinRules) -> bool {
        let q = v.map(|v| glam::Vec3::from(v.pos).as_dvec3());
        let n = v.iter().map(|v| unpack_normal_fine(v.normal)).sum::<glam::Vec3>().normalize_or_zero().as_dvec3();
        let p = (q[0] + q[1] + q[2]) / 3.0;
        let [x, y, z] = p.to_array();
        let middle = glam::DVec3::new(0.0, 0.5 * (self.y[0] + self.y[1]), 0.5 * (self.z[0] + self.z[1])) - p;
        let faces_in = n.dot(middle) > 0.0 && (q[1] - q[0]).cross(q[2] - q[0]).dot(middle) > 0.0;
        let (margin, lining) = (f64::from(rules.margin_m), f64::from(rules.lining_m));
        let (sy, sz) = (y.clamp(self.y[0], self.y[1]), z.clamp(self.z[0], self.z[1]));
        let s = &self.side;
        let across = s[0] + s[1] * sy + s[2] * sy * sy + s[3] * sz + s[4] * sz * sz;
        // under a pane's foot the cabin goes no further out than at its foot
        let end = |f: &Option<[f64; 3]>, foot: f64, bare: f64| f.map_or((bare, [0.0; 2]), |f| (f[0] + f[1] * y.max(foot) + f[2] * x * x, [2.0 * f[2] * x, if y > foot { f[1] } else { 0.0 }]));
        let (ahead, fa) = end(&self.front, self.foot[0], self.z[1]);
        let (behind, ra) = end(&self.rear, self.foot[1], self.z[0]);
        // a bonnet's or a tailgate's own shape comes in under the glass's foot
        let under = |foot: f64| if y < foot { f64::from(rules.under_m) } else { margin };
        let back = if self.rear.is_some() { margin } else { f64::from(rules.depth_m) };
        let walls = [
            (across - x.abs(), margin, margin, glam::DVec3::new(x.signum(), 0.0, 0.0)),
            (self.y[1] + if self.bus { f64::from(rules.bus_rise_m) } else { 0.0 } - y, margin, lining, glam::DVec3::Y),
            (ahead - z, under(self.foot[0]), margin, glam::DVec3::new(-fa[0], -fa[1], 1.0)),
            (z - behind, under(self.foot[1]), back, glam::DVec3::new(ra[0], ra[1], -1.0)),
        ];
        let clear = f64::from(rules.arch * self.wheel_radius);
        // (a post or a grab rail stands well inside every wall: its far side is in the cabin too,
        // where an outer panel lies at a wall)
        let deep = f64::from(rules.under_m);
        y > self.y[0] - f64::from(rules.depth_m)
            && (!skin || faces_in || walls.iter().all(|(inset, ..)| *inset > deep))
            && walls.iter().all(|(inset, clear, past, out)| inset > clear || (*inset > -past && n.dot(out.normalize()) < -0.5))
            && self.wheels.iter().all(|w| (y - f64::from(w[1])).hypot(z - f64::from(w[2])) > clear)
    }
}

fn corners<'a>(t: &[u32], mesh: &GpuMesh, vertices: &'a [AgentVertex]) -> Option<[&'a AgentVertex; 3]> {
    let v = |i: u32| vertices.get(usize::try_from(mesh.base_vertex + i as i32).ok()?);
    Some([v(t[0])?, v(t[1])?, v(t[2])?])
}

/// (`--car-day-glass`, after [`tag_vertices`]) Mark every vehicle mesh's opaque triangles
/// inside the cabin with [`CABIN_CODE`], and add [`ONE_FACE`] to the pane classes of a mesh
/// whose panes are one face on a body whose finest level draws two. The shader reads a
/// triangle's code from its first vertex, so a vertex takes the code only where every
/// triangle it starts is inside.
pub fn tag_cabin(vertices: &mut [AgentVertex], lib: &Library, rules: FrameRules, space: CabinRules) {
    let mut seen = std::collections::HashSet::new();
    for m in &lib.models {
        if m.class != CLASS_VEHICLE || m.skeleton != 0 || m.meshes[0] == NO_MESH {
            continue;
        }
        let cabin = Cabin::of(m, lib, rules);
        let faces = |mi: u32| frame(&GpuModel { meshes: [mi; 4], ..*m }, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)[2];
        let two = faces(m.meshes[0]) > 0.5;
        for &mi in &m.meshes {
            if mi == NO_MESH || !seen.insert(mi) {
                continue;
            }
            let Some(mesh) = lib.meshes.get(mi as usize) else { continue };
            let list = |first: u32, count: u32| lib.indices.get(first as usize..(first + count) as usize).unwrap_or(&[]);
            let at = |i: u32| usize::try_from(mesh.base_vertex + i as i32).ok().filter(|&i| i < vertices.len());
            let mut codes: HashMap<usize, u32> = HashMap::new();
            if two && faces(mi) < 0.5 {
                for v in list(mesh.glass_first, mesh.glass_count).iter().filter_map(|&i| at(i)) {
                    let class = vertices[v].tag >> PANE_SHIFT & 0xf;
                    if (1..=4).contains(&class) {
                        codes.insert(v, class + ONE_FACE);
                    }
                }
            }
            if let Some(cabin) = &cabin {
                for t in list(mesh.first_index, mesh.index_count).chunks_exact(3) {
                    let (Some(first), Some(v)) = (at(t[0]), corners(t, mesh, &lib.vertices)) else { continue };
                    let skin = lib.materials.get((v[0].tag & 0xffff) as usize).is_some_and(|m| m.flags & crate::M_PAINT != 0 || role_of_flags(m.flags) == ROLE_LIVERY);
                    let inside = cabin.holds(v, skin, space);
                    let code = codes.entry(first).or_insert(CABIN_CODE);
                    if !inside {
                        *code = 0;
                    }
                }
            }
            for (v, code) in codes {
                vertices[v].tag = (vertices[v].tag & !PANE_MASK) | code << PANE_SHIFT;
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

    /// What a pane reflects and passes, against a flat pane of soda-lime glass (index 1.52)
    /// worked out face by face, at 0, 60 and 80 degrees. Tint takes the second face's share of
    /// the reflection, never the first's.
    #[test]
    fn car_glass_reflects_with_both_faces() {
        for (t0, reflects, passes) in [(0.70, [0.065, 0.125, 0.458], [0.70, 0.60, 0.30]), (0.20, [0.044, 0.094, 0.393], [0.20, 0.13, 0.05])] {
            for (i, deg) in [0.0f64, 60.0, 80.0].into_iter().enumerate() {
                let [r, t] = pane(t0, deg.to_radians().cos(), 1.52);
                assert!((r - reflects[i]).abs() < 0.002, "{t0} at {deg} degrees reflects {r:.4}, not {}", reflects[i]);
                assert!((t - passes[i]).abs() < 0.006, "{t0} at {deg} degrees passes {t:.4}, not {}", passes[i]);
            }
        }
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

    /// One pane as one face or two; the B-pillar from the driver's door glass, else the wheelbase, on a bus ahead of the front axle.
    #[test]
    fn car_glass_frame_reads_the_door_and_the_faces() {
        let glass = AgentMaterial { flags: ROLE_GLASS << M_ROLE_SHIFT, ..Default::default() };
        let rules = FrameRules { wheelbase_share: 0.6, bus_top: 2.5, bus_ahead_m: 0.66, double_share: 0.25 };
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
        assert_eq!(f, [0.5, 1.3, 0.0, 0.5], "one face; the door's glass from z 0.5, which is the furthest forward");
        let f = one([quad(0.8, true, 9.0), quad(0.797, false, 9.0)].concat());
        assert_eq!(f[2], 1.0, "two faces");
        assert!((f[0] - (1.4 - 0.6 * 2.7)).abs() < 1e-6, "no door: the wheelbase's share, {}", f[0]);
        let tall = |door_from: f32| one(quad(0.8, true, door_from).into_iter().map(|v| AgentVertex { pos: [v.pos[0], v.pos[1] + 1.6, v.pos[2]], ..v }).collect());
        assert!((tall(9.0)[0] - (1.4 + 0.66)).abs() < 1e-6, "a bus without the door: ahead of its front axle, {}", tall(9.0)[0]);
        assert_eq!(tall(0.5)[0], 0.5, "a bus with a hinged door: the door's glass");
        let person = GpuModel { class: crate::CLASS_PERSON, ..model };
        assert_eq!(frame(&person, &[], &[], &[], &[], rules), [0.0; 4]);
    }

    /// One level's triangles in the body's frame, the opaque ones first.
    struct Soup {
        corner: Vec<Vec3>,
        edges: Vec<[Vec3; 2]>,
        /// The normal the shader has, the material's flags and the tag code of the triangle's first vertex.
        face: Vec<(Vec3, u32, u32)>,
        opaque: usize,
    }

    impl Soup {
        fn of(lib: &Library, tagged: &[AgentVertex], mesh: &GpuMesh) -> Self {
            let mut out = Soup { corner: vec![], edges: vec![], face: vec![], opaque: 0 };
            for (first, count) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
                for t in lib.indices[first as usize..(first + count) as usize].chunks_exact(3) {
                    let v = corners(t, mesh, tagged).unwrap();
                    let p = v.map(|v| Vec3::from(v.pos));
                    out.corner.push(p[0]);
                    out.edges.push([p[1] - p[0], p[2] - p[0]]);
                    out.face.push((v.iter().map(|v| unpack_normal_fine(v.normal)).sum::<Vec3>().normalize_or_zero(), lib.materials[(v[0].tag & 0xffff) as usize].flags, v[0].tag >> 24 & 15));
                }
                if first == mesh.first_index && out.opaque == 0 {
                    out.opaque = out.corner.len();
                }
            }
            out
        }

        fn hit(&self, range: std::ops::Range<usize>, o: Vec3, d: Vec3, tmin: f32) -> Option<(f32, usize)> {
            let mut best: Option<(f32, usize)> = None;
            for i in range {
                let [e1, e2] = self.edges[i];
                let h = d.cross(e2);
                let a = e1.dot(h);
                if a.abs() < 1e-10 {
                    continue;
                }
                let s = o - self.corner[i];
                let u = s.dot(h) / a;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = d.dot(q) / a;
                let t = e2.dot(q) / a;
                if v >= 0.0 && u + v <= 1.0 && t > tmin && best.is_none_or(|b| t < b.0) {
                    best = Some((t, i));
                }
            }
            best
        }
    }

    /// The fleet as play cooks it, its vertices as `--car-day-glass` marks them.
    fn fleet() -> (Library, Vec<AgentVertex>) {
        use crate::library::{CookOptions, PeopleSource};
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { fleet_v4: true, studio_cars: true, car_materials: true, far_body: true, ..Default::default() };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        let (rules, space) = (FrameRules::from_records().unwrap(), CabinRules::from_records().unwrap());
        let mut v = lib.vertices.clone();
        tag_vertices(&mut v, &lib, rules);
        tag_cabin(&mut v, &lib, rules, space);
        (lib, v)
    }

    /// `f` for every fleet body on a few threads, its results by body name.
    fn each_body<T: Send>(lib: &Library, f: impl Fn(&GpuModel) -> T + Sync) -> std::collections::BTreeMap<String, T> {
        let bodies: Vec<(&String, &GpuModel)> = lib.meta.vehicle_models.iter().map(|(k, m)| (k, &lib.models[*m as usize])).collect();
        let (next, out) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(std::collections::BTreeMap::new()));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    while let Some((name, m)) = bodies.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        let r = f(m);
                        out.lock().unwrap().insert((*name).clone(), r);
                    }
                });
            }
        });
        out.into_inner().unwrap()
    }

    /// Eyes round a body, `heights` over the street, and the rays each sends over the body.
    fn looks(m: &GpuModel, top: f32, heights: &[f32], each: impl FnMut(Vec3, Vec3)) {
        let mut each = each;
        for (az, &h) in (0..12).flat_map(|az| heights.iter().map(move |h| (az, h))) {
            let a = (az as f32 + 0.37) / 12.0 * std::f32::consts::TAU;
            let mid = Vec3::new(m.center[0], 0.0, m.center[2]);
            let eye = mid + Vec3::Y * h + Vec3::new(a.cos(), 0.0, a.sin()) * (m.radius + 2.0);
            let across = Vec3::new(-a.sin(), 0.0, a.cos());
            for (iy, ix) in (0..8).flat_map(|iy| (0..9).map(move |ix| (iy, ix))) {
                let to = mid + Vec3::Y * (0.35 + (iy as f32 + 0.5) / 8.0 * (top - 0.2)) + across * ((ix as f32 + 0.5) / 9.0 - 0.5) * m.radius * 1.6;
                each(eye, (to - eye).normalize());
            }
        }
    }

    fn is_window(flags: u32) -> bool {
        matches!(role_of_flags(flags), ROLE_GLASS | ROLE_GLASS_TINT)
    }

    /// Whether agents_draw.wgsl `ag_dg_cabin` gives a surface seen along `d` the cabin's light.
    fn cabin_lit((n, flags, code): (Vec3, u32, u32), d: Vec3) -> bool {
        let role = role_of_flags(flags);
        let shell = flags & crate::M_PAINT != 0 || role == ROLE_LIVERY || role == 0 || role == crate::vehicles::ROLE_TRIM;
        role == crate::vehicles::ROLE_INTERIOR || shell && (code == CABIN_CODE || n.dot(d) > 0.05)
    }

    /// The windscreen's foot stands ahead of the front seats and no further than the nose on every body
    /// (agents_draw.wgsl `ag_cg_eye_inside` takes an eye behind it for one in the car).
    #[test]
    fn car_glass_frame_holds_the_front_seats() {
        let (lib, _) = fleet();
        let rules = FrameRules::from_records().unwrap();
        let mut seen = 0;
        for m in lib.models.iter().filter(|m| m.class == CLASS_VEHICLE) {
            let [split, top, _, ahead] = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules);
            if top <= 0.0 {
                continue;
            }
            let (mesh, rear) = (&lib.meshes[m.meshes[0] as usize], m.wheel[2][2].min(2.0 * m.center[2] - ahead));
            let all = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
            let nose = all.iter().map(|&i| lib.vertices[(mesh.base_vertex + i as i32) as usize].pos[2]).fold(f32::MIN, f32::max);
            println!("windscreen foot {ahead:.2} m, nose {nose:.2}, B-pillar {split:.2}, front axle {:.2}, back to {rear:.2}, glass to {top:.2}", m.wheel[0][2]);
            assert!(ahead > split + 0.4 && ahead <= nose && rear < split - 0.3 && top > 1.0, "{ahead} {nose} {split} {rear} {top}");
            seen += 1;
        }
        assert!(seen > 15, "{seen}");
    }

    /// (`--car-day-glass`) Over every body and level: from outside, no painted panel and next
    /// to no trim is taken for the cabin; through the windows, most of what is seen is.
    #[test]
    fn car_glass_marks_the_cabin_and_nothing_outside_it() {
        let (lib, tagged) = fleet();
        let rules = FrameRules::from_records().unwrap();
        let found = each_body(&lib, |m| {
            let top = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)[1];
            let mut n = [0u32; 6];
            for &mi in &m.meshes {
                let soup = Soup::of(&lib, &tagged, &lib.meshes[mi as usize]);
                looks(m, top, &[1.0, 1.62, 3.5], |eye, d| {
                    let Some((t, i)) = soup.hit(0..soup.corner.len(), eye, d, 0.0) else { return };
                    let (_, flags, code) = soup.face[i];
                    if i < soup.opaque {
                        let shell = matches!(role_of_flags(flags), 0 | crate::vehicles::ROLE_TRIM | ROLE_LIVERY);
                        let skin = flags & crate::M_PAINT != 0 || role_of_flags(flags) == ROLE_LIVERY;
                        n[0] += 1;
                        n[1] += u32::from(shell && code == CABIN_CODE);
                        n[2] += u32::from(skin && code == CABIN_CODE);
                    } else if is_window(flags) && let Some((_, i)) = soup.hit(0..soup.opaque, eye, d, t) {
                        let (normal, flags, code) = soup.face[i];
                        n[3] += 1;
                        n[4] += u32::from(!cabin_lit((normal, flags, code), d));
                        n[5] += u32::from(!cabin_lit((normal, flags, 0), d));
                    }
                });
            }
            n
        });
        let sum = found.values().fold([0u32; 6], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        let share = |a: usize, b: usize| f64::from(sum[a]) / f64::from(sum[b]);
        println!("{} rays meet a body from outside: {:.3} % of them on a marked part, {:.3} % on a marked painted one", sum[0], 100.0 * share(1, 0), 100.0 * share(2, 0));
        println!("{} rays meet a surface through a window: {:.1} % keep the street's light, {:.1} % without the marks", sum[3], 100.0 * share(4, 3), 100.0 * share(5, 3));
        assert!(share(1, 0) < 0.005 && share(2, 0) < 0.001, "outside: {found:?}");
        assert!(share(4, 3) < 0.7 * share(5, 3) && share(4, 3) < 0.14, "the marks reach what the windows show: {found:?}");
    }

    /// The recorded share of the street a cabin's surfaces see through its windows, measured:
    /// from the surfaces a standing person sees through them, rays spread as light falls on a
    /// matte surface, the share that leaves without meeting the body.
    #[test]
    fn car_glass_cabin_sees_this_share_of_the_street() {
        let (lib, tagged) = fleet();
        let rules = FrameRules::from_records().unwrap();
        let found = each_body(&lib, |m| {
            let top = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)[1];
            let soup = Soup::of(&lib, &tagged, &lib.meshes[m.meshes[0] as usize]);
            let (mut free, mut rays, mut k) = (0u32, 0u32, 0u32);
            looks(m, top, &[1.62], |eye, d| {
                k += 1;
                let Some((t, i)) = soup.hit(0..soup.corner.len(), eye, d, 0.0).filter(|(_, i)| k % 2 == 0 && *i >= soup.opaque && is_window(soup.face[*i].1)) else { return };
                let _ = i;
                let Some((t, i)) = soup.hit(0..soup.opaque, eye, d, t).filter(|(_, i)| cabin_lit(soup.face[*i], d)) else { return };
                let n = soup.face[i].0 * -soup.face[i].0.dot(d).signum();
                let (p, u) = (eye + d * t + n * 0.004, n.any_orthonormal_vector());
                let v = n.cross(u);
                for j in 0..48 {
                    let r2 = (j as f32 + 0.5) / 48.0;
                    let (sin, cos) = (j as f32 * 2.399_963).sin_cos();
                    let q = (u * cos + v * sin) * r2.sqrt() + n * (1.0 - r2).sqrt();
                    rays += 1;
                    free += u32::from(soup.hit(0..soup.opaque, p, q, 0.01).is_none());
                }
            });
            f64::from(free) / f64::from(rays.max(1))
        });
        let mean = found.values().sum::<f64>() / found.len() as f64;
        println!("the share of the street a cabin sees: {mean:.3} over {} bodies, {:.3} to {:.3}", found.len(), found.values().copied().fold(1.0, f64::min), found.values().copied().fold(0.0, f64::max));
        let recorded = number(&records().unwrap(), "car-glass/cabin/light", "open_share").unwrap();
        assert!((mean - recorded).abs() < 0.02, "{mean:.3}, recorded {recorded}: {found:?}");
    }

    /// (`--car-day-glass`) What the windows let through at each level, against the same with
    /// the materials' own alphas: the near level no longer passes several times the far ones'.
    #[test]
    fn car_glass_is_as_dark_near_as_far() {
        let (lib, tagged) = fleet();
        let (rules, set) = (FrameRules::from_records().unwrap(), records().unwrap());
        let clear = number(&set, "car-glass/position/front-side", "transmittance").unwrap();
        // each level's mean light through one crossing of a window, before and with the switch
        let found = each_body(&lib, |m| {
            m.meshes.map(|mi| {
                let mesh = &lib.meshes[mi as usize];
                let two = frame(&GpuModel { meshes: [mi; 4], ..*m }, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)[2] > 0.5;
                let body = frame(m, &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules)[2] > 0.5;
                let (mut before, mut with, mut area) = (0.0, 0.0, 0.0);
                for t in lib.indices[mesh.glass_first as usize..(mesh.glass_first + mesh.glass_count) as usize].chunks_exact(3) {
                    let v = corners(t, mesh, &tagged).unwrap();
                    let mat = &lib.materials[(v[0].tag & 0xffff) as usize];
                    if !is_window(mat.flags) {
                        continue;
                    }
                    let q = v.map(|v| Vec3::from(v.pos));
                    let a = f64::from((q[1] - q[0]).cross(q[2] - q[0]).length());
                    let code = v[0].tag >> PANE_SHIFT & 0xf;
                    assert_eq!(code > ONE_FACE, body && !two, "a one-face pane of a two-face body says so");
                    before += a * f64::from(1.0 - mat.base[3].max(0.25)).powi(if two { 2 } else { 1 });
                    with += a * clear;
                    area += a;
                }
                (before / area, with / area)
            })
        });
        for (name, levels) in &found {
            println!("{name}: a clear pane passes {} before, {} with the switch", levels.map(|l| format!("{:.2}", l.0)).join(" / "), levels.map(|l| format!("{:.2}", l.1)).join(" / "));
        }
        let worst = found.values().map(|l| l[0].0 / l[1..].iter().map(|l| l.0).fold(1.0, f64::min)).fold(0.0, f64::max);
        println!("before: the near level passed up to {worst:.1} times what a farther one did");
        assert!(worst > 2.0, "what the switch is for: near over far {worst:.1}");
        assert!(found.values().all(|l| l.iter().all(|l| (l.1 - clear).abs() < 1e-9)), "one law at every level");
    }

    /// Whether the ray meets a person standing at `at`: an upright capsule of a 1.78 m body.
    fn meets_person(o: Vec3, d: Vec3, tmin: f32, at: Vec3) -> bool {
        let (r, low, high) = (0.22f32, 0.22f32, 1.56f32);
        (0..400).map(|i| tmin + i as f32 * 0.02).any(|t| {
            let p = o + d * t - at;
            Vec3::new(p.x, p.y - p.y.clamp(low, high), p.z).length() < r
        })
    }

    /// (`--car-sharp-reflections`) A side window's own mirror ray meets a person standing by
    /// the car, on every fleet body with windows: another person looking at the window, and
    /// the player from the camera behind them. The ray starts where agents_rt.wgsl
    /// `ag_rt_self_exit` lets it; the panes' real shapes and normals.
    #[test]
    fn car_glass_side_windows_reflect_the_person_beside_them() {
        let (lib, tagged) = fleet();
        let found = each_body(&lib, |m| {
            let soup = Soup::of(&lib, &tagged, &lib.meshes[m.meshes[0] as usize]);
            let mesh = &lib.meshes[m.meshes[0] as usize];
            // the outer faces of the windows on the person's side (not the far side's inner
            // ones, which face the same way): 16 points of each with their shading normals
            let panes: Vec<(Vec3, Vec3, f32)> = lib.indices[mesh.glass_first as usize..(mesh.glass_first + mesh.glass_count) as usize]
                .chunks_exact(3)
                .filter_map(|t| {
                    let v = corners(t, mesh, &tagged)?;
                    let side = matches!(v[0].tag >> PANE_SHIFT & 0xf, 2 | 3) && is_window(lib.materials[(v[0].tag & 0xffff) as usize].flags);
                    let (q, n) = (v.map(|v| Vec3::from(v.pos)), v.map(|v| unpack_normal_fine(v.normal)));
                    let mid = (q[0] + q[1] + q[2]) / 3.0;
                    let out = (n[0] + n[1] + n[2]).normalize_or_zero();
                    (side && mid.x > m.center[0] && out.x > 0.5).then_some((q, n, (q[1] - q[0]).cross(q[2] - q[0]).length() / 16.0))
                })
                .flat_map(|(q, n, area)| {
                    // the centres of a triangle cut in 16
                    let cut = (0..4).flat_map(|i| (0..4 - i).flat_map(move |j| [(i, j, 1.0f32), (i, j, 2.0)].into_iter().filter(move |c| c.2 < 1.5 || i + j < 3)));
                    cut.map(move |(i, j, up)| {
                        let (u, w) = ((i as f32 + up / 3.0) / 4.0, (j as f32 + up / 3.0) / 4.0);
                        let at = |v: [Vec3; 3]| v[0] * (1.0 - u - w) + v[1] * u + v[2] * w;
                        (at(q), at(n).normalize_or_zero(), area)
                    })
                })
                .collect();
            let area: f32 = panes.iter().map(|p| p.2).sum();
            let z = panes.iter().map(|p| p.0.z * p.2).sum::<f32>() / area;
            let flank = panes.iter().map(|p| p.0.x).fold(0.0, f32::max);
            // the car's own box (`ag_rt_self_exit`): the wheels, the flank and its margin
            let hx = m.wheel.iter().map(|w| (w[0] - m.center[0]).abs()).fold(0.0, f32::max) + 0.4;
            let share = |eye: Vec3, person: Vec3| {
                let hit: f32 = panes
                    .iter()
                    .filter(|(p, n, _)| {
                        let d = (*p - eye).normalize();
                        let r = d - *n * 2.0 * d.dot(*n);
                        // and drawn: nothing of the body before the pane
                        d.dot(*n) < 0.0
                            && meets_person(*p, r, ((hx - p.x) / r.x.max(1e-3)).max(0.04), person)
                            && soup.hit(0..soup.opaque, eye, d, 0.0).is_none_or(|(t, _)| t > (*p - eye).length() - 0.01)
                    })
                    .map(|p| p.2)
                    .sum();
                hit / area
            };
            let person = |away: f32, along: f32| Vec3::new(flank + away, 0.0, z + along);
            // Someone at 1, 2 and 3 m, seen by an eye at 1.62 m beside them; then the player
            // at the same distances, seen from a camera 3 m behind and 0.35 m aside, 1.9 m high
            let seen = [1.0, 2.0, 3.0].map(|away| {
                let other = share(person(away, 0.9) + Vec3::Y * 1.62, person(away, -0.9));
                let own = share(person(away + 3.0, 0.35) + Vec3::Y * 1.9, person(away, 0.0));
                [other, own]
            });
            let lean = panes.iter().map(|p| p.1.y.asin().to_degrees() * p.2).sum::<f32>() / area;
            (lean, seen)
        });
        for (name, (lean, r)) in &found {
            let line = |k: usize| r.map(|r| format!("{:.0} %", 100.0 * r[k].abs())).join(" / ");
            println!("{name} (side glass leaning in {lean:.0} degrees): a person 1 / 2 / 3 m away fills {} of the side windows, the player's own body {}", line(0), line(1));
        }
        // Glass that leans in sends the ray up, twice its lean over the eye's: a metre away it
        // meets a head, from two metres only the upright glass of vans, trucks and buses does.
        // The delivery van is not one of them: its glass leans in 8 degrees, and the front view it
        // was built from (tmp/delivery-van/refs/full/front.png) measures 11 at window height.
        let shows = |away: usize| found.values().filter(|(_, r)| r[away].iter().any(|s| *s > 0.005)).count();
        println!("a person shows in the side windows of {} / {} / {} of {} bodies", shows(0), shows(1), shows(2), found.len());
        assert!(shows(0) >= 14 && shows(2) >= 3, "{found:?}");
        let upright: Vec<_> = found.iter().filter(|(_, (lean, _))| lean.abs() < 8.0).collect();
        // The mirrored ray turns by twice the lean: at the delivery van's 7.7 degrees it rises about 15
        // and passes over a head at 3 m, so only glass under 5 degrees must show someone there.
        let shown = |shares: &[[f32; 2]], least: f32| shares.iter().flatten().all(|s| *s > least);
        // Owner's exception (2026-12-25): the box truck's side glass leans and sits high as in its
        // reference pictures, so a person 1 m away fills 0.47 % of it; it is asked for 0.4 %.
        let least = |name: &str| if name == "boxTruck" { 0.004 } else { 0.005 };
        assert!(!upright.is_empty() && upright.iter().all(|(name, (lean, r))| shown(&r[..2], least(name)) && (lean.abs() >= 5.0 || shown(&r[2..], least(name)))), "upright windows: {upright:?}");
    }

    /// What a pane shows of a level line opposite: along 40 rows of points over the pane, how
    /// often the mirrored direction turns back on itself (a straight wall seen as waves).
    fn folds(tris: &[&PaneTri], vertices: &[AgentVertex], n: Vec3, eye: Vec3) -> usize {
        let along = Vec3::Y.cross(n).normalize();
        let up = n.cross(along);
        let corner = |t: &PaneTri| t.corners.map(|i| Vec3::from(vertices[i].pos));
        let all: Vec<Vec3> = tris.iter().flat_map(|t| corner(t)).collect();
        let span = |a: Vec3| all.iter().map(|p| p.dot(a)).fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
        let ((x0, x1), (y0, y1)) = (span(along), span(up));
        let mut turns = 0;
        for row in 0..40 {
            let y = y0 + (y1 - y0) * (row as f32 + 0.5) / 40.0;
            let mut last: Option<(f32, f32)> = None;
            for col in 0..160 {
                let x = x0 + (x1 - x0) * (col as f32 + 0.5) / 160.0;
                let found = tris.iter().find_map(|t| {
                    let p = corner(t).map(|p| (p.dot(along) - x, p.dot(up) - y));
                    let cross = |a: (f32, f32), b: (f32, f32)| a.0 * b.1 - a.1 * b.0;
                    let k = [cross(p[1], p[2]), cross(p[2], p[0]), cross(p[0], p[1])];
                    let sum = k[0] + k[1] + k[2];
                    let k = k.map(|k| k / sum);
                    (sum.abs() > 1e-9 && k.iter().all(|k| *k >= 0.0)).then(|| {
                        let normal: Vec3 = (0..3).map(|i| unpack_normal_fine(vertices[t.corners[i]].normal) * k[i]).sum();
                        ((0..3).map(|i| corner(t)[i] * k[i]).sum::<Vec3>(), normal.normalize())
                    })
                });
                let Some((p, normal)) = found else { continue };
                let d = (p - eye).normalize();
                let r = d - normal * 2.0 * d.dot(normal);
                let at = r.dot(along).atan2(r.dot(n));
                if let Some((before, way)) = last {
                    let step = at - before;
                    if step.abs() < 1e-3 {
                        continue;
                    }
                    turns += usize::from(way != 0.0 && step.signum() != way);
                    last = Some((at, step.signum()));
                } else {
                    last = Some((at, 0.0));
                }
            }
        }
        turns
    }

    /// (`--car-sharp-reflections`) Every window mirrors a straight line as a line, on every body
    /// and level, and only window glass is touched.
    #[test]
    fn car_glass_panes_mirror_as_one_sheet() {
        let (lib, tagged) = fleet();
        let rules = SheetRules::from_records().unwrap();
        let mut smooth = tagged.clone();
        let start = std::time::Instant::now();
        smooth_sheets(&mut smooth, &lib, rules);
        println!("smoothed in {} ms", start.elapsed().as_millis());
        let glass = |v: &AgentVertex| matches!(role_of_flags(lib.materials[(v.tag & 0xffff) as usize].flags), ROLE_GLASS | ROLE_GLASS_TINT);
        for (a, b) in tagged.iter().zip(&smooth) {
            assert_eq!(AgentVertex { normal: a.normal, ..*b }, *a, "only the normal changes");
            assert!(a.normal == b.normal || glass(a), "only window glass changes");
        }
        let found = each_body(&lib, |m| {
            [0, 1].map(|level| {
                let mi = m.meshes[level];
                if mi == NO_MESH {
                    return [0; 3];
                }
                let (tris, comps, _) = panes(&lib.vertices, &lib.meshes[mi as usize], m.center, &lib.indices, &lib.materials);
                let mut sum = [0usize; 3];
                for (ci, c) in comps.iter().enumerate().filter(|(_, c)| c.area > 0.1) {
                    let n = c.normal.normalize();
                    // the face toward the eye
                    let face: Vec<&PaneTri> = tris.iter().filter(|(t, p)| *p == ci && t.corners.iter().all(|&i| unpack_normal_fine(lib.vertices[i].normal).dot(n) > 0.5)).map(|t| &t.0).collect();
                    let eye = c.centroid / c.area as f32 + n * 3.0;
                    let (before, after) = (folds(&face, &lib.vertices, n, eye), folds(&face, &smooth, n, eye));
                    sum = [sum[0] + before, sum[1] + after, sum[2] + 40];
                }
                sum
            })
        });
        let mut total = [0usize; 3];
        for (name, levels) in &found {
            println!("{name}: a level line turns back {} times of its rows before, {} after", levels.map(|l| format!("{:.1}", l[0] as f64 / l[2].max(1) as f64)).join(" / "), levels.map(|l| format!("{:.2}", l[1] as f64 / l[2].max(1) as f64)).join(" / "));
            for l in levels {
                total = std::array::from_fn(|i| total[i] + l[i]);
            }
        }
        println!("all: {total:?}");
        assert!(total[0] > 10 * total[1], "the sheets take the waves out: {total:?}");
    }
}
