//! (CM11's drawing, `--car-damage`) What the agents' vertex stage reads to draw a dent
//! (eo-render `agents_dents.rs`, group 2 bindings 15 and 16; Docs/CAR-MATERIALS-PLAN.md 11.4).
//!
//! - **The weights** (binding 15, once): each drawn vertex of a caged body follows its four
//!   strongest cage points. A cage file (cages.rs) weights the GLB's own vertex order (nodes by
//!   node index, each mesh's primitives in order, the shadow proxies included) with eight
//!   points a vertex; the cook walks the nodes depth first and skips the shadow proxies
//!   (vehicles.rs `cook_model`), so each cooked primitive's run is found in the cage's order by
//!   its (node, primitive) (`cook_to_cage`), and the four strongest weights are kept and
//!   renormalised to a full set (`strongest`).
//! - **A dented car's block** (binding 16, per frame, only for the dented cars drawn): each
//!   cage point's offset (eo-player `crash_marks::cage_offsets`), slid clear of the wheels
//!   (`clamp_to_wheels`), with the offset's gradient there (`gradients`), from which the vertex
//!   stage turns the normals; then the car's crash marks (eo-agents `feed::DamageMark`, dents and
//!   scuffs: the fragment stage's hook for CM3 and CM5, unread yet) (`car_block`).
//! - **The long triangles** (`split_long`): a triangle only bends at its corners, so one whose
//!   corners all lie outside a dent stays flat across it, and one of the inner panels' (a bumper
//!   beam, a lamp housing, the floor) then stood out through the pressed-in skin. The cook cuts
//!   the caged bodies' triangles to `SPLIT_M` at the finest level, each new corner with the
//!   weights a cage file would give it there (`point_words`).
use super::cages::{Cage, FULL};
use anyhow::{Result, bail, ensure};
use glam::{Mat3, Vec3};
use std::collections::HashMap;

/// Cage points each drawn vertex follows (the files carry eight; measured in CM11's drawing:
/// `dent_stream::tests`, the error against all eight on CM11's dent fixtures).
pub const DENT_WEIGHTS: usize = 4;
/// A mesh without dent weights (`DentStream::meshes`).
pub const NO_STREAM: u32 = u32::MAX;
/// Rows of a car block's header (with its tyres), and of each cage point, and of each mark (`car_block`).
pub const BLOCK_HEADER_ROWS: usize = 1 + WHEEL_ROWS;
/// The tyres the vertex stage holds each vertex off: a row per wheel (centre, radius with the
/// air kept round it), then their half widths (with the air and the front tyres' swing).
pub const WHEEL_ROWS: usize = 5;
pub const POINT_ROWS: usize = 3;
pub const MARK_ROWS: usize = 4;

/// The library's dent weights (`Library::dents`, `--car-damage` with the cages fetched).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DentStream {
    /// Per library mesh at cook time: the row of its first vertex in `weights`, or `NO_STREAM`
    /// (the people, the far bodies, the uncaged bodies; meshes added after the cook have none).
    pub meshes: Vec<u32>,
    /// `DENT_WEIGHTS` words per vertex of each caged mesh, in the mesh's vertex order:
    /// cage point in the low 16 bits, unorm16 weight in the high 16 (a full set, or all zero
    /// when the vertex is rigid).
    pub weights: Vec<[u32; DENT_WEIGHTS]>,
    /// Each caged vehicle model's cage.
    pub models: Vec<DentModel>,
    /// The cut triangles of the finest meshes' opaque lists (`split_long`), a model's together
    /// (`DentModel::cuts`): where each lies in the triangle it was cut from, for the body's
    /// masks (eo-render `car_wear.rs`).
    pub cuts: Vec<[u32; 4]>,
}

/// One caged model's cage: its rest points (the drawn model's frame, metres) and its wheels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DentModel {
    pub model: u32,
    pub points: Vec<[f32; 3]>,
    pub wheels: [WheelSolid; 4],
    /// Its run of `DentStream::cuts`: the first and how many.
    pub cuts: [u32; 2],
}

/// A wheel's tyre as a solid the clamp keeps the body out of: a cylinder across the car about
/// `centre` (radius 0: no wheel).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelSolid {
    pub centre: [f32; 3],
    pub radius: f32,
    pub half_width: f32,
}

impl DentStream {
    /// Library model `model`'s cut triangles (none for a body with no cage).
    pub fn cuts_of(&self, model: u32) -> &[[u32; 4]] {
        self.models.iter().find(|m| m.model == model).map_or(&[], |m| &self.cuts[m.cuts[0] as usize..][..m.cuts[1] as usize])
    }

    /// The mesh table after the library moved its last `count` meshes to index `first`
    /// (`local_coupe`'s `group_vehicle_meshes`), `meshes` in all.
    pub(crate) fn regroup(&mut self, meshes: usize, first: usize, count: usize) {
        self.meshes.resize(meshes, NO_STREAM);
        self.meshes[first..].rotate_right(count);
    }

    /// Library model `model`'s cage (None: it has none, or a level of it was refused).
    pub fn model(&self, model: u32) -> Option<&DentModel> {
        self.models.iter().find(|m| m.model == model && !m.points.is_empty())
    }

    /// The GPU bytes of binding 15: the mesh table (`meshes.len()` words, padded to a row, each
    /// entry offset by the table's own rows, 0 for none), then the weights.
    pub fn gpu_rows(&self, mesh_count: usize) -> Vec<[u32; 4]> {
        let table_rows = mesh_count.div_ceil(4).max(1);
        let mut out = vec![[0u32; 4]; table_rows];
        for (i, &m) in self.meshes.iter().enumerate().take(mesh_count) {
            if m != NO_STREAM {
                out[i / 4][i % 4] = table_rows as u32 + m;
            }
        }
        out.extend_from_slice(&self.weights);
        out
    }
}

/// For each cooked vertex (`CookedBody::prims`' runs), its vertex in the cage file's order.
pub fn cook_to_cage(prims: &[[u32; 4]], cage_prims: &[[u32; 3]]) -> Result<Vec<u32>> {
    let mut starts: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut at = 0u32;
    for &[node, prim, count] in cage_prims {
        starts.insert((node, prim), (at, count));
        at += count;
    }
    let total = prims.iter().map(|p| p[2] + p[3]).max().unwrap_or(0);
    let mut out = vec![u32::MAX; total as usize];
    for &[node, prim, first, count] in prims {
        let Some(&(start, n)) = starts.get(&(node, prim)) else {
            bail!("primitive {prim} of node {node} is not in the cage's vertex table");
        };
        ensure!(n == count, "primitive {prim} of node {node}: {count} cooked vertices, {n} in the cage");
        for i in 0..count {
            out[(first + i) as usize] = start + i;
        }
    }
    ensure!(out.iter().all(|&v| v != u32::MAX), "a cooked vertex outside every cooked primitive");
    Ok(out)
}

/// Cage vertex `v`'s `DENT_WEIGHTS` strongest weights, renormalised to a full set (`FULL`; the
/// remainder of the rounding on the strongest), strongest first; all zero when it is rigid.
pub fn strongest(cage: &Cage, v: usize) -> [u32; DENT_WEIGHTS] {
    let mut w: Vec<(usize, u32)> = cage.weights(v).filter(|(_, w)| *w > 0).collect();
    w.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    w.truncate(DENT_WEIGHTS);
    let sum: u64 = w.iter().map(|x| x.1 as u64).sum();
    let mut out = [0u32; DENT_WEIGHTS];
    if sum == 0 {
        return out;
    }
    let mut q: Vec<u32> = w.iter().map(|x| (x.1 as u64 * FULL as u64 / sum) as u32).collect();
    q[0] += FULL - q.iter().sum::<u32>();
    for (k, (i, _)) in w.iter().enumerate() {
        out[k] = *i as u32 | q[k] << 16;
    }
    out
}

/// What lies under the skin moves this much further than the skin does, so that the inner sheets,
/// trim and seals of a dented panel stay behind it and not show through as dark specks (their
/// triangles are longer than the skin's, and chord the dent); and how deep under it counts, m.
const SINK: f64 = 1.25;
const UNDER_M: [f32; 2] = [0.008, 0.09];

/// Every vertex of `body` that paint facing out covers (`UNDER_M`) moves as that paint does,
/// `SINK` times as far: the weights of the covering triangle's nearest corner, so that the two
/// keep their gap whatever the cage says of the sheet itself. Glass covers nothing (a pillar's
/// trim behind it is seen through it), and the wheels are left alone. The vertices' count.
pub fn sink_inner(body: &crate::vehicles::CookedBody, words: &mut [[u32; DENT_WEIGHTS]]) -> usize {
    const CELL: f32 = 0.1;
    let skin: Vec<bool> = body.material_names.iter().map(|n| n.starts_with("VehiclePaint") || n.starts_with("VehicleLivery")).collect();
    let (min, max) = (Vec3::from(body.min), Vec3::from(body.max));
    let height = min.y + 0.4 * (max.y - min.y);
    let (rear, front) = (min.z + 1.0, (max.z - 1.0).max(min.z + 1.0));
    // away from the body's long axis, at `p`
    let out = |p: Vec3| (p - Vec3::new(0.0, height, p.z.clamp(rear, front))).normalize_or_zero();
    let cell = |p: Vec3| (p / CELL).floor().as_ivec3();
    let mut grid: HashMap<glam::IVec3, Vec<([Vec3; 3], [usize; 3])>> = HashMap::new();
    for t in body.opaque.chunks_exact(3) {
        let at = [0, 1, 2].map(|k| t[k] as usize);
        let v = at.map(|i| body.vertices[i]);
        if !skin.get((v[0].tag & 0xffff) as usize).copied().unwrap_or(false) {
            continue;
        }
        let p = v.map(|v| Vec3::from(v.pos));
        let n = v.iter().fold(Vec3::ZERO, |s, v| s + crate::vehicles::unpack_normal_fine(v.normal)).normalize_or_zero();
        if n.dot(out((p[0] + p[1] + p[2]) / 3.0)) <= 0.25 {
            continue;
        }
        let (a, b) = (cell(p[0].min(p[1]).min(p[2])), cell(p[0].max(p[1]).max(p[2])));
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    grid.entry(glam::IVec3::new(x, y, z)).or_default().push((p, at));
                }
            }
        }
    }
    // the corner of the paint over `p`, the nearest one
    let cover = |p: Vec3| -> Option<usize> {
        let way = out(p);
        let (from, to) = (p + way * UNDER_M[0], p + way * UNDER_M[1]);
        let (a, b) = (cell(from.min(to)), cell(from.max(to)));
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    for (t, at) in grid.get(&glam::IVec3::new(x, y, z)).into_iter().flatten() {
                        if segment_meets(from, to, *t) {
                            return (0..3).min_by(|&i, &j| t[i].distance_squared(p).total_cmp(&t[j].distance_squared(p))).map(|k| at[k]);
                        }
                    }
                }
            }
        }
        None
    };
    let found: Vec<(usize, usize)> = body.vertices.iter().zip(words.iter()).enumerate()
        .filter(|(_, (v, _))| !(1..=8).contains(&((v.tag >> 16) & 0xff)))
        .filter_map(|(i, (v, _))| cover(Vec3::from(v.pos)).map(|c| (i, c)))
        .filter(|&(_, c)| words[c] != [0; DENT_WEIGHTS])
        .collect();
    let sunk: Vec<(usize, [u32; DENT_WEIGHTS])> = found.iter().map(|&(i, c)| (i, heavier(words[c], SINK))).collect();
    for &(i, w) in &sunk {
        words[i] = w;
    }
    sunk.len()
}

/// Whether the segment meets the triangle, from either side.
fn segment_meets(from: Vec3, to: Vec3, t: [Vec3; 3]) -> bool {
    let (d, e1, e2) = (to - from, t[1] - t[0], t[2] - t[0]);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = from - t[0];
    let u = s.dot(h) / det;
    let q = s.cross(e1);
    let (v, along) = (d.dot(q) / det, e2.dot(q) / det);
    u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 && (0.0..=1.0).contains(&along)
}

/// `w` with every weight `by` times as much. A weight holds at most `FULL`: what the strongest
/// has past it goes into the weakest's place, on the same cage point.
fn heavier(w: [u32; DENT_WEIGHTS], by: f64) -> [u32; DENT_WEIGHTS] {
    let mut out = w;
    let mut over = 0;
    for (k, word) in w.iter().enumerate() {
        let q = (f64::from(word >> 16) * by).round() as u32;
        out[k] = word & 0xffff | q.min(FULL) << 16;
        over += q.saturating_sub(FULL);
    }
    if over > 0 {
        out[DENT_WEIGHTS - 1] = w[0] & 0xffff | over.min(FULL) << 16;
    }
    out
}

/// The words of a vertex at `p` that no cage file holds: the file's own weights there
/// (scripts/assets/enhance-vehicles/bake_cages.py: the eight nearest cage points, ties by
/// index, `((R - d) / (R d))^4` with R the ninth's distance), the `DENT_WEIGHTS` strongest
/// renormalised as `strongest` does.
pub fn point_words(points: &[[f32; 3]], p: Vec3) -> [u32; DENT_WEIGHTS] {
    const K: usize = 8;
    if points.len() <= K {
        return [0; DENT_WEIGHTS];
    }
    let mut near: Vec<(f32, usize)> = points.iter().enumerate().map(|(i, c)| (Vec3::from(*c).distance_squared(p), i)).collect();
    let order = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    near.select_nth_unstable_by(K, order);
    near.truncate(K + 1);
    near.sort_by(order);
    let far = near[K].0.sqrt();
    let mut w: Vec<(usize, f64)> = near[..K]
        .iter()
        .map(|&(d2, i)| {
            let d = d2.sqrt();
            (i, (f64::from((far - d).max(0.0)) / f64::from(far * d).max(1e-12)).powi(4))
        })
        .collect();
    if near[0].0 == 0.0 {
        w = vec![(near[0].1, 1.0)]; // on a cage point: that point alone
    }
    w.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    w.truncate(DENT_WEIGHTS);
    let sum: f64 = w.iter().map(|x| x.1).sum();
    let mut out = [0u32; DENT_WEIGHTS];
    if sum <= 0.0 {
        out[0] = near[0].1 as u32 | FULL << 16;
        return out;
    }
    let mut q: Vec<u32> = w.iter().map(|x| (x.1 / sum * FULL as f64) as u32).collect();
    q[0] += FULL - q.iter().sum::<u32>();
    for (k, (i, _)) in w.iter().enumerate() {
        out[k] = *i as u32 | q[k] << 16;
    }
    out
}

/// The longest edge a caged body's finest triangles keep (m): `split_long`. Measured on the
/// fifteen caged bodies hit at 50 km/h (a wall, a corner, a pole, the rear, the side), the share
/// of a dent's face where an inside part shows through: `eo-app/src/agents/dents.rs`
/// `dent_layers_keep_their_order` holds the outcome.
pub const SPLIT_M: f32 = 0.30;
/// A cut's corner in the triangle it was cut from: its weights on that one's second and third
/// corners, in this many steps (`cut_row`; an edge halved nine times).
pub const CUT_STEPS: u32 = 512;

/// A row of `DentStream::cuts`: the triangle `tri` of the opaque list lies in the triangle whose
/// first corner is the GLB's opaque index `parent`, its corners at `at` there (each its weights
/// on the parent's second and third corners, in `CUT_STEPS`).
fn cut_row(tri: u32, parent: u32, at: [[u32; 2]; 3]) -> [u32; 4] {
    let pack = |k: usize| at[0][k] | at[1][k] << 10 | at[2][k] << 20;
    [tri, parent, pack(0), pack(1)]
}

/// `cut_row` read back: the triangle, its parent's first index, and each corner's weights on the
/// parent's three corners.
pub fn cut_at(row: [u32; 4]) -> (u32, u32, [[f32; 3]; 3]) {
    let at = std::array::from_fn(|c| {
        let w = [2, 3].map(|r| (row[r] >> (10 * c) & 0x3ff) as f32 / CUT_STEPS as f32);
        [1.0 - w[0] - w[1], w[0], w[1]]
    });
    (row[0], row[1], at)
}

/// Cut `body`'s triangles until no edge is longer than `longest`, its rigid ones (the wheels: no
/// words) left whole; `words` grows with its vertices (`point_words` in the cage `points`).
/// Both sides of an edge are cut at the same places, so the surface stays closed. The opaque
/// and glass triangles keep their places, a cut one's first piece in its own and the others at
/// the end of its list; every opaque piece has its `DentStream::cuts` row, in the list's order.
pub fn split_long(body: &mut crate::vehicles::CookedBody, words: &mut Vec<[u32; DENT_WEIGHTS]>, points: &[[f32; 3]], longest: f32) -> Vec<[u32; 4]> {
    type Piece = ([u32; 3], [[u32; 2]; 3]);
    let mut cuts = vec![];
    let mut mids: HashMap<(u32, u32), u32> = HashMap::new();
    let (mut opaque, mut glass) = (std::mem::take(&mut body.opaque), std::mem::take(&mut body.glass));
    let uv0_words: Vec<bool> = (0..body.materials.len()).map(|m| body.extension_maps.get(m).is_some_and(|maps| !maps.is_empty())).collect();
    for (list, is_glass) in [(&mut opaque, false), (&mut glass, true)] {
        for t in 0..list.len() / 3 {
            let whole = [list[3 * t], list[3 * t + 1], list[3 * t + 2]];
            if whole.iter().any(|&i| words[i as usize] == [0; DENT_WEIGHTS]) {
                continue;
            }
            let mut todo: Vec<Piece> = vec![(whole, [[0, 0], [CUT_STEPS, 0], [0, CUT_STEPS]])];
            let mut done: Vec<Piece> = vec![];
            while let Some((c, at)) = todo.pop() {
                let place = |i: u32| Vec3::from(body.vertices[i as usize].pos);
                let long: [bool; 3] = std::array::from_fn(|k| {
                    let (a, b) = (at[k], at[(k + 1) % 3]);
                    // (a step's halves must stay whole numbers)
                    (a[0] + b[0]) % 2 == 0 && (a[1] + b[1]) % 2 == 0 && place(c[k]).distance(place(c[(k + 1) % 3])) > longest
                });
                let mut mid = |k: usize| -> (u32, [u32; 2]) {
                    let (a, b) = (c[k], c[(k + 1) % 3]);
                    let (p, q) = (at[k], at[(k + 1) % 3]);
                    let half = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
                    let v = *mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let v = midpoint(&body.vertices[a.min(b) as usize], &body.vertices[a.max(b) as usize], uv0_words[(body.vertices[a as usize].tag & 0xffff) as usize]);
                        words.push(point_words(points, Vec3::from(v.pos)));
                        body.vertices.push(v);
                        body.vertices.len() as u32 - 1
                    });
                    (v, half)
                };
                let corner = |k: usize| (c[k % 3], at[k % 3]);
                let piece = |p: [(u32, [u32; 2]); 3]| -> Piece { (p.map(|x| x.0), p.map(|x| x.1)) };
                match long.iter().filter(|l| **l).count() {
                    0 => done.push((c, at)),
                    3 => {
                        let (x, y, z) = (mid(0), mid(1), mid(2));
                        todo.extend([piece([corner(0), x, z]), piece([x, corner(1), y]), piece([z, y, corner(2)]), piece([x, y, z])]);
                    }
                    2 => {
                        let s = long.iter().position(|l| !l).unwrap_or(0); // the short edge s to s + 1
                        let (y, x) = (mid((s + 1) % 3), mid((s + 2) % 3));
                        todo.extend([piece([corner(s), corner(s + 1), y]), piece([corner(s), y, x]), piece([x, y, corner(s + 2)])]);
                    }
                    _ => {
                        let s = long.iter().position(|l| *l).unwrap_or(0);
                        let x = mid(s);
                        todo.extend([piece([corner(s), x, corner(s + 2)]), piece([x, corner(s + 1), corner(s + 2)])]);
                    }
                }
            }
            if done.len() == 1 {
                continue;
            }
            for (n, (c, at)) in done.into_iter().enumerate() {
                let slot = if n == 0 { t } else { list.len() / 3 };
                if n == 0 {
                    list[3 * t..3 * t + 3].copy_from_slice(&c);
                } else {
                    list.extend(c);
                    body.triangles += 1;
                }
                if !is_glass {
                    cuts.push(cut_row(slot as u32, 3 * t as u32, at));
                }
            }
        }
    }
    (body.opaque, body.glass) = (opaque, glass);
    cuts.sort_unstable_by_key(|c| c[0]);
    cuts
}

/// The vertex halfway along an edge. `uv0_words`: the skin lanes hold the authored texture
/// coordinates (vehicles.rs `cook_model`): two floats, or with the tag's top bit two pairs of
/// half floats.
fn midpoint(a: &crate::AgentVertex, b: &crate::AgentVertex, uv0_words: bool) -> crate::AgentVertex {
    use crate::vehicles::{pack_normal, pack_normal_fine, unpack_normal_fine};
    let n = unpack_normal_fine(a.normal) + unpack_normal_fine(b.normal);
    let fine = a.normal[3] != 0 || b.normal[3] != 0;
    let mut v = crate::AgentVertex {
        pos: ((Vec3::from(a.pos) + Vec3::from(b.pos)) * 0.5).to_array(),
        normal: if fine { pack_normal_fine(n) } else { pack_normal(n) },
        uv: [0, 1].map(|k| ((u32::from(a.uv[k]) + u32::from(b.uv[k]) + 1) / 2) as u16),
        ..*a
    };
    if uv0_words {
        let mean = |p: [u8; 4], q: [u8; 4]| -> [u8; 4] {
            if a.tag >> 31 != 0 {
                let (p, q): ([u16; 2], [u16; 2]) = (bytemuck::cast(p), bytemuck::cast(q));
                bytemuck::cast([0, 1].map(|k| crate::morphs::f32_to_f16((crate::morphs::f16_to_f32(p[k]) + crate::morphs::f16_to_f32(q[k])) * 0.5)))
            } else {
                ((f32::from_le_bytes(p) + f32::from_le_bytes(q)) * 0.5).to_le_bytes()
            }
        };
        v.joints = mean(a.joints, b.joints);
        v.weights = mean(a.weights, b.weights);
    }
    v
}

/// A cooked body's stream: the `strongest` words of each vertex of its GLB's primitives (a
/// part the cook adds after them is in no cage file: `point_words`).
/// A fitted plate follows the bumper at its mounted position. Reuse the
/// cook's interpolation for new positions and preserve all authored
/// weights on the rest of the body, including the rigid wheels.
pub fn body_words(cage: &Cage, prims: &crate::vehicles::CookedPrimitives) -> Result<Vec<[u32; DENT_WEIGHTS]>> {
    let map = cook_to_cage(prims, &cage.primitives)?;
    ensure!(map.iter().all(|&v| (v as usize) < cage.vertices()), "a cooked vertex past the cage's {}", cage.vertices());
    let mut words: Vec<_> = map.iter().map(|&v| strongest(cage, v as usize)).collect();
    for &(i, position) in &prims.mounted {
        ensure!(i < words.len(), "mount outside the cooked vertex table");
        if words[i] != [0; DENT_WEIGHTS] {
            words[i] = point_words(&cage.points, position.into());
            ensure!(words[i].iter().map(|w| w >> 16).sum::<u32>() == FULL, "incomplete mount weights at vertex {i}");
        }
    }
    Ok(words)
}

/// A coarser level's words, from the finest level's (`words`, one a vertex of `finest`). Where
/// the simplifier only picked among the finest level's vertices (vehicles.rs `far_body`), each
/// of `level`'s is one of them and takes its weights. A level from a file of its own has others
/// besides: a wheel's stays rigid, one in a finest vertex's place takes its weights, and any
/// other the nearest finest vertex's (within `NEAR_M`; past that it does not move).
pub fn level_words(finest: &[crate::AgentVertex], words: &[[u32; DENT_WEIGHTS]], level: &[crate::AgentVertex]) -> Result<Vec<[u32; DENT_WEIGHTS]>> {
    ensure!(finest.len() == words.len(), "{} words for {} vertices", words.len(), finest.len());
    const NEAR_M: f32 = 0.25;
    let turning = |v: &crate::AgentVertex| (1..=8).contains(&((v.tag >> 16) & 0xff));
    // the place and the part (a wheel's vertex is rigid where a panel's beside it is not)
    let key = |v: &crate::AgentVertex| (v.pos.map(f32::to_bits), v.tag);
    let mut found: HashMap<_, Option<[u32; DENT_WEIGHTS]>> = level.iter().map(|v| (key(v), None)).collect();
    for (v, w) in finest.iter().zip(words) {
        if let Some(slot) = found.get_mut(&key(v)) {
            slot.get_or_insert(*w);
        }
    }
    let cell = |p: [f32; 3]| p.map(|x| (x / NEAR_M).floor() as i32);
    // the finest level's panel vertices by place, made only when one is not found
    let mut grid: Option<HashMap<[i32; 3], Vec<usize>>> = None;
    let out = level.iter().map(|v| {
        if let Some(w) = found[&key(v)] {
            return w;
        }
        if turning(v) {
            return [0; DENT_WEIGHTS];
        }
        let grid = grid.get_or_insert_with(|| {
            let mut g: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
            for (i, f) in finest.iter().enumerate().filter(|(_, f)| !turning(f)) {
                g.entry(cell(f.pos)).or_default().push(i);
            }
            g
        });
        let at = Vec3::from(v.pos);
        let c = cell(v.pos);
        let mut best = (NEAR_M * NEAR_M, [0; DENT_WEIGHTS]);
        for x in c[0] - 1..=c[0] + 1 {
            for y in c[1] - 1..=c[1] + 1 {
                for z in c[2] - 1..=c[2] + 1 {
                    for &i in grid.get(&[x, y, z]).into_iter().flatten() {
                        let d = Vec3::from(finest[i].pos).distance_squared(at);
                        if d < best.0 {
                            best = (d, words[i]);
                        }
                    }
                }
            }
        }
        best.1
    });
    Ok(out.collect())
}

/// How far each vertex moves with the drawn words (`strongest`) for cage offsets `moved`.
pub fn word_offsets(words: &[[u32; DENT_WEIGHTS]], moved: &[[f32; 3]]) -> Vec<[f32; 3]> {
    words
        .iter()
        .map(|w| {
            let mut o = Vec3::ZERO;
            for word in w {
                let wt = (word >> 16) as f32 / FULL as f32;
                if wt > 0.0 {
                    o += Vec3::from(moved[(word & 0xFFFF) as usize]) * wt;
                }
            }
            o.to_array()
        })
        .collect()
}

/// The tyres of a cooked body: each wheel's vertices' bounds (parts 1 to 8: wheel `(part - 1) % 4`).
pub fn wheel_solids(vertices: &[crate::AgentVertex]) -> [WheelSolid; 4] {
    let mut lo = [Vec3::splat(f32::MAX); 4];
    let mut hi = [Vec3::splat(f32::MIN); 4];
    for v in vertices {
        let part = (v.tag >> 16) & 0xff;
        if (1..=8).contains(&part) {
            let w = ((part - 1) % 4) as usize;
            lo[w] = lo[w].min(Vec3::from(v.pos));
            hi[w] = hi[w].max(Vec3::from(v.pos));
        }
    }
    std::array::from_fn(|w| {
        if lo[w].x > hi[w].x {
            return WheelSolid::default();
        }
        let half = (hi[w] - lo[w]) * 0.5;
        WheelSolid { centre: ((lo[w] + hi[w]) * 0.5).to_array(), radius: half.y.max(half.z), half_width: half.x }
    })
}

/// How deep `p` lies inside wheel `w` (0 outside): the lesser of its depths through the tread
/// and through the side wall, with `margin` of air kept round the tyre.
pub fn wheel_depth(w: &WheelSolid, p: Vec3, margin: f32) -> f32 {
    if w.radius <= 0.0 {
        return 0.0;
    }
    let q = p - Vec3::from(w.centre);
    let radial = w.radius + margin - q.y.hypot(q.z);
    let side = w.half_width + margin - q.x.abs();
    radial.min(side).max(0.0)
}

/// (CM11's second known fault: a panel next to a wheel passed through it) Each moved cage point
/// held clear of the tyres: a point goes no deeper into a wheel's solid (with `margin`, and for
/// the front wheels `steer_margin` more across the car for the tyre's swing) than it lay at rest.
/// A move that would take it deeper is slid along the tyre's nearest face (its tread or side
/// wall) until it is no deeper, keeping the part of the move along that face rather than
/// shortening the whole dent. Returns how many points were held.
pub fn clamp_to_wheels(rest: &[[f32; 3]], offsets: &mut [[f32; 3]], wheels: &[WheelSolid; 4], margin: f32, steer_margin: f32) -> usize {
    let mut held = 0;
    for (r, o) in rest.iter().zip(offsets.iter_mut()) {
        let want = Vec3::from(*o);
        if want == Vec3::ZERO {
            continue;
        }
        let r = Vec3::from(*r);
        let mut d = want;
        // Two passes: sliding clear of one tyre can only meet another if the solids overlap.
        for _ in 0..2 {
            for (i, w0) in wheels.iter().enumerate() {
                if w0.radius <= 0.0 {
                    continue;
                }
                let mut w = *w0;
                if i < 2 {
                    w.half_width += steer_margin;
                }
                let allowed = wheel_depth(&w, r, margin);
                let q = r + d;
                if wheel_depth(&w, q, margin) <= allowed {
                    continue;
                }
                let rel = q - Vec3::from(w.centre);
                let radial = w.radius + margin - rel.y.hypot(rel.z);
                let side = w.half_width + margin - rel.x.abs();
                // The smaller depth is the nearer face; push only the excess over `allowed`
                // out along that face, keeping the move along the face.
                let excess = radial.min(side) - allowed;
                if excess <= 0.0 {
                    continue;
                }
                let ryz = rel.y.hypot(rel.z);
                if radial <= side && ryz > 1e-5 {
                    let k = excess / ryz;
                    d.y += rel.y * k;
                    d.z += rel.z * k;
                } else {
                    let push = (side - allowed).max(0.0);
                    d.x += if rel.x < 0.0 { -push } else { push };
                }
            }
        }
        if d != want {
            *o = d.to_array();
            held += 1;
        }
    }
    held
}

/// Each cage point's gradient of the offset field (row-major 3x3: `J[r][c] = d offset_r / d x_c`),
/// fitted by weighted least squares to its neighbours' offsets within `NEIGHBOURS` mean spacings
/// (zero where nothing near moved). The vertex stage turns a normal `n` by `cof(I + J) n`.
pub fn gradients(rest: &[[f32; 3]], offsets: &[[f32; 3]]) -> Vec<[f32; 9]> {
    const NEIGHBOURS: f32 = 2.5;
    let pts: Vec<Vec3> = rest.iter().map(|p| Vec3::from(*p)).collect();
    let off: Vec<Vec3> = offsets.iter().map(|p| Vec3::from(*p)).collect();
    let mut out = vec![[0.0f32; 9]; pts.len()];
    let moved: Vec<usize> = (0..pts.len()).filter(|&i| off[i] != Vec3::ZERO).collect();
    if moved.is_empty() {
        return out;
    }
    // The cage's mean spacing: each point's nearest neighbour, averaged.
    let mut sum = 0.0f32;
    for (i, p) in pts.iter().enumerate() {
        let near = pts.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, q)| (*q - *p).length_squared()).fold(f32::MAX, f32::min);
        sum += near.sqrt();
    }
    let r = NEIGHBOURS * sum / pts.len().max(1) as f32;
    let r2 = r * r;
    for i in 0..pts.len() {
        let p = pts[i];
        if !moved.iter().any(|&j| (pts[j] - p).length_squared() < r2) {
            continue;
        }
        let (mut a, mut b) = (Mat3::ZERO, Mat3::ZERO);
        for j in 0..pts.len() {
            let dc = pts[j] - p;
            let l2 = dc.length_squared();
            if j == i || l2 >= r2 {
                continue;
            }
            let t = 1.0 - l2 / r2;
            let w = t * t;
            let dd = off[j] - off[i];
            // A += w dc dc^T; B += w dd dc^T (columns: dc's components).
            a += Mat3::from_cols(dc * (w * dc.x), dc * (w * dc.y), dc * (w * dc.z));
            b += Mat3::from_cols(dd * (w * dc.x), dd * (w * dc.y), dd * (w * dc.z));
        }
        // A little of the identity keeps a flat neighbourhood's normal direction at zero gradient.
        let eps = 1e-3 * (a.x_axis.x + a.y_axis.y + a.z_axis.z).max(1e-9);
        let a = a + Mat3::from_diagonal(Vec3::splat(eps));
        if a.determinant().abs() < 1e-20 {
            continue;
        }
        let j = b * a.inverse();
        // Row-major.
        out[i] = [j.x_axis.x, j.y_axis.x, j.z_axis.x, j.x_axis.y, j.y_axis.y, j.z_axis.y, j.x_axis.z, j.y_axis.z, j.z_axis.z];
    }
    out
}

/// Air kept round a tyre when a dent's panels are held off it (`clamp_to_wheels`), metres.
/// Estimate, measured in CM11 (the cooked bodies' wheel-arch gaps run 15 to 40 mm round the tread).
pub const WHEEL_MARGIN_M: f32 = 0.015;
/// More across the car for a front tyre's swing when it steers, metres. Estimate, measured in
/// CM11: a 0.33 m tyre at 6 degrees of lock (the street's turns) moves its tread's ends 35 mm across.
pub const STEER_MARGIN_M: f32 = 0.035;

/// A dented car's block from its cage points' `offsets` (in the cage's frame): held clear of its
/// tyres, the offsets' gradients fitted, its crash marks after them. Returns the block and how
/// many cage points the tyres held.
pub fn draw_block(model: &DentModel, offsets: &mut [[f32; 3]], marks: &[crate::feed::DamageMark]) -> (Vec<[u32; 4]>, usize) {
    let held = clamp_to_wheels(&model.points, offsets, &model.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
    let grads = gradients(&model.points, offsets);
    (car_block(offsets, &grads, &held_tyres(&model.wheels), marks), held)
}

/// The tyres as the vertex stage holds a vertex off them (`clamp_to_wheels`' solids): each with
/// `WHEEL_MARGIN_M` of air, the front ones `STEER_MARGIN_M` wider.
pub fn held_tyres(wheels: &[WheelSolid; 4]) -> [WheelSolid; 4] {
    std::array::from_fn(|i| {
        let w = wheels[i];
        if w.radius <= 0.0 {
            return w;
        }
        WheelSolid { centre: w.centre, radius: w.radius + WHEEL_MARGIN_M, half_width: w.half_width + WHEEL_MARGIN_M + if i < 2 { STEER_MARGIN_M } else { 0.0 } }
    })
}

/// One dented car's block (binding 16): the header row (cage points, marks, the marks' first
/// row from the block's start, 0), `WHEEL_ROWS` of its tyres as held (`held_tyres`: centre and
/// radius a row, then the four half widths), `POINT_ROWS` rows per cage point (offset x y z and
/// J00; J01 J02 J10 J11; J12 J20 J21 J22, f32 bits), then `MARK_ROWS` rows per mark
/// (`feed::DamageMark`).
pub fn car_block(offsets: &[[f32; 3]], grads: &[[f32; 9]], tyres: &[WheelSolid; 4], marks: &[crate::feed::DamageMark]) -> Vec<[u32; 4]> {
    let p = offsets.len();
    let first_mark = BLOCK_HEADER_ROWS + POINT_ROWS * p;
    let mut out = Vec::with_capacity(first_mark + MARK_ROWS * marks.len());
    out.push([p as u32, marks.len() as u32, first_mark as u32, 0]);
    for t in tyres {
        out.push([t.centre[0].to_bits(), t.centre[1].to_bits(), t.centre[2].to_bits(), t.radius.to_bits()]);
    }
    out.push(tyres.map(|t| t.half_width.to_bits()));
    for (o, j) in offsets.iter().zip(grads) {
        let f = |x: f32| x.to_bits();
        out.push([f(o[0]), f(o[1]), f(o[2]), f(j[0])]);
        out.push([f(j[1]), f(j[2]), f(j[3]), f(j[4])]);
        out.push([f(j[5]), f(j[6]), f(j[7]), f(j[8])]);
    }
    for m in marks {
        let rows: [[u32; 4]; MARK_ROWS] = bytemuck::cast(*m);
        out.extend_from_slice(&rows);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::unpack_normal_fine;

    fn cage_of(points: usize, words: Vec<u32>, prims: Vec<[u32; 3]>) -> Cage {
        Cage { glb_sha256: [0; 32], cage_sha256: [0; 32], primitives: prims, points: vec![[0.0; 3]; points], k: 8, words, rigid: 0 }
    }

    #[test]
    fn cook_order_maps_to_the_cage_order() {
        // Cage order: node 0 (2 prims), node 2 (a shadow proxy, skipped by the cook), node 5.
        let cage_prims = [[0, 0, 3], [0, 1, 2], [2, 0, 4], [5, 0, 1]];
        // Cook order: depth first from the last root: node 5, then node 0's prims.
        let prims = [[5, 0, 0, 1], [0, 0, 1, 3], [0, 1, 4, 2]];
        assert_eq!(cook_to_cage(&prims, &cage_prims).unwrap(), vec![9, 0, 1, 2, 3, 4]);
        assert!(cook_to_cage(&[[7, 0, 0, 1]], &cage_prims).is_err(), "a primitive the cage lacks");
        assert!(cook_to_cage(&[[5, 0, 0, 2]], &cage_prims).is_err(), "a count that differs");
    }

    #[test]
    fn mounted_corners_follow_the_new_location_without_moving_other_vertices() {
        // Cook the two primitives in reverse order. Only the first
        // drawn corner moves. The second remains rigid at the same point.
        let mut source = vec![0; 24];
        source[0] = FULL << 16 | 1;
        source[8] = FULL << 16 | 2;
        let mut cage = cage_of(10, source, vec![[0, 0, 1], [1, 0, 2]]);
        for (i, p) in cage.points.iter_mut().enumerate() {
            *p = [i as f32, 0., 0.];
        }
        let mut prims = crate::vehicles::CookedPrimitives::default();
        prims.push([1, 0, 0, 2]);
        prims.push([0, 0, 2, 1]);
        let file = body_words(&cage, &prims).unwrap();
        assert_eq!(file, [[FULL << 16 | 2, 0, 0, 0], [0; 4], [FULL << 16 | 1, 0, 0, 0]]);
        prims.mounted.extend([(0, cage.points[6]), (1, cage.points[6])]);
        let mounted = body_words(&cage, &prims).unwrap();
        assert_eq!(mounted[0], [FULL << 16 | 6, 0, 0, 0]);
        assert_eq!(mounted[1..], file[1..]);
        prims.mounted.push((file.len(), cage.points[4]));
        assert!(body_words(&cage, &prims).is_err());
    }

    /// A level from a file of its own (another caliper, another seal) is still dented.
    #[test]
    fn a_coarse_level_with_vertices_of_its_own_still_takes_weights() {
        let at = |x: f32, part: u32| crate::AgentVertex { pos: [x, 0.0, 0.0], tag: part << 16, ..Default::default() };
        let finest = [at(0.0, 0), at(1.0, 0), at(2.0, 1)];
        let words = [[1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        let level = [at(1.0, 0), at(0.05, 0), at(2.01, 1), at(1.0, 9), at(5.0, 0)];
        let got: Vec<u32> = level_words(&finest, &words, &level).unwrap().iter().map(|w| w[0]).collect();
        assert_eq!(got, vec![2, 1, 0, 2, 0]);
    }

    #[test]
    fn the_four_strongest_make_a_full_set() {
        let w = |i: u32, wt: u32| i | wt << 16;
        let words = vec![w(3, 30000), w(1, 20000), w(7, 9000), w(2, 4000), w(9, 2000), w(4, 535), 0, 0];
        let cage = cage_of(10, [words, vec![0; 8]].concat(), vec![[0, 0, 2]]);
        let s = strongest(&cage, 0);
        assert_eq!(s.iter().map(|x| x & 0xFFFF).collect::<Vec<_>>(), vec![3, 1, 7, 2]);
        assert_eq!(s.iter().map(|x| x >> 16).sum::<u32>(), FULL);
        assert_eq!(strongest(&cage, 1), [0; 4], "a rigid vertex stays rigid");
    }

    #[test]
    fn a_shear_has_its_gradient_and_the_wheels_hold_the_body_out() {
        // A 4 x 4 x 4 lattice at 0.1 m, sheared: offset z = 0.2 x.
        let mut rest = vec![];
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    rest.push([x as f32 * 0.1, y as f32 * 0.1, z as f32 * 0.1]);
                }
            }
        }
        let off: Vec<[f32; 3]> = rest.iter().map(|p| [0.0, 0.0, 0.2 * p[0]]).collect();
        let g = gradients(&rest, &off);
        let mid = rest.iter().position(|p| *p == [0.1, 0.1, 0.1]).unwrap();
        let want = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0];
        assert!(g[mid].iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{:?}", g[mid]);
        // A tyre at x = 0.5: a point pushed into it stops at its side wall.
        let wheels = [WheelSolid { centre: [0.5, 0.0, 0.0], radius: 0.3, half_width: 0.1 }, WheelSolid::default(), WheelSolid::default(), WheelSolid::default()];
        let mut o = vec![[0.3f32, 0.0, 0.0]];
        assert_eq!(clamp_to_wheels(&[[0.1, 0.0, 0.0]], &mut o, &wheels, 0.02, 0.0), 1);
        assert!((o[0][0] - 0.28).abs() < 1e-3, "{:?}", o[0]);
        let mut clear = vec![[0.0f32, 0.0, -0.3]];
        assert_eq!(clamp_to_wheels(&[[0.1, 0.0, 0.0]], &mut clear, &wheels, 0.02, 0.0), 0);
        // A move into the side wall that also runs along the car keeps its run along the wall
        // (the old scaling clamp shrank the whole move to the wall, losing a fifth of its z).
        let mut slide = vec![[0.1f32, 0.0, 0.05]];
        assert_eq!(clamp_to_wheels(&[[0.3, 0.0, 0.0]], &mut slide, &wheels, 0.02, 0.0), 1);
        assert!((slide[0][0] - 0.08).abs() < 1e-3 && (slide[0][2] - 0.05).abs() < 1e-5, "{:?}", slide[0]);
        let q = Vec3::new(0.3, 0.0, 0.0) + Vec3::from(slide[0]);
        assert!(wheel_depth(&wheels[0], q, 0.02) < 1e-5, "no deeper in the tyre than at rest");
    }

    /// The dents survive the library's caches (`DNT2`, after the other sections), and a library
    /// without them writes no section.
    #[test]
    fn dent_stream_rides_the_library_caches() {
        let dir = std::env::temp_dir().join(format!("eo-agents-dents-cache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut lib = crate::library::Library::default();
        let plain = dir.join("plain.eoal");
        crate::library::write_cache(&plain, &lib).unwrap();
        let before = std::fs::read(&plain).unwrap();
        let wheel = WheelSolid { centre: [0.8, 0.33, 1.4], radius: 0.33, half_width: 0.11 };
        lib.dents = Some(DentStream {
            meshes: vec![NO_STREAM, 0, 2],
            weights: vec![[1 | FULL << 16, 0, 0, 0], [2 | 30000 << 16, 3 | 35535 << 16, 0, 0], [0; 4]],
            models: vec![DentModel { model: 3, points: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], wheels: [wheel, WheelSolid::default(), wheel, wheel], cuts: [0, 1] }],
            cuts: vec![[5, 9, 1 | 2 << 10, 3 << 20]],
        });
        for (write, read, name) in [
            (crate::library::write_cache as fn(&std::path::Path, &crate::library::Library) -> Result<()>, crate::library::read_cache as fn(&std::path::Path) -> Result<crate::library::Library>, "eoal"),
            (crate::library::write_hum1_cache, crate::library::read_hum1_cache, "hum1"),
        ] {
            let p = dir.join(format!("dents.{name}"));
            write(&p, &lib).unwrap();
            assert_eq!(read(&p).unwrap().dents, lib.dents, "{name}");
        }
        lib.dents = None;
        crate::library::write_cache(&plain, &lib).unwrap();
        assert_eq!(std::fs::read(&plain).unwrap(), before, "no dents, the cache's bytes as before");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every caged body (fleet-v4 and the studio cars), every level of detail: each cooked vertex
    /// finds its cage vertex, at exactly the cage's rest position (the driver's seat that far drawn
    /// to the wheel, seat_slide.rs); a wheel's vertices are rigid;
    /// every other vertex's four weights make a full set. And through the library: the studio
    /// compactHatchSport's compacted levels keep each vertex's weights. Skipped (with a line) when
    /// the cages are not fetched.
    #[test]
    fn dent_stream_maps_every_cooked_vertex_of_every_body_and_level() {
        use crate::catalog::AgentsJs;
        use crate::library::CookOptions;
        use super::super::cages::{Cages, rest_vertices, root};
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let Some(r) = root(&repo).filter(|r| cages.bodies.values().flat_map(|b| &b.lods).all(|f| f.at(r).is_some_and(|p| p.is_file()))) else {
            eprintln!("vehicle cages are not fetched; skipped");
            return;
        };
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut jobs = vec![];
        for js in [&v4, &studio] {
            for b in js.vehicles.values() {
                if Cages::required(&b.lods[0].url) && !jobs.iter().any(|(u, _, _): &(String, usize, crate::catalog::Lod)| *u == b.lods[0].url) {
                    for (k, l) in b.lods.iter().enumerate() {
                        jobs.push((b.lods[0].url.clone(), k, l.clone()));
                    }
                }
            }
        }
        assert_eq!(jobs.len(), 45, "15 bodies, three levels each");
        let lamps = crate::vehicles::LampColours::from_js(&v4);
        let checked: Vec<String> = std::thread::scope(|s| {
            let hs: Vec<_> = jobs
                .iter()
                .map(|(url, k, l)| {
                    let (cages, r, repo, lamps) = (&cages, &r, &repo, &lamps);
                    s.spawn(move || {
                        let glb = crate::catalog::read_verified(repo, &l.asset()).unwrap();
                        let dir = l.asset().path(repo);
                        let body = crate::vehicles::cook_fleet(&glb, lamps, CookOptions::default(), dir.parent().unwrap(), &mut vec![]).unwrap();
                        let cage = Cage::parse(&cages.bodies[url].lods[*k].read(r).unwrap()).unwrap();
                        let first = Cage::parse(&cages.bodies[url].lods[0].read(r).unwrap()).unwrap();
                        assert!(cage.points == first.points, "{} level {k}: one block of offsets serves every level, its cage points as level 0's", l.url);
                        let map = cook_to_cage(&body.prims, &cage.primitives).unwrap_or_else(|e| panic!("{} level {k}: {e:#}", l.url));
                        assert_eq!(map.len(), body.vertices.len(), "{}", l.url);
                        let rest = rest_vertices(&glb).unwrap();
                        let words = body_words(&cage, &body.prims).unwrap();
                        for (i, (v, &c)) in body.vertices.iter().zip(&map).enumerate() {
                            let at = rest.positions[c as usize];
                            let slid = Vec3::from(v.pos).distance(Vec3::from(at) + body.seat_slide) < 1e-5;
                            assert!(v.pos == at || slid, "{} level {k}: cooked vertex {i} at {:?} is not cage vertex {c} at {at:?}", l.url, v.pos);
                            let part = (v.tag >> 16) & 0xff;
                            let sum: u32 = words[i].iter().map(|w| w >> 16).sum();
                            if (1..=8).contains(&part) {
                                assert!(rest.rigid[c as usize] && sum == 0, "{} level {k}: wheel vertex {i} would move", l.url);
                            } else {
                                assert_eq!(sum, if rest.rigid[c as usize] { 0 } else { FULL }, "{} level {k}: vertex {i}", l.url);
                            }
                        }
                        format!("{} level {k}: {} cooked of {} cage vertices", l.url, map.len(), cage.vertices())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for line in &checked {
            eprintln!("{line}");
        }
        // The compacted body (the studio compactHatchSport): each drawn vertex's weights are those
        // of a cooked vertex at its very position.
        let b = &studio.vehicles["compactHatchSport"];
        let lods: Vec<_> = b.lods.iter().map(|l| {
            let glb = crate::catalog::read_verified(&repo, &l.asset()).unwrap();
            crate::vehicles::cook_fleet(&glb, &lamps, CookOptions::default(), l.asset().path(&repo).parent().unwrap(), &mut vec![]).unwrap()
        }).collect();
        let cage_list: Vec<Cage> = cages.bodies[&b.lods[0].url].lods.iter().map(|f| Cage::parse(&f.read(&r).unwrap()).unwrap()).collect();
        let lib = crate::library::tests_support::compact_vehicle(&lods, &cage_list);
        let d = lib.dents.as_ref().expect("dents");
        for (k, cooked) in lods.iter().enumerate() {
            let mesh = lib.models[0].meshes[k] as usize;
            let base = lib.meshes[mesh].base_vertex as usize;
            let first = d.meshes[mesh] as usize;
            let (mut cooked, mut words) = (cooked.clone(), body_words(&cage_list[k], &cooked.prims).unwrap());
            if k < 2 {
                split_long(&mut cooked, &mut words, &cage_list[0].points, SPLIT_M);
                sink_inner(&cooked, &mut words);
            }
            let mut at: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
            for (i, v) in cooked.vertices.iter().enumerate() {
                at.entry(v.pos.map(f32::to_bits)).or_default().push(i);
            }
            let end = if mesh + 1 < lib.meshes.len() { lib.meshes[mesh + 1].base_vertex as usize } else { lib.vertices.len() };
            assert!(end - base < cooked.vertices.len(), "level {k}: the compaction merged vertices");
            for j in base..end {
                let w = d.weights[first + j - base];
                let same = &at[&lib.vertices[j].pos.map(f32::to_bits)];
                assert!(same.iter().any(|&i| words[i] == w), "level {k}: drawn vertex {j}'s weights are no cooked vertex's there");
            }
        }
    }

    /// (`split_long`) Every caged body's finest level cut: no bending triangle keeps an edge past
    /// `SPLIT_M`; the surface is as closed as it was (its open edges as long) and as large; each
    /// new vertex carries a full set of weights; each opaque piece's row puts its corners where
    /// they are in the triangle it was cut from, and the rows hold every added triangle in order.
    /// And `point_words` gives a vertex of the cage file the file's own weights: the offsets they
    /// make of a made-up dent differ by under a tenth of a millimetre on average.
    #[test]
    fn dent_stream_cuts_the_long_triangles_and_keeps_the_body_closed() {
        use super::super::cages::{Cages, root};
        use crate::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let Some(r) = root(&repo).filter(|r| cages.bodies.values().all(|b| b.lods[0].at(r).is_some_and(|p| p.is_file()))) else {
            eprintln!("vehicle cages are not fetched; skipped");
            return;
        };
        let mut lods: std::collections::BTreeMap<String, crate::catalog::Lod> = Default::default();
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        for b in v4.vehicles.values().chain(studio.vehicles.values()) {
            if Cages::required(&b.lods[0].url) {
                lods.insert(b.lods[0].url.clone(), b.lods[0].clone());
            }
        }
        let lamps = crate::vehicles::LampColours::from_js(&v4);
        let long = |b: &crate::vehicles::CookedBody, words: &[[u32; 4]]| {
            let at = |i: u32| Vec3::from(b.vertices[i as usize].pos);
            let bends = |t: &&[u32]| t.iter().all(|&i| words[i as usize] != [0; 4]);
            b.opaque.chunks_exact(3).chain(b.glass.chunks_exact(3)).filter(bends).map(|t| (0..3).map(|k| at(t[k]).distance(at(t[(k + 1) % 3]))).fold(0.0, f32::max)).fold(0.0, f32::max)
        };
        // (the area, and the length of the edges one triangle alone has, by position)
        let measure = |b: &crate::vehicles::CookedBody| {
            let at = |i: u32| Vec3::from(b.vertices[i as usize].pos);
            let (mut area, mut edges) = (0.0f64, HashMap::<[[u32; 3]; 2], i32>::new());
            for t in b.opaque.chunks_exact(3).chain(b.glass.chunks_exact(3)) {
                let p = [at(t[0]), at(t[1]), at(t[2])];
                area += f64::from((p[1] - p[0]).cross(p[2] - p[0]).length()) / 2.0;
                for k in 0..3 {
                    let mut e = [p[k], p[(k + 1) % 3]].map(|q| q.to_array().map(f32::to_bits));
                    e.sort();
                    *edges.entry(e).or_default() += 1;
                }
            }
            let open: f64 = edges.iter().filter(|(_, n)| **n == 1).map(|(e, _)| f64::from(e.map(|p| Vec3::from(p.map(f32::from_bits)))[0].distance(Vec3::from(e[1].map(f32::from_bits))))).sum();
            (area, open)
        };
        let lines: Vec<String> = std::thread::scope(|s| {
            let jobs: Vec<_> = lods
                .iter()
                .map(|(url, l)| {
                    let (cages, r, repo, lamps, long, measure) = (&cages, &r, &repo, &lamps, &long, &measure);
                    s.spawn(move || {
                        let glb = crate::catalog::read_verified(repo, &l.asset()).unwrap();
                        let mut body = crate::vehicles::cook_body_with(&glb, lamps, true).unwrap();
                        let cage = Cage::parse(&cages.bodies[url].lods[0].read(r).unwrap()).unwrap();
                        let mut words = body_words(&cage, &body.prims).unwrap();
                        // the file's weights and `point_words`', on a dent of the front
                        let push: Vec<Vec3> = cage.points.iter().map(|p| Vec3::NEG_Z * 0.4 * (1.0 - (Vec3::from(*p) - Vec3::new(0.5, 0.5, body.max[2])).length() / 0.7).max(0.0)).collect();
                        let moved = |w: &[u32; 4]| w.iter().fold(Vec3::ZERO, |o, w| o + push[(w & 0xffff) as usize] * ((w >> 16) as f32 / FULL as f32));
                        let (mut off, mut n) = (0.0f64, 0);
                        for (v, w) in body.vertices.iter().zip(&words).step_by(7).filter(|(_, w)| **w != [0; 4]) {
                            let mine = point_words(&cage.points, Vec3::from(v.pos));
                            assert_eq!(mine.iter().map(|w| w >> 16).sum::<u32>(), FULL);
                            if moved(w) != Vec3::ZERO {
                                (off, n) = (off + f64::from(moved(w).distance(moved(&mine))), n + 1);
                            }
                        }
                        let off = off / f64::from(n.max(1)) * 1e3;
                        assert!(n > 100 && off < 0.1, "{url}: {off:.3} mm off the file's weights over {n} vertices");
                        let whole = body.clone();
                        let cuts = split_long(&mut body, &mut words, &cage.points, SPLIT_M);
                        assert_eq!(words.len(), body.vertices.len());
                        let (was, is) = (long(&whole, &words), long(&body, &words));
                        assert!(is <= SPLIT_M, "{url}: an edge of {is} m");
                        let ((a0, e0), (a1, e1)) = (measure(&whole), measure(&body));
                        assert!((a1 / a0 - 1.0).abs() < 1e-4 && (e1 - e0).abs() < 1e-3 * e0.max(1.0), "{url}: area {a0} -> {a1} m^2, open edges {e0} -> {e1} m");
                        assert!(words[whole.vertices.len()..].iter().all(|w| w.iter().map(|w| w >> 16).sum::<u32>() == FULL), "{url}");
                        let (first, end) = ((whole.opaque.len() / 3) as u32, (body.opaque.len() / 3) as u32);
                        assert!(cuts.iter().map(|c| c[0]).filter(|t| *t >= first).eq(first..end), "{url}: each added triangle's row, in order");
                        for &c in &cuts {
                            let (tri, parent, at) = cut_at(c);
                            let p = |b: &crate::vehicles::CookedBody, i: u32| Vec3::from(b.vertices[b.opaque[i as usize] as usize].pos);
                            for (k, w) in at.iter().enumerate() {
                                let there = (0..3).fold(Vec3::ZERO, |o, j| o + p(&whole, parent + j as u32) * w[j]);
                                assert!(there.distance(p(&body, 3 * tri + k as u32)) < 1e-5, "{url}: triangle {tri}");
                            }
                        }
                        // every piece faces as its parent, keeps its material and marks, and its corners'
                        // normals and coordinates lie between the parent's
                        for &c in &cuts {
                            let (tri, parent, at) = cut_at(c);
                            let corners = |b: &crate::vehicles::CookedBody, i: u32| [0, 1, 2].map(|k| b.vertices[b.opaque[(i + k) as usize] as usize]);
                            let (old, new) = (corners(&whole, parent), corners(&body, 3 * tri));
                            let face = |v: [crate::AgentVertex; 3]| (Vec3::from(v[1].pos) - Vec3::from(v[0].pos)).cross(Vec3::from(v[2].pos) - Vec3::from(v[0].pos)).normalize_or_zero();
                            let cross = |v: [crate::AgentVertex; 3]| (Vec3::from(v[1].pos) - Vec3::from(v[0].pos)).cross(Vec3::from(v[2].pos) - Vec3::from(v[0].pos));
                            assert!(cross(new).length() < 1e-5 || face(new).dot(face(old)) > 0.999, "{url}: triangle {tri} faces another way: {:?} of {:?}", new.map(|v| v.pos), old.map(|v| v.pos));
                            for (v, w) in new.iter().zip(at) {
                                assert!(old.iter().all(|o| o.tag == v.tag), "{url}: triangle {tri}: material or marks");
                                let mean = (0..3).fold(Vec3::ZERO, |n, j| n + unpack_normal_fine(old[j].normal) * w[j]).normalize_or_zero();
                                let angle = unpack_normal_fine(v.normal).angle_between(mean).to_degrees();
                                // (halving in steps and a mean of unit normals differ on a sharply curved parent)
                                let spread = (0..3).map(|j| unpack_normal_fine(old[j].normal).angle_between(unpack_normal_fine(old[(j + 1) % 3].normal)).to_degrees()).fold(0.0, f32::max);
                                assert!(angle < 1.5 + 0.1 * spread, "{url}: triangle {tri}: normal {angle} degrees off");
                                for k in 0..2 {
                                    let want: f32 = (0..3).map(|j| f32::from(old[j].uv[k]) * w[j]).sum();
                                    assert!((f32::from(v.uv[k]) - want).abs() <= 8.0, "{url}: triangle {tri}: uv {} for {want}", v.uv[k]);
                                }
                            }
                        }
                        let n = |b: &crate::vehicles::CookedBody| (b.opaque.len() + b.glass.len()) / 3;
                        format!("cut {url}: {} -> {} triangles, longest {was:.2} -> {is:.2} m; weights {off:.4} mm off the file's", n(&whole), n(&body))
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        assert_eq!(lines.len(), 15); // with the box truck and the delivery van
        for l in &lines {
            eprintln!("{l}");
        }
    }

    /// (`vehicles::mend_normals`) The delivery van's black shards: triangles whose corner
    /// normals lie on both sides of their face. Its file has them; none is left after the
    /// mend, nor after the cuts, and no corner moves. Skipped when the body is not fetched.
    #[test]
    fn dent_stream_bodies_have_no_triangle_with_normals_on_both_sides() {
        use crate::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let lamps = crate::vehicles::LampColours::from_js(&studio);
        let mixed = |b: &crate::vehicles::CookedBody| {
            b.opaque
                .chunks_exact(3)
                .filter(|t| {
                    let v = [0, 1, 2].map(|k| b.vertices[t[k] as usize]);
                    let p = v.map(|v| Vec3::from(v.pos));
                    let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                    let back = v.iter().filter(|v| unpack_normal_fine(v.normal).dot(face) < 0.0).count();
                    !(1..=8).contains(&((v[0].tag >> 16) & 0xff)) && (back == 1 || back == 2)
                })
                .count()
        };
        for id in ["deliveryVan", "sedan"] {
            let l = &studio.vehicles[id].lods[0];
            let Ok(glb) = crate::catalog::read_verified(&repo, &l.asset()) else {
                eprintln!("{id} is not fetched; skipped");
                continue;
            };
            let mut body = crate::vehicles::cook_body_opts(&glb, &lamps, true, true).unwrap();
            let corners = |b: &crate::vehicles::CookedBody| b.opaque.iter().map(|&i| b.vertices[i as usize].pos).collect::<Vec<_>>();
            let (was, at) = (mixed(&body), corners(&body));
            let added = crate::vehicles::mend_normals(&mut body);
            let is = mixed(&body);
            assert!(corners(&body) == at, "{id}: a corner moved");
            let points = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]];
            let mut words = vec![[FULL << 16, 0, 0, 0]; body.vertices.len()];
            split_long(&mut body, &mut words, &points, SPLIT_M);
            eprintln!("{id}: {was} mixed triangles, {is} after the mend ({added} vertices added), {} after the cuts", mixed(&body));
            assert!(id != "deliveryVan" || was > 0, "the fault this mends is gone from the file");
            assert_eq!((is, mixed(&body)), (0, 0), "{id}");
        }
    }

    /// Per pixel of one view: 0 other, 1 paint facing the eye, 2 paint facing away, 3 paint
    /// facing away with eye-facing paint within 5 mm behind it (the dark shard).
    fn paint_seen(b: &crate::vehicles::CookedBody, eye: Vec3) -> Vec<u8> {
        const W: usize = 800;
        const H: usize = 650;
        let paint: Vec<bool> = b.material_names.iter().map(|n| n.starts_with("VehiclePaint") || n.starts_with("VehicleLivery")).collect();
        let middle = (Vec3::from(b.min) + Vec3::from(b.max)) * 0.5;
        let f = (middle - eye).normalize();
        let r = f.cross(Vec3::Y).normalize();
        let u = r.cross(f);
        // the body's bounding sphere fills the height
        let radius = (Vec3::from(b.max) - middle).length();
        let fl = H as f32 * 0.5 * (middle - eye).length() / radius;
        // every pixel a triangle covers, with its depth along the ray
        let raster = |p: [Vec3; 3], hit: &mut dyn FnMut(usize, f32)| {
            let s = p.map(|p| {
                let z = (p - eye).dot(f);
                (W as f32 / 2.0 + (p - eye).dot(r) / z * fl, H as f32 / 2.0 - (p - eye).dot(u) / z * fl, z)
            });
            let area = (s[1].0 - s[0].0) * (s[2].1 - s[0].1) - (s[2].0 - s[0].0) * (s[1].1 - s[0].1);
            if area.abs() < 1e-9 || s.iter().any(|s| s.2 < 0.1) {
                return;
            }
            let low = |a: f32| a.floor().max(0.0) as usize;
            for y in low(s[0].1.min(s[1].1).min(s[2].1))..low(s[0].1.max(s[1].1).max(s[2].1) + 1.0).min(H) {
                for x in low(s[0].0.min(s[1].0).min(s[2].0))..low(s[0].0.max(s[1].0).max(s[2].0) + 1.0).min(W) {
                    let q = (x as f32 + 0.5, y as f32 + 0.5);
                    let e = |a: usize, c: usize| ((s[a].0 - q.0) * (s[c].1 - q.1) - (s[c].0 - q.0) * (s[a].1 - q.1)) / area;
                    let l = [e(1, 2), e(2, 0), e(0, 1)];
                    if l.iter().all(|&v| v >= -1e-5) {
                        hit(y * W + x, 1.0 / (l[0] / s[0].2 + l[1] / s[1].2 + l[2] / s[2].2));
                    }
                }
            }
        };
        let corners = |t: &[u32]| [0, 1, 2].map(|k| Vec3::from(b.vertices[t[k] as usize].pos));
        // two nearest of each pixel: (depth, paint, faces the eye)
        let mut hits = vec![[(f32::MAX, false, false); 2]; W * H];
        for t in b.opaque.chunks_exact(3) {
            let p = corners(t);
            let n = t.iter().fold(Vec3::ZERO, |s, &i| s + unpack_normal_fine(b.vertices[i as usize].normal));
            let is_paint = paint[(b.vertices[t[0] as usize].tag & 0xffff) as usize];
            let faces = n.dot(eye - (p[0] + p[1] + p[2]) / 3.0) >= 0.0;
            raster(p, &mut |i, z| {
                let px = &mut hits[i];
                if z < px[0].0 {
                    px[1] = px[0];
                    px[0] = (z, is_paint, faces);
                } else if z < px[1].0 {
                    px[1] = (z, is_paint, faces);
                }
            });
        }
        // what lies behind a window is the cabin, not the skin
        let mut glass = vec![f32::MAX; W * H];
        for t in b.glass.chunks_exact(3) {
            raster(corners(t), &mut |i, z| glass[i] = glass[i].min(z));
        }
        hits.iter().enumerate()
            .map(|(i, [a, b])| match (a.1, a.2) {
                _ if glass[i] < a.0 => 0,
                (false, _) => 0,
                (true, true) => 1,
                (true, false) if b.1 && b.2 && b.0 - a.0 < 0.005 => 3,
                (true, false) => 2,
            })
            .collect()
    }

    /// (`vehicles::hide_inner_paint`) The delivery van's dark shards: its inner paint sheet lies
    /// through, or flush under, the outer skin. Every body is looked at from six places: the
    /// van's dark rays go (4746 -> 9 of 405,381 on the skin at level 0), and on no body does
    /// the mend open the skin past 0.2% of its rays. Skipped where a body is not fetched.
    #[test]
    fn inner_paint_does_not_lie_through_the_skin() {
        use crate::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut js = AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        let lamps = crate::vehicles::LampColours::from_js(&js);
        let eyes = [[3.3, 1.75, 6.2], [-3.3, 1.75, 6.2], [3.3, 1.75, -6.2], [-3.3, 1.75, -6.2], [0.0, 1.7, 8.0], [7.0, 1.7, 0.0]].map(Vec3::from);
        for (id, spec) in &js.vehicles {
            for (level, l) in spec.lods.iter().take(2).enumerate() {
                let Ok(glb) = crate::catalog::read_verified(&repo, &l.asset()) else {
                    eprintln!("{id} level {level} is not fetched; skipped");
                    continue;
                };
                let mut body = crate::vehicles::cook_body_opts(&glb, &lamps, true, true).unwrap();
                crate::vehicles::mend_normals(&mut body);
                let was: Vec<_> = eyes.iter().map(|&e| paint_seen(&body, e)).collect();
                let count = body.opaque.len();
                let hidden = crate::vehicles::hide_inner_paint(&mut body);
                assert_eq!(body.opaque.len(), count, "{id}: the triangle list must keep its places");
                let is: Vec<_> = eyes.iter().map(|&e| paint_seen(&body, e)).collect();
                let of = |v: &[Vec<u8>], k: u8| v.iter().flatten().filter(|&&p| p == k).count();
                // a ray that met paint turned to it and now meets no paint at all
                let holes = was.iter().flatten().zip(is.iter().flatten()).filter(|(a, b)| **a == 1 && **b == 0).count();
                let (before, after, skin) = (of(&was, 3), of(&is, 3), of(&was, 1));
                eprintln!("inner paint {id} level {level}: dark within 5 mm {before} -> {after} rays ({skin} on the skin), {holes} opened, {hidden} triangles hidden");
                assert!(holes * 500 <= skin, "{id} level {level}: {holes} rays see through where the skin was");
                // (a few rays of noise at sheet edges: the exotic coupe's 1 -> 9)
                assert!(after <= before + 10, "{id} level {level}: {before} -> {after}");
                if id == "deliveryVan" && level == 0 {
                    assert!(before > 1000, "the fault this mends is gone from the file");
                    assert!(after * 50 < before, "{after} of {before} dark rays left");
                }
            }
        }
    }
}
