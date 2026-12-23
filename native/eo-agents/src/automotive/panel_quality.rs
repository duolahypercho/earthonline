//! Surface ripple and wandering body lines on a car's outer panels. Reports, never edits.
//!
//! Each outer vertex is predicted from the smooth surface through its neighbours (the vertex
//! itself is left out). The part of its height and of its shading normal that the smooth
//! surface does not explain is the error. The smooth surface is a cubic or quartic patch,
//! plus up to three parallel folds, which may bend. Long forms that curve more than what is
//! around them (creases, fillets, arch flares) are drawn: they are left out and no fit reaches
//! across them. Lines are judged the same way along their length.
//!
//! A finding is a fail only when differently built fits agree within a factor of two: for a
//! surface, plain patches without folds, one of them wider and of lower order, through other
//! vertices where the mesh has them; for a line, a shorter parabola. Otherwise it is
//! `ByEye`, with both numbers.
//!
//! Blind spots. A long, even dent looks like a drawn form and is left out. A wander that turns
//! a line by more than `BEND_DEG`, or does not turn back twice, counts as drawn. Where the mesh is too coarse to
//! show a `MUST_SHOW` bump, only larger waves can be found.
//!
//! Limits. No published pass limit for the slope of a car panel was found: makers keep their
//! own (https://compositesworld.com/articles/automotive-composites-taking-subjectivity-out-of-class-a-surface-evaluation).
//! - `SLOPE_DEG` is derived. A mirror tilted by a turns its reflection by 2a. At 0.25 degrees a
//!   reflected edge moves 0.5 degrees, the width of the sun's disc. At 0.5 degrees it moves two.
//! - `LINE_MM` is derived. An eye that resolves one arcminute sees 0.58 mm at 2 m.
//!   The failing limit is twice that.
//! - `power` (1/m, 4 pi^2 W / L^2) is the roll wave measure of ASTM C1651
//!   (https://store.astm.org/c1651-11.html). It is a raw number here, with no verdict: glass
//!   for buildings is commonly bought to 0.1 /m over 95 % of its area
//!   (https://iibec.org/publication-post/glass-distortion-not-such-a-clear-view/), a supplier's
//!   requirement for flat panes seen from far away.
use super::blender_slot;
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DMat4, DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Warn, fail.
pub const SLOPE_DEG: [f64; 2] = [0.25, 0.5];
/// Warn, fail.
pub const LINE_MM: [f64; 2] = [0.58, 1.16];
/// Radii of the fitted patches in metres. A patch shows errors up to about 1.5 radii long.
pub const RADII: [f64; 4] = [0.03, 0.06, 0.12, 0.24];
/// Half lengths of the fitted stretch of a line.
const LINE_HALF: [f64; 2] = [0.05, 0.1];
/// A wave 2 mm high and 80 mm long turns a line by 9 degrees. Lines that turn more are drawn so.
const BEND_DEG: f64 = 15.0;
/// A fold this sharp ends a panel.
const SHARP_DEG: f64 = 25.0;
/// A panel must be able to show a bump this wide, or it is called too coarse.
pub const MUST_SHOW: f64 = 0.06;
/// A round cosine bump keeps half its height at the vertex nearest its top when it is this many
/// edges wide: no point of an even triangle is farther than 0.577 edges from a corner, and the
/// bump falls to half at a quarter of its width.
const WAVE_PER_EDGE: f64 = 4.0 * 0.577;
/// A fold this sharp and tighter than a 100 mm radius is a drawn feature, if it is long.
const FEATURE_DEG: f64 = 10.0;
const FEATURE_CURVATURE: f64 = 10.0;
const FEATURE_LENGTH: f64 = 0.08;
/// Trim is measured from this size.
const TRIM_AREA: f64 = 0.03;
/// An open panel this large is body skin whatever covers it: some doors are veneered.
const SKIN_AREA: f64 = 0.05;
const WELD: f64 = 2e-5;
/// Slope is measured over at least this distance.
const SLOPE_BASE: f64 = 0.004;

/// One mesh primitive in car space, metres, +Y up, +Z forward.
#[derive(Clone, Debug, Default)]
pub struct Surface {
    pub node: String,
    pub node_index: usize,
    pub primitive: usize,
    pub material: String,
    pub positions: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    Pass,
    /// Too small or too cut up for a fit.
    NotJudged,
    /// The mesh could hide a `MUST_SHOW` bump. Nothing bad was seen, which proves nothing.
    TooCoarse,
    Warn,
    /// Over the failing limit, but a second, differently built fit does not agree.
    ByEye,
    Fail,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        ["pass", "not judged", "too coarse", "warn", "check by eye", "fail"][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// The mesh itself is off the smooth surface.
    Ripple,
    /// The shading normals turn off the smooth field.
    Shading,
    /// A crease wanders sideways.
    Crease,
    /// An open panel edge wanders sideways.
    Edge,
}

impl Kind {
    pub fn name(self) -> &'static str {
        ["surface ripple", "shading ripple", "wandering crease", "wandering edge"][self as usize]
    }
}

#[derive(Clone, Debug)]
pub struct Finding {
    pub kind: Kind,
    pub verdict: Verdict,
    pub panel: usize,
    pub place: String,
    pub position: DVec3,
    /// Largest distance from the smooth surface or line. Zero for shading.
    pub amplitude_mm: f64,
    /// Zero for lines.
    pub slope_deg: f64,
    /// Estimated length of one full wave, from the size of the spot.
    pub wavelength_mm: f64,
    /// Wavelengths the fit that found it can show.
    pub band_mm: [f64; 2],
    /// 4 pi^2 W / L^2 in 1/m.
    pub power: f64,
    pub vertices: usize,
    /// What the second look measured where the first one was over the failing limit: mm and
    /// degrees, as above. None when it could not be made.
    pub second: Option<[f64; 2]>,
}

/// 95th percentile and worst value over the judged vertices, before any limit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spread {
    pub p95: f64,
    pub max: f64,
}

#[derive(Clone, Debug)]
pub struct Panel {
    pub node: String,
    pub node_index: usize,
    pub primitives: Vec<usize>,
    pub material: String,
    /// Index among the panels of the same node and material, largest first.
    pub index: usize,
    pub place: String,
    /// Paint, glass or any panel of `SKIN_AREA` that is open to the outside. The rest (small
    /// trim, parts seen through glass or gaps) is listed after it.
    pub skin: bool,
    pub area_m2: f64,
    /// Share of the outer area on which a fit was possible.
    pub judged: f64,
    /// Share lost to drawn features and edges.
    pub on_feature: f64,
    /// Median edge away from features.
    pub edge_mm: f64,
    /// Shortest wave the triangles of half the panel can show at half its height or better.
    pub shortest_wave_mm: f64,
    /// Share of the panel that shows a wave of `MUST_SHOW`.
    pub resolved: f64,
    pub amplitude_mm: Spread,
    pub slope_deg: Spread,
    pub shading_deg: Spread,
    pub line_mm: Spread,
    pub verdict: Verdict,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub panels: Vec<Panel>,
    /// Worst first.
    pub findings: Vec<Finding>,
}

/// The role of a surface that can be outer skin, and whether it is paint or glass.
fn skin(raw: &str) -> Option<(String, bool)> {
    let (role, _) = blender_slot(raw);
    let low = role.to_lowercase();
    let is = |words: &[&str]| words.iter().any(|w| low.contains(w));
    if is(&["inner", "instrument", "interior"]) {
        return None;
    }
    let main = is(&["paint", "glass", "windshield", "windscreen", "lens", "liverybody", "boxpanel", "boxroof", "boxaluminium"]);
    // Whole doors and roofs come in veneer, satin or carbon. Small trim is left out by size.
    (main || is(&["vehiclewood", "vehicletrim", "vehiclecarbon", "vehiclebrushed", "vehiclechrome"])).then(|| (role.to_owned(), main))
}

/// Every drawn triangle of the active scene, with node transforms applied.
pub fn read_glb(bytes: &[u8]) -> Result<Vec<Surface>> {
    let glb = gltf::Gltf::from_slice_without_validation(bytes)?;
    let blob = glb.blob.as_deref().context("the GLB has no binary chunk")?;
    let scene = glb.default_scene().or_else(|| glb.scenes().next()).context("missing vehicle scene")?;
    let mut out = Vec::new();
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, DMat4::IDENTITY)).collect();
    let mut seen = vec![false; glb.nodes().len()];
    while let Some((node, parent)) = stack.pop() {
        ensure!(!std::mem::replace(&mut seen[node.index()], true), "vehicle nodes must form a hierarchy");
        let m = parent * glam::Mat4::from_cols_array_2d(&node.transform().matrix()).as_dmat4();
        stack.extend(node.children().map(|c| (c, m)));
        let Some(mesh) = node.mesh() else { continue };
        let linear = DMat3::from_mat4(m);
        ensure!(linear.determinant().abs() > 1e-12, "degenerate transform on node {}", node.index());
        let turn = linear.inverse().transpose();
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| (b.index() == 0).then_some(blob));
            let positions: Vec<DVec3> = reader
                .read_positions()
                .with_context(|| format!("node {} has no readable positions", node.index()))?
                .map(|p| m.transform_point3(glam::Vec3::from(p).as_dvec3()))
                .collect();
            let normals: Vec<DVec3> = reader
                .read_normals()
                .map(|n| n.map(|n| (turn * glam::Vec3::from(n).as_dvec3()).normalize_or_zero()).collect())
                .unwrap_or_default();
            let flat: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            ensure!(flat.iter().all(|&i| (i as usize) < positions.len()), "bad index on node {}", node.index());
            // A mirrored node turns the winding round.
            let flip = linear.determinant() < 0.0;
            out.push(Surface {
                node: node.name().unwrap_or("unnamed").to_owned(),
                node_index: node.index(),
                primitive: prim.index(),
                material: prim.material().name().unwrap_or("").to_owned(),
                positions,
                normals,
                triangles: flat.chunks_exact(3).map(|t| if flip { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] }).collect(),
            });
        }
    }
    out.sort_by_key(|s| (s.node_index, s.primitive));
    Ok(out)
}

// ---- fitting ----

/// Quartic terms, folds.
const TERMS: usize = 18;
type Row = [f64; TERMS];

fn basis(p: DVec2, degree: usize) -> Row {
    let mut row = [0.0; TERMS];
    let mut k = 0;
    for d in 0..=degree {
        for j in 0..=d {
            row[k] = p.x.powi((d - j) as i32) * p.y.powi(j as i32);
            k += 1;
        }
    }
    row
}

/// Cholesky factor of the weighted normal equations.
struct Factor {
    a: [Row; TERMS],
    m: usize,
}

impl Factor {
    fn new(rows: &[Row], w: &[f64], m: usize) -> Option<Self> {
        let mut a = [[0.0; TERMS]; TERMS];
        for (r, &w) in rows.iter().zip(w).filter(|(_, w)| **w > 0.0) {
            for i in 0..m {
                let wr = w * r[i];
                for j in 0..=i {
                    a[i][j] += wr * r[j];
                }
            }
        }
        let trace: f64 = (0..m).map(|i| a[i][i]).sum();
        for i in 0..m {
            a[i][i] += 1e-10 * trace;
            for j in 0..=i {
                let s = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
                if i == j {
                    if s <= 0.0 {
                        return None;
                    }
                    a[i][i] = s.sqrt();
                } else {
                    a[i][j] = s / a[j][j];
                }
            }
        }
        Some(Self { a, m })
    }

    /// Solves in place. Returns the variance factor of a prediction at the row given.
    fn back(&self, v: &mut Row) -> f64 {
        let (a, m) = (&self.a, self.m);
        for i in 0..m {
            v[i] = (v[i] - (0..i).map(|k| a[i][k] * v[k]).sum::<f64>()) / a[i][i];
        }
        let half = v[..m].iter().map(|x| x * x).sum::<f64>();
        for i in (0..m).rev() {
            v[i] = (v[i] - (i + 1..m).map(|k| a[k][i] * v[k]).sum::<f64>()) / a[i][i];
        }
        half
    }

    fn solve<const T: usize>(&self, rows: &[Row], y: &[[f64; T]], w: &[f64]) -> [Row; T] {
        let mut b = [[0.0; TERMS]; T];
        for ((r, y), &w) in rows.iter().zip(y).zip(w) {
            for t in 0..T {
                for i in 0..self.m {
                    b[t][i] += w * r[i] * y[t];
                }
            }
        }
        for v in &mut b {
            self.back(v);
        }
        b
    }
}

/// Weighted least squares for several right hand sides, and the variance factor of a
/// prediction at `at`.
fn solve<const T: usize>(rows: &[Row], y: &[[f64; T]], w: &[f64], m: usize, at: &Row) -> Option<([Row; T], f64)> {
    let f = Factor::new(rows, w, m)?;
    let mut v = *at;
    Some((f.solve(rows, y, w), f.back(&mut v)))
}

fn dot(a: &Row, b: &Row, m: usize) -> f64 {
    (0..m).map(|i| a[i] * b[i]).sum()
}

/// Robust fit: points that leave the surface the others agree on stop counting.
fn robust<const T: usize>(rows: &[Row], y: &[[f64; T]], w: &[f64], m: usize, at: &Row, floor: f64) -> Option<([f64; T], f64)> {
    settle(rows, y, w, m, at, floor, 4)
}

/// Nine rounds, of which the first `mild` only weaken far points and the others drop them.
fn settle<const T: usize>(rows: &[Row], y: &[[f64; T]], w: &[f64], m: usize, at: &Row, floor: f64, mild: usize) -> Option<([f64; T], f64)> {
    let mut weights = w.to_vec();
    let mut best = None;
    let mut surround = f64::INFINITY;
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let total: f64 = w.iter().sum();
    for pass in 0..9 {
        let (c, var) = solve(rows, y, &weights, m, at)?;
        // How well the points surround the place, before any stopped counting.
        surround = surround.min(var);
        best = Some((c.map(|c| dot(&c, at, m)), if var < 4.0 { surround } else { var }));
        let off: Vec<f64> = rows
            .iter()
            .zip(y)
            .map(|(r, y)| (0..T).map(|t| (y[t] - dot(&c[t], r, m)).powi(2)).sum::<f64>().sqrt())
            .collect();
        order.sort_by(|&a, &b| off[a].total_cmp(&off[b]).then(a.cmp(&b)));
        let mut half = 0.0;
        let median = order.iter().find(|&&i| {
            half += w[i];
            half >= total * 0.5
        });
        let scale = (1.4826 * off[*median?]).max(floor);
        for i in 0..rows.len() {
            weights[i] = w[i]
                * if pass < mild {
                    scale / off[i].max(scale)
                } else {
                    let u = off[i] / (4.7 * scale);
                    if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 }
                };
        }
    }
    best
}

struct Sample {
    at: DVec2,
    weight: f64,
}

/// The value the neighbours predict at the origin, or None when they do not pin it down.
/// `limit` is the error below which the plain patch is good enough.
fn predict<const T: usize>(near: &[Sample], y: &[[f64; T]], truth: [f64; T], floor: f64, limit: f64) -> Option<[f64; T]> {
    // How far the patch is trusted without points around it.
    const TRUST: f64 = 0.6;
    let n = near.len();
    let degree = if n >= 40 { 4 } else { 3 };
    if n < 16 {
        return None;
    }
    let m = (degree + 1) * (degree + 2) / 2;
    let w: Vec<f64> = near.iter().map(|s| s.weight).collect();
    let mut rows: Vec<Row> = near.iter().map(|s| basis(s.at, degree)).collect();
    let mut at = basis(DVec2::ZERO, degree);
    let miss = |p: &[f64; T]| (0..T).map(|t| (p[t] - truth[t]).powi(2)).sum::<f64>().sqrt();
    let plain = robust(&rows, y, &w, m, &at, floor).filter(|f| f.1 < TRUST);
    let (plain, _) = plain?;
    if miss(&plain) < limit || n < m + 5 {
        return Some(plain);
    }
    // Look for the direction, bend and place of a fold that explains the rest.
    let (c, _) = solve(&rows, y, &w, m, &at)?;
    let mut rest: Vec<[f64; T]> = rows.iter().zip(y).map(|(r, y)| std::array::from_fn(|t| y[t] - dot(&c[t], r, m))).collect();
    let fold = |p: DVec2, a: usize, bend: f64, place: f64| {
        let d = DVec2::from_angle(a as f64 * std::f64::consts::PI / 12.0);
        let s = p.dot(d) + bend * p.perp_dot(d).powi(2) - place;
        // Heights have a corner at a fold, slopes have a step.
        if T == 1 { s.abs() } else { (s / 0.15).clamp(-1.0, 1.0) }
    };
    let gain = |f: &Factor, rows: &[Row], rest: &[[f64; T]], a: usize, bend: f64, place: f64| {
        let col: Vec<[f64; 1]> = near.iter().map(|s| [fold(s.at, a, bend, place)]).collect();
        let q = f.solve(rows, &col, &w);
        let (mut zz, mut zr) = (1e-9, [0.0; T]);
        for i in 0..n {
            let z = col[i][0] - dot(&q[0], &rows[i], f.m);
            zz += w[i] * z * z;
            for t in 0..T {
                zr[t] += w[i] * z * rest[i][t];
            }
        }
        zr.iter().map(|v| v * v).sum::<f64>() / zz
    };
    let factor = Factor::new(&rows, &w, m)?;
    let mut top = (0.0, 0, 0.0);
    for a in 0..12 {
        for bend in [-0.3, -0.12, 0.0, 0.12, 0.3] {
            for place in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6] {
                let g = gain(&factor, &rows, &rest, a, bend, place);
                if g > top.0 {
                    top = (g, a, bend);
                }
            }
        }
    }
    let mut m = m;
    for _ in 0..3 {
        if m >= TERMS || n < m + 5 {
            break;
        }
        let factor = Factor::new(&rows, &w, m)?;
        let mut next = (0.0, 0.0);
        for k in -10..=10 {
            let place = k as f64 * 0.08;
            let g = gain(&factor, &rows, &rest, top.1, top.2, place);
            if g > next.0 {
                next = (g, place);
            }
        }
        if next.0 <= 0.0 {
            break;
        }
        for (r, s) in rows.iter_mut().zip(near) {
            r[m] = fold(s.at, top.1, top.2, next.1);
        }
        at[m] = fold(DVec2::ZERO, top.1, top.2, next.1);
        m += 1;
        let Some((c, _)) = solve(&rows, y, &w, m, &at) else { break };
        for i in 0..n {
            rest[i] = std::array::from_fn(|t| y[i][t] - dot(&c[t], &rows[i], m));
        }
        let (p, var) = robust(&rows, y, &w, m, &at, floor)?;
        if var >= TRUST {
            // One more fold might explain it, but nothing here can tell. Near the end of a panel.
            return None;
        }
        if miss(&p) < limit.max(miss(&plain) / 3.0) {
            return Some(p);
        }
    }
    // Folds that explain only part of it do not make it smaller.
    Some(plain)
}

// ---- mesh ----

fn root(up: &mut [u32], mut i: u32) -> u32 {
    while up[i as usize] != i {
        up[i as usize] = up[up[i as usize] as usize];
        i = up[i as usize];
    }
    i
}

fn join(up: &mut [u32], a: u32, b: u32) {
    let (a, b) = (root(up, a), root(up, b));
    up[a.max(b) as usize] = a.min(b);
}

/// One node's surfaces of one role, welded.
#[derive(Default)]
struct Mesh {
    at: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    normal: Vec<DVec3>,
    area: Vec<f64>,
    /// Shading normals per corner.
    shade: Vec<[DVec3; 3]>,
    prim: Vec<usize>,
}

impl Mesh {
    fn build(parts: &[&Surface]) -> Self {
        let mut mesh = Self::default();
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        let mut known = std::collections::HashSet::new();
        for s in parts {
            let ids: Vec<u32> = s.positions.iter().map(|&p| {
                let c = (p / WELD).floor().as_ivec3();
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let near = cells.get(&[c.x + dx, c.y + dy, c.z + dz]);
                            if let Some(&i) = near.and_then(|v| v.iter().find(|&&i| mesh.at[i as usize].distance(p) < WELD)) {
                                return i;
                            }
                        }
                    }
                }
                mesh.at.push(p);
                cells.entry(c.to_array()).or_default().push(mesh.at.len() as u32 - 1);
                mesh.at.len() as u32 - 1
            }).collect();
            for t in &s.triangles {
                let v = t.map(|i| ids[i as usize]);
                let [a, b, c] = v.map(|i| mesh.at[i as usize]);
                let cross = (b - a).cross(c - a);
                let mut key = v;
                key.sort_unstable();
                if cross.length() < 1e-12 || !known.insert(key) {
                    continue;
                }
                let face = cross.normalize();
                let shade = t.map(|i| s.normals.get(i as usize).copied().unwrap_or(face));
                // Follow the side the artist shaded, whatever the winding.
                let side = if (shade[0] + shade[1] + shade[2]).dot(face) < 0.0 { -1.0 } else { 1.0 };
                mesh.tris.push(v);
                mesh.normal.push(face * side);
                mesh.area.push(cross.length() * 0.5);
                mesh.shade.push(shade);
                mesh.prim.push(s.primitive);
            }
        }
        mesh
    }
}

/// Depth pictures from around and above the car. A vertex that several of them show is outer.
struct Views {
    views: Vec<View>,
}

struct View {
    dir: DVec3,
    x: DVec3,
    y: DVec3,
    low: DVec2,
    wide: usize,
    depth: Vec<f32>,
}

const PIXEL: f64 = 0.006;

impl Views {
    fn new(surfaces: &[Surface]) -> Self {
        let mut dirs = vec![DVec3::Y];
        for (up, turns) in [(0.0f64, 16), (0.45, 12), (0.95, 8)] {
            dirs.extend((0..turns).map(|k| {
                let a = (k as f64 + 0.5) / turns as f64 * std::f64::consts::TAU;
                DVec3::new(a.cos() * up.cos(), up.sin(), a.sin() * up.cos())
            }));
        }
        let views = std::thread::scope(|s| {
            let jobs: Vec<_> = dirs.into_iter().map(|d| s.spawn(move || View::new(surfaces, d))).collect();
            jobs.into_iter().map(|j| j.join().expect("depth view")).collect()
        });
        Self { views }
    }

    /// How many views show a point, and their share of the views it faces.
    fn shows(&self, p: DVec3, n: DVec3) -> (usize, f64) {
        let facing: Vec<bool> = self.views.iter().filter(|v| n.dot(v.dir) > 0.15).map(|v| v.shows(p)).collect();
        let seen = facing.iter().filter(|s| **s).count();
        (seen, seen as f64 / facing.len().max(1) as f64)
    }
}

impl View {
    fn new(surfaces: &[Surface], dir: DVec3) -> Self {
        let x = dir.any_orthonormal_vector();
        let y = dir.cross(x);
        let flat = |p: DVec3| DVec2::new(p.dot(x), p.dot(y));
        let (mut low, mut high) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for s in surfaces {
            for &p in &s.positions {
                low = low.min(flat(p));
                high = high.max(flat(p));
            }
        }
        low -= DVec2::splat(2.0 * PIXEL);
        let size = if low.is_finite() { (high - low) / PIXEL } else { DVec2::ZERO };
        let (wide, tall) = ((size.x as usize + 3).min(8192), (size.y as usize + 3).min(8192));
        let mut depth = vec![f32::NEG_INFINITY; wide * tall];
        for s in surfaces {
            for t in &s.triangles {
                let p = t.map(|i| s.positions[i as usize]);
                let q = p.map(|p| (flat(p) - low) / PIXEL);
                let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
                if area.abs() < 1e-9 {
                    continue;
                }
                let z = p.map(|p| p.dot(dir));
                let (a, b) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
                for j in (a.y - 0.5).ceil().max(0.0) as usize..=((b.y - 0.5).floor().max(-1.0) + 1.0) as usize {
                    for i in (a.x - 0.5).ceil().max(0.0) as usize..=((b.x - 0.5).floor().max(-1.0) + 1.0) as usize {
                        let c = DVec2::new(i as f64 + 0.5, j as f64 + 0.5);
                        let u = (q[1] - c).perp_dot(q[2] - c) / area;
                        let v = (q[2] - c).perp_dot(q[0] - c) / area;
                        if u < 0.0 || v < 0.0 || u + v > 1.0 || i >= wide || j >= tall {
                            continue;
                        }
                        let d = &mut depth[j * wide + i];
                        *d = d.max((u * z[0] + v * z[1] + (1.0 - u - v) * z[2]) as f32);
                    }
                }
            }
        }
        Self { dir, x, y, low, wide, depth }
    }

    fn shows(&self, p: DVec3) -> bool {
        let q = (DVec2::new(p.dot(self.x), p.dot(self.y)) - self.low) / PIXEL;
        let z = p.dot(self.dir) + 0.012;
        self.depth.get(q.y as usize * self.wide + q.x as usize).is_some_and(|&d| z >= d as f64)
    }
}

// ---- names ----

fn tidy(node: &str) -> Option<String> {
    let low = node.to_lowercase();
    let words: Vec<&str> = low.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let has = |w: &str| low.contains(w);
    let end = |w: &str| words.contains(&w);
    let side = if end("fl") || end("rl") || end("l") {
        "left "
    } else if end("fr") || end("rr") || end("r") {
        "right "
    } else {
        ""
    };
    let row = if end("fl") || end("fr") {
        "front "
    } else if end("rl") || end("rr") || has("doorrear") {
        "rear "
    } else {
        ""
    };
    let part = [
        ("doorhandle", "door handle"), ("handle", "door handle"), ("window", "window"), ("windscreen", "windscreen"),
        ("windshield", "windscreen"), ("glass", "window"), ("door", "door"), ("panel", "door"), ("hood", "bonnet"),
        ("bonnet", "bonnet"), ("trunk", "tailgate"), ("tailgate", "tailgate"), ("hatch", "tailgate"), ("mirror", "door mirror"),
        ("arch", "wheel arch"), ("spoiler", "spoiler"), ("bumper", "bumper"), ("roof", "roof"), ("fender", "wing"),
        ("lamp", "lamp cover"), ("fog", "fog lamp cover"), ("optics", "lamp cover"),
    ]
    .iter()
    .find(|(k, _)| has(k))?
    .1;
    let (side, row) = if part == "bonnet" { ("", "") } else { (side, row) };
    Some(format!("{side}{row}{part}"))
}

struct Frame {
    low: DVec3,
    high: DVec3,
}

impl Frame {
    fn of(points: impl Iterator<Item = DVec3>) -> Self {
        let mut f = Self { low: DVec3::INFINITY, high: DVec3::NEG_INFINITY };
        for p in points {
            f.low = f.low.min(p);
            f.high = f.high.max(p);
        }
        f
    }

    fn part(&self, p: DVec3) -> DVec3 {
        (p - self.low) / (self.high - self.low).max(DVec3::splat(1e-6))
    }

    /// Where on the car, for a body in one piece.
    fn region(&self, p: DVec3, n: DVec3) -> String {
        let q = self.part(p);
        let side = if q.x > 0.65 { "left " } else if q.x < 0.35 { "right " } else { "" };
        let name = if q.y > 0.8 && n.y > 0.6 {
            "roof"
        } else if n.y > 0.6 && q.z > 0.6 {
            "bonnet"
        } else if n.z > 0.6 && q.z > 0.8 {
            "front end"
        } else if n.z < -0.6 && q.z < 0.2 {
            "rear end"
        } else if q.y > 0.62 {
            "window frame and pillars"
        } else if q.z > 0.68 {
            "front quarter"
        } else if q.z < 0.32 {
            "rear quarter"
        } else {
            "side"
        };
        format!("{side}{name}")
    }

    /// Where on a panel: "upper rear".
    fn within(&self, p: DVec3) -> String {
        let q = self.part(p);
        let size = self.high - self.low;
        let third = |v: f64, low: &'static str, high: &'static str| if v < 1.0 / 3.0 { low } else if v > 2.0 / 3.0 { high } else { "" };
        let mut words = Vec::new();
        if size.y > 0.25 * size.x.max(size.z) {
            words.push(third(q.y, "lower", "upper"));
        }
        if size.z > 0.2 * size.x.max(size.y) {
            words.push(third(q.z, "rear", "front"));
        }
        if size.x > 0.5 * size.z.max(size.y) {
            words.push(third(q.x, "right", "left"));
        }
        words.retain(|w| !w.is_empty());
        if words.is_empty() { "middle".into() } else { words.join(" ") }
    }
}

// ---- measuring ----

fn spread(mut v: Vec<f64>) -> Spread {
    v.sort_by(f64::total_cmp);
    let Some(&max) = v.last() else { return Spread::default() };
    Spread { p95: v[(v.len() - 1) * 95 / 100], max }
}

/// Two looks that agree within a factor of two.
fn near(a: f64, b: f64) -> bool {
    a <= 2.0 * b && b <= 2.0 * a
}

fn grade(value: f64, limits: [f64; 2]) -> Verdict {
    if value >= limits[1] {
        Verdict::Fail
    } else if value >= limits[0] {
        Verdict::Warn
    } else {
        Verdict::Pass
    }
}

#[derive(Clone, Copy)]
struct Fold {
    ends: [u32; 2],
    crease: bool,
}

/// What one welded mesh knows about its vertices.
struct Net {
    mesh: Mesh,
    /// Panel per triangle.
    panel: Vec<u32>,
    folds: Vec<Fold>,
    wall: Vec<bool>,
    outer: Vec<bool>,
    /// Share of the views a vertex faces that show it.
    open: Vec<f64>,
    /// Geometric and shading normal, area share and mean spacing per vertex.
    face: Vec<DVec3>,
    shade: Vec<DVec3>,
    share: Vec<f64>,
    next: Vec<Vec<u32>>,
    home: Vec<u32>,
}

impl Net {
    fn build(parts: &[&Surface], views: &Views) -> Self {
        let mesh = Mesh::build(parts);
        let n = mesh.at.len();
        let mut edges: BTreeMap<[u32; 2], Vec<u32>> = BTreeMap::new();
        for (i, t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges.entry([a.min(b), a.max(b)]).or_default().push(i as u32);
            }
        }
        let mut panel: Vec<u32> = (0..mesh.tris.len() as u32).collect();
        let mut folds = Vec::new();
        let mut soft = Vec::new();
        let mut wall = vec![false; n];
        for (&e, tris) in &edges {
            let long = mesh.at[e[0] as usize].distance(mesh.at[e[1] as usize]);
            if let [a, b] = tris[..] {
                let (a, b) = (a as usize, b as usize);
                let tall = [a, b].map(|t| 2.0 * mesh.area[t] / long);
                // A sliver has no direction of its own.
                let sliver = tall[0].min(tall[1]) < 5e-4;
                let turn = mesh.normal[a].angle_between(mesh.normal[b]);
                if sliver || turn < SHARP_DEG.to_radians() {
                    join(&mut panel, a as u32, b as u32);
                    if !sliver && turn >= FEATURE_DEG.to_radians() && turn > FEATURE_CURVATURE * 0.5 * (tall[0] + tall[1]) {
                        soft.push(e);
                    }
                    continue;
                }
                folds.push(Fold { ends: e, crease: true });
            } else {
                folds.push(Fold { ends: e, crease: false });
            }
            wall[e[0] as usize] = true;
            wall[e[1] as usize] = true;
        }
        // A short soft fold on its own is a dent or noise, not a drawn feature.
        let mut group: Vec<u32> = (0..n as u32).collect();
        for e in &soft {
            join(&mut group, e[0], e[1]);
        }
        let mut span: BTreeMap<u32, (Frame, bool)> = BTreeMap::new();
        for v in soft.iter().flatten().copied() {
            let p = mesh.at[v as usize];
            let s = span.entry(root(&mut group, v)).or_insert_with(|| (Frame::of([p].into_iter()), false));
            s.0.low = s.0.low.min(p);
            s.0.high = s.0.high.max(p);
            s.1 |= wall[v as usize];
        }
        for e in soft {
            let s = &span[&root(&mut group, e[0])];
            if s.1 || (s.0.high - s.0.low).length() >= FEATURE_LENGTH {
                folds.push(Fold { ends: e, crease: true });
                wall[e[0] as usize] = true;
                wall[e[1] as usize] = true;
            }
        }
        for t in 0..panel.len() as u32 {
            panel[t as usize] = root(&mut panel, t);
        }
        let mut face = vec![DVec3::ZERO; n];
        let mut shade = vec![DVec3::ZERO; n];
        let mut share = vec![0.0; n];
        let mut home = vec![u32::MAX; n];
        let mut best = vec![0.0; n];
        for (i, t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let v = t[k] as usize;
                let [p, a, b] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]].map(|i| mesh.at[i as usize]);
                let angle = (a - p).angle_between(b - p);
                face[v] += mesh.normal[i] * angle;
                shade[v] += mesh.shade[i][k] * angle;
                share[v] += mesh.area[i] / 3.0;
                if mesh.area[i] > best[v] {
                    best[v] = mesh.area[i];
                    home[v] = panel[i];
                }
            }
        }
        for v in face.iter_mut().chain(&mut shade) {
            *v = v.normalize_or_zero();
        }
        let mut next = vec![Vec::new(); n];
        for e in edges.keys() {
            next[e[0] as usize].push(e[1]);
            next[e[1] as usize].push(e[0]);
        }
        let seen: Vec<(usize, f64)> = (0..n).map(|v| if share[v] > 0.0 { views.shows(mesh.at[v], face[v]) } else { (0, 0.0) }).collect();
        let outer = seen.iter().map(|s| s.0 >= 3).collect();
        let open = seen.iter().map(|s| s.1).collect();
        Self { mesh, panel, folds, wall, outer, open, face, shade, share, next, home }
    }

}

/// The mesh thinned to about one vertex per sixth of a band's radius. The kept vertices are
/// real ones, so a dense mesh costs no more than a coarse one and nothing is smoothed.
struct Level {
    radius: f64,
    /// The mesh vertex each point stands for, and the point each mesh vertex belongs to.
    vertex: Vec<u32>,
    owner: Vec<u32>,
    share: Vec<f64>,
    next: Vec<Vec<u32>>,
    /// Folds, and curves tighter than the band: smaller bands judge those, this one stops there.
    wall: Vec<bool>,
    /// The walls found in this band itself.
    drawn: Vec<bool>,
}

impl Level {
    fn new(net: &Net, radius: f64) -> Self {
        let n = net.mesh.at.len();
        let mut level = Self { radius, vertex: Vec::new(), owner: vec![u32::MAX; n], share: Vec::new(), next: Vec::new(), drawn: Vec::new(), wall: Vec::new() };
        // Points of folds are kept apart from points of the open surface.
        for v in 0..n {
            if level.owner[v] != u32::MAX {
                continue;
            }
            let id = level.vertex.len() as u32;
            level.vertex.push(v as u32);
            level.owner[v] = id;
            let mut list = vec![v as u32];
            let mut k = 0;
            while k < list.len() {
                for &j in &net.next[list[k] as usize] {
                    let q = j as usize;
                    if level.owner[q] == u32::MAX && net.wall[q] == net.wall[v] && net.mesh.at[q].distance(net.mesh.at[v]) < radius / 6.0 {
                        level.owner[q] = id;
                        list.push(j);
                    }
                }
                k += 1;
            }
            level.share.push(list.iter().map(|&i| net.share[i as usize]).sum());
        }
        level.next = vec![Vec::new(); level.vertex.len()];
        for v in 0..n {
            let a = level.owner[v];
            for &j in &net.next[v] {
                let b = level.owner[j as usize];
                if a != b {
                    level.next[a as usize].push(b);
                }
            }
        }
        for list in &mut level.next {
            list.sort_unstable();
            list.dedup();
        }
        level.wall = level.vertex.iter().map(|&v| net.wall[v as usize]).collect();
        let count = level.vertex.len();
        // Curvature at each point. The kept points can step over a narrow fold, so every mesh
        // vertex has its say.
        let bend = |a: DVec3, b: DVec3, far: f64| {
            let turn = a.angle_between(b);
            if turn > 0.01 { [turn / far.max(1e-4), turn] } else { [0.0; 2] }
        };
        let sharper = |a: [f64; 2], b: [f64; 2]| if b[0] > a[0] { b } else { a };
        let mut curve: Vec<[f64; 2]> = (0..count as u32).map(|i| {
            let (at, face) = (level.at(net, i), level.face(net, i));
            level.next[i as usize].iter().map(|&j| bend(face, level.face(net, j), at.distance(level.at(net, j)))).fold([0.0; 2], sharper)
        }).collect();
        for v in 0..n {
            let c = &mut curve[level.owner[v] as usize];
            for &j in &net.next[v] {
                *c = sharper(*c, bend(net.face[v], net.face[j as usize], net.mesh.at[v].distance(net.mesh.at[j as usize])));
            }
        }
        // A drawn form is tighter than two bands, or curved more than what is around it, or is
        // a kink of 4.5 degrees that the mesh spreads over an edge.
        let tight: Vec<bool> = each(count, |i| {
            let [k, turn] = curve[i];
            if k * radius > 0.5 || turn > 0.08 && k > 6.0 {
                return true;
            }
            if k * radius < 0.08 {
                return false;
            }
            let mut near: Vec<f64> = level.around(net, i as u32).into_iter().map(|j| curve[j as usize][0]).collect();
            near.sort_by(f64::total_cmp);
            let excess = k - near.get(near.len() / 4).copied().unwrap_or(0.0);
            excess > 0.7 && excess * radius > 0.08
        });
        // The strongest bend each way, hollow above zero.
        let ways: Vec<(f64, f64)> = each(count, |i| {
            level.next[i].iter().map(|&j| {
                let d = level.at(net, j) - level.at(net, i as u32);
                (level.face(net, j) - level.face(net, i as u32)).dot(d) / d.length_squared().max(1e-9)
            }).fold((0.0f64, 0.0f64), |a, w| (a.0.min(w), a.1.max(w)))
        });
        let strong = |(low, high): (f64, f64)| if high > -low { high } else { low };
        // As for soft folds, a short one on its own is an error and stays in.
        let mut done = vec![false; count];
        for start in 0..count {
            if done[start] || !tight[start] {
                continue;
            }
            done[start] = true;
            let mut spot = vec![start as u32];
            let (mut k, mut drawn) = (0, false);
            while k < spot.len() {
                let i = spot[k];
                drawn |= net.wall[level.vertex[i as usize] as usize];
                for &j in &level.next[i as usize] {
                    if tight[j as usize] && !std::mem::replace(&mut done[j as usize], true) {
                        spot.push(j);
                    }
                }
                k += 1;
            }
            let frame = Frame::of(spot.iter().map(|&i| level.at(net, i)));
            let long = (frame.high - frame.low).length();
            // A drawn form keeps its bend from one point to the next, as the hollow and the round
            // side of an arch flare each do. A broad field that does not is noise.
            let (mut both, mut same, mut all) = (0, 0.0, 1e-12);
            for &i in &spot {
                let (low, high) = ways[i as usize];
                both += usize::from(low * radius < -0.06 && high * radius > 0.06);
                for &j in level.next[i as usize].iter().filter(|&&j| tight[j as usize]) {
                    let pair = strong(ways[i as usize]) * strong(ways[j as usize]);
                    same += pair;
                    all += pair.abs();
                }
            }
            let wide = spot.iter().map(|&i| level.share[i as usize]).sum::<f64>() / long.max(1e-6);
            let noise = wide > 0.7 * radius && (both * 2 > spot.len() || same < 0.6 * all);
            if (drawn || long >= FEATURE_LENGTH.max(radius)) && !noise {
                spot.iter().for_each(|&i| level.wall[i as usize] = true);
            }
        }
        level
    }

    fn all(net: &Net) -> Vec<Level> {
        let mut out: Vec<Level> = Vec::new();
        for r in RADII {
            let mut level = Level::new(net, r);
            level.drawn = level.wall.clone();
            // A form drawn at a fine scale is no surface to judge at a coarse one.
            if let Some(fine) = out.last() {
                for (wall, &v) in level.wall.iter_mut().zip(&level.vertex) {
                    *wall |= fine.wall[fine.owner[v as usize] as usize];
                }
            }
            // A form is flat where it turns from hollow to round. That strip belongs to it.
            for _ in 0..2 {
                let shut: Vec<bool> = each(level.wall.len(), |i| {
                    let p = level.at(net, i as u32);
                    let sides: Vec<DVec3> = level.next[i].iter().filter(|&&j| level.wall[j as usize])
                        .map(|&j| (level.at(net, j) - p).normalize_or_zero()).collect();
                    level.wall[i] || sides.iter().any(|a| sides.iter().any(|b| a.dot(*b) < -0.7))
                });
                level.wall = shut;
            }
            out.push(level);
        }
        // Nor is it seen whole at half its size.
        for k in (1..out.len()).rev() {
            let (fine, coarse) = out.split_at_mut(k);
            let fine = &mut fine[k - 1];
            for (wall, &v) in fine.wall.iter_mut().zip(&fine.vertex) {
                *wall |= coarse[0].drawn[coarse[0].owner[v as usize] as usize];
            }
        }
        out
    }

    fn at(&self, net: &Net, i: u32) -> DVec3 {
        net.mesh.at[self.vertex[i as usize] as usize]
    }

    fn face(&self, net: &Net, i: u32) -> DVec3 {
        net.face[self.vertex[i as usize] as usize]
    }

    fn shade(&self, net: &Net, i: u32) -> DVec3 {
        net.shade[self.vertex[i as usize] as usize]
    }

    /// The smooth normal beside a fold belongs half to the other side.
    fn leans(&self, i: u32) -> bool {
        self.wall[i as usize] || self.next[i as usize].iter().any(|&j| self.wall[j as usize])
    }

    /// Points within the radius, reached over the mesh without crossing a fold.
    fn around(&self, net: &Net, v: u32) -> Vec<u32> {
        let (p, n) = (self.at(net, v), self.face(net, v));
        let mut seen = std::collections::HashSet::from([v]);
        let mut list = vec![v];
        let mut k = 0;
        while k < list.len() {
            let i = list[k];
            k += 1;
            if k > 1 && self.wall[i as usize] {
                continue;
            }
            for &j in &self.next[i as usize] {
                if self.at(net, j).distance(p) < self.radius && self.face(net, j).dot(n) > 0.3 && seen.insert(j) {
                    list.push(j);
                }
            }
        }
        list.remove(0);
        list.sort_unstable();
        list
    }

    /// Height error in metres and shading error in radians at one point.
    fn error(&self, net: &Net, v: u32) -> (Option<f64>, Option<f64>) {
        self.error_at(net, v, self.vertex[v as usize] as usize)
    }

    /// The same at any vertex that point `v` stands for.
    fn error_at(&self, net: &Net, v: u32, vertex: usize) -> (Option<f64>, Option<f64>) {
        let near = self.around(net, v);
        // A narrow strip between folds is part of the feature, not a panel to fit.
        let reached: f64 = near.iter().filter(|&&i| !self.wall[i as usize]).map(|&i| self.share[i as usize]).sum();
        if near.len() < 16 || reached < 0.35 * std::f64::consts::PI * self.radius.powi(2) {
            return (None, None);
        }
        let (radius, face) = (self.radius, net.face[vertex]);
        let up = (near.iter().map(|&i| self.face(net, i) * self.share[i as usize]).sum::<DVec3>() + face * self.share[v as usize])
            .normalize_or(face);
        let x = up.any_orthonormal_vector();
        let y = up.cross(x);
        let p = net.mesh.at[vertex];
        let mean = near.iter().map(|&i| self.share[i as usize]).sum::<f64>() / near.len() as f64;
        let sample = |i: &u32| {
            let d = self.at(net, *i) - p;
            Sample { at: DVec2::new(d.dot(x), d.dot(y)) / radius, weight: (self.share[*i as usize] / mean).clamp(0.1, 4.0) }
        };
        let samples: Vec<_> = near.iter().map(sample).collect();
        let heights: Vec<_> = near.iter().map(|&i| [(self.at(net, i) - p).dot(up)]).collect();
        // Two neighbours that both miss by this much cannot make a slope worth a warning.
        let limit = 0.5 * SLOPE_DEG[0].to_radians().tan() * radius / 6.0;
        let height = predict(&samples, &heights, [0.0], limit * 0.2, limit).map(|h| -h[0] * face.dot(up));
        let clear: Vec<u32> = near.iter().copied().filter(|&i| !self.leans(i) && self.shade(net, i).dot(up) > 0.3).collect();
        let lean = |n: DVec3| {
            let z = n.dot(up).max(0.05);
            [-n.dot(x) / z, -n.dot(y) / z]
        };
        let samples: Vec<_> = clear.iter().map(sample).collect();
        let leans: Vec<_> = clear.iter().map(|&i| lean(self.shade(net, i))).collect();
        let limit = SLOPE_DEG[0].to_radians();
        let turn = (!self.leans(v) && net.shade[vertex].dot(up) > 0.3)
            .then(|| predict(&samples, &leans, lean(net.shade[vertex]), limit * 0.2, limit))
            .flatten()
            .map(|[a, b]| (up - x * a - y * b).angle_between(net.shade[vertex]));
        (height, turn)
    }

    /// A second look at a spot: one patch, one order lower and a quarter wider (`wide`) or of
    /// the first look's order and size, without folds
    /// and without dropping far points, through mesh vertices that the first look did not use where there are enough of them.
    /// Returns the size at `top` (metres, or radians for shading) and the slope at `steep`.
    fn second(&self, net: &Net, shading: bool, wide: bool, top: usize, steep: usize) -> Option<[f64; 2]> {
        let reach = if wide { 1.25 * self.radius } else { self.radius };
        let p = net.mesh.at[top];
        let shut = |v: usize| self.wall[self.owner[v] as usize] || net.wall[v];
        let mut seen = std::collections::HashSet::from([top as u32]);
        let mut all = vec![top as u32];
        let mut k = 0;
        while k < all.len() {
            for &j in &net.next[all[k] as usize] {
                let v = j as usize;
                if !shut(v) && net.mesh.at[v].distance(p) < reach && net.face[v].dot(net.face[top]) > 0.3 && seen.insert(j) {
                    all.push(j);
                }
            }
            k += 1;
        }
        all.sort_unstable();
        let fresh: Vec<u32> = all.iter().copied().filter(|&v| self.vertex[self.owner[v as usize] as usize] != v).collect();
        let used = if fresh.len() >= 60 { &fresh } else { &all };
        let used: Vec<usize> = used.iter().step_by(used.len() / 500 + 1).map(|&v| v as usize).filter(|&v| v != top).collect();
        let degree = if self.around(net, self.owner[top]).len() >= 40 { 3 } else { 2 } + usize::from(!wide);
        let m = (degree + 1) * (degree + 2) / 2;
        if used.len() < m + 6 {
            return None;
        }
        let up = used.iter().map(|&v| net.face[v] * net.share[v]).sum::<DVec3>().normalize_or(net.face[top]);
        let x = up.any_orthonormal_vector();
        let y = up.cross(x);
        let row = |v: usize| {
            let d = net.mesh.at[v] - p;
            basis(DVec2::new(d.dot(x), d.dot(y)) / reach, degree)
        };
        let rows: Vec<Row> = used.iter().map(|&v| row(v)).collect();
        let mean = used.iter().map(|&v| net.share[v]).sum::<f64>() / used.len() as f64;
        let w: Vec<f64> = used.iter().map(|&v| (net.share[v] / mean).clamp(0.1, 4.0)).collect();
        if shading {
            let lean = |v: usize| {
                let n = net.shade[v];
                let z = n.dot(up).max(0.05);
                [-n.dot(x) / z, -n.dot(y) / z]
            };
            let values: Vec<_> = used.iter().map(|&v| lean(v)).collect();
            let (c, var) = settle(&rows, &values, &w, m, &row(top), SLOPE_DEG[0].to_radians() * 0.2, 9)?;
            let turn = (up - x * c[0] - y * c[1]).angle_between(net.shade[top]);
            return (var < 0.6).then_some([turn, turn]);
        }
        let height = |v: usize| (net.mesh.at[v] - p).dot(up);
        let values: Vec<_> = used.iter().map(|&v| [height(v)]).collect();
        let floor = 0.1 * SLOPE_DEG[0].to_radians().tan() * self.radius / 6.0;
        let off = |v: usize| settle(&rows, &values, &w, m, &row(v), floor, 9).filter(|f| f.1 < 0.6).map(|f| height(v) - f.0[0]);
        let size = off(top)?;
        let mut slope = 0.0f64;
        if let Some(a) = off(steep) {
            for j in self.around(net, self.owner[steep]) {
                let v = self.vertex[j as usize] as usize;
                let far = net.mesh.at[v].distance(net.mesh.at[steep]);
                // The steepest pair of a wave is within half the band.
                if far < 0.5 * self.radius && let Some(b) = off(v) {
                    slope = slope.max(((a - b).abs() / far.max(SLOPE_BASE)).atan());
                }
            }
        }
        Some([size * net.face[top].dot(up).signum(), slope])
    }

    /// The errors of every point, with the slope between neighbouring height errors.
    fn marks(&self, net: &Net) -> [Vec<Option<Mark>>; 2] {
        let n = self.vertex.len();
        let errors = each(n, |i| {
            let i = i as u32;
            if self.wall[i as usize] || !net.outer[self.vertex[i as usize] as usize] { (None, None) } else { self.error(net, i) }
        });
        let ripple = each(n, |i| {
            let height = errors[i].0?;
            let p = self.at(net, i as u32);
            let slope = self
                .around(net, i as u32)
                .into_iter()
                .filter_map(|j| errors[j as usize].0.map(|g| (height - g).abs() / p.distance(self.at(net, j)).max(SLOPE_BASE)))
                .fold(0.0, f64::max);
            Some(Mark { height, slope: slope.atan().to_degrees() })
        });
        let shading = errors.iter().map(|e| e.1.map(|t| Mark { height: 0.0, slope: t.to_degrees() })).collect();
        [ripple, shading]
    }
}

/// The measured error at one point of a level.
#[derive(Clone, Copy, Default)]
struct Mark {
    height: f64,
    slope: f64,
}

/// Runs `f` over 0..n on all cores and keeps the order.
fn each<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let cores = std::thread::available_parallelism().map_or(4, |c| c.get());
    let step = n.div_ceil(cores * 4).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, Vec<R>)> = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..cores).map(|_| s.spawn(|| {
            let mut out = Vec::new();
            loop {
                let a = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                if a >= n {
                    return out;
                }
                out.push((a, (a..(a + step).min(n)).map(&f).collect()));
            }
        })).collect();
        jobs.into_iter().flat_map(|j| j.join().expect("panel measurement")).collect()
    });
    parts.sort_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

pub fn measure(surfaces: &[Surface]) -> Report {
    let mut groups: BTreeMap<(usize, (String, bool)), Vec<&Surface>> = BTreeMap::new();
    for s in surfaces {
        if let Some(role) = skin(&s.material) {
            groups.entry((s.node_index, role)).or_default().push(s);
        }
    }
    let views = Views::new(surfaces);
    let car = Frame::of(surfaces.iter().flat_map(|s| s.positions.iter().copied()));
    let mut report = Report::default();
    for ((node_index, (material, main)), parts) in groups {
        measure_net(&Net::build(&parts, &views), &car, &parts[0].node, node_index, &material, main, &mut report);
    }
    let kind = |f: &Finding| if f.kind >= Kind::Crease { f.amplitude_mm / LINE_MM[1] } else { f.slope_deg / SLOPE_DEG[1] };
    let skin = |f: &Finding| report.panels[f.panel].skin;
    let mut findings = std::mem::take(&mut report.findings);
    findings.sort_by(|a, b| skin(b).cmp(&skin(a)).then(b.verdict.cmp(&a.verdict)).then(kind(b).total_cmp(&kind(a))));
    report.findings = findings;
    report
}

fn measure_net(net: &Net, car: &Frame, node: &str, node_index: usize, material: &str, main: bool, report: &mut Report) {
    let least = if main { 0.0 } else { TRIM_AREA };
    let n = net.mesh.at.len();
    let levels = Level::all(net);
    let marks: Vec<[Vec<Option<Mark>>; 2]> = levels.iter().map(|l| l.marks(net)).collect();
    let judged = |v: usize| levels.iter().zip(&marks).any(|(l, m)| m[0][l.owner[v] as usize].is_some());

    // Panels, largest first.
    let mut faces: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (t, &p) in net.panel.iter().enumerate() {
        if net.mesh.tris[t].iter().any(|&v| net.outer[v as usize]) {
            faces.entry(p).or_default().push(t);
        }
    }
    let area = |tris: &[usize]| tris.iter().map(|&t| net.mesh.area[t]).sum::<f64>();
    let mut faces: Vec<(u32, Vec<usize>)> = faces.into_iter().collect();
    // A corner that peeps out does not make an inner panel outer.
    let seen = |tris: &[usize]| tris.iter().filter(|&&t| net.mesh.tris[t].iter().filter(|&&v| net.outer[v as usize]).count() >= 2).copied().collect::<Vec<_>>();
    faces.retain(|f| area(&f.1) >= least && area(&seen(&f.1)) >= 0.3 * area(&f.1));
    faces.sort_by(|a, b| area(&b.1).total_cmp(&area(&a.1)).then(a.0.cmp(&b.0)));
    let first = report.panels.len();
    let mut slot: HashMap<u32, usize> = HashMap::new();
    let mut frames = Vec::new();
    for (index, (id, tris)) in faces.iter().enumerate() {
        let frame = Frame::of(tris.iter().flat_map(|&t| net.mesh.tris[t]).map(|v| net.mesh.at[v as usize]));
        let own: Vec<usize> = (0..n).filter(|&v| net.home[v] == *id && net.outer[v]).collect();
        let sum = |f: &dyn Fn(usize) -> bool| own.iter().filter(|&&v| f(v)).map(|&v| net.share[v]).sum::<f64>();
        let whole = sum(&|_| true).max(1e-12);
        let mut primitives: Vec<usize> = tris.iter().map(|&t| net.mesh.prim[t]).collect();
        primitives.sort_unstable();
        primitives.dedup();
        let mean = tris.iter().map(|&t| net.mesh.normal[t] * net.mesh.area[t]).sum::<DVec3>().normalize_or_zero();
        let mid = (frame.low + frame.high) * 0.5;
        let big = (frame.high - frame.low).max_element() > 0.6 * (car.high - car.low).max_element();
        let place = tidy(node).unwrap_or_else(|| if big { "body".into() } else { car.region(mid, mean) });
        slot.insert(*id, first + index);
        let judged = sum(&|v| judged(v)) / whole;
        let on_feature = sum(&|v| net.wall[v]) / whole;
        // The longest wave a triangle can hide, away from drawn features.
        let mut waves: Vec<(f64, f64)> = tris.iter().filter_map(|&t| {
            let v = net.mesh.tris[t];
            let p = v.map(|i| net.mesh.at[i as usize]);
            let long = p[0].distance(p[1]).max(p[1].distance(p[2])).max(p[2].distance(p[0]));
            (!v.iter().all(|&i| net.wall[i as usize])).then_some((long * WAVE_PER_EDGE, net.mesh.area[t]))
        }).collect();
        waves.sort_by(|a, b| a.0.total_cmp(&b.0));
        let open: f64 = waves.iter().map(|w| w.1).sum();
        let mut sofar = 0.0;
        let wave = waves.iter().find(|w| {
            sofar += w.1;
            sofar >= 0.5 * open
        }).map_or(0.0, |w| w.0);
        let resolved = if open > 0.0 { waves.iter().filter(|w| w.0 <= MUST_SHOW).map(|w| w.1).sum::<f64>() / open } else { 0.0 };
        let mut edges: Vec<f64> = tris.iter().flat_map(|&t| {
            let v = net.mesh.tris[t].map(|i| i as usize);
            [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])]
        }).filter(|&(a, b)| !net.wall[a] && !net.wall[b]).map(|(a, b)| net.mesh.at[a].distance(net.mesh.at[b])).collect();
        edges.sort_by(f64::total_cmp);
        let verdict = if open > 0.0 && resolved < 0.8 {
            Verdict::TooCoarse
        } else if judged < 0.5 * (1.0 - on_feature) || judged == 0.0 {
            Verdict::NotJudged
        } else {
            Verdict::Pass
        };
        let worst = |which: usize, value: &dyn Fn(&Mark) -> f64| {
            levels.iter().zip(&marks).map(|(l, m)| {
                spread(l.vertex.iter().zip(&m[which]).filter(|(v, _)| net.home[**v as usize] == *id).filter_map(|(_, m)| m.as_ref().map(value)).collect())
            }).fold(Spread::default(), |a, b| Spread { p95: a.p95.max(b.p95), max: a.max.max(b.max) })
        };
        let open = sum(&|_| true).max(1e-12);
        let open = own.iter().map(|&v| net.share[v] * net.open[v]).sum::<f64>() / open;
        report.panels.push(Panel {
            skin: (main || area(tris) >= SKIN_AREA) && open >= 0.5,
            node: node.to_owned(),
            node_index,
            primitives,
            material: material.to_owned(),
            index,
            place,
            area_m2: area(tris),
            judged,
            on_feature,
            edge_mm: edges.get(edges.len() / 2).copied().unwrap_or(0.0) * 1e3,
            shortest_wave_mm: wave * 1e3,
            resolved,
            amplitude_mm: worst(0, &|m| m.height.abs() * 1e3),
            slope_deg: worst(0, &|m| m.slope),
            shading_deg: worst(1, &|m| m.slope),
            line_mm: Spread::default(),
            verdict,
        });
        frames.push((frame, big));
    }
    let place = |panel: usize, p: DVec3, normal: DVec3| {
        let (frame, big) = &frames[panel - first];
        if *big && tidy(node).is_none() {
            car.region(p, normal)
        } else {
            format!("{}, {}", report.panels[panel].place, frame.within(p))
        }
    };

    // Neighbouring bad points are one finding. Several bands can see the same spot: the
    // tallest account of it stays and keeps the steepest slope.
    let mut found = Vec::new();
    for (which, kind) in [(0, Kind::Ripple), (1, Kind::Shading)] {
        let mut spots: Vec<(Finding, u32, Vec<u32>)> = Vec::new();
        for (level, marks) in levels.iter().zip(&marks) {
            let marks = &marks[which];
            let bad = |i: u32| marks[i as usize].filter(|m| m.slope >= SLOPE_DEG[0]);
            let size = |i: u32| marks[i as usize].map_or(0.0, |m| if which == 0 { m.height.abs() } else { m.slope });
            let home = |i: u32| net.home[level.vertex[i as usize] as usize];
            let mut done = vec![false; marks.len()];
            for start in 0..marks.len() as u32 {
                if done[start as usize] || bad(start).is_none() {
                    continue;
                }
                done[start as usize] = true;
                let mut spot = vec![start];
                let mut k = 0;
                while k < spot.len() {
                    for &j in &level.next[spot[k] as usize] {
                        if !done[j as usize] && bad(j).is_some() && home(j) == home(start) {
                            done[j as usize] = true;
                            spot.push(j);
                        }
                    }
                    k += 1;
                }
                let peak = spot.iter().copied().max_by(|&a, &b| size(a).total_cmp(&size(b)).then(b.cmp(&a))).unwrap_or(start);
                let slope = spot.iter().filter_map(|&i| bad(i)).map(|m| m.slope).fold(0.0, f64::max);
                let (Some(mark), Some(&panel)) = (bad(peak), slot.get(&home(start))) else { continue };
                let mut inside = vec![false; marks.len()];
                spot.iter().for_each(|&i| inside[i as usize] = true);
                // The kept points can straddle the top. Look at the vertices between them.
                let mut top = (size(peak), level.vertex[peak as usize] as usize);
                let between: Vec<usize> = (0..n)
                    .filter(|&v| inside[level.owner[v] as usize] && net.mesh.at[v].distance(level.at(net, peak)) < level.radius / 2.0)
                    .collect();
                let stride = between.len() / 400 + 1;
                let between: Vec<usize> = between.into_iter().step_by(stride).collect();
                let sizes = each(between.len(), |i| {
                    let e = level.error_at(net, level.owner[between[i]], between[i]);
                    let same = |h: f64| if h * mark.height > 0.0 { h.abs() } else { 0.0 };
                    if which == 0 { e.0.map_or(0.0, same) } else { e.1.map_or(0.0, f64::to_degrees) }
                });
                for (&v, &size) in between.iter().zip(&sizes) {
                    if size > top.0 {
                        top = (size, v);
                    }
                }
                // Half of a round wave's width stands above half its height.
                let half: f64 = between.iter().zip(&sizes).filter(|(_, s)| **s >= 0.5 * top.0).map(|(&v, _)| net.share[v] * stride as f64).sum();
                let long = (4.0 * (half / std::f64::consts::PI).sqrt()).clamp(0.01, 1.5 * level.radius);
                let slope = if which == 0 { slope } else { slope.max(top.0) };
                let height = top.0 * f64::from(which == 0);
                let at = net.mesh.at[top.1];
                let mut verdict = grade(slope, SLOPE_DEG);
                let mut second = None;
                if verdict == Verdict::Fail {
                    let steep = spot.iter().copied().max_by(|&a, &b| {
                        let slope = |i: u32| bad(i).map_or(0.0, |m| m.slope);
                        slope(a).total_cmp(&slope(b)).then(b.cmp(&a))
                    }).unwrap_or(peak);
                    let agree = |look: &Option<[f64; 2]>| look.is_some_and(|[size, tilt]| {
                        near(slope, tilt.to_degrees()) && (which == 1 || size * mark.height > 0.0 && near(top.0, size.abs()))
                    });
                    // Both must agree. The one that does not is reported.
                    let looks = [true, false].map(|wide| level.second(net, which == 1, wide, top.1, level.vertex[steep as usize] as usize));
                    let look = looks.iter().find(|l| !agree(l)).unwrap_or(&looks[0]);
                    let agree = agree(look);
                    second = look.map(|[size, tilt]| [if which == 0 { size.abs() * 1e3 } else { 0.0 }, tilt.to_degrees()]);
                    if !agree {
                        verdict = Verdict::ByEye;
                    }
                }
                let finding = Finding {
                    kind,
                    verdict,
                    second,
                    panel,
                    place: place(panel, at, net.face[top.1]),
                    position: at,
                    amplitude_mm: height * 1e3,
                    slope_deg: slope,
                    wavelength_mm: long * 1e3,
                    band_mm: [report.panels[panel].shortest_wave_mm.max(1e3 * level.radius / 3.0).min(1.5e3 * level.radius), 1.5e3 * level.radius],
                    power: 4.0 * std::f64::consts::PI.powi(2) * height / (long * long),
                    vertices: 0,
                };
                let vertices = (0..n as u32).filter(|&v| inside[level.owner[v as usize] as usize]).collect();
                spots.push((finding, level.vertex[peak as usize], vertices));
            }
        }
        spots.sort_by(|a, b| {
            let size = |f: &Finding| if which == 0 { f.amplitude_mm } else { f.slope_deg };
            size(&b.0).total_cmp(&size(&a.0)).then(a.1.cmp(&b.1))
        });
        let mut owner = vec![usize::MAX; n];
        for (mut finding, peak, vertices) in spots {
            let mut id = owner[peak as usize];
            if id == usize::MAX {
                id = found.len();
                finding.vertices = vertices.len();
                found.push(finding);
            } else {
                // The worse account speaks for the spot, with its own numbers.
                let first: &mut Finding = &mut found[id];
                if finding.verdict > first.verdict {
                    finding.vertices = first.vertices;
                    *first = finding;
                } else if finding.verdict == first.verdict && first.verdict == Verdict::Fail {
                    // Both are confirmed, so the steeper slope is too.
                    first.slope_deg = first.slope_deg.max(finding.slope_deg);
                }
            }
            for v in vertices {
                let o = &mut owner[v as usize];
                *o = (*o).min(id);
            }
        }
    }
    let mut lines: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (kind, chain) in chains(net) {
        for run in wander(net, &chain, kind) {
            let Some(&panel) = slot.get(&net.home[chain[run.peak] as usize]) else { continue };
            lines.entry(panel).or_default().push(run.miss * 1e3);
            let mut verdict = grade(run.miss * 1e3, LINE_MM);
            if verdict == Verdict::Fail && !run.second.is_some_and(|s| near(s, run.miss)) {
                verdict = Verdict::ByEye;
            }
            if verdict == Verdict::Pass {
                continue;
            }
            let v = chain[run.peak] as usize;
            found.push(Finding {
                kind,
                verdict,
                panel,
                place: place(panel, net.mesh.at[v], net.face[v]),
                position: net.mesh.at[v],
                amplitude_mm: run.miss * 1e3,
                slope_deg: 0.0,
                wavelength_mm: run.long * 1e3,
                band_mm: [10.0, 2000.0 * LINE_HALF[1]],
                power: 0.0,
                vertices: run.count,
                second: run.second.map(|s| [s * 1e3, 0.0]),
            });
        }
    }
    for (panel, v) in lines {
        report.panels[panel].line_mm = spread(v);
    }
    for f in &found {
        let v = &mut report.panels[f.panel].verdict;
        *v = (*v).max(f.verdict);
    }
    report.findings.extend(found);
}

/// Creases and open edges as strings of vertices.
fn chains(net: &Net) -> Vec<(Kind, Vec<u32>)> {
    let mut out = Vec::new();
    for (kind, crease) in [(Kind::Crease, true), (Kind::Edge, false)] {
        let mut next: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for f in net.folds.iter().filter(|f| f.crease == crease && f.ends.iter().all(|&v| net.outer[v as usize])) {
            next.entry(f.ends[0]).or_default().push(f.ends[1]);
            next.entry(f.ends[1]).or_default().push(f.ends[0]);
        }
        let at = |v: u32| net.mesh.at[v as usize];
        // Forks and drawn corners end a line.
        let ends = |v: u32| {
            let e = &next[&v];
            e.len() != 2 || (at(e[0]) - at(v)).angle_between(at(v) - at(e[1])) > 35f64.to_radians()
        };
        let mut used = std::collections::HashSet::new();
        let starts: Vec<u32> = next.keys().copied().filter(|&v| ends(v)).chain(next.keys().copied()).collect();
        for a in starts {
            for &b in &next[&a] {
                if !used.insert([a.min(b), a.max(b)]) {
                    continue;
                }
                let mut chain = vec![a, b];
                loop {
                    let v = chain[chain.len() - 1];
                    if ends(v) {
                        break;
                    }
                    let c = if next[&v][0] == chain[chain.len() - 2] { next[&v][1] } else { next[&v][0] };
                    if !used.insert([v.min(c), v.max(c)]) {
                        break;
                    }
                    chain.push(c);
                }
                if chain.len() >= 8 {
                    out.push((kind, chain));
                }
            }
        }
    }
    out
}

struct Run {
    peak: usize,
    miss: f64,
    long: f64,
    count: usize,
    second: Option<f64>,
}

/// How often a line changes its turning, not counting turns under a quarter of the largest.
fn legs(lean: &[f64]) -> usize {
    let (low, high) = lean.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |r, &l| (r.0.min(l), r.1.max(l)));
    let least = 0.25 * (high - low);
    let (mut count, mut up, mut down, mut way) = (0, lean[0], lean[0], 0);
    for &l in lean {
        (up, down) = (up.max(l), down.min(l));
        if way != 1 && l - down > least {
            (count, way, up) = (count + 1, 1, l);
        } else if way != -1 && up - l > least {
            (count, way, down) = (count + 1, -1, l);
        }
    }
    count
}

/// Worst sideways miss of each stretch, judged or not.
fn wander(net: &Net, chain: &[u32], kind: Kind) -> Vec<Run> {
    let at: Vec<DVec3> = chain.iter().map(|&v| net.mesh.at[v as usize]).collect();
    let mut along = vec![0.0; at.len()];
    for i in 1..at.len() {
        along[i] = along[i - 1] + at[i].distance(at[i - 1]);
    }
    let look = |i: usize, half: f64, m: usize| -> Option<f64> {
        let near: Vec<usize> = (0..at.len()).filter(|&j| j != i && (along[j] - along[i]).abs() <= half).collect();
        let (&a, &b) = (near.first()?, near.last()?);
        // Both sides, or the end of the line is a guess.
        if near.len() < 7 || along[i] - along[a] < 0.5 * half || along[b] - along[i] < 0.5 * half {
            return None;
        }
        let rows: Vec<Row> = near.iter().map(|&j| {
            let s = (along[j] - along[i]) / half;
            let mut r = [0.0; TERMS];
            (r[0], r[1], r[2], r[3]) = (1.0, s, s * s, s * s * s);
            r
        }).collect();
        let y: Vec<[f64; 3]> = near.iter().map(|&j| (at[j] - at[i]).to_array()).collect();
        let w: Vec<f64> = near.iter().map(|&j| {
            let (p, q) = (j.saturating_sub(1), (j + 1).min(at.len() - 1));
            (along[q] - along[p]).clamp(0.001, 0.03) / 0.01
        }).collect();
        let mut origin = [0.0; TERMS];
        origin[0] = 1.0;
        let (c, _) = solve(&rows, &y, &w, m, &origin)?;
        let way = |s: f64| DVec3::from_array(std::array::from_fn(|t| c[t][1] + 2.0 * s * c[t][2] + 3.0 * s * s * c[t][3])).normalize_or_zero();
        // A drawn corner is not an error.
        if way(-1.0).angle_between(way(1.0)) > 25f64.to_radians() {
            return None;
        }
        let (p, _) = robust(&rows, &y, &w, m, &origin, 5e-5)?;
        // Across a wide gap the neighbours only guess where the line should run.
        if solve(&rows, &y, &vec![1.0; near.len()], m, &origin)?.1 > 0.6 {
            return None;
        }
        let mut miss = DVec3::from_array(p).reject_from(way(0.0));
        // An edge may follow a crease in its panel. What leaves the surface is ripple.
        if kind == Kind::Edge {
            miss = miss.reject_from(net.face[chain[i] as usize]);
        }
        // A line that keeps turning one way is a drawn curve, however fast it turns. One that
        // wanders off by the miss must turn away and back again.
        let side = miss.normalize_or_zero();
        let lean: Vec<f64> = (a..b).map(|j| (at[j + 1] - at[j]).dot(side) / (along[j + 1] - along[j]).max(1e-6)).collect();
        let turns = lean.windows(2).map(|l| (l[1] - l[0]).abs()).sum::<f64>();
        let kept = (lean[lean.len() - 1] - lean[0]).abs();
        // Turns of `BEND_DEG` off the smooth line are drawn corners of a lamp or trim outline.
        let off = lean.iter().enumerate().map(|(k, l)| {
            let s = 0.5 * (along[a + k] + along[a + k + 1]) - along[i];
            l - way(s / half).dot(side)
        });
        let (low, high) = off.fold((f64::INFINITY, f64::NEG_INFINITY), |r, l| (r.0.min(l), r.1.max(l)));
        // A line that wanders off and returns turns three times. A drawn S turns twice.
        let drawn = legs(&lean) < 3 || turns - kept < 2.0 * miss.length() / half || high - low > BEND_DEG.to_radians().tan();
        Some(if drawn { 0.0 } else { miss.length() })
    };
    let best: Vec<(f64, f64)> = (0..at.len()).map(|i| {
        LINE_HALF.iter().filter_map(|&half| Some((look(i, half, 4)?, half))).fold((-1.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    }).collect();
    let miss: Vec<f64> = best.iter().map(|b| b.0).collect();
    let mut out: Vec<Run> = Vec::new();
    let mut from = 0;
    let bad = |m: f64| m * 1e3 >= LINE_MM[0];
    let mut last = f64::NEG_INFINITY;
    for i in 0..at.len() {
        if miss[i] < 0.0 {
            continue;
        }
        match out.last_mut() {
            Some(r) if bad(miss[i]) && bad(r.miss) && along[i] - last < 0.1 => {
                r.count += 1;
                r.long = (along[i] - along[from]).max(0.01);
                if miss[i] > r.miss {
                    (r.miss, r.peak) = (miss[i], i);
                }
            }
            _ => {
                from = i;
                out.push(Run { peak: i, miss: miss[i], long: 0.02, count: 1, second: None });
            }
        }
        if bad(miss[i]) {
            last = along[i];
        }
    }
    // The second look at a line: a parabola over a stretch a quarter shorter.
    for r in &mut out {
        if r.miss * 1e3 >= LINE_MM[1] {
            r.second = look(r.peak, 0.75 * best[r.peak].1, 3);
        }
    }
    out
}

// ---- report ----

fn round(v: f64) -> f64 {
    (v * 1e4).round() / 1e4 + 0.0
}

impl Report {
    /// The verdict on the painted skin and the glass.
    pub fn verdict(&self) -> Verdict {
        self.group(true)
    }

    /// The verdict on small trim and parts behind others.
    pub fn others(&self) -> Verdict {
        self.group(false)
    }

    /// True when no panel fails and the skin could be judged. A coarse panel that also warns
    /// is still coarse.
    pub fn clean(&self) -> bool {
        matches!(self.verdict(), Verdict::Pass | Verdict::Warn | Verdict::ByEye)
            && self.others() != Verdict::Fail
            && !self.panels.iter().any(|p| p.skin && p.area_m2 >= SKIN_AREA && p.shortest_wave_mm > 0.0 && p.resolved < 0.8)
    }

    fn group(&self, skin: bool) -> Verdict {
        // A small part that cannot be judged is listed but does not speak for the car.
        self.panels
            .iter()
            .filter(|p| p.skin == skin)
            .filter(|p| p.verdict >= Verdict::Warn || p.area_m2 >= 0.05)
            .map(|p| p.verdict)
            .max()
            .unwrap_or(Verdict::NotJudged)
    }

    fn name(&self, panel: usize) -> String {
        let p = &self.panels[panel];
        format!("{}/{}/{}", p.node, p.material, p.index)
    }

    pub fn json(&self) -> Value {
        let group = |skin: bool| if skin { "skin" } else { "other" };
        let two = |s: Spread| json!({"p95": round(s.p95), "max": round(s.max)});
        json!({
            "version": 2,
            "verdict": self.verdict().name(),
            "other_verdict": self.others().name(),
            "limits": {
                "must_show_mm": MUST_SHOW * 1e3, "slope_warn_fail_deg": SLOPE_DEG, "line_warn_fail_mm": LINE_MM,
                "basis": "derived from what a mirror reflection shows, not a published car limit",
            },
            "panels": self.panels.iter().enumerate().map(|(i, p)| json!({
                "panel": self.name(i), "node": p.node, "node_index": p.node_index, "primitives": p.primitives,
                "material": p.material, "index": p.index, "place": p.place, "group": group(p.skin), "verdict": p.verdict.name(),
                "area_m2": round(p.area_m2), "judged": round(p.judged), "on_feature": round(p.on_feature),
                "edge_mm": round(p.edge_mm), "shortest_wave_mm": round(p.shortest_wave_mm), "resolved": round(p.resolved),
                "amplitude_mm": two(p.amplitude_mm), "slope_deg": two(p.slope_deg),
                "shading_deg": two(p.shading_deg), "line_mm": two(p.line_mm),
            })).collect::<Vec<_>>(),
            "findings": self.findings.iter().map(|f| json!({
                "kind": f.kind.name(), "verdict": f.verdict.name(), "panel": self.name(f.panel), "place": f.place,
                "group": group(self.panels[f.panel].skin), "second_look": f.second.map(|s| json!({"amplitude_mm": round(s[0]), "slope_deg": round(s[1])})),
                "position_m": f.position.to_array().map(round), "amplitude_mm": round(f.amplitude_mm),
                "slope_deg": round(f.slope_deg), "wavelength_mm": round(f.wavelength_mm),
                "band_mm": f.band_mm.map(round), "power_per_m": round(f.power), "vertices": f.vertices,
            })).collect::<Vec<_>>(),
        })
    }

    /// A short list for a person: the worst `most` findings of the skin, then a few others.
    pub fn text(&self, most: usize) -> String {
        let mut out = String::new();
        for (skin, title, most) in [(true, "Panel shape", most), (false, "Small trim and parts behind others", most / 3)] {
            let panels: Vec<&Panel> = self.panels.iter().filter(|p| p.skin == skin).collect();
            if panels.is_empty() && !skin {
                continue;
            }
            let count = |v: Verdict| panels.iter().filter(|p| p.verdict == v).count();
            out += &format!(
                "{title}: {} ({} fail, {} check by eye, {} warn, {} too coarse, {} not judged, {} pass)\n",
                self.group(skin).name(), count(Verdict::Fail), count(Verdict::ByEye), count(Verdict::Warn),
                count(Verdict::TooCoarse), count(Verdict::NotJudged), count(Verdict::Pass),
            );
            let list: Vec<&Finding> = self.findings.iter().filter(|f| self.panels[f.panel].skin == skin).collect();
            for f in list.iter().take(most) {
                let size = |mm: f64, deg: f64| match f.kind {
                    Kind::Ripple => format!("{mm:.2} mm, {deg:.2} deg"),
                    Kind::Shading => format!("{deg:.2} deg"),
                    _ => format!("{mm:.2} mm sideways"),
                };
                let mut line = size(f.amplitude_mm, f.slope_deg);
                if f.verdict == Verdict::ByEye {
                    line += &f.second.map_or(" (no second look)".into(), |s| format!(" (second look {})", size(s[0], s[1])));
                }
                if f.kind <= Kind::Shading {
                    line += &format!(" over about {:.0} mm", f.wavelength_mm);
                }
                let [x, y, z] = f.position.to_array();
                out += &format!("  {} {}: {} [{}] {line} at ({x:.3}, {y:.3}, {z:.3})\n", f.verdict.name(), f.kind.name(), f.place, self.name(f.panel));
            }
            if list.len() > most {
                out += &format!("  and {} more\n", list.len() - most);
            }
            let (all, judged) = panels.iter().fold((1e-12, 0.0), |s, p| (s.0 + p.area_m2, s.1 + p.area_m2 * p.judged));
            out += &format!("  judged {:.0} % of its area; the rest is on drawn forms, too narrow or too coarse to tell\n", 100.0 * judged / all);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A door-sized panel. `shape` gives the height over (length, height), `dense` the grid step.
    fn sheet(step: f64, shape: impl Fn(f64, f64) -> f64) -> Surface {
        let (nx, ny) = ((0.9 / step).round() as usize, (0.6 / step).round() as usize);
        let mut s = Surface { node: "Door_FL".into(), material: "VehiclePaint".into(), ..Default::default() };
        for j in 0..=ny {
            for i in 0..=nx {
                // Uneven spacing, as real meshes have.
                let wide = |k: usize, n: usize| {
                    let t = k as f64 / n as f64;
                    t + 0.04 * (t * std::f64::consts::TAU).sin()
                };
                let (z, y) = (wide(i, nx) * 0.9, wide(j, ny) * 0.6);
                let e = 1e-5;
                let n = DVec3::new(1.0, -(shape(z, y + e) - shape(z, y - e)) / (2.0 * e), -(shape(z + e, y) - shape(z - e, y)) / (2.0 * e));
                s.positions.push(DVec3::new(shape(z, y), y, z));
                s.normals.push(n.normalize());
            }
        }
        let w = nx as u32 + 1;
        for j in 0..ny as u32 {
            for i in 0..nx as u32 {
                let a = j * w + i;
                let quad = [a, a + 1, a + w + 1, a + w];
                s.triangles.push([quad[0], quad[2], quad[1]]);
                s.triangles.push([quad[0], quad[3], quad[2]]);
            }
        }
        s
    }

    /// A strongly curved door skin whose curvature changes over its height.
    fn door(z: f64, y: f64) -> f64 {
        0.9 - 0.12 * (z - 0.45).powi(2) - 0.35 * (y - 0.35).powi(2) - 0.5 * (y - 0.3).powi(3)
    }

    /// 8 mm radius body line that also bows.
    fn crease(z: f64, y: f64) -> f64 {
        let d = y - 0.3 - 0.1 * (z - 0.45).powi(2);
        -0.12 * (d * d + 0.000_9f64.powi(2) * 4.0).sqrt()
    }

    fn bump(z: f64, y: f64, at: [f64; 2], height: f64, wide: f64) -> f64 {
        let r = (z - at[0]).hypot(y - at[1]) / wide;
        if r < 0.5 { height * (std::f64::consts::PI * r).cos().powi(2) } else { 0.0 }
    }

    fn moved(mut s: Surface, m: DMat3) -> Surface {
        for v in s.positions.iter_mut().chain(&mut s.normals) {
            *v = m * *v;
        }
        if m.determinant() < 0.0 {
            for t in &mut s.triangles {
                t.swap(1, 2);
            }
        }
        s
    }

    fn check(s: Surface) -> Report {
        measure(&[s])
    }

    const AT: [f64; 2] = [0.62, 0.42];

    fn dented(z: f64, y: f64) -> f64 {
        door(z, y) + crease(z, y) + bump(z, y, AT, 0.0005, 0.06)
    }

    #[test]
    fn clean_curved_panel_passes() {
        for step in [0.008, 0.015] {
            let r = check(sheet(step, door));
            assert_eq!(r.verdict(), Verdict::Pass, "{}", r.text(5));
            assert!(r.panels[0].judged > 0.8, "{}", r.panels[0].judged);
        }
    }

    #[test]
    fn clean_crease_and_arch_flare_pass() {
        let creased = |z, y| door(z, y) + crease(z, y);
        // A flare that rises 12 mm over 50 mm around a 0.35 m wheel opening.
        let flare = |z: f64, y: f64| {
            let r = (z - 0.45f64).hypot(y + 0.05) - 0.36;
            door(z, y) + 0.012 / (1.0 + (r / 0.02).exp())
        };
        for step in [0.008, 0.012] {
            let r = check(sheet(step, creased));
            assert_eq!(r.verdict(), Verdict::Pass, "crease {}", r.text(5));
            let r = check(sheet(step, flare));
            assert_eq!(r.verdict(), Verdict::Pass, "flare {}", r.text(5));
        }
    }

    #[test]
    fn planted_bump_is_named_and_placed() {
        for step in [0.007, 0.01, 0.014] {
            let r = check(sheet(step, dented));
            assert_eq!(r.verdict(), Verdict::Fail, "step {step}");
            let f = r.findings.iter().find(|f| f.kind == Kind::Ripple).expect("a ripple");
            let truth = DVec3::new(dented(AT[0], AT[1]), AT[1], AT[0]);
            assert!(f.position.distance(truth) < 0.015, "step {step}: {f:?}");
            assert!((f.amplitude_mm - 0.5).abs() < 0.15, "step {step}: {f:?}");
            // The steepest slope of the planted wave is pi W / L, 1.5 degrees.
            assert!((0.8..1.8).contains(&f.slope_deg), "step {step}: {f:?}");
            assert!((35.0..95.0).contains(&f.wavelength_mm), "step {step}: {f:?}");
            assert_eq!(f.place, "left front door, upper front");
            // Nothing is reported away from it.
            assert!(r.findings.iter().all(|f| f.position.distance(truth) < 0.05), "{}", r.text(9));
        }
    }

    #[test]
    fn a_broad_dent_and_a_lumpy_skin_are_not_taken_for_drawn_forms() {
        for step in [0.008, 0.012] {
            let r = check(sheet(step, |z, y| door(z, y) - bump(z, y, [0.5, 0.3], 0.002, 0.2)));
            assert_eq!(r.verdict(), Verdict::Fail, "dent {}", r.text(5));
            assert!((r.findings[0].position.z - 0.5).hypot(r.findings[0].position.y - 0.3) < 0.06, "dent {}", r.text(5));
            // Waves of 90 to 160 mm in several directions, as on a generated body.
            let lumps = |z: f64, y: f64| {
                [(61.0, 23.0, 0.4), (-35.0, 47.0, 1.9), (12.0, -58.0, 4.0), (44.0, 9.0, 2.6)]
                    .iter().map(|(a, b, c)| 0.000_3 * (a * z + b * y + c).sin()).sum::<f64>()
            };
            let r = check(sheet(step, |z, y| door(z, y) + lumps(z, y)));
            assert_eq!(r.verdict(), Verdict::Fail, "lumps {}", r.text(5));
            assert!(r.panels[0].judged > 0.5, "lumps {}", r.text(5));
        }
    }

    #[test]
    fn turning_and_mirroring_keep_the_verdict() {
        let turns = [
            DMat3::from_rotation_y(0.7),
            DMat3::from_rotation_y(2.1) * DMat3::from_rotation_z(0.4),
            DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0)),
        ];
        let plain = check(sheet(0.01, dented));
        for m in turns {
            assert_eq!(check(moved(sheet(0.01, door), m)).verdict(), Verdict::Pass);
            let r = check(moved(sheet(0.01, dented), m));
            assert_eq!(r.verdict(), Verdict::Fail);
            assert!(r.findings[0].position.distance(m * plain.findings[0].position) < 1e-6);
            assert!((r.findings[0].amplitude_mm - plain.findings[0].amplitude_mm).abs() < 0.05);
        }
    }

    #[test]
    fn washboard_is_not_taken_for_body_lines() {
        let r = check(sheet(0.01, |z, y| door(z, y) + 0.000_2 * (z / 0.05 * std::f64::consts::TAU).sin()));
        assert_eq!(r.verdict(), Verdict::Fail, "{}", r.text(5));
    }

    #[test]
    fn wrong_normals_on_a_clean_surface_are_shading_ripple() {
        let mut s = sheet(0.01, door);
        for (p, n) in s.positions.iter().zip(&mut s.normals) {
            let b = bump(p.z, p.y, AT, 1.0, 0.06);
            *n = (*n + DVec3::Y * 0.03 * b).normalize();
        }
        let r = check(s);
        assert_eq!(r.verdict(), Verdict::Fail);
        assert!(r.findings.iter().all(|f| f.kind == Kind::Shading), "{}", r.text(5));
        assert!((r.findings[0].slope_deg - 1.7).abs() < 0.5, "{}", r.text(3));
    }

    /// Two flat faces that meet at 40 degrees along y = 0.3 + path(z).
    fn folded(path: impl Fn(f64) -> f64) -> Surface {
        let mut s = Surface { node: "Hood".into(), material: "VehiclePaint".into(), ..Default::default() };
        let n = 90;
        for i in 0..=n {
            let z = 0.9 * i as f64 / n as f64;
            let line = 0.3 + path(z);
            for (k, t) in [0.0, 0.5, 1.0, 0.5, 0.0].into_iter().enumerate() {
                let y = if k < 3 { line * t } else { line + (0.6 - line) * (1.0 - t) };
                s.positions.push(DVec3::new(1.0 - 0.364 * (y - line).abs(), y, z));
                s.normals.push(DVec3::X);
            }
        }
        for i in 0..n as u32 {
            for k in 0..4 {
                let a = i * 5 + k;
                s.triangles.push([a, a + 1, a + 6]);
                s.triangles.push([a, a + 6, a + 5]);
            }
        }
        s
    }

    #[test]
    fn planted_wavy_line_is_caught_and_a_bowed_one_is_not() {
        let lines = |s| {
            let mut r = check(s);
            r.findings.retain(|f| f.kind == Kind::Crease);
            r
        };
        let r = lines(folded(|z| 0.05 * (z - 0.45).powi(2)));
        assert!(r.findings.is_empty(), "{}", r.text(5));
        let r = lines(folded(|z| bump(z, 0.0, [0.6, 0.0], 0.002, 0.08)));
        let f = r.findings.first().expect("a wandering crease");
        assert!((f.position.z - 0.6).abs() < 0.015 && (f.amplitude_mm - 2.0).abs() < 0.5, "{f:?}");
        assert_eq!(f.verdict, Verdict::Fail);
    }

    #[test]
    fn a_drawn_bend_and_a_gap_in_a_line_are_not_wandering() {
        // A line that turns 20 degrees within 60 mm and runs straight on both sides.
        let mut s = folded(|z| 0.088 * ((z - 0.45) + ((z - 0.45f64).powi(2) + 0.0004).sqrt()));
        let lines = |s: &Surface| {
            let mut r = check(s.clone());
            r.findings.retain(|f| f.kind == Kind::Crease);
            r
        };
        let r = lines(&s);
        assert!(r.findings.is_empty(), "{}", r.text(5));
        // A few vertices beside a 150 mm gap, each 0.2 mm off, say nothing about the gap.
        s = folded(|z| 0.000_2 * (z * 700.0).sin());
        let keep = |v: u32| !matches!(v / 5, 40..=47 | 49..=56);
        let near = |v: u32| if v / 5 < 48 { v / 5 * 5 } else { v };
        s.triangles.retain(|t| t.iter().all(|&v| keep(v)) || t.iter().all(|&v| near(v) == v && keep(v)));
        let row = |i: u32| (0..4u32).map(move |k| (i * 5 + k, i * 5 + k + 1));
        for (a, b) in [(39u32, 48u32), (48, 57)] {
            for ((p, q), (r, t)) in row(a).zip(row(b)) {
                s.triangles.push([p, q, t]);
                s.triangles.push([p, t, r]);
            }
        }
        let r = lines(&s);
        assert!(r.findings.is_empty(), "{}", r.text(5));
    }

    #[test]
    fn a_drawn_s_bend_is_not_wandering() {
        let lines = |s| {
            let mut r = check(s);
            r.findings.retain(|f| f.kind == Kind::Crease);
            r
        };
        // The line steps over by `step` within about four times `soft`, straight on both sides.
        for (step, soft) in [(0.006, 0.012), (0.01, 0.02), (0.015, 0.03), (0.004, 0.02)] {
            let r = lines(folded(|z| step * ((z - 0.45) / soft).tanh()));
            assert!(r.findings.is_empty(), "{step} {soft} {}", r.text(5));
        }
        // The same S with a wave planted beside it.
        let r = lines(folded(|z| 0.01 * ((z - 0.3) / 0.02).tanh() + bump(z, 0.0, [0.65, 0.0], 0.002, 0.08)));
        assert_eq!(r.findings.first().map(|f| f.verdict), Some(Verdict::Fail), "{}", r.text(5));
        assert!((r.findings[0].position.z - 0.65).abs() < 0.015, "{}", r.text(5));
    }

    #[test]
    fn a_fail_needs_a_second_look_that_agrees() {
        assert!(near(1.0, 0.5) && near(0.5, 1.0) && !near(1.0, 0.49) && !near(0.8, 0.0));
        let r = check(sheet(0.01, dented));
        for f in r.findings.iter().filter(|f| f.verdict == Verdict::Fail) {
            let [mm, deg] = f.second.expect("a second look");
            assert!(near(f.amplitude_mm, mm) && deg > 0.25, "{f:?}");
        }
    }

    #[test]
    fn trim_and_inner_parts_do_not_speak_for_the_skin() {
        let mut trim = sheet(0.01, |z, y| dented(z, y) - 0.4);
        (trim.material, trim.node_index) = ("VehicleTrimBlack".into(), 1);
        // A strip of 0.04 m2 round the dent.
        let at = trim.positions.clone();
        trim.triangles.retain(|t| t.iter().all(|&i| {
            let p = at[i as usize];
            (p.z - AT[0]).abs() < 0.101 && (p.y - AT[1]).abs() < 0.101
        }));
        for p in &mut trim.positions {
            p.z += 2.0;
        }
        // A painted wall behind a window is seen past its sides.
        let mut wall = sheet(0.01, dented);
        wall.node_index = 2;
        wall.positions.iter_mut().for_each(|p| *p += DVec3::new(-0.2, 0.0, 4.0));
        let mut pane = sheet(0.01, door);
        (pane.material, pane.node_index) = ("VehicleGlass".into(), 3);
        pane.positions.iter_mut().for_each(|p| p.z += 4.0);
        let r = measure(&[sheet(0.01, door), trim, wall, pane]);
        assert_ne!(r.verdict(), Verdict::Fail, "{}", r.text(9));
        assert_eq!(r.others(), Verdict::Fail, "{}", r.text(9));
        assert!(!r.clean());
        assert!(r.panels.iter().filter(|p| p.node_index == 1 || p.node_index == 2).all(|p| !p.skin));
        assert!([0, 3].iter().all(|&n| r.panels.iter().any(|p| p.node_index == n && p.skin)));
        assert!(r.panels.iter().any(|p| p.node_index == 2), "the wall is listed");
    }

    #[test]
    fn a_large_open_panel_is_skin_whatever_covers_it() {
        let mut wood = sheet(0.01, dented);
        wood.material = "VehicleWood".into();
        let r = check(wood);
        assert!(r.panels[0].skin, "{:?}", r.panels[0]);
        assert_eq!(r.verdict(), Verdict::Fail, "{}", r.text(9));
    }

    #[test]
    fn a_mesh_that_can_hide_a_bump_is_too_coarse_not_clean() {
        // The bump sits between the vertices of a 75 mm grid.
        let r = check(sheet(0.075, |z, y| door(z, y) + bump(z, y, [0.5, 0.33], 0.0005, 0.06)));
        assert_eq!((r.verdict(), r.panels[0].verdict), (Verdict::TooCoarse, Verdict::TooCoarse));
        assert!((150.0..300.0).contains(&r.panels[0].shortest_wave_mm), "{:?}", r.panels[0]);
        let fine = check(sheet(0.01, door));
        assert!(fine.panels[0].shortest_wave_mm < 40.0 && fine.panels[0].resolved > 0.99);
    }

    #[test]
    fn tilt_fails_a_panel_without_height() {
        // 0.02 mm high and 5 mm long: pi W / L is 0.72 degrees.
        let low = |z: f64, y: f64| {
            let near = bump(z, y, [0.09, 0.09], 1.0, 0.12);
            0.000_01 * near * (z / 0.005 * std::f64::consts::TAU).sin()
        };
        let mut s = sheet(0.01, door);
        // A small dense piece, so that the ripple is really in the mesh.
        for (p, n) in s.positions.iter_mut().zip(&mut s.normals) {
            (p.y, p.z) = (p.y * 0.2, p.z * 0.2);
            let (y, z, e) = (p.y, p.z, 1e-6);
            let shape = |z: f64, y: f64| door(z + 0.3, y + 0.3) + low(z, y);
            p.x = shape(z, y);
            *n = DVec3::new(1.0, (shape(z, y - e) - shape(z, y + e)) / (2.0 * e), (shape(z - e, y) - shape(z + e, y)) / (2.0 * e)).normalize();
        }
        let r = check(s);
        assert_eq!(r.verdict(), Verdict::Fail, "{}", r.text(3));
        assert!(r.panels[0].amplitude_mm.max < 0.04, "{:?}", r.panels[0]);
    }

    #[test]
    fn split_vertices_and_holes_do_not_make_findings() {
        let mut s = sheet(0.01, door);
        // Every triangle gets its own vertices, as after an unwrap, and a handle opening is cut.
        let (p, n) = (s.positions.clone(), s.normals.clone());
        let tris: Vec<_> = s.triangles.drain(..).filter(|t| {
            let c = t.iter().map(|&i| p[i as usize]).sum::<DVec3>() / 3.0;
            (c.z - 0.2).abs() > 0.06 || (c.y - 0.4).abs() > 0.02
        }).collect();
        (s.positions, s.normals) = (Vec::new(), Vec::new());
        for t in tris {
            let k = s.positions.len() as u32;
            for i in t {
                s.positions.push(p[i as usize]);
                s.normals.push(n[i as usize]);
            }
            s.triangles.push([k, k + 1, k + 2]);
        }
        let r = check(s);
        assert_eq!(r.panels.len(), 1);
        assert!(!r.findings.iter().any(|f| matches!(f.kind, Kind::Ripple | Kind::Shading)), "{}", r.text(5));
    }

    #[test]
    fn tiny_and_hidden_parts_are_listed_or_left_out_not_judged() {
        let mut chip = sheet(0.3, door);
        chip.node = "Chip".into();
        chip.node_index = 1;
        let r = measure(&[chip]);
        assert_eq!((r.panels[0].verdict, r.panels[0].judged), (Verdict::TooCoarse, 0.0));
        // The same dent on a skin behind another one is not outer.
        let mut hidden = sheet(0.01, |z, y| dented(z, y) - 0.05);
        hidden.node_index = 2;
        let cover = sheet(0.01, |z, y| door(z, y) + crease(z, y));
        let mut r = measure(&[cover, hidden]);
        r.findings.retain(|f| (f.position.y - AT[1]).abs() < 0.03 && (f.position.z - AT[0]).abs() < 0.03);
        assert!(r.findings.is_empty(), "{}", r.text(5));
    }
}
