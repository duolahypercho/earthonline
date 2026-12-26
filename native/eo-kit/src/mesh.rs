//! Parts to triangles (the emitters of src/world/buildings/authored/kit/build.js):
//! boxes as six quads, profiles as swept quads plus earcut end caps, plates
//! and prisms likewise, every vertex clamped to the footprint's plan bounds
//! plus the part's projection allowance (`makeClamp`). Flat normals per face.
//! UVs are not emitted: the renderer projects the kit maps in world space.
//!
//! The relief's parts (`relief.rs`, `--kit-relief`) carry three meta keys no
//! other part sets, so without them every emitter is as before: `faces` (a
//! box's faces as a bit mask, `relief::F_*`), `bevel` (a profile's segments
//! whose ends take the normals of the faces beside them: a rounded arris) and
//! `shade: "smooth"` (a profile's or prism's sides shaded as a cylinder).

use crate::elevation::{Part, Plan, Shape};
use crate::frame::{DEFAULT_PROJECTION_ALLOWANCE, FITTING_PROJECTION_ALLOWANCE, Frame, point_in_polygon};
use std::sync::atomic::{AtomicBool, Ordering};

static EDGE_BEVEL: AtomicBool = AtomicBool::new(false);

/// (`--edge-bevel` / `--no-edge-bevel`) Emit true architectural micro-bevels with
/// face-weighted normals on qualifying procedural building boxes (off by default).
pub fn set_edge_bevel(on: bool) {
    EDGE_BEVEL.store(on, Ordering::Relaxed);
}

/// Whether geometric micro-bevels are enabled for procedural kit boxes.
pub fn edge_bevel_enabled() -> bool {
    EDGE_BEVEL.load(Ordering::Relaxed) && !crate::pcg::package::active()
}

/// Cache key suffix contributed to `eo_kit::rules_cache_tag()`.
pub fn edge_bevel_cache_tag() -> &'static str {
    match (edge_bevel_enabled(), crate::free_edges::enabled()) {
        (true, false) => "edge-bevel-v2",
        (true, true) => "edge-bevel-v2-free-v1",
        _ => "",
    }
}

/// Triangles of one material: positions, normals, indices local to `positions`.
#[derive(Clone, Debug, Default)]
pub struct Sink {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl Sink {
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }

    /// A triangle with a normal per vertex (for chamfered box corners).
    fn tri_n(&mut self, p: [[f64; 3]; 3], n: [[f64; 3]; 3]) {
        let base = self.positions.len() as u32;
        for (q, m) in p.into_iter().zip(n) {
            self.positions.push(q);
            self.normals.push([m[0] as f32, m[1] as f32, m[2] as f32]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    /// A quad with a normal per vertex (the relief's bevelled and smooth sides).
    fn quad_n(&mut self, p: [[f64; 3]; 4], n: [[f64; 3]; 4]) {
        let base = self.positions.len() as u32;
        for (q, m) in p.into_iter().zip(n) {
            self.positions.push(q);
            self.normals.push([m[0] as f32, m[1] as f32, m[2] as f32]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn quad(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], n: [f64; 3]) {
        let base = self.positions.len() as u32;
        let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
        for p in [a, b, c, d] {
            self.positions.push(p);
            self.normals.push(nf);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// A planar polygon, triangulated on `plan2d` (or on its own first two
    /// non-degenerate axes); `reverse` flips the winding.
    fn polygon(&mut self, points: &[[f64; 3]], n: [f64; 3], reverse: bool, plan2d: &[[f64; 2]]) {
        if points.len() < 3 {
            return;
        }
        let mut tri: Vec<u32> = vec![];
        let mut ear = earcut::Earcut::<f64>::new();
        ear.earcut(plan2d.iter().copied(), &[] as &[u32], &mut tri);
        let base = self.positions.len() as u32;
        let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
        for p in points {
            self.positions.push(*p);
            self.normals.push(nf);
        }
        for t in tri.chunks_exact(3) {
            if reverse {
                self.indices.extend_from_slice(&[base + t[0], base + t[2], base + t[1]]);
            } else {
                self.indices.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }
    }
}

/// The vertex clamp of `makeClamp(plan, frame)`.
pub struct Clamp<'a> {
    frame: &'a Frame,
    y_min: f64,
    base_y: f64,
    roof_top: f64,
    plant_allowance: f64,
    pub clamped: usize,
}

impl<'a> Clamp<'a> {
    pub fn new(plan: &Plan, frame: &'a Frame) -> Self {
        Self {
            frame,
            y_min: plan.base_y - 0.12,
            base_y: plan.base_y,
            roof_top: plan.envelope.roof_top,
            plant_allowance: plan.envelope.roof_plant_allowance,
            clamped: 0,
        }
    }

    fn allowance(&self, part: &Part) -> f64 {
        // (a part that names how far it stands out of the footprint: a garage apron's driveway)
        if let Some(a) = part.meta.get("projection").and_then(|v| v.as_f64()).filter(|a| a.is_finite() && *a > 0.0) {
            return a;
        }
        if part.fitting {
            return FITTING_PROJECTION_ALLOWANCE;
        }
        if let Some(e) = part.edge.and_then(|e| self.frame.edges.get(e)) {
            return e.allowance;
        }
        if self.frame.allowance.is_finite() { self.frame.allowance } else { DEFAULT_PROJECTION_ALLOWANCE }
    }

    pub fn apply(&mut self, part: &Part, p: [f64; 3]) -> [f64; 3] {
        let allowance = self.allowance(part);
        let roof = part.meta_flag("roof");
        let y_max = self.base_y + self.roof_top + if roof { self.plant_allowance } else { 0.02 };
        let b = &self.frame.plan_bounds;
        let local = self.frame.to_plan(p[0], p[2]);
        let (mut x, mut z, mut y) = (local.x, local.z, p[1]);
        let mut clamped = false;
        let (min_x, max_x, min_z, max_z) = (b.min_x - allowance, b.max_x + allowance, b.min_z - allowance, b.max_z + allowance);
        let over = (min_x - x).max(x - max_x).max(min_z - z).max(z - max_z).max(0.0);
        if over > 1e-6 {
            clamped = true;
            x = x.clamp(min_x, max_x);
            z = z.clamp(min_z, max_z);
        }
        let floor = if part.meta_flag("belowFloor") { part.y0 } else { self.y_min };
        if y < floor {
            y = floor;
            clamped = true;
        }
        if y > y_max {
            y = y_max;
            clamped = true;
        }
        if clamped {
            self.clamped += 1;
            let w = self.frame.to_world(x, z);
            return [w.x, y, w.z];
        }
        p
    }
}

/// Emit one part into `sink` (the JS emitters' faces, in their order).
pub fn emit_part(sink: &mut Sink, part: &Part, clamp: &mut Clamp) {
    emit_part_among(sink, part, clamp, None);
}

/// `emit_part` with the parts drawn round it (`--bevel-free-edges`): a box's edge that one of them
/// touches is not bevelled. None: every edge is, as before.
pub fn emit_part_among(sink: &mut Sink, part: &Part, clamp: &mut Clamp, others: Option<&crate::free_edges::Neighbours>) {
    match &part.shape {
        Shape::Box => emit_box(sink, part, clamp, others),
        Shape::Profile(p) => emit_profile(sink, part, p, clamp),
        Shape::Plate(p) => emit_plate(sink, part, p, clamp),
        Shape::Prism(_) => emit_prism(sink, part, clamp),
    }
}

fn basis_point(part: &Part, s: f64, y: f64, w: f64) -> [f64; 3] {
    let (x, z) = part.basis.at(s, w);
    [x, y, z]
}

fn emit_box(sink: &mut Sink, part: &Part, clamp: &mut Clamp, others: Option<&crate::free_edges::Neighbours>) {
    let [ux, uz] = part.basis.u;
    let [nx, nz] = part.basis.n;
    let (s0, s1, y0, y1, w0, w1) = (part.s0, part.s1, part.y0, part.y1, part.w0, part.w1);
    let mask = box_faces(part);
    if edge_bevel_enabled() {
        let ds = (s1 - s0).abs();
        let dy = (y1 - y0).abs();
        let dw = (w1 - w0).abs();
        let min_dim = ds.min(dy).min(dw);
        // Chamfer major structural/masonry architectural boxes (>= 22 cm thick, >= 80 cm long)
        // while keeping thin mullions, window frames, railings, awnings, and glass sheets untouched
        // so kit triangle budgets stay compact and every near building stays resident.
        let max_dim = ds.max(dy).max(dw);
        let skip_thin_part = part.slot.contains("glass")
            || part.kind.contains("glass")
            || part.kind.contains("mullion")
            || part.kind.contains("rail")
            || part.kind.contains("frame")
            || part.kind.contains("bar")
            || part.kind.contains("sign")
            || part.kind.contains("awning")
            || part.kind.contains("door")
            || part.kind.contains("window")
            || part.kind.contains("balust");
        let rh = ux * nz - uz * nx >= 0.0;
        let bevelled = rh && min_dim >= 0.22 && max_dim >= 0.80 && !skip_thin_part;
        let edges = if let (true, Some(o)) = (bevelled, others) { o.free(part) } else { crate::free_edges::ALL };
        let b = (min_dim * 0.08).clamp(0.018, 0.036);
        if bevelled && others.is_some() && edges != 0 && (edges != crate::free_edges::ALL || mask != 63) {
            crate::free_edges::emit_box(
                sink,
                part.basis.u,
                part.basis.n,
                (s0, s1),
                (y0, y1),
                (w0, w1),
                mask,
                edges,
                b,
                |s, y, w| clamp.apply(part, basis_point(part, s, y, w)),
            );
            return;
        }
        if bevelled && edges != 0 {
            emit_box_beveled_geom(
                sink,
                part.basis.u,
                part.basis.n,
                (s0, s1),
                (y0, y1),
                (w0, w1),
                mask,
                b,
                |s, y, w| clamp.apply(part, basis_point(part, s, y, w)),
            );
            return;
        }
    }
    let mut p = |s, y, w| clamp.apply(part, basis_point(part, s, y, w));
    let q = [
        ([p(s0, y0, w1), p(s1, y0, w1), p(s1, y1, w1), p(s0, y1, w1)], [nx, 0.0, nz]),
        ([p(s1, y0, w0), p(s0, y0, w0), p(s0, y1, w0), p(s1, y1, w0)], [-nx, 0.0, -nz]),
        ([p(s1, y0, w1), p(s1, y0, w0), p(s1, y1, w0), p(s1, y1, w1)], [ux, 0.0, uz]),
        ([p(s0, y0, w0), p(s0, y0, w1), p(s0, y1, w1), p(s0, y1, w0)], [-ux, 0.0, -uz]),
        ([p(s0, y1, w1), p(s1, y1, w1), p(s1, y1, w0), p(s0, y1, w0)], [0.0, 1.0, 0.0]),
        ([p(s0, y0, w0), p(s1, y0, w0), p(s1, y0, w1), p(s0, y0, w1)], [0.0, -1.0, 0.0]),
    ];
    for (k, ([a, b, c, d], n)) in q.into_iter().enumerate() {
        if mask & (1 << k) != 0 {
            sink.quad(a, b, c, d, n);
        }
    }
}

/// Emit a chamfered architectural box with flat face-weighted main faces and
/// smooth normal-interpolated 45-degree bevel strips along every exposed edge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_box_beveled_geom(
    sink: &mut Sink,
    u_ax: [f64; 2],
    n_ax: [f64; 2],
    s_rng: (f64, f64),
    y_rng: (f64, f64),
    w_rng: (f64, f64),
    mask: u32,
    b: f64,
    mut p: impl FnMut(f64, f64, f64) -> [f64; 3],
) {
    let [ux, uz] = u_ax;
    let [nx, nz] = n_ax;
    let (s0, s1) = if s_rng.0 <= s_rng.1 { s_rng } else { (s_rng.1, s_rng.0) };
    let (y0, y1) = if y_rng.0 <= y_rng.1 { y_rng } else { (y_rng.1, y_rng.0) };
    let (w0, w1) = if w_rng.0 <= w_rng.1 { w_rng } else { (w_rng.1, w_rng.0) };
    let (sa, sb) = (s0 + b, s1 - b);
    let (ya, yb) = (y0 + b, y1 - b);
    let (wa, wb) = (w0 + b, w1 - b);
    if sb <= sa + 1e-5 || yb <= ya + 1e-5 || wb <= wa + 1e-5 {
        return;
    }
    let has = |k: u32| (mask & (1 << k)) != 0;
    let n_fn = [nx, 0.0, nz];
    let n_bn = [-nx, 0.0, -nz];
    let n_pu = [ux, 0.0, uz];
    let n_mu = [-ux, 0.0, -uz];
    let n_up = [0.0, 1.0, 0.0];
    let n_dn = [0.0, -1.0, 0.0];

    // 1. Inset planar faces (100% flat face-weighted normals -> zero pillowing).
    if has(0) { sink.quad(p(sa, ya, w1), p(sb, ya, w1), p(sb, yb, w1), p(sa, yb, w1), n_fn); }
    if has(1) { sink.quad(p(sb, ya, w0), p(sa, ya, w0), p(sa, yb, w0), p(sb, yb, w0), n_bn); }
    if has(2) { sink.quad(p(s1, ya, wb), p(s1, ya, wa), p(s1, yb, wa), p(s1, yb, wb), n_pu); }
    if has(3) { sink.quad(p(s0, ya, wa), p(s0, ya, wb), p(s0, yb, wb), p(s0, yb, wa), n_mu); }
    if has(4) { sink.quad(p(sa, y1, wb), p(sb, y1, wb), p(sb, y1, wa), p(sa, y1, wa), n_up); }
    if has(5) { sink.quad(p(sa, y0, wa), p(sb, y0, wa), p(sb, y0, wb), p(sa, y0, wb), n_dn); }

    // 2. 12 chamfer strips with face-weighted edge normals (only where BOTH meeting faces exist).
    // Vertical corners (4):
    if has(0) && has(2) {
        sink.quad_n([p(sb, ya, w1), p(s1, ya, wb), p(s1, yb, wb), p(sb, yb, w1)], [n_fn, n_pu, n_pu, n_fn]);
    }
    if has(2) && has(1) {
        sink.quad_n([p(s1, ya, wa), p(sb, ya, w0), p(sb, yb, w0), p(s1, yb, wa)], [n_pu, n_bn, n_bn, n_pu]);
    }
    if has(1) && has(3) {
        sink.quad_n([p(sa, ya, w0), p(s0, ya, wa), p(s0, yb, wa), p(sa, yb, w0)], [n_bn, n_mu, n_mu, n_bn]);
    }
    if has(3) && has(0) {
        sink.quad_n([p(s0, ya, wb), p(sa, ya, w1), p(sa, yb, w1), p(s0, yb, wb)], [n_mu, n_fn, n_fn, n_mu]);
    }
    // Top edges (4):
    if has(0) && has(4) {
        sink.quad_n([p(sa, yb, w1), p(sb, yb, w1), p(sb, y1, wb), p(sa, y1, wb)], [n_fn, n_fn, n_up, n_up]);
    }
    if has(1) && has(4) {
        sink.quad_n([p(sb, yb, w0), p(sa, yb, w0), p(sa, y1, wa), p(sb, y1, wa)], [n_bn, n_bn, n_up, n_up]);
    }
    if has(2) && has(4) {
        sink.quad_n([p(s1, yb, wb), p(s1, yb, wa), p(sb, y1, wa), p(sb, y1, wb)], [n_pu, n_pu, n_up, n_up]);
    }
    if has(3) && has(4) {
        sink.quad_n([p(s0, yb, wa), p(s0, yb, wb), p(sa, y1, wb), p(sa, y1, wa)], [n_mu, n_mu, n_up, n_up]);
    }
    // Bottom edges (4):
    if has(0) && has(5) {
        sink.quad_n([p(sa, y0, wb), p(sb, y0, wb), p(sb, ya, w1), p(sa, ya, w1)], [n_dn, n_dn, n_fn, n_fn]);
    }
    if has(1) && has(5) {
        sink.quad_n([p(sb, y0, wa), p(sa, y0, wa), p(sa, ya, w0), p(sb, ya, w0)], [n_dn, n_dn, n_bn, n_bn]);
    }
    if has(2) && has(5) {
        sink.quad_n([p(sb, y0, wb), p(sb, y0, wa), p(s1, ya, wa), p(s1, ya, wb)], [n_dn, n_dn, n_pu, n_pu]);
    }
    if has(3) && has(5) {
        sink.quad_n([p(sa, y0, wa), p(sa, y0, wb), p(s0, ya, wb), p(s0, ya, wa)], [n_dn, n_dn, n_mu, n_mu]);
    }

    // 3. 8 triangular corner chamfers (only where all 3 meeting faces exist).
    if has(0) && has(2) && has(4) { sink.tri_n([p(sb, yb, w1), p(s1, yb, wb), p(sb, y1, wb)], [n_fn, n_pu, n_up]); }
    if has(2) && has(1) && has(4) { sink.tri_n([p(s1, yb, wa), p(sb, yb, w0), p(sb, y1, wa)], [n_pu, n_bn, n_up]); }
    if has(1) && has(3) && has(4) { sink.tri_n([p(sa, yb, w0), p(s0, yb, wa), p(sa, y1, wa)], [n_bn, n_mu, n_up]); }
    if has(3) && has(0) && has(4) { sink.tri_n([p(s0, yb, wb), p(sa, yb, w1), p(sa, y1, wb)], [n_mu, n_fn, n_up]); }
    if has(0) && has(2) && has(5) { sink.tri_n([p(sb, ya, w1), p(sb, y0, wb), p(s1, ya, wb)], [n_fn, n_dn, n_pu]); }
    if has(2) && has(1) && has(5) { sink.tri_n([p(s1, ya, wa), p(sb, y0, wa), p(sb, ya, w0)], [n_pu, n_dn, n_bn]); }
    if has(1) && has(3) && has(5) { sink.tri_n([p(sa, ya, w0), p(sa, y0, wa), p(s0, ya, wa)], [n_bn, n_dn, n_mu]); }
    if has(3) && has(0) && has(5) { sink.tri_n([p(s0, ya, wb), p(sa, y0, wb), p(sa, ya, w1)], [n_mu, n_dn, n_fn]); }
}

/// A relief box's faces (`relief::F_*`: +n, -n, +u, -u, top, bottom); all six for any other part.
fn box_faces(part: &Part) -> u32 {
    match &part.meta {
        crate::js::J::Object(m) => m.get("faces").and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(63),
        _ => 63,
    }
}

/// A relief part's side shading: `smooth` (all), or the profile segments named by `bevel`.
fn shading(part: &Part) -> (bool, Vec<usize>) {
    let crate::js::J::Object(m) = &part.meta else { return (false, vec![]) };
    let smooth = m.get("shade").and_then(|v| v.as_str()) == Some("smooth");
    let bevel = m.get("bevel").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
    (smooth, bevel)
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-12 { v } else { [v[0] / l, v[1] / l, v[2] / l] }
}

fn emit_profile(sink: &mut Sink, part: &Part, profile: &[[f64; 2]], clamp: &mut Clamp) {
    let [ux, uz] = part.basis.u;
    let [nx, nz] = part.basis.n;
    let n = profile.len();
    let mut area = 0.0;
    for i in 0..n {
        let [w0, y0] = profile[i];
        let [w1, y1] = profile[(i + 1) % n];
        area += w0 * y1 - w1 * y0;
    }
    let ccw = area > 0.0;
    let (smooth, bevel) = shading(part);
    // each segment's outward normal (None: degenerate), for the relief's blended normals
    let seg_normal = |i: usize| -> Option<[f64; 3]> {
        let [wa, ya] = profile[i];
        let [wb, yb] = profile[(i + 1) % n];
        let (dw, dy) = (wb - wa, yb - ya);
        let len = dw.hypot(dy);
        if len < 1e-6 {
            return None;
        }
        let (mut pw, mut py) = (dy / len, -dw / len);
        if !ccw {
            pw = -pw;
            py = -py;
        }
        Some([nx * pw, py, nz * pw])
    };
    for i in 0..n {
        let [wa, ya] = profile[i];
        let [wb, yb] = profile[(i + 1) % n];
        let Some(normal) = seg_normal(i) else { continue };
        let a0 = clamp.apply(part, basis_point(part, part.s0, ya, wa));
        let b0 = clamp.apply(part, basis_point(part, part.s1, ya, wa));
        let b1 = clamp.apply(part, basis_point(part, part.s1, yb, wb));
        let a1 = clamp.apply(part, basis_point(part, part.s0, yb, wb));
        if smooth || bevel.contains(&i) {
            let prev = seg_normal((i + n - 1) % n).unwrap_or(normal);
            let next = seg_normal((i + 1) % n).unwrap_or(normal);
            let (ns, ne) = if smooth {
                (norm3([prev[0] + normal[0], prev[1] + normal[1], prev[2] + normal[2]]), norm3([next[0] + normal[0], next[1] + normal[1], next[2] + normal[2]]))
            } else {
                (prev, next)
            };
            if ccw {
                sink.quad_n([a0, b0, b1, a1], [ns, ns, ne, ne]);
            } else {
                sink.quad_n([b0, a0, a1, b1], [ns, ns, ne, ne]);
            }
            continue;
        }
        if ccw {
            sink.quad(a0, b0, b1, a1, normal);
        } else {
            sink.quad(b0, a0, a1, b1, normal);
        }
    }
    let plan: Vec<[f64; 2]> = profile.to_vec();
    let end: Vec<[f64; 3]> = profile.iter().map(|[w, y]| clamp.apply(part, basis_point(part, part.s1, *y, *w))).collect();
    let start: Vec<[f64; 3]> = profile.iter().map(|[w, y]| clamp.apply(part, basis_point(part, part.s0, *y, *w))).collect();
    sink.polygon(&end, [ux, 0.0, uz], true, &plan);
    sink.polygon(&start, [-ux, 0.0, -uz], false, &plan);
}

fn emit_plate(sink: &mut Sink, part: &Part, pts: &[[f64; 2]], clamp: &mut Clamp) {
    let [ux, uz] = part.basis.u;
    let [nx, nz] = part.basis.n;
    let count = pts.len();
    let mut area = 0.0;
    for i in 0..count {
        let [sa, ya] = pts[i];
        let [sb, yb] = pts[(i + 1) % count];
        area += sa * yb - sb * ya;
    }
    let ordered: Vec<[f64; 2]> = if area > 0.0 { pts.to_vec() } else { pts.iter().rev().copied().collect() };
    let front: Vec<[f64; 3]> = ordered.iter().map(|[s, y]| clamp.apply(part, basis_point(part, *s, *y, part.w1))).collect();
    let back: Vec<[f64; 3]> = ordered.iter().map(|[s, y]| clamp.apply(part, basis_point(part, *s, *y, part.w0))).collect();
    sink.polygon(&front, [nx, 0.0, nz], false, &ordered);
    sink.polygon(&back, [-nx, 0.0, -nz], true, &ordered);
    for i in 0..count {
        let [sa, ya] = ordered[i];
        let [sb, yb] = ordered[(i + 1) % count];
        let (ds, dy) = (sb - sa, yb - ya);
        let len = ds.hypot(dy);
        if len < 1e-6 {
            continue;
        }
        let (es, ey) = (dy / len, -ds / len);
        let normal = [ux * es, ey, uz * es];
        let a0 = clamp.apply(part, basis_point(part, sa, ya, part.w0));
        let b0 = clamp.apply(part, basis_point(part, sb, yb, part.w0));
        let b1 = clamp.apply(part, basis_point(part, sb, yb, part.w1));
        let a1 = clamp.apply(part, basis_point(part, sa, ya, part.w1));
        sink.quad(a0, b0, b1, a1, normal);
    }
}

fn emit_prism(sink: &mut Sink, part: &Part, clamp: &mut Clamp) {
    let Shape::Prism(pts) = &part.shape else { return };
    let count = pts.len();
    let taper = prism_meta_f64(part, "taper").filter(|t| t.is_finite() && *t > 0.0 && (*t - 1.0).abs() > 1e-6);
    if part.side_faces && shading(part).0 && count >= 3 {
        emit_prism_smooth(sink, part, pts, clamp, taper);
    } else if part.side_faces {
        for i in 0..count {
            let (a, b) = (pts[i], pts[(i + 1) % count]);
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let len = dx.hypot(dz);
            if len < 1e-6 {
                continue;
            }
            let (mut nx, mut nz) = (-dz / len, dx / len);
            let (mx, mz) = ((a.x + b.x) / 2.0 + nx * 0.05, (a.z + b.z) / 2.0 + nz * 0.05);
            if point_in_polygon(mx, mz, pts) {
                nx = -nx;
                nz = -nz;
            }
            let p00 = clamp.apply(part, [a.x, part.y0, a.z]);
            let p10 = clamp.apply(part, [b.x, part.y0, b.z]);
            let p11 = clamp.apply(part, [b.x, part.y1, b.z]);
            let p01 = clamp.apply(part, [a.x, part.y1, a.z]);
            let e1 = [p10[0] - p00[0], p10[2] - p00[2]];
            let h = part.y1 - part.y0;
            let cross = [-e1[1] * h, e1[0] * h];
            let normal = [nx, 0.0, nz];
            if cross[0] * nx + cross[1] * nz >= 0.0 {
                sink.quad(p00, p10, p11, p01, normal);
            } else {
                sink.quad(p10, p00, p01, p11, normal);
            }
        }
    }
    let plan: Vec<[f64; 2]> = pts.iter().map(|p| [p.x, p.z]).collect();
    if part.top_cap {
        let top_pts: Vec<[f64; 2]> = if let Some(t) = taper {
            let (cx, cz) = prism_center(pts);
            pts.iter().map(|p| [cx + (p.x - cx) * t, cz + (p.z - cz) * t]).collect()
        } else {
            plan.clone()
        };
        if let Some(plane) = part.meta.get("roofPlane").and_then(|p| p.as_array()) {
            let [x, z, c] = [0, 1, 2].map(|i| plane[i].as_f64().unwrap());
            let top: Vec<_> = top_pts.iter().map(|p| clamp.apply(part, [p[0], part.y1 + x*p[0] + z*p[1] + c, p[1]])).collect();
            sink.polygon(&top, norm3([-x, 1.0, -z]), true, &top_pts);
        } else {
            let top: Vec<[f64; 3]> = top_pts.iter().map(|p| clamp.apply(part, [p[0], part.y1, p[1]])).collect();
            sink.polygon(&top, [0.0, 1.0, 0.0], true, &top_pts);
        }
    }
    if part.bottom_cap {
        let bottom: Vec<[f64; 3]> = pts.iter().map(|p| clamp.apply(part, [p.x, part.y0, p.z])).collect();
        sink.polygon(&bottom, [0.0, -1.0, 0.0], false, &plan);
    }
}

fn prism_meta_f64(part: &Part, key: &str) -> Option<f64> {
    match &part.meta {
        crate::js::J::Object(m) => m.get(key).and_then(|v| v.as_f64()),
        _ => None,
    }
}

fn prism_center(pts: &[crate::frame::P2]) -> (f64, f64) {
    let n = pts.len().max(1) as f64;
    let (sx, sz) = pts.iter().fold((0.0, 0.0), |(ax, az), p| (ax + p.x, az + p.z));
    (sx / n, sz / n)
}

/// A relief prism's sides shaded as a cylinder (`shade: "smooth"`): each corner
/// takes the mean of its two faces' outward normals. Optional `taper` scales
/// the top ring toward the centroid (for smooth rolled domes and frustum cones),
/// with optional `ny0`/`ny1` tilting the bottom/top normals continuously.
fn emit_prism_smooth(sink: &mut Sink, part: &Part, pts: &[crate::frame::P2], clamp: &mut Clamp, taper: Option<f64>) {
    let count = pts.len();
    let (cx, cz) = if taper.is_some() { prism_center(pts) } else { (0.0, 0.0) };
    let ny0 = prism_meta_f64(part, "ny0").unwrap_or(0.0).clamp(-0.999, 0.999);
    let ny1 = prism_meta_f64(part, "ny1").unwrap_or(ny0).clamp(-0.999, 0.999);
    let h0 = (1.0 - ny0 * ny0).max(0.0).sqrt();
    let h1 = (1.0 - ny1 * ny1).max(0.0).sqrt();
    let normals: Vec<Option<[f64; 3]>> = (0..count)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % count]);
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let len = dx.hypot(dz);
            if len < 1e-6 {
                return None;
            }
            let (mut nx, mut nz) = (-dz / len, dx / len);
            let (mx, mz) = ((a.x + b.x) / 2.0 + nx * 0.005, (a.z + b.z) / 2.0 + nz * 0.005);
            if point_in_polygon(mx, mz, pts) {
                nx = -nx;
                nz = -nz;
            }
            Some([nx, 0.0, nz])
        })
        .collect();
    for i in 0..count {
        let Some(n) = normals[i] else { continue };
        let prev = normals[(i + count - 1) % count].unwrap_or(n);
        let next = normals[(i + 1) % count].unwrap_or(n);
        let na = norm3([prev[0] + n[0], 0.0, prev[2] + n[2]]);
        let nb = norm3([next[0] + n[0], 0.0, next[2] + n[2]]);
        let na0 = [na[0] * h0, ny0, na[2] * h0];
        let nb0 = [nb[0] * h0, ny0, nb[2] * h0];
        let na1 = [na[0] * h1, ny1, na[2] * h1];
        let nb1 = [nb[0] * h1, ny1, nb[2] * h1];
        let (a, b) = (pts[i], pts[(i + 1) % count]);
        let (atx, atz, btx, btz) = if let Some(t) = taper {
            (cx + (a.x - cx) * t, cz + (a.z - cz) * t, cx + (b.x - cx) * t, cz + (b.z - cz) * t)
        } else {
            (a.x, a.z, b.x, b.z)
        };
        let p00 = clamp.apply(part, [a.x, part.y0, a.z]);
        let p10 = clamp.apply(part, [b.x, part.y0, b.z]);
        let p11 = clamp.apply(part, [btx, part.y1, btz]);
        let p01 = clamp.apply(part, [atx, part.y1, atz]);
        // the winding emit_prism gives the same face
        let e1 = [p10[0] - p00[0], p10[2] - p00[2]];
        let h = part.y1 - part.y0;
        if -e1[1] * h * n[0] + e1[0] * h * n[2] >= 0.0 {
            sink.quad_n([p00, p10, p11, p01], [na0, nb0, nb1, na1]);
        } else {
            sink.quad_n([p10, p00, p01, p11], [nb0, na0, na1, nb1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_bevel_box_emits_outward_wound_chamfers_and_cache_tag() {
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = edge_bevel_enabled();
        set_edge_bevel(false);
        assert_eq!(edge_bevel_cache_tag(), "");
        set_edge_bevel(true);
        assert_eq!(edge_bevel_cache_tag(), "edge-bevel-v2");
        set_edge_bevel(prev);

        // Right-handed kit basis: u = +X, y = +Y, n = u x y = +Z.
        let mut s_on = Sink::default();
        emit_box_beveled_geom(
            &mut s_on,
            [1.0, 0.0],
            [0.0, 1.0],
            (0.0, 2.0),
            (0.0, 3.0),
            (0.0, 1.0),
            63,
            0.03,
            |s, y, w| [s, y, w],
        );

        // 6 faces (12 tris) + 12 bevel strips (24 tris) + 8 corner tris = 44 tris.
        assert_eq!(s_on.triangles(), 44);
        for tri in s_on.indices.chunks_exact(3) {
            let a = s_on.positions[tri[0] as usize];
            let b = s_on.positions[tri[1] as usize];
            let c = s_on.positions[tri[2] as usize];
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let na = s_on.normals[tri[0] as usize];
            let nb = s_on.normals[tri[1] as usize];
            let nc = s_on.normals[tri[2] as usize];
            let avg = [na[0] as f64 + nb[0] as f64 + nc[0] as f64, na[1] as f64 + nb[1] as f64 + nc[1] as f64, na[2] as f64 + nb[2] as f64 + nc[2] as f64];
            let dot = cx * avg[0] + cy * avg[1] + cz * avg[2];
            assert!(dot > 0.0, "chamfer triangle must wind outward, dot={dot}");
        }
    }
}
