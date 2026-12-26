// SPDX-License-Identifier: Apache-2.0
//! Rest-pose tailoring for the resident collection, before simplification.
//! Keep the original vertex IDs, weights and both charts across the armholes.
use super::{
    AgentVertex, Mesh,
    envelope::{ease, normal},
};
use crate::pose_pool::{
    J_L_CLAV, J_L_FARM, J_L_HAND, J_L_UARM, J_NECK, J_PELVIS, J_R_CLAV, J_R_HAND, J_SPINE, J_SPINE2,
};
use glam::Vec3;
use std::collections::{BTreeMap, HashMap, HashSet};

fn cloth(v: &AgentVertex) -> bool {
    crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH
        && v.joints.iter().zip(v.weights).any(|(&j, w)| {
            w != 0 && matches!(j as usize, J_SPINE..=J_NECK | J_L_CLAV..=J_L_HAND | J_R_CLAV..=J_R_HAND)
        })
}

#[derive(Clone, Copy)]
struct Edge {
    face: usize,
    a: usize,
    b: usize,
    corner: usize,
}

fn key(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

fn area(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    (b - a).cross(c - a)
}

// Split a long boundary edge opposite two shorter ones. The new corner
// follows the skin on the other side of the seam, but samples this panel's
// chart. Keep the packed UV determinants on the same side of zero.
fn split(mesh: &mut Mesh, edge: Edge, other: usize) -> bool {
    let vertices = &mesh.tier.vertices;
    let [a, b, c, d] = [edge.a, edge.b, other, edge.corner].map(|i| Vec3::from(vertices[i].pos));
    let old = area(a, b, d);
    if old.dot(area(a, c, d)) <= 0. || old.dot(area(c, b, d)) <= 0. {
        return false;
    }
    let fraction = ((b - a).dot(c - a) / (b - a).length_squared()).clamp(0.15, 0.85);
    let interpolate = |uv: [[u16; 2]; 3]| {
        let [u, v, w] = uv.map(|p| p.map(f64::from));
        let t = f64::from(fraction);
        let mid = [0, 1].map(|k| (u[k] + (v[k] - u[k]) * t).round() as u16);
        let det = |a: [f64; 2], b: [f64; 2]| {
            (b[0] - a[0]) * (w[1] - a[1]) - (b[1] - a[1]) * (w[0] - a[0])
        };
        let p = mid.map(f64::from);
        (det(u, v) * det(u, p) > 0. && det(u, v) * det(p, v) > 0.).then_some(mid)
    };
    let ids = [edge.a, edge.b, edge.corner];
    let Some(uv) = interpolate(ids.map(|i| vertices[i].uv)) else {
        return false;
    };
    let Some(hd_uv) = interpolate(ids.map(|i| mesh.extra[i].hd_uv)) else {
        return false;
    };
    let mut vertex = vertices[other];
    vertex.uv = uv;
    let mut extra = mesh.extra[edge.a];
    extra.hd_uv = hd_uv;
    extra.morph_vertex = u32::MAX;
    let id = vertices.len() as u32;
    mesh.tier.vertices.push(vertex);
    mesh.extra.push(extra);
    mesh.morphs.vertex_header.push(u32::MAX);
    mesh.tier.indices[edge.face..edge.face + 3].copy_from_slice(&[
        edge.a as u32,
        id,
        edge.corner as u32,
    ]);
    mesh.tier
        .indices
        .extend([id, edge.b as u32, edge.corner as u32]);
    true
}

fn stitch(mesh: &mut Mesh, shoulder: f32) {
    let vertices = &mesh.tier.vertices;
    let mut points = HashMap::new();
    let mut ids = vec![0; vertices.len()];
    let mut faces = HashMap::<usize, Vec<usize>>::new();
    let mut edges = HashMap::<[usize; 2], Option<Edge>>::new();
    for (face, tri) in mesh.tier.indices.chunks_exact(3).enumerate() {
        let corners = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !corners
            .iter()
            .all(|&i| cloth(&vertices[i]) && (vertices[i].pos[1] - shoulder).abs() < 0.08)
        {
            continue;
        }
        for i in corners {
            ids[i] = *points.entry(vertices[i].pos.map(f32::to_bits)).or_insert(i);
            faces.entry(ids[i]).or_default().push(face * 3);
        }
        for k in 0..3 {
            let [a, b, corner] = [k, (k + 1) % 3, (k + 2) % 3].map(|j| corners[j]);
            edges
                .entry(key(ids[a], ids[b]))
                .and_modify(|e| *e = None)
                .or_insert(Some(Edge {
                    face: face * 3,
                    a,
                    b,
                    corner,
                }));
        }
    }
    let mut open = BTreeMap::new();
    for edge in edges.values().flatten() {
        let a = ids[edge.a];
        let b = ids[edge.b];
        let distance = Vec3::from(vertices[a].pos).distance(Vec3::from(vertices[b].pos));
        if distance < 0.022
            && mesh.extra[a].morph_vertex == u32::MAX
            && mesh.extra[b].morph_vertex == u32::MAX
        {
            open.entry(a).or_insert_with(Vec::new).push(*edge);
        }
    }
    while let Some((&start, _)) = open.first_key_value() {
        let mut ring = Vec::new();
        let mut at = start;
        while let Some(next) = open.remove(&at) {
            if next.len() != 1 || ring.len() >= 5 {
                break;
            }
            ring.push(next[0]);
            at = ids[next[0].b];
            if at == start {
                break;
            }
        }
        if at != start || !(3..=5).contains(&ring.len()) {
            continue;
        }

        // A one-triangle tip was cut against a different copy of the same
        // seam. Rejoin it only when the opposite binding matches exactly.
        if ring.len() >= 4 {
            let pair = ring.iter().find_map(|edge| {
                let i = ids[edge.a];
                if faces[&i].len() > 2 || i != edge.a {
                    return None;
                }
                let v = mesh.tier.vertices[i];
                ring.iter().map(|e| ids[e.a]).find_map(|j| {
                    let mate = mesh.tier.vertices[j];
                    if i == j
                        || v.joints != mate.joints
                        || v.weights != mate.weights
                        || edges.contains_key(&key(i, j))
                        || faces[&j].len() <= 2
                    {
                        return None;
                    }
                    let valid = faces[&i].iter().all(|&k| {
                        let [a, b, c] = [k, k + 1, k + 2].map(|p| {
                            let index = mesh.tier.indices[p] as usize;
                            Vec3::from(
                                mesh.tier.vertices[if ids[index] == i { j } else { index }].pos,
                            )
                        });
                        area(a, b, c).dot(normal(&mate)) > 0.
                    });
                    valid.then_some((i, j))
                })
            });
            let Some((tip, mate)) = pair else { continue };
            mesh.tier.vertices[tip].pos = mesh.tier.vertices[mate].pos;
            mesh.tier.vertices[tip].normal = mesh.tier.vertices[mate].normal;
            ids[tip] = mate;
            // Two pairs of opposing half-edges now meet. A fifth edge
            // can leave one triangular junction after the weld.
            ring.retain(|e| {
                let a = ids[e.a];
                let b = ids[e.b];
                if a == mate || b == mate {
                    let other = if a == mate { b } else { a };
                    return !(edges.contains_key(&key(tip, other))
                        && edges.contains_key(&key(mate, other)));
                }
                true
            });
        }
        if ring.len() != 3 {
            continue;
        }
        let distance = |e: &Edge| {
            Vec3::from(mesh.tier.vertices[e.a].pos)
                .distance_squared(Vec3::from(mesh.tier.vertices[e.b].pos))
        };
        ring.sort_by(|a, b| distance(b).total_cmp(&distance(a)));
        for edge in ring.iter().copied() {
            let other = ring
                .iter()
                .map(|e| ids[e.a])
                .find(|&i| i != ids[edge.a] && i != ids[edge.b]);
            if let Some(other) = other
                && !edges.contains_key(&key(ids[edge.corner], other))
                && split(mesh, edge, other)
            {
                break;
            }
        }
    }
    // Both sides of an armhole have the same position but different
    // charts. Shade the whole seam, including any corner inserted above.
    let vertices = &mesh.tier.vertices;
    let mut seams = HashSet::new();
    for (v, extra) in vertices.iter().zip(&mesh.extra) {
        let x = v.pos[0].abs();
        if !(0.12..=0.26).contains(&x) || !cloth(v) || extra.attrs[0] != 150 {
            continue;
        }
        let pos = v.pos.map(f32::to_bits);
        if let Some(&j) = points.get(&pos)
            && v.uv[0].abs_diff(vertices[j].uv[0]) > 786
        {
            seams.insert(pos);
        }
    }
    for (v, extra) in vertices.iter().zip(&mut mesh.extra) {
        if extra.attrs[0] == 150 && cloth(v) && seams.contains(&v.pos.map(f32::to_bits)) {
            extra.attrs[2] = extra.attrs[2].min(188);
        }
    }
}

struct Axis {
    origin: Vec3,
    unit: Vec3,
    length: f32,
}

impl Axis {
    fn new(origin: Vec3, end: Vec3) -> Self {
        let d = end - origin;
        Self {
            origin,
            unit: d.normalize_or_zero(),
            length: d.length(),
        }
    }

    fn project(&self, p: Vec3) -> (f32, Vec3) {
        let offset = p - self.origin;
        let s = self.unit.dot(offset);
        (s, offset - s * self.unit)
    }
}

struct Tailor {
    upper: Axis,
    fore: Axis,
    taper: f32,
    hip: f32,
    chest: f32,
    neck: Vec3,
}

impl Tailor {
    fn position(&self, p: Vec3) -> Vec3 {
        let Vec3 { x, y, z } = p;
        let side = x.signum();
        let u = x.abs();
        let (s, upper) = self.upper.project(Vec3::new(u, y, z));
        let (t, lower) = self.fore.project(Vec3::new(u, y, z));
        let elbow = ease((s - 0.19) / 0.11);
        let along = s + (self.upper.length + t - s) * elbow;
        // Taper around the bone axis, blending through the elbow. Leave
        // the cuff and its intersection with the hand at their source fit.
        let sleeve = ease((s - 0.03) / 0.08) * ease((0.225 - t) / 0.07) * ease((u - 0.22) / 0.07);
        // Keep the full cuff opening. Take in the forearm before it
        // reaches the ribbing and soften the repeated compression folds.
        let room = ease((0.205 - t) / 0.08);
        let gather = 0.050 * room * ease((t - 0.03) / 0.08);
        let fold = (0.05 - 0.0125 * room)
            * (92. * along + 0.4 * side + 17. * z).sin()
            * ease((along - 0.18) / 0.09);
        // The sleeve crown starts above the arm pivot, where the ordinary
        // taper is still zero. Round that excess into the upper arm before
        // the arm rotates down, fading out under the arm and into the yoke.
        let rise = y - self.upper.origin.y;
        let crown = ease((s + 0.030) / 0.105)
            * ease((0.22 - s) / 0.09)
            * ease((u - self.upper.origin.x + 0.015) / 0.09)
            * ease((rise + 0.013) / 0.045);
        let taper = sleeve * (self.taper + fold + gather);
        let offset = upper.lerp(lower, elbow) * (taper + (0.30 - taper) * crown);
        let shoulder = ease((rise + 0.07) / 0.11)
            * ease((u - 0.086) / 0.095)
            * ease((0.292 - u) / 0.06);

        // The folded outer collar sits behind the neck pivot. Draw its
        // roll down and in, with an untouched core for the head join.
        let collar = Vec3::new(x - self.neck.x, 0., z - self.neck.z + 0.012);
        let radius = collar.length();
        let core = 0.091 - 0.010 * ease((y - self.neck.y - 0.022) / 0.035);
        let roll = ease((radius - core) / 0.035)
            * ease((0.205 - radius) / 0.09)
            * ease((y - self.neck.y + 0.054) / 0.07);
        // Let the outer lip of the collar settle lower at the front.
        // The inner neck opening and the head join remain fixed.
        let rim = ease((radius - 0.073) / 0.012)
            * ease((0.105 - radius) / 0.014)
            * ease((y - self.neck.y - 0.022) / 0.029)
            * ease((z - self.neck.z - 0.032) / 0.034);
        let sag = 0.012 * rim * (0.8 + 1.5 * collar.z);
        let height = y - self.hip;
        let panel = ease((0.20 - u) / 0.05)
            * ease((height - 0.07) / 0.10)
            * ease((self.chest + 0.02 - y) / 0.14);
        let crease = |d: f32, width: f32| {
            let q = (d / width).powi(2);
            (1. - 2. * q) * (-q).exp()
        };
        let folds = 0.007 * crease(height - 0.14 - 0.28 * x - 0.35 * x * x, 0.055)
            + 0.0055 * crease(height - 0.234 + 0.33 * x - 0.65 * x * x, 0.045)
            + 0.004 * crease(height - 0.304 - 0.42 * x, 0.055);
        let fall = 0.0025 * (39. * x + 7. * height + 0.6 * (19. * height).sin()).sin();
        let radial = Vec3::new(x, 0., z).normalize_or_zero();
        let q = p - Vec3::new(side * offset.x, offset.y + 0.020 * shoulder, offset.z)
            + radial * (panel * (folds + fall))
            - (collar * 0.085 + Vec3::Y * 0.009) * roll
            - Vec3::Y * sag;

        // Settle the top of the sleeve into the shoulder after tapering.
        // Leave the underarm free to fold when the arm comes down.
        let cap = ease((q.y - self.upper.origin.y + 0.001) / 0.022)
            * ease((q.x.abs() - 0.160) / 0.037)
            * ease((0.264 - q.x.abs()) / 0.080);
        q - Vec3::new(0.002 * side, 0.005, 0.030 * q.z) * cap
    }
}

// The folded neckband is a separate, neck-rigid strip with six intervals
// across its width. Spend its long straight span on a softer turn instead.
// The lower row stays buried in the yoke, the short inner return tucks under
// the neckline. Leave the skin seam and the corrective morphs untouched.
fn band(v: &AgentVertex, extra: &super::HeroVertexExtra, neck: Vec3) -> Option<usize> {
    let p = Vec3::from(v.pos) - neck;
    if extra.attrs[0] != 150
        || extra.morph_vertex != u32::MAX
        || crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH
        || v.joints[0] as usize != J_NECK
        || v.weights[0] != 255
        || p.x.abs() > 0.115
        || p.z.abs() > 0.125
        || !(-0.05..=0.07).contains(&p.y)
    {
        return None;
    }
    let row = (65535 - extra.hd_uv[1]) as usize;
    let ring = (row * 6 + 32767) / 65535;
    (row.abs_diff(ring * 65535 / 6) <= 1).then_some(ring)
}

fn roll_band(mesh: &mut Mesh, neck: Vec3) {
    let vertices = &mesh.tier.vertices;
    let mut rings: [Vec<usize>; 7] = Default::default();
    for (i, (v, extra)) in vertices.iter().zip(&mesh.extra).enumerate() {
        if let Some(row) = band(v, extra, neck) {
            rings[row].push(i);
        }
    }
    let n = rings[0].len();
    if n < 12 || rings.iter().any(|r| r.len() != n) {
        return;
    }
    for ring in &mut rings {
        ring.sort_by_key(|&i| mesh.extra[i].hd_uv[0]);
        let a = ring[0];
        let b = ring[n - 1];
        if mesh.extra[a].hd_uv[0] != 0
            || mesh.extra[b].hd_uv[0] != u16::MAX
            || vertices[a].pos != vertices[b].pos
        {
            return;
        }
    }
    let center = neck + Vec3::NEG_Z * 0.014;
    let mut positions = Vec::with_capacity(n);
    let mut cavities = Vec::with_capacity(n);
    for j in 0..n {
        let ids = rings.each_ref().map(|r| r[j]);
        let u = mesh.extra[ids[0]].hd_uv[0];
        if ids.iter().any(|&i| mesh.extra[i].hd_uv[0] != u) {
            return;
        }
        let [base, lower, _, _, lip, _, inside] = ids.map(|i| Vec3::from(vertices[i].pos));
        let outward = (base - center).with_y(0.).normalize_or_zero();
        let front = outward.z.max(0.);
        let back = (-outward.z).max(0.);
        let height = (lip.y - neck.y - 0.023).clamp(0., 0.035);
        let top = neck.y + 0.039 + 0.55 * height - 0.013 * front
            + 0.004 * back
            + 0.002 * outward.x * (1. - 0.6 * back);
        let opening = (inside - center).with_y(0.).length() + 0.003 + 0.007 * front - 0.002 * back
            + height * (0.18 * front - 0.25 * back);
        let radius = (lower - center).with_y(0.).length();
        let width = radius - opening;
        if !(0.014..=0.06).contains(&width)
            || !(0.028..=0.09).contains(&(top - lower.y))
            || (lower - center).dot(outward) < 0.075
            || (inside - center).dot(outward) < 0.035
        {
            return;
        }
        let point = |r: f32, y: f32| (center + r * outward).with_y(y);
        let fold = 0.001 * (outward.x * 3. + outward.z * 6.).sin();
        // The fold has a dense joining stitch at its base and a
        // tucked inner return. Shade the broad knit channels between
        // them with a whole number of periods across the wrap seam.
        let ribs = (n - 1) / 3;
        let phase = std::f32::consts::TAU * (j % (n - 1)) as f32 * ribs as f32 / (n - 1) as f32;
        let groove = (36. * (1. - phase.cos())) as u8;
        cavities.push([210, 184, 245 - groove, 255 - groove, 255 - groove / 2, 222, 172]);
        positions.push([
            base,
            lower,
            point(
                radius + fold + 0.04 * height,
                lower.y + 0.50 * (top - lower.y),
            ),
            point(opening + 0.72 * width, top - 0.008),
            point(opening + 0.45 * width, top),
            point(opening + 0.12 * width, top - 0.002),
            point(opening - 0.001, top - 0.011),
        ]);
    }
    // Use the actual surface directions through the fold. Both copies of
    // the wrap seam share the same frame, but keep their own atlas samples.
    for j in 0..n {
        let left = if j == 0 { n - 2 } else { j - 1 };
        let right = if j + 1 == n { 1 } else { j + 1 };
        for row in 0..7 {
            let i = rings[row][j];
            let v = &mut mesh.tier.vertices[i];
            let extra = &mut mesh.extra[i];
            let p = positions[j][row];
            let across = (positions[right][row] - positions[left][row]).normalize_or_zero();
            let slope = |r: usize| (positions[j][r] - p).normalize_or_zero();
            let tangent = slope(row.saturating_sub(1)) - slope((row + 1).min(6));
            let normal = across.cross(tangent).normalize_or_zero();
            v.pos = p.to_array();
            v.normal = crate::vehicles::pack_normal(normal);
            let sign = extra.tangent[3];
            extra.tangent = crate::vehicles::pack_normal(across);
            extra.tangent[3] = sign;
            extra.attrs[2] = extra.attrs[2].min(cavities[j][row]);
        }
    }
}

pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) {
    if bind.len() <= J_R_HAND {
        return;
    }
    let pivot = |j: usize| Vec3::from(bind[j]);
    let upper = Axis::new(pivot(J_L_UARM), pivot(J_L_FARM));
    let fore = Axis::new(pivot(J_L_FARM), pivot(J_L_HAND));
    if !(0.20..=0.35).contains(&upper.length) || !(0.20..=0.35).contains(&fore.length) {
        return;
    }
    let mut sum = 0.;
    let mut count = 0;
    for v in &mesh.tier.vertices {
        if cloth(v) && v.pos[0] > 0. && matches!(v.joints[0] as usize, J_L_UARM | J_L_FARM) {
            let (s, offset) = fore.project(Vec3::from(v.pos));
            if (0.04..0.10).contains(&s) {
                sum += offset.length();
                count += 1;
            }
        }
    }
    if count < 8 || sum <= 0. {
        return;
    }
    let tailor = Tailor {
        upper,
        fore,
        taper: (1. - 0.045 * count as f32 / sum).clamp(0.05, 0.28),
        hip: pivot(J_PELVIS).y,
        chest: pivot(J_SPINE2).y,
        neck: pivot(J_NECK),
    };
    stitch(mesh, tailor.upper.origin.y);
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, extra) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if !cloth(v) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let q = tailor.position(p);
        if q == p {
            continue;
        }
        lo = lo.min(q);
        hi = hi.max(q);
        v.pos = q.to_array();

        // Transport the authored frame by the same field as the positions.
        // Both sides of a chart split see the same gradient.
        let [dx, dy, dz] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            let d = axis * 0.001;
            (tailor.position(p + d) - tailor.position(p - d)) / 0.002
        });
        super::envelope::transport(v, extra, [dx, dy, dz]);
    }
    roll_band(mesh, tailor.neck);
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HeroVertexExtra, vehicles::pack_normal};

    #[test]
    fn folded_band_keeps_the_join_and_rounds_the_edge() {
        let neck = Vec3::Y * 1.464;
        let mut mesh = Mesh {
            tier: Default::default(),
            extra: Vec::new(),
            morphs: Default::default(),
        };
        let profile = [
            (0.095, -0.040),
            (0.100, -0.024),
            (0.097, 0.018),
            (0.094, 0.026),
            (0.089, 0.031),
            (0.076, 0.029),
            (0.065, 0.022),
        ];
        let count = 24;
        for (row, (radius, height)) in profile.into_iter().enumerate() {
            for j in 0..=count {
                let angle = (j % count) as f32 * std::f32::consts::TAU / count as f32;
                let (s, c) = angle.sin_cos();
                let position = neck + Vec3::new(c * radius, height, s * radius - 0.014);
                let uv = [(65535 * j / count) as u16, (65535 * (6 - row) / 6) as u16];
                mesh.tier.vertices.push(AgentVertex {
                    pos: position.to_array(),
                    normal: pack_normal(Vec3::new(c, 0., s)),
                    uv,
                    joints: [J_NECK as u8, 0, 0, 0],
                    weights: [255, 0, 0, 0],
                    tag: crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
                });
                mesh.extra.push(HeroVertexExtra {
                    tangent: [0, 0, 127, 127],
                    hd_uv: uv,
                    attrs: [150, 70, 255, 9],
                    morph_vertex: u32::MAX,
                });
            }
        }
        // A neck corrective may sit in the same volume as the collar.
        mesh.tier.vertices.push(mesh.tier.vertices[0]);
        mesh.extra.push(HeroVertexExtra {
            morph_vertex: 1,
            ..mesh.extra[0]
        });
        let before = mesh.tier.vertices.clone();
        let extras = mesh.extra.clone();
        roll_band(&mut mesh, neck);
        let after = &mesh.tier.vertices;
        assert_eq!(before.last(), after.last());
        assert_eq!(extras.last(), mesh.extra.last());
        for (a, b) in before.iter().zip(after) {
            assert_eq!(a.joints, b.joints);
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.uv, b.uv);
        }
        for row in 0..7 {
            let start = row * (count + 1);
            assert_eq!(after[start].pos, after[start + count].pos);
            assert_eq!(after[start].normal, after[start + count].normal);
            assert_eq!(mesh.extra[start].tangent, mesh.extra[start + count].tangent);
            assert_eq!(mesh.extra[start].attrs, mesh.extra[start + count].attrs);
            if row < 2 {
                assert_eq!(before[start].pos, after[start].pos);
            }
        }
        let cavity = |row: usize, j: usize| mesh.extra[row * (count + 1) + j].attrs[2];
        assert!(cavity(1, 0) < cavity(2, 0));
        assert!(cavity(3, 1) < cavity(3, 0));
        assert!(cavity(6, 0) < cavity(4, 0));
        let front = |row: usize| after[row * (count + 1) + count / 4];
        assert!(front(4).pos[1] < before[4 * (count + 1) + count / 4].pos[1]);
        assert!(front(4).pos[1] > front(3).pos[1] && front(4).pos[1] > front(5).pos[1]);
        assert!(normal(&front(4)).y > 0.85);
        assert!(normal(&front(6)).z < -0.4);
    }
}
