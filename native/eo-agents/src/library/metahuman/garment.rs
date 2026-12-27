// SPDX-License-Identifier: Apache-2.0
//! Rest-pose tailoring for the resident collection, before simplification.
//! Keep the original vertex IDs, joint support and both charts across the armholes.
use super::{
    AgentVertex, Mesh,
    envelope::{ease, normal},
};
use crate::pose_pool::{
    J_L_CLAV, J_L_FARM, J_L_HAND, J_L_UARM, J_NECK, J_PELVIS, J_R_CLAV, J_R_HAND, J_SPINE, J_SPINE2,
    J_L_THIGH, J_L_CALF, J_L_FOOT, J_SPINE1, J_R_FARM, J_R_THIGH, J_R_CALF,
};
use glam::Vec3;
use std::collections::{BTreeMap, HashMap, HashSet};

mod portrait;
pub(super) use portrait::fit as portrait;

// The shirt is double skinned. At the front hem the inward-facing
// return can cross the outer panel during the stride. The reduced cut
// also changes the interpolation between its surviving corners. Measure
// the local gap on each finished cut without touching the visible panel.
pub(super) fn settle_hem(
    vertices: &mut [AgentVertex],
    extra: &[super::HeroVertexExtra],
    indices: &[u32],
    mut record: impl FnMut(usize, f32),
) {
    let front = |e: &super::HeroVertexExtra| matches!(e.attrs, [127, _, _, 0x59]);
    let hem = vertices.iter().zip(extra)
        .filter(|(_, e)| front(e))
        .map(|(v, _)| v.pos[1])
        .fold(f32::INFINITY, f32::min);
    if !hem.is_finite() {
        return;
    }
    let mut outer = Vec::new();
    for tri in indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !ids.iter().all(|&i| {
            matches!(extra[i].attrs, [127, _, 160..=255, 0x59])
                && vertices[i].pos[1] < hem + 0.18
                && vertices[i].pos[2] > 0.04
        }) {
            continue;
        }
        let [a, b, c] = ids.map(|i| Vec3::from(vertices[i].pos));
        let ab = b - a;
        let ac = c - a;
        let area = ab.cross(ac).z;
        if area > 1e-8 {
            outer.push((a, ab, ac, area.recip()));
        }
    }

    for (index, (v, e)) in vertices.iter_mut().zip(extra).enumerate() {
        if !matches!(e.attrs, [127, _, 0..=24, 0x59]) || v.pos[2] <= 0.065 || normal(v).z > 0.10 {
            continue;
        }
        let p = Vec3::from(v.pos);
        let h = p.y - hem;
        // Fade to the original cut at the rolled edge, sides and waist.
        let fade = ease((h - 0.010) / 0.020)
            * ease((0.125 - h) / 0.035);
        if fade == 0. {
            continue;
        }
        let mut gap = f32::INFINITY;
        for &(a, ab, ac, inv) in &outer {
            let d = p - a;
            let u = d.cross(ac).z * inv;
            let w = ab.cross(d).z * inv;
            if u < -1e-6 || w < -1e-6 || u + w > 1. + 1e-6 {
                continue;
            }
            let z = u * ab.z + w * ac.z - d.z;
            if z.abs() < 0.008 {
                gap = gap.min(z);
            }
        }
        // Leave the outer surface and the return's joint weights intact.
        // Keep at most 3 mm of additional clearance for the thin lining.
        let shift = (0.0035 - gap).clamp(0., 0.003) * fade;
        if shift > 0. {
            record(index, p.z);
            v.pos[2] -= shift;
        }
    }
}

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
        // Give the upper sleeve some clearance at the armpit. Start the
        // taper on the outer wall and carry it most of the way to the elbow.
        let upper_arm = ease((s - 0.035) / 0.095) * ease((0.225 - s) / 0.09);
        let outside = ease((u - 0.246) / 0.078);
        let taper = sleeve * (self.taper + fold + gather);
        let offset = upper.lerp(lower, elbow) * (taper + (0.30 - taper) * crown);
        let wall = ease((upper.y + 0.007) / 0.040);
        let tuck = upper * (0.19 * upper_arm * outside * wall * ease((z + 0.075) / 0.043));
        let sidewall = ease((u - 0.225) / 0.061) * ease((0.39 - u) / 0.125);
        let settle = sidewall * ease((rise + 0.043) / 0.069) * ease((0.054 - z.abs()) / 0.032);
        let shoulder_drop = Vec3::new(0.005 * side, 0.008, 0.) * settle
            + Vec3::new(side * tuck.x, tuck.y, tuck.z);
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
        // Let the front of the knit hang loosely from the breastbone.
        // Short tension folds run toward the armholes. Keep the high,
        // inner edge of the panel clear of the separate neckband.
        let front = ease((z - 0.089) / 0.046);
        let span = ease((0.130 - u) / 0.058);
        let anchor = ease((rise + 0.25) / 0.10) * ease((-rise - 0.082) / 0.055);
        let sweep = rise + 0.125 + 0.33 * x - 0.62 * x * x;
        let hang = 0.003 * crease(sweep, 0.035)
            + 0.002 * crease(sweep + 0.076 - 0.44 * x, 0.039);
        let slack = 0.009 * ease((-rise - 0.100) / 0.055);
        let drape = Vec3::Z * (front * span * anchor * (slack + hang));
        let q = p - Vec3::new(side * offset.x, offset.y + 0.020 * shoulder, offset.z)
            + radial * (panel * (folds + fall))
            - (collar * 0.085 + Vec3::Y * 0.009) * roll
            - Vec3::Y * sag + drape - shoulder_drop;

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
    // Read the cut from the whole authored lip. A short band can dip
    // at the throat while still covering the neck join along the sides.
    // Use one decision around the ring, including both copies of the seam.
    let scoop = rings[4].iter().all(|&i| vertices[i].pos[1] - neck.y < 0.027);
    let center = neck + Vec3::NEG_Z * 0.014;
    // A narrow medium-rise band has enough slack to roll a wider crew
    // opening. Keep taller or wider bands on the standing collar profile.
    let mid = !scoop && rings[4].iter().all(|&i| vertices[i].pos[1] - neck.y < 0.040)
        && rings[1].iter().any(|&i| {
            (Vec3::from(vertices[i].pos) - center).with_y(0.).length() < 0.097
        });
    let hooded = (scoop || mid) && vertices.iter().zip(&mesh.extra).any(|(v, extra)| {
        // On hooded tops the second neck strip is carried by the chest.
        // Leave room for its motion relative to the neck in a stride.
        let p = Vec3::from(v.pos) - center;
        extra.attrs[0] == 150
            && extra.morph_vertex == u32::MAX
            && v.joints[0] as usize == J_SPINE2
            && v.weights[0] == 255
            && p.y > -0.060
            && p.x.abs() < 0.110
            && (0.040..0.120).contains(&p.z)
    });
    let hood = mid && hooded;
    let crew = mid && !hood;
    // The yoke ends on the lower edge of the face chart. A low lip can
    // expose the irregular cut at the throat. Raise the front of the fold
    // over that join, keeping the opening clear of the moving neck.
    // A chest-bound hood crosses underneath the fold and needs its own fit.
    let throat = if (crew || scoop) && !hooded {
        vertices
            .iter()
            .filter_map(|v| {
                let p = Vec3::from(v.pos) - center;
                (crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN
                    && p.z > 0.035
                    && p.x.abs() < 0.018
                    && p.y.abs() < 0.04)
                    .then_some(p.y)
            })
            .reduce(f32::min)
    } else {
        None
    };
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
        let (top, opening) = if crew {
            (
                neck.y + 0.036 - 0.021 * front.powi(3) + 0.009 * back,
                0.072 + 0.004 * front - 0.003 * back,
            )
        } else if scoop {
            (
                neck.y + 0.039 - 0.033 * front.powi(3) + 0.004 * back,
                0.070 + 0.003 * front - 0.003 * back,
            )
        } else {
            (
                neck.y + 0.039 + 0.55 * height - 0.013 * front
                    + 0.004 * back
                    + 0.002 * outward.x * (1. - 0.6 * back),
                (inside - center).with_y(0.).length() + 0.003 + 0.007 * front - 0.002 * back
                    + height * (0.18 * front - 0.25 * back),
            )
        };
        let outer_height = top;
        let top = if let Some(seam) = throat {
            let (dip, margin) = if crew { (0.015, 0.012) } else { (0.006, 0.010) };
            top + (seam + margin - dip).max(0.) * front.powi(3)
        } else {
            top
        };
        // Raise the front lip above the moving hood. Keep the lower fold
        // in place where the chest and neck pull the two strips apart.
        let (top, opening) = if hood {
            let flare = ease((front - 0.6) / 0.4);
            (top + 0.010 * flare, opening + 0.006 * flare)
        } else {
            (top, opening)
        };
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
        let (rise, turn, depth, tuck) = if crew {
            (0.54, 0.65, 0.005, 0.008)
        } else if scoop {
            (0.58, 0.62, 0.004, 0.007)
        } else {
            (0.50, 0.72, 0.008, 0.011)
        };
        positions.push([
            base,
            lower,
            point(
                radius + fold + 0.04 * height,
                lower.y + rise * (outer_height - lower.y),
            ),
            point(opening + turn * width, top - depth),
            point(opening + 0.45 * width, top),
            point(opening + 0.12 * width, top - 0.002),
            point(opening - 0.001, top - tuck),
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

// The collection exposes hands as skin and dresses the torso and legs
// directly. Vary the fitted silhouette in bind space, where every panel
// sharing a point sees the same map, before the common LOD reduction.
struct Build {
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    waist: f32,
    shoulder: Vec3,
    fore: Axis,
    girth: f32,
    frame: f32,
    ease: f32,
    leg: f32,
}

impl Build {
    fn new(bind: &[[f32; 3]], key: &super::FaceKey, seed: u64) -> Self {
        use crate::wardrobe::splitmix64;
        let mut state = splitmix64(seed ^ splitmix64(key.identity) ^ key.seed.rotate_left(24));
        // A separate stream lets the build vary independently of the face.
        let mut signed = || {
            state = splitmix64(state);
            (state >> 40) as f32 * (2. / 16_777_215.) - 1.
        };
        let pivot = |j: usize| Vec3::from(bind[j]);
        Self {
            hip: pivot(J_L_THIGH),
            knee: pivot(J_L_CALF),
            ankle: pivot(J_L_FOOT),
            waist: pivot(J_SPINE1).y,
            shoulder: pivot(J_L_UARM),
            fore: Axis::new(pivot(J_L_FARM), pivot(J_L_HAND)),
            girth: signed(),
            frame: signed(),
            ease: signed(),
            leg: signed(),
        }
    }

    fn position(&self, p: Vec3) -> Vec3 {
        let Vec3 { x, y, z } = p;
        let u = x.abs();
        let side = x.signum();
        let hip = self.hip.y;
        let knee = self.knee.y;
        let ankle = self.ankle.y;
        let shoulder = self.shoulder;
        let blend = |start: f32, end: f32| ease((y - start) / (end - start));

        // Give the upper thigh and calf separate amounts of room. Keep
        // the inside of the leg near the crotch and the shoe opening fixed.
        let rise = blend(ankle + 0.08, knee);
        let thigh = blend(knee - 0.07, knee + 0.17);
        let seat = blend(hip - 0.29, hip - 0.155);
        let centre = self.ankle.lerp(self.knee, rise).lerp(self.hip, thigh);
        let calf = 0.08 * self.girth + 0.27 * self.leg;
        let trouser = 0.11 * self.girth + 0.12 * self.leg;
        let room = (calf + thigh * (trouser - calf)) * rise;
        let outside = ease((u - 0.07) / 0.064);
        let inside = 1. - blend(knee, knee + 0.13);
        let across = u - centre.x;
        let leg = Vec3::new(side * across, 0., z - centre.z) * (room * inside.max(outside));

        // Let a loose knit hang clear at the waist. The yoke and the
        // hem must keep their fit against the neckband and waistband.
        let waist = blend(hip + 0.160, self.waist - 0.075)
            * (1. - blend(self.waist - 0.075, self.waist - 0.004));
        let width = -0.094 + 0.046 * self.girth - 0.024 * self.frame + 0.031 * self.ease;
        let depth = 0.12 * self.girth + 0.06 * self.ease;
        let panel = ease((shoulder.x + 0.025 - u) / 0.053);
        let torso = Vec3::new(x * width, 0., z * depth * ease((0.155 - u) / 0.055)) * (panel * waist);

        // Change the sleeve taper around the moving arm, keeping the
        // armhole and the wrist opening themselves at the source fit.
        let mirrored = Vec3::new(u, y, z);
        let (t, lower) = self.fore.project(mirrored);
        let sleeve = ease((u - self.fore.origin.x - 0.057) / 0.030)
            * ease((t - 0.040) / 0.044) * ease((0.14 - t) / 0.042);
        let taper = -0.09 + 0.04 * self.girth + 0.03 * self.frame + 0.02 * self.ease;
        let arm = lower * (sleeve * taper);
        // Open the inner seam gradually into the upper thigh. The
        // displacement vanishes on the centreline, so mirrored panels
        // stay joined and the original folds keep their shape.
        let clearance = ease((y - hip + 0.30) / 0.09)
            * ease((hip - 0.040 - y) / 0.118)
            * ease((0.12 - u) / 0.12)
            * ease((0.10 - z.abs()) / 0.080);
        p + leg * (1. - seat) + torso + Vec3::new(side * arm.x + 0.63 * x * clearance, arm.y, arm.z)
    }
}

// The outer cap has to follow the descending arm through its turn. Keep
// its shared rest points and quantized joint support. At the front
// seam, the panel follows the neck while the sleeve follows the arm.
fn shoulder_weights(mesh: &mut Mesh, shoulder: Vec3) {
    use crate::pose_pool::J_R_UARM;
    for (v, extra) in mesh.tier.vertices.iter_mut().zip(&mesh.extra) {
        if !cloth(v) || extra.morph_vertex != u32::MAX {
            continue;
        }
        let p = Vec3::from(v.pos);
        let x = p.x.abs() - shoulder.x;
        let y = p.y - shoulder.y;
        let falloff = |value: f32, width: f32| ease(1. - value.abs() / width);
        let cap = falloff(x - 0.040, 0.050)
            * falloff(y - 0.012, 0.035)
            * falloff(p.z - shoulder.z - 0.010, 0.025);
        let arm = if p.x > 0. { J_L_UARM } else { J_R_UARM };
        let Some(j) = v.joints.iter().position(|&j| j as usize == arm) else { continue };
        if v.weights[j] == 0 || v.weights[j] == 255 {
            continue;
        }
        let Some(k) = v.joints.iter().position(|&k| k as usize == arm - 1) else { continue };
        // As the arm lowers, the moving edge can turn a narrow triangle
        // over against the chest. Share the load with the clavicle at the
        // front of the armhole, tapering away before the cap and underarm.
        let front = ease(-x / 0.045)
            * ease((y + 0.050) / 0.050)
            * ease((0.012 - y) / 0.032)
            * ease((p.z - shoulder.z - 0.085) / 0.030)
            * ease((x + 0.084) / 0.024);
        if v.weights[k] != 0 {
            let shift = ((12.750 * front).round() as u8).min(v.weights[j] - 1);
            v.weights[j] -= shift;
            v.weights[k] += shift;
        }
        let shift = ((24. * cap).round() as u8).min(v.weights[k].saturating_sub(1));
        v.weights[j] += shift;
        v.weights[k] -= shift;
    }
}

// Both thighs pull on the same strip between the legs. Give the middle of
// the rise to the pelvis as the legs separate. Keep the original joint
// support on either side of the seam and use identical weights on UV splits.
fn rise_weights(v: &mut AgentVertex, hip: f32) {
    let [x, y, z] = v.pos;
    let share = ease((0.075 - x.abs()) / 0.061)
        * ease((y - hip + 0.184) / 0.055)
        * ease((hip - 0.097 - y) / 0.070)
        * ease((0.140 - z.abs()) / 0.090);
    if share == 0. {
        return;
    }
    let Some(pelvis) = v.joints.iter().position(|&j| j as usize == J_PELVIS) else {
        return;
    };
    if v.weights[pelvis] == 0 {
        return;
    }
    for k in 0..4 {
        if !matches!(v.joints[k] as usize, J_L_THIGH | J_R_THIGH) {
            continue;
        }
        let shift = ((0.88 * share * f32::from(v.weights[k])).round() as u8)
            .min(v.weights[k].saturating_sub(1));
        v.weights[k] -= shift;
        v.weights[pelvis] += shift;
    }
}

// A collapse across the neckline and sleeve can leave two neck-bound
// corners opposite one moving arm corner. The thin triangle turns inside
// out as the arm lowers. Protect the shared transition on the upper front
// panel during the near reduction, where that opening would be visible.
pub(super) fn lock_yoke(src: &super::CookedTier, shoulder: Vec3, locked: &mut [bool]) {
    use crate::pose_pool::J_R_UARM;
    let influenced = |v: &AgentVertex, joint: usize| {
        v.joints.iter().zip(v.weights).any(|(&j, w)| w > 0 && j as usize == joint)
    };
    for tri in src.indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|i| tri[i] as usize);
        let corners = ids.map(|i| &src.vertices[i]);
        if !corners.iter().all(|v| {
            cloth(v)
                && v.pos[1] > shoulder.y - 0.013
                && v.pos[2] > shoulder.z + 0.060
        }) {
            continue;
        }
        if corners.iter().any(|v| influenced(v, J_NECK))
            && corners.iter().any(|v| influenced(v, J_L_UARM) || influenced(v, J_R_UARM))
        {
            for i in ids {
                locked[i] = true;
            }
        }
    }
}

pub(super) fn fit_build(mesh: &mut Mesh, bind: &[[f32; 3]], key: &super::FaceKey, seed: u64) {
    if bind.len() <= J_L_FOOT {
        return;
    }
    let build = Build::new(bind, key, seed);
    shoulder_weights(mesh, build.shoulder);
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        // Some sleeves use the same atlas tile as footwear. The bind
        // distinguishes garment panels from caps, shoes and the hands.
        if crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH
            || e.morph_vertex != u32::MAX
            || !v.joints.iter().zip(v.weights).any(|(&j, w)| {
                w != 0 && matches!(j as usize, J_PELVIS..=J_NECK | J_L_CLAV..=J_L_FARM
                    | J_R_CLAV..=J_R_FARM | J_L_THIGH..=J_L_CALF | J_R_THIGH..=J_R_CALF)
            })
        {
            continue;
        }
        let p = Vec3::from(v.pos);
        rise_weights(v, build.hip.y);
        let q = build.position(p);
        if q == p {
            continue;
        }
        v.pos = q.to_array();
        lo = lo.min(q);
        hi = hi.max(q);
        let gradient = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            let d = axis * 0.001;
            (build.position(p + d) - build.position(p - d)) / 0.002
        });
        super::envelope::transport(v, e, gradient);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

// Fit a second silhouette to the dressed rest pose. Work in metres relative
// to the shared skeleton, so the two sides of a seam see the same field.
struct Profile<'a> {
    build: &'a crate::humans::Build,
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    waist: f32,
    chest: f32,
    shoulder: Vec3,
    neck: Vec3,
    upper: Axis,
    fore: Axis,
}

impl Profile<'_> {
    fn position(&self, p: Vec3) -> Vec3 {
        let b = self.build;
        let Vec3 { x, y, z } = p;
        let u = x.abs();
        let side = x.signum();
        if u >= self.fore.origin.x + 0.125 || (u <= 0.18 && y >= self.neck.y - 0.07) {
            return p;
        }
        let muscle = b.muscle - 0.32;
        let fat = b.fat - 0.30;
        let frame = b.frame;
        let blend = |start: f32, end: f32| ease((y - start) / (end - start));

        // The sole stays on the ground. Change the shoe around the ankle,
        // fading the same displacement through the trouser opening.
        let ankle = self.ankle;
        let shoe = b.shoe * (1. - blend(ankle.y + 0.05, ankle.y + 0.17));
        let foot = Vec3::new(side * (u - ankle.x) * 0.10, 0., z * 0.12) * shoe;

        // Ease the calf and thigh relative to their own axes. Keep the
        // inside of the rise free to open when the legs separate.
        let knee = self.knee;
        let hip = self.hip;
        let thigh = blend(knee.y - 0.06, knee.y + 0.16);
        let calf = blend(ankle.y + 0.06, knee.y - 0.12);
        let centre = ankle.lerp(knee, calf).lerp(hip, thigh);
        let lower = 0.13 * muscle + 0.11 * fat;
        let upper = 0.18 * muscle + 0.16 * fat + 0.06 * b.hips + 0.035 * frame;
        let room = (lower + (upper - lower) * thigh) * calf;
        let outer = ease((u - 0.065) / 0.085);
        let outer_thigh = ease((u - 0.095) / 0.10) * blend(hip.y - 0.28, hip.y - 0.12);
        let across = room - 0.72 * room.max(0.) * outer_thigh;
        let leg = Vec3::new(
            side * (u - centre.x) * (1. - thigh + thigh * outer) * across,
            0.,
            (z - centre.z) * room,
        ) * (1. - blend(hip.y - 0.19, hip.y - 0.04));

        // Carry the hip width through the hem. The rear panel has its
        // own depth control, independent of the width and front rise.
        let rise = blend(hip.y - 0.30, hip.y - 0.05);
        let high = blend(hip.y + 0.06, self.waist - 0.035);
        let seat = rise * (1. - high);
        let width = 0.050 * frame + 0.094 * b.hips + 0.08 * fat + 0.03 * muscle;
        let rear = 0.16 * b.seat + 0.055 * frame + 0.11 * fat + 0.075 * muscle;
        // The hands swing past the outer thigh and hip. Let the seat
        // grow in depth and taper the extra width toward the side seam.
        let depth = 0.08 * b.hips + 0.12 * fat + rear * ease(-z / 0.10);
        let pelvis = Vec3::new(
            x * (width - 0.80 * width.max(0.) * ease((u - 0.085) / 0.12)),
            0.,
            z * (depth - 0.85 * depth.max(0.) * ease((u - 0.07) / 0.12)),
        ) * seat;

        // The knit hangs from the chest over the waist. A broad front
        // panel carries the bust and belly without exposing muscle relief.
        let shoulder = self.shoulder;
        let chest = blend(self.waist - 0.07, self.chest - 0.015);
        let panel = ease((shoulder.x + 0.17 - u) / 0.22);
        let front = ease(z / 0.11);
        let waist_width = 0.14 * b.waist + 0.145 * fat - 0.055 * frame + 0.022 * muscle;
        // Keep the front and back panels free to grow while the
        // sides of the knit clear the moving sleeves.
        let side_seam = ease((u - 0.07) / 0.09);
        let waist = Vec3::new(
            x * (waist_width - 0.67 * waist_width.max(0.) * side_seam),
            0.,
            z * (0.14 * b.waist + 0.22 * fat + 0.12 * fat * front),
        ) * (high * (1. - chest) * panel);
        let yoke = 1. - blend(self.chest - 0.04, self.neck.y - 0.07);
        let bust = 0.08 * frame + 0.12 * b.chest + 0.09 * fat + 0.055 * muscle;
        let chest_width = 0.09 * b.chest + 0.09 * fat + 0.08 * muscle - 0.055 * frame;
        let torso = Vec3::new(
            x * (chest_width - 0.80 * chest_width.max(0.) * side_seam),
            0.,
            z * (0.075 * b.chest + 0.09 * fat + 0.11 * muscle + front * bust),
        ) * (chest * panel * yoke);

        // Share the shoulder displacement across the sleeve seam. Blend
        // the upper arm into the forearm and leave the hand and cuff fixed.
        let mirrored = Vec3::new(u, y, z);
        let (s, upper) = self.upper.project(mirrored);
        let (t, lower) = self.fore.project(mirrored);
        let elbow = ease((s - 0.17) / 0.12);
        let cap = ease((u - 0.145) / 0.14) * (1. - ease((s - 0.035) / 0.24));
        let span = -0.022 * frame + 0.018 * muscle + 0.008 * fat;
        let sleeve = ease((u - 0.16) / 0.12) * ease((0.16 - t) / 0.15);
        let bulk = 0.19 * muscle + 0.07 * fat - 0.05 * frame;
        // Leave room for the arm to rotate down against the flank.
        // Fade the extra ease before the cuff and the sleeve cap.
        let inside = ease((u - shoulder.x) / 0.12)
            * ease((self.fore.origin.x + 0.06 - u) / 0.12)
            * ease((shoulder.y - y) / 0.17);
        let ease_in = (waist_width + 0.45 * bulk + 0.4 * chest_width).max(0.);
        let bulk = bulk - 0.9 * bulk.max(0.) * inside;
        let tuck = ease_in * 0.070 * inside * ease((0.15 - upper.y.abs()) / 0.09);
        let arm = upper.lerp(lower, elbow) * (bulk * sleeve * (1. - 0.45 * elbow));
        let motion = Vec3::new(side * (span * cap + arm.x + tuck), arm.y, arm.z);
        let collar = 1. - blend(self.neck.y - 0.145, self.neck.y - 0.07)
            * (1. - ease((u - 0.18) / 0.12));
        let cuff = ease((self.fore.origin.x + 0.125 - u) / 0.115);
        p + foot + leg + pelvis * panel + waist + (torso + motion) * (collar * cuff)
    }
}

pub(super) fn fit_profile(mesh: &mut Mesh, bind: &[[f32; 3]], build: &crate::humans::Build) {
    if bind.len() <= J_L_FOOT {
        return;
    }
    let pivot = |j: usize| Vec3::from(bind[j]);
    let shoulder = pivot(J_L_UARM);
    let elbow = pivot(J_L_FARM);
    let profile = Profile {
        build,
        hip: pivot(J_L_THIGH),
        knee: pivot(J_L_CALF),
        ankle: pivot(J_L_FOOT),
        waist: pivot(J_SPINE1).y,
        chest: pivot(J_SPINE2).y,
        shoulder,
        neck: pivot(J_NECK),
        upper: Axis::new(shoulder, elbow),
        fore: Axis::new(elbow, pivot(J_L_HAND)),
    };
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, extra) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if crate::vertex_role(v.tag) != crate::M_ROLE_CLOTH || extra.morph_vertex != u32::MAX {
            continue;
        }
        let p = Vec3::from(v.pos);
        let q = profile.position(p);
        if p == q {
            continue;
        }
        v.pos = q.to_array();
        lo = lo.min(q);
        hi = hi.max(q);
        let gradient = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            let d = axis * 0.001;
            (profile.position(p + d) - profile.position(p - d)) / 0.002
        });
        super::envelope::transport(v, extra, gradient);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HeroVertexExtra, vehicles::pack_normal};

    #[test]
    fn resident_build_varies_fit_preserving_contact_and_panel_seams() {
        use crate::{people::CookedTier, pose_pool::J_HEAD};

        let mut bind = [[0.; 3]; 55];
        bind[J_L_THIGH] = [0.092, 0.91, 0.];
        bind[J_L_CALF] = [0.109, 0.51, 0.02];
        bind[J_L_FOOT] = [0.116, 0.095, 0.];
        bind[J_SPINE1] = [0., 1.197, 0.];
        bind[J_L_UARM] = [0.185, 1.435, 0.];
        bind[J_L_FARM] = [0.412, 1.25, -0.014];
        bind[J_L_HAND] = [0.603, 1.061, 0.028];
        let key = super::super::FaceKey {
            generator: "recipe".into(),
            seed: 42,
            identity: 1,
        };
        let waist = [0.155, 1.12, 0.064];
        let samples = [
            (waist, J_SPINE1, crate::M_ROLE_CLOTH),
            (waist, J_SPINE, crate::M_ROLE_CLOTH),
            ([0.173, 0.36, 0.], J_L_CALF, crate::M_ROLE_CLOTH),
            ([0.500, 1.205, 0.], J_L_FARM, crate::M_ROLE_CLOTH),
            ([0.106, 1.47, 0.], J_NECK, crate::M_ROLE_CLOTH),
            ([0.174, 0.96, 0.], J_PELVIS, crate::M_ROLE_CLOTH),
            ([0.195, 1.42, 0.05], J_L_UARM, crate::M_ROLE_CLOTH),
            ([0.536, 1.079, 0.], J_L_FARM, crate::M_ROLE_CLOTH),
            ([0.13, 0.12, 0.], J_L_CALF, crate::M_ROLE_CLOTH),
            ([0.13, 0.07, 0.], J_L_FOOT, crate::M_ROLE_CLOTH),
            ([0.1, 1.57, 0.], J_HEAD, crate::M_ROLE_CLOTH),
            ([0.500, 1.205, 0.], J_L_FARM, crate::M_ROLE_BODY_SKIN),
        ];
        let source = Mesh {
            tier: CookedTier {
                vertices: samples
                    .map(|(pos, joint, role)| AgentVertex {
                        pos,
                        normal: [127, 0, 0, 0],
                        joints: [joint as u8, 0, 0, 0],
                        weights: [255, 0, 0, 0],
                        tag: crate::tag_with_role(0, 0, role),
                        ..Default::default()
                    })
                    .to_vec(),
                ..Default::default()
            },
            extra: vec![
                HeroVertexExtra {
                    tangent: [0, 0, 127, 127],
                    morph_vertex: u32::MAX,
                    ..Default::default()
                };
                samples.len()
            ],
            morphs: Default::default(),
        };
        let fitted = |seed| {
            let mut mesh = Mesh {
                tier: source.tier.clone(),
                extra: source.extra.clone(),
                morphs: Default::default(),
            };
            fit_build(&mut mesh, &bind, &key, seed);
            assert_eq!(mesh.tier.vertices[4..], source.tier.vertices[4..]);
            assert_eq!(mesh.extra[4..], source.extra[4..]);
            assert_eq!(mesh.tier.vertices[0].pos, mesh.tier.vertices[1].pos);
            for (before, after) in source.tier.vertices.iter().zip(&mesh.tier.vertices) {
                assert_eq!(before.weights, after.weights);
                assert_eq!(before.joints, after.joints);
                assert_eq!(before.uv, after.uv);
                assert_eq!(before.tag, after.tag);
            }
            mesh.tier.vertices
        };
        let first = fitted(42);
        assert_eq!(first, fitted(42));
        let other = fitted(17);
        for i in 0..4 {
            assert_ne!(first[i].pos, other[i].pos);
        }
    }

    #[test]
    fn shoulder_transition_keeps_supported_joints_and_both_charts() {
        use crate::people::CookedTier;
        let shoulder = Vec3::new(0.185, 1.435, 0.);
        let mut sleeve = AgentVertex {
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
            pos: (shoulder + Vec3::new(0.040, 0.012, 0.)).to_array(),
            joints: [J_L_UARM as u8, J_L_CLAV as u8, J_SPINE2 as u8, 0],
            weights: [154, 76, 25, 0],
            ..Default::default()
        };
        let seam = AgentVertex { uv: [65535, 0], ..sleeve };
        let hand = AgentVertex {
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_BODY_SKIN),
            ..sleeve
        };
        let inside = AgentVertex { pos: [0.210, 1.36, 0.], ..sleeve };
        let limited = AgentVertex { weights: [248, 1, 6, 0], ..sleeve };
        sleeve.pos[0] *= -1.;
        sleeve.joints = [crate::pose_pool::J_R_UARM as u8, J_R_CLAV as u8, J_SPINE2 as u8, 0];
        let mut mesh = Mesh {
            tier: CookedTier {
                vertices: vec![seam, AgentVertex { uv: [0, 0], ..seam }, sleeve, hand, inside, limited],
                ..Default::default()
            },
            extra: vec![HeroVertexExtra { morph_vertex: u32::MAX, ..Default::default() }; 6],
            morphs: Default::default(),
        };
        let original = mesh.tier.vertices.clone();
        shoulder_weights(&mut mesh, shoulder);
        let out = &mesh.tier.vertices;
        assert!(out[0].weights[0] > original[0].weights[0]);
        assert_eq!(out[0].weights, out[1].weights);
        assert_eq!(out[0].weights, out[2].weights);
        assert_eq!(out[3..], original[3..]);
        for (before, after) in original.iter().zip(out) {
            assert_eq!(after.weights.map(u16::from).iter().sum::<u16>(), 255);
            assert_eq!(after.weights.map(|w| w != 0), before.weights.map(|w| w != 0));
            assert_eq!(after.joints, before.joints);
            assert_eq!(after.pos, before.pos);
            assert_eq!(after.uv, before.uv);
        }
    }

    #[test]
    fn trouser_rise_keeps_its_winding_during_a_split_stride() {
        // A narrow strip shared by both thighs at the saddle. Its
        // three vertices have different blends of the same joints.
        let sample = |pos, weights| AgentVertex {
            pos,
            joints: [J_PELVIS as u8, J_L_THIGH as u8, J_R_THIGH as u8, 0],
            weights,
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
            ..Default::default()
        };
        let mut strip = [
            sample([0.0002, 0.7956, -0.0031], [138, 70, 47, 0]),
            sample([0., 0.7959, -0.0089], [138, 58, 59, 0]),
            sample([0., 0.7961, -0.0123], [139, 70, 46, 0]),
        ];
        let original = strip;
        for v in &mut strip {
            rise_weights(v, 0.91);
        }
        for (before, after) in original.iter().zip(&strip) {
            assert_eq!(before.joints, after.joints);
            assert_eq!(before.weights.map(|w| w != 0), after.weights.map(|w| w != 0));
            assert_eq!(after.weights.map(u16::from).iter().sum::<u16>(), 255);
        }
        let normal = |[a, b, c]: [Vec3; 3]| (b - a).cross(c - a);
        let rest = normal(strip.map(|v| Vec3::from(v.pos)));
        let posed = normal(strip.map(|v| {
            let p = Vec3::from(v.pos);
            let turn = |angle: f32| {
                let hip = Vec3::Y * 0.91;
                hip + glam::Quat::from_rotation_x(angle) * (p - hip)
            };
            (p * f32::from(v.weights[0])
                + turn(0.55) * f32::from(v.weights[1])
                + turn(-0.12) * f32::from(v.weights[2])) / 255.
        }));
        assert!(posed.dot(rest) > 0.);
    }

    #[test]
    fn mixed_neck_and_arm_triangle_keeps_its_upper_join() {
        let shoulder = Vec3::new(0.185, 1.435, 0.);
        let make = |joint: usize, pos| AgentVertex {
            pos,
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
            weights: [255, 0, 0, 0],
            joints: [joint as u8, 0, 0, 0],
            ..Default::default()
        };
        let tier = super::super::CookedTier {
            vertices: vec![
                make(J_NECK, [0.143, 1.434, 0.081]),
                make(J_NECK, [0.174, 1.434, 0.069]),
                make(J_L_UARM, [0.181, 1.436, 0.064]),
                make(J_L_UARM, [0.183, 1.408, 0.064]),
            ],
            indices: vec![0, 1, 2, 1, 2, 3],
            ..Default::default()
        };
        let mut locked = [false; 4];
        lock_yoke(&tier, shoulder, &mut locked);
        assert_eq!(locked, [true, true, true, false]);
    }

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

        // A shorter authored band on the same rig opens at the throat.
        // Its buried edge, chart seam and neck corrective stay attached.
        let raised = front(4).pos[1];
        mesh.tier.vertices = before.clone();
        mesh.extra = extras.clone();
        for row in 2..7 {
            let start = row * (count + 1);
            for v in &mut mesh.tier.vertices[start..start + count + 1] {
                v.pos[1] -= 0.010;
            }
        }
        roll_band(&mut mesh, neck);
        let after = &mesh.tier.vertices;
        let front = |row: usize| after[row * (count + 1) + count / 4];
        assert!(raised - front(4).pos[1] > 0.020);
        assert!(front(4).pos[1] > front(3).pos[1] && front(4).pos[1] > front(5).pos[1]);
        assert_eq!(after.last(), before.last());
        for row in 0..7 {
            let start = row * (count + 1);
            assert_eq!(after[start].pos, after[start + count].pos);
            assert_eq!(after[start].normal, after[start + count].normal);
            if row < 2 {
                assert_eq!(after[start].pos, before[start].pos);
            }
        }

        // The same rise on a narrower base leaves room for a crew cut.
        // Its throat falls between the standing and scoop necklines.
        let scoop = front(4).pos[1];
        mesh.tier.vertices = before;
        mesh.extra = extras;
        let start = count + 1;
        let center = neck + Vec3::NEG_Z * 0.014;
        for v in &mut mesh.tier.vertices[start..2 * start] {
            let p = Vec3::from(v.pos);
            v.pos = (center + (p - center).with_y(0.) * 0.92).with_y(p.y).to_array();
        }
        let base = mesh.tier.vertices.clone();
        roll_band(&mut mesh, neck);
        let after = &mesh.tier.vertices;
        let front = |row: usize| after[row * start + count / 4];
        assert!(front(4).pos[1] > scoop && front(4).pos[1] < raised);
        assert!(front(4).pos[1] > front(3).pos[1] && front(4).pos[1] > front(5).pos[1]);
        assert!(front(6).pos[2] > base[6 * start + count / 4].pos[2]);
        for i in 0..2 * start {
            assert_eq!(after[i].pos, base[i].pos);
        }
        assert_eq!(after.last(), base.last());
        for row in 0..7 {
            assert_eq!(after[row * start].pos, after[row * start + count].pos);
            assert_eq!(after[row * start].normal, after[row * start + count].normal);
        }

        // An exposed head join should sit below the crest. The lower
        // fold, inner radius, and face boundary stay at the source fit.
        let previous = [front(2).pos, front(6).pos];
        mesh.tier.vertices = base.clone();
        let mut throat = base[0];
        throat.pos = (center + Vec3::Z * 0.065 + Vec3::Y * 0.018).to_array();
        throat.tag = crate::tag_with_role(0, 0, crate::M_ROLE_FACE_SKIN);
        mesh.tier.vertices.push(throat);
        mesh.extra.push(mesh.extra[0]);
        roll_band(&mut mesh, neck);
        let after = &mesh.tier.vertices;
        assert_eq!(after.last(), Some(&throat));
        assert!(after[4 * start + count / 4].pos[1] > throat.pos[1]);
        assert_eq!(after[6 * start + count / 4].pos[2], previous[1][2]);
        assert_eq!(after[2 * start + count / 4].pos, previous[0]);
        mesh.extra.pop();

        // A second chest-rigid strip occupies the front of a hooded top.
        // Lift the lip away from it without moving its anchor.
        mesh.tier.vertices = base;
        let mut hood = mesh.tier.vertices[0];
        hood.pos = (center + Vec3::Z * 0.090).to_array();
        hood.joints[0] = J_SPINE2 as u8;
        mesh.tier.vertices.push(hood);
        mesh.extra.push(mesh.extra[0]);
        roll_band(&mut mesh, neck);
        let after = &mesh.tier.vertices;
        assert_eq!(after.last(), Some(&hood));
        assert!(after[4 * start + count / 4].pos[1] > raised);
        assert_eq!(after[2 * start].pos, after[2 * start + count].pos);
    }
}
