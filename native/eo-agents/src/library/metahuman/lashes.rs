//! Lashes on paired resident portraits. Find the roll from the wet
//! margin into the outer lid in the fitted skin. The full live mesh owns the
//! ribbons. The reduced live mesh and the three crowd tiers omit them.
use super::{FaceKey, Hero, HeroVertexExtra, Mesh, envelope};
use crate::human_dna::splitmix64;
use crate::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R};
use crate::pose_pool::J_HEAD;
use crate::vehicles::pack_normal;
use crate::{M_ROLE_BROW_LASH, tag_with_role};
use glam::Vec3;

fn roots(mesh: &Mesh, eye: [f32; 4], side: f32) -> Option<Vec<usize>> {
    let center = Vec3::from_slice(&eye);
    let radius = eye[3];
    let vertices = &mesh.tier.vertices;
    let local = |i: usize| (Vec3::from(vertices[i].pos) - center) / radius;
    let mut globe = false;
    let mut upper = false;
    for (i, extra) in mesh.extra.iter().enumerate() {
        let p = local(i);
        if p.length_squared() > 4.0 {
            continue;
        }
        match extra.attrs {
            [156, _, _, 0x54 | 0x55] => globe = true,
            [0x43, 0, _, 0x87] if p.y < -0.13 => return None,
            [0x43, 0, _, 0x87] if p.y > 0.0 => upper = true,
            _ => {}
        }
    }
    if !globe || !upper {
        return None;
    }

    // A short edge across the roll changes the upward normal component
    // through 0.08. The upper endpoint sits at the outer edge of the shelf.
    // Keep both canthi clear and exclude the buried skin behind the globe.
    let mut roots = Vec::new();
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !ids
            .iter()
            .all(|&i| matches!(mesh.extra[i].attrs, [158, _, _, 0x11]))
        {
            continue;
        }
        for i in ids {
            let v = &vertices[i];
            if !(10..75).contains(&v.normal[1])
                || v.normal[2] <= 84
                || v.joints[0] as usize != J_HEAD
                || v.weights[0] != 255
            {
                continue;
            }
            let p = local(i);
            if !(-0.68..=0.80).contains(&(side * p.x))
                || !(-0.68..=-0.27).contains(&p.y)
                || p.z <= 0.56
            {
                continue;
            }
            if ids.iter().any(|&j| {
                let d = p - local(j);
                vertices[j].normal[1] < 10
                    && d.x.abs() < 0.04
                    && d.y > 0.0
                    && d.y < 0.06
                    && d.z.abs() < 0.05
            }) {
                roots.push(i);
            }
        }
    }
    roots.sort_unstable_by(|&a, &b| vertices[a].pos[0].total_cmp(&vertices[b].pos[0]));
    roots.dedup();
    if !(8..=20).contains(&roots.len())
        || roots.windows(2).any(|pair| {
            let gap = local(pair[1]).x - local(pair[0]).x;
            !(0.05..=0.18).contains(&gap)
        })
    {
        return None;
    }
    let blink = if side > 0.0 {
        AK_EYE_BLINK_L
    } else {
        AK_EYE_BLINK_R
    };
    roots
        .iter()
        .all(|&i| {
            let Some(header) = mesh.morphs.headers.get(mesh.extra[i].morph_vertex as usize) else {
                return false;
            };
            let start = header.delta_offset as usize;
            mesh.morphs.deltas[start..start + header.delta_count as usize]
                .iter()
                .any(|d| d.shape_and_dx as u16 as usize == blink)
        })
        .then_some(roots)
}

// Follow the two sides of each source ribbon by their UV edges. The
// vertices of a strand need not be contiguous or in increasing v order.
fn upper_ribbons(mesh: &Mesh) -> Option<Vec<Vec<[usize; 2]>>> {
    use std::collections::BTreeMap;
    let mut across = BTreeMap::new();
    let mut along = BTreeMap::new();
    let vertices = &mesh.extra;
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        if !ids
            .iter()
            .all(|&i| matches!(mesh.extra[i].attrs, [0x43, _, _, 0x87]))
        {
            continue;
        }
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let [u, v] = vertices[a].hd_uv;
            let [x, y] = vertices[b].hd_uv;
            if v == y && u != x {
                let (lo, hi) = if u == 0 && x == u16::MAX {
                    (a, b)
                } else if x == 0 && u == u16::MAX {
                    (b, a)
                } else {
                    return None;
                };
                if across.insert(lo, hi).is_some_and(|j| j != hi) {
                    return None;
                }
            }
            if u == 0 && x == 0 {
                let (lo, hi) = if v < y { (a, b) } else { (b, a) };
                if v == y {
                    return None;
                }
                along
                    .entry(lo)
                    .and_modify(|next| *next = None)
                    .or_insert(Some(hi));
            }
        }
    }
    let mut ribbons = Vec::new();
    'strands: for &root in across.keys().filter(|&&i| vertices[i].hd_uv[1] == 0) {
        let mut rows = Vec::new();
        let mut i = root;
        loop {
            rows.push([i, *across.get(&i)?]);
            if vertices[i].hd_uv[1] == u16::MAX {
                break;
            }
            let Some(&Some(next)) = along.get(&i) else {
                continue 'strands;
            };
            i = next;
        }
        if rows.len() < 3 {
            return None;
        }
        ribbons.push(rows);
    }
    Some(ribbons)
}

// The measured ribbons share the lid's translation. Preserve their
// anchors and fan, lifting the shafts on opening and returning to the
// authored sweep on closure. Paired heads have their own fitted strips.
pub(super) fn lift_upper(mesh: &mut Mesh, hero: &Hero) {
    let Some(ribbons) = upper_ribbons(mesh) else {
        return;
    };
    let mut owners = vec![0usize; mesh.morphs.headers.len()];
    for &header in &mesh.morphs.vertex_header {
        if let Some(n) = owners.get_mut(header as usize) {
            *n += 1;
        }
    }
    for rows in ribbons {
        let center = |[a, b]: [usize; 2]| {
            (Vec3::from(mesh.tier.vertices[a].pos) + Vec3::from(mesh.tier.vertices[b].pos)) * 0.5
        };
        let root = center(rows[0]);
        let eye = hero.eyes[usize::from(root.x < 0.0)];
        let local = root - Vec3::from_slice(&eye);
        if eye[3] <= 0.0 || local.y < -0.13 * eye[3] || local.z < 0.3 * eye[3] {
            continue;
        }
        let blink = if root.x > 0.0 { AK_EYE_BLINK_L } else { AK_EYE_BLINK_R };
        let shaft = center(rows[rows.len() - 1]) - root;
        if shaft.z <= 0.0 {
            continue;
        }
        // The inner and outer ends of the fan turn out towards the
        // canthi. Use the source's own curvature and preserve its length.
        let lateral = (local.x / eye[3]).abs().min(1.0);
        let angle = (0.30 - shaft.y.atan2(shaft.z)).clamp(0.0, 0.56)
            * (1.0 - lateral * lateral);
        if angle <= 0.0 {
            continue;
        }
        let extra = &mesh.extra;
        let headers = &mesh.morphs.headers;
        let header = |i: usize| extra[i].morph_vertex as usize;
        let range = |i: usize| {
            let h = headers[header(i)];
            let start = h.delta_offset as usize;
            start..start + h.delta_count as usize
        };
        if rows.iter().flatten().any(|&i| {
            owners.get(header(i)) != Some(&1)
                || !mesh.morphs.deltas[range(i)].iter().any(|d| {
                    let (key, p, _) = crate::morphs::unpack_morph_delta(*d);
                    key as usize == blink && p.y < -0.16 * eye[3]
                })
        }) {
            continue;
        }
        let [a, b] = rows[0];
        let span = Vec3::from(mesh.tier.vertices[b].pos) - Vec3::from(mesh.tier.vertices[a].pos);
        let axis = span.normalize_or_zero();
        if axis.x.abs() < 0.50 {
            continue;
        }
        let rotation = glam::Quat::from_axis_angle(axis, -angle.copysign(axis.x));
        for &i in rows.iter().flatten() {
            let h = mesh.morphs.headers[mesh.extra[i].morph_vertex as usize];
            let start = h.delta_offset as usize;
            let span = start..start + h.delta_count as usize;
            let vertex = &mut mesh.tier.vertices[i];
            let origin = Vec3::from(vertex.pos);
            let normal = envelope::normal(vertex);
            let point = root + rotation * (origin - root);
            let rotated = rotation * normal;
            vertex.pos = point.to_array();
            vertex.normal = pack_normal(rotated);
            let tangent = &mut mesh.extra[i].tangent;
            let [x, y, z, sign] = *tangent;
            *tangent = pack_normal(rotation * Vec3::new(x as f32, y as f32, z as f32));
            tangent[3] = sign;
            for d in &mut mesh.morphs.deltas[span] {
                let (key, dp, dn) = crate::morphs::unpack_morph_delta(*d);
                if key as usize == blink {
                    *d = crate::morphs::pack_morph_delta(key, dp + origin - point, dn + normal - rotated);
                }
            }
        }
    }
}

pub(super) fn upper(mesh: &mut Mesh, hero: &Hero) {
    let eyes = hero.eyes;
    if eyes.iter().any(|v| v[3] <= 0.0) {
        return;
    }
    let Some(ribbons) = upper_ribbons(mesh) else {
        return;
    };
    // Only update source rows owned by individual lash vertices. Shared
    // morph headers may drive unrelated surfaces on other head packs.
    let mut unique = vec![0usize; mesh.morphs.headers.len()];
    for &header in &mesh.morphs.vertex_header {
        if let Some(n) = unique.get_mut(header as usize) {
            *n += 1;
        }
    }
    for eye in eyes {
        let center = Vec3::from_slice(&eye);
        let radius = eye[3];
        let vertices = &mesh.tier.vertices;
        let local = |i: usize| (Vec3::from(vertices[i].pos) - center) / radius;
        let blink = if center.x > 0.0 {
            AK_EYE_BLINK_L
        } else {
            AK_EYE_BLINK_R
        };
        let mut rim = Vec::new();
        for (i, extra) in mesh.extra.iter().enumerate() {
            if !matches!(extra.attrs, [158, _, _, 0x11]) {
                continue;
            }
            let p = local(i);
            let v = &vertices[i];
            if p.x.abs() > 1.25
                || !(-0.13..0.58).contains(&p.y)
                || p.z < 0.30
                || v.joints[0] as usize != J_HEAD
                || v.weights[0] != 255
                || !(-70..62).contains(&v.normal[1])
                || v.normal[2] < 72
            {
                continue;
            }
            let Some(header) = mesh.morphs.headers.get(extra.morph_vertex as usize) else {
                continue;
            };
            let start = header.delta_offset as usize;
            if mesh.morphs.deltas[start..start + header.delta_count as usize]
                .iter()
                .any(|&d| {
                    let (key, offset, _) = crate::morphs::unpack_morph_delta(d);
                    key as usize == blink && offset.y < -0.28 * radius
                })
            {
                rim.push(i);
            }
        }
        let mut matches = Vec::new();
        for rows in &ribbons {
            if rows
                .iter()
                .flatten()
                .any(|&i| unique.get(mesh.extra[i].morph_vertex as usize) != Some(&1))
            {
                continue;
            }
            let [a, b] = rows[0];
            let root = (local(a) + local(b)) * 0.5;
            if root.x.abs() > 1.24 || root.y < -0.13 || root.z < 0.28 {
                continue;
            }
            let Some(&home) = rim.iter().min_by(|&&i, &&j| {
                local(i)
                    .distance_squared(root)
                    .total_cmp(&local(j).distance_squared(root))
            }) else {
                continue;
            };
            if local(home).distance(root) > 0.13 {
                continue;
            }
            matches.push((rows, home));
        }
        for (rows, home) in matches {
            fit_upper(mesh, rows, home, radius);
        }
    }
}

fn fit_upper(mesh: &mut Mesh, rows: &[[usize; 2]], home: usize, radius: f32) {
    let v = mesh.tier.vertices[home];
    let anchor = Vec3::from(v.pos);
    let normal = envelope::normal(&v);
    let axis = Vec3::new(1.0, 0.0, -normal.x / normal.z).normalize();
    let mut tangent = pack_normal(axis);
    tangent[3] = -127;
    let center = |[a, b]: [usize; 2]| {
        (Vec3::from(mesh.tier.vertices[a].pos) + Vec3::from(mesh.tier.vertices[b].pos)) * 0.5
    };
    let root = center(rows[0]);
    let shaft = center(rows[rows.len() - 1]) - root;
    let mm = radius / 14.6;
    let length = shaft.length();
    // A small slide along the rim preserves sub-vertex spacing.
    let spread = 0.12 * mm * normal.z;
    let shift = (root - anchor).dot(axis).clamp(-spread, spread);
    let origin = anchor + axis * shift;
    if length < 3.0 * mm || length > 14.0 * mm {
        return;
    }
    // Preserve the source fan and length variation. Curl away from the
    // lid instead of pointing the narrow edge of the card at the camera.
    let lift = (0.24 * length + 0.42 * shaft.y).clamp(1.1 * mm, 4.0 * mm);
    let width = 0.34 * mm;
    let reach = shaft.z.max(0.58 * length);
    let root_header = mesh.extra[home].morph_vertex;

    let range = |i: usize| {
        let h = mesh.morphs.headers[mesh.extra[i].morph_vertex as usize];
        let start = h.delta_offset as usize;
        start..start + h.delta_count as usize
    };
    let lid = mesh.morphs.deltas[range(home)].to_vec();
    let first = mesh.morphs.deltas[range(rows[0][0])].to_vec();
    let last = mesh.morphs.deltas[range(rows[rows.len() - 1][0])].to_vec();
    let find = |row: &[crate::HeroMorphDelta], key: u16| {
        row.iter()
            .find(|d| d.shape_and_dx as u16 == key)
            .map(|d| crate::morphs::unpack_morph_delta(*d).1)
            .unwrap_or(Vec3::ZERO)
    };
    for &[a, b] in rows {
        let t = f32::from(mesh.extra[a].hd_uv[1]) / 65535.0;
        // The root follows the skin exactly. Interpolate the source tip’s
        // rotation relative to its own root, preserving the downward sweep
        // on closure without a bend at the first free knot.
        let header = if t == 0.0 {
            root_header
        } else {
            mesh.extra[a].morph_vertex
        };
        if t > 0.0 {
            let h = mesh.morphs.headers[header as usize];
            let start = h.delta_offset as usize;
            for delta in &mut mesh.morphs.deltas[start..start + h.delta_count as usize] {
                let (key, _, n) = crate::morphs::unpack_morph_delta(*delta);
                let tilt = find(&last, key) - find(&first, key);
                *delta =
                    crate::morphs::pack_morph_delta(key, find(&lid, key) + tilt * (t * 0.78), n);
            }
        }
        let position = origin + Vec3::new(shaft.x * t, lift * t * (0.28 + 0.72 * t), reach * t);
        let forward = Vec3::new(shaft.x, lift * (0.28 + 1.44 * t), reach);
        let normal = pack_normal(forward.cross(axis));
        for (i, s) in [(a, -1.0), (b, 1.0)] {
            mesh.tier.vertices[i].pos = (position + axis * (s * width * 0.5)).to_array();
            mesh.tier.vertices[i].normal = normal;
            mesh.extra[i].tangent = tangent;
            mesh.extra[i].morph_vertex = header;
            mesh.morphs.vertex_header[i] = header;
        }
    }
}

fn ribbon(mesh: &mut Mesh, root: usize, eye: [f32; 4], side: f32, seed: u64, blade: u64) {
    let v = mesh.tier.vertices[root];
    let extra = mesh.extra[root];
    let [u, v_uv] = extra.hd_uv;
    let id = splitmix64(seed ^ (u64::from(u) << 16) ^ u64::from(v_uv) ^ blade);
    let sample = |shift| ((id >> shift) as u8) as f32 / 255.0;
    let x = side * (v.pos[0] - eye[0]) / eye[3];
    let mm = eye[3] / 14.6;
    let scale = (0.82 + 0.28 * sample(8)) * (0.86 + 0.23 * x.max(0.0));
    // Shorter than the upper fringe. Fan two fibres from the same follicle
    // with a downward curl and a widening sweep toward the temple.
    let fan = (blade as f32 * 2.0 - 1.0) * 0.24 + (sample(16) - 0.5) * 0.36;
    let tip = Vec3::new(
        side * (2.8 * x + fan),
        -(1.97 + 0.73 * sample(24)),
        2.42 - 0.42 * x.abs(),
    ) * (mm * scale);
    let normal = envelope::normal(&v);
    let axis = Vec3::new(1.0, 0.0, -normal.x / normal.z).normalize();
    let half_width = axis * (0.5 * mm * (0.25 + 0.06 * sample(32)));
    let mut tangent = pack_normal(axis);
    tangent[3] = -127;
    let base = mesh.tier.vertices.len() as u32;
    for (row, t) in [0.0, 0.5, 1.0].into_iter().enumerate() {
        let center = Vec3::from(v.pos) + tip * Vec3::new(t, t * (0.36 + 0.64 * t), t);
        let along = tip * Vec3::new(1.0, 0.36 + 1.28 * t, 1.0);
        let normal = pack_normal(along.cross(axis));
        for across in [-1.0, 1.0] {
            let uv = [
                if across < 0.0 { 0 } else { u16::MAX },
                [0, 32768, u16::MAX][row],
            ];
            mesh.tier.vertices.push(crate::AgentVertex {
                pos: (center + half_width * across).to_array(),
                normal,
                uv,
                tag: tag_with_role(0, 0, M_ROLE_BROW_LASH),
                ..v
            });
            mesh.extra.push(HeroVertexExtra {
                tangent,
                attrs: [0x43, [0, 128, 255][row], id as u8, 0x87],
                hd_uv: uv,
                morph_vertex: extra.morph_vertex,
            });
            // Reuse the skin's exact sparse header. Neither gaze bones nor
            // independently rounded blink/width deltas can pull the root off.
            mesh.morphs.vertex_header.push(extra.morph_vertex);
        }
    }
    for a in [base, base + 2] {
        mesh.tier
            .indices
            .extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
    }
}

/// Return the number of appended indices, so the crowd tiers can truncate
/// them together with the full haircut. Reject incomplete pairs atomically.
pub(super) fn add(mesh: &mut Mesh, hero: &Hero, face: &FaceKey) -> usize {
    let [left, right] = hero.eyes;
    if left[0] <= 0.0 || right[0] >= 0.0 {
        return 0;
    }
    let (Some(l), Some(r)) = (roots(mesh, left, 1.0), roots(mesh, right, -1.0)) else {
        return 0;
    };
    let count = (l.len() + r.len()) * 2;
    // The full resident budget includes the selected haircut. Do not borrow
    // from the reduced live or crowd tiers to fit additional fibres.
    if mesh.tier.indices.len() / 3 + 4 * count > 125_000 {
        return 0;
    }
    let seed = face.identity ^ face.seed.rotate_left(24);
    for (eye, side, roots) in [(left, 1.0, l), (right, -1.0, r)] {
        for i in roots {
            for blade in 0..2 {
                ribbon(mesh, i, eye, side, seed, blade);
            }
        }
    }
    count * 12
}
