//! Lower lashes on paired resident portraits. Find the roll from the wet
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
