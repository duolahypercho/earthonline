// SPDX-License-Identifier: Apache-2.0
//! Transfer the short-scale flow of the measured forehead hairs to the
//! wide locks. The rest of each section follows its authored long guide.
use super::Cut;
use glam::Vec3;

pub(crate) struct Lead {
    pub root: Vec3,
    pub departure: Vec3,
    pub bend: Vec3,
}

pub(crate) fn shape(cut: &mut Cut, leads: &[Lead]) {
    if leads.is_empty() {
        return;
    }
    let tension = if cut.tied { 0.45 } else { 1. };
    for &(start, [across, along]) in &cut.sheets {
        let stride = across + 1;
        let rows = &mut cut.vertices[start as usize..][..stride * (along + 1)];
        let root = (rows[0].p + rows[across].p) * 0.5;
        if rows[0].root_to_tip != 0. || root.z < 0.22 || root.y < 0.32 {
            continue;
        }
        let normal = root.normalize_or(Vec3::Z);
        let side = (rows[across].p - rows[0].p).normalize_or(Vec3::X);
        // Choose by scalp direction. The unpinned crown is substantially
        // farther out than the measured root, even in the same direction.
        let closest = leads
            .iter()
            .map(|lead| {
                (
                    lead,
                    lead.root.normalize_or(Vec3::Z).distance_squared(normal),
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((lead, d)) = closest else { continue };
        if d > 0.015 {
            continue;
        }
        let offset = (lead.root - root)
            .reject_from_normalized(normal)
            .clamp_length_max(0.025);
        let lean = lead.departure.normalize_or_zero().dot(side);
        let bow = lead.bend.dot(normal).clamp(-0.04, 0.04);
        let mut last = 0;
        for (j, row) in rows.chunks_exact_mut(stride).enumerate() {
            let t = row[0].root_to_tip;
            if t >= 0.42 {
                break;
            }
            last = j;
            let h = t / 0.42;
            let follow = (1. - h).powi(2) * (1. + 2. * h);
            let turn = 16. * h * h * (1. - h).powi(2);
            let lateral = row[across].p - row[0].p;
            for v in row {
                let u = v.uv.x;
                let ridge = 4. * u * (1. - u);
                // The two margins keep their overlap. The blades between
                // them roll in opposite directions as the section develops.
                let roll = (2. * u - 1.) * lean * 0.021 + 0.011 + 0.21 * bow;
                v.p += offset * (0.36 * follow * tension);
                v.p += (lateral * (0.10 * lean) + normal * roll) * (ridge * turn * tension);
            }
        }
        for j in 0..=(last + 1).min(along) {
            for col in 0..stride {
                let k = j * stride + col;
                let tangent = rows[(j + 1).min(along) * stride + col].p
                    - rows[j.saturating_sub(1) * stride + col].p;
                let across = rows[j * stride + (col + 1).min(across)].p
                    - rows[j * stride + col.saturating_sub(1)].p;
                rows[k].along = tangent.normalize_or(rows[k].along);
                rows[k].normal = rows[k].along.cross(across).normalize_or(rows[k].normal);
            }
        }
    }
    cut.crown_fit = true;
}
