// SPDX-License-Identifier: Apache-2.0
//! The V1 garment and measured lower neck use different mixes of the
//! spine, neck and clavicle. Give the front shoulder panel room to turn
//! with the skin. Work on the verified garment before tangent generation.
use super::{VERTEX, write, xyz};
use crate::pose_pool::{J_L_CLAV, J_L_UARM, J_NECK, J_R_CLAV, J_R_UARM};
use anyhow::{Result, ensure};
use glam::Vec3;

// The first tested allowance that cleared the measured twisting pose
// without moving the collar opening, skin, joint weights or UVs.
const EASE_M: f32 = 0.002;

fn fade(value: f32) -> f32 {
    let u = value.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

/// Taper from the front shoulder to the collar, sleeve and chest.
/// Express the support in the actor's own clavicle span. The same
/// position always receives the same offset on split UV and lining rows.
fn allowance(p: Vec3, bind: &[[f32; 3]; 55], neck_skin: &[(usize, Vec3, Vec3)]) -> Vec3 {
    let (clavicle, arm) = if p.x >= 0. {
        (J_L_CLAV, J_L_UARM)
    } else {
        (J_R_CLAV, J_R_UARM)
    };
    let clav = Vec3::from(bind[clavicle]);
    let span = clav.distance(Vec3::from(bind[arm]));
    if span < 0.05 {
        return Vec3::ZERO;
    }
    let x = p.x.abs() / span;
    let y = (p.y - clav.y) / span;
    let z = (p.z - clav.z) / span;
    let neck = (bind[J_NECK][1] - clav.y) / span;
    let weight = fade((x - 0.3) / 0.25)
        * fade((1.2 - x) / 0.2)
        * fade((y + 0.2) / 0.3)
        * fade((neck + 0.3 - y) / 0.25)
        * fade((z + 0.1) / 0.2)
        * fade((0.7 - z) / 0.3);
    if weight <= 0. {
        return Vec3::ZERO;
    }
    // Require actual skin support close to the garment. A short neck
    // insert or a different cut should not expand the free sleeve.
    let distance = neck_skin
        .iter()
        .map(|(_, q, _)| p.distance_squared(*q))
        .fold(f32::INFINITY, f32::min)
        .sqrt();
    let support = fade((0.04 - distance) / 0.02);
    (Vec3::Y + Vec3::Z).normalize() * (weight * support * EASE_M)
}

pub(super) fn ease(
    bytes: &mut [u8],
    bind: &[[f32; 3]; 55],
    neck_skin: &[(usize, Vec3, Vec3)],
) -> Result<()> {
    let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let vertices = &mut bytes[16..16 + n * VERTEX];
    for row in vertices.chunks_exact_mut(VERTEX) {
        // Match both the compact wardrobe chart and the HD top page.
        // Never extend the colour chart to the shorts or another part.
        let u = f32::from_le_bytes(row[32..36].try_into()?);
        let v = f32::from_le_bytes(row[36..40].try_into()?);
        if row[51] != 0x59
            || row[48] != 127
            || !(0.5..0.75).contains(&u)
            || !(0.0..0.25).contains(&v)
        {
            continue;
        }
        let p = xyz(row);
        ensure!(p.is_finite(), "nonfinite shoulder panel");
        let delta = allowance(p, bind, neck_skin);
        if delta != Vec3::ZERO {
            write(row, p + delta);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metahuman_shoulder_panel_preserves_seams_and_non_garment_rows() {
        let mut bind = crate::npc_live_motion::canonical_bip_bind();
        for (clav, arm, sign) in [(J_L_CLAV, J_L_UARM, 1.), (J_R_CLAV, J_R_UARM, -1.)] {
            bind[clav] = [0., 1.45, -0.04];
            bind[arm] = [sign * 0.15, 1.45, -0.04];
        }
        bind[J_NECK] = [0., 1.52, -0.04];
        let point = Vec3::new(0.11, 1.49, 0.);
        let neck = [(0, point - Vec3::Y * 0.005, Vec3::Y)];
        let mut bytes = b"EOH1".to_vec();
        for size in [5u32, 3, 0] {
            bytes.extend(size.to_le_bytes());
        }
        let mut row = [0u8; VERTEX];
        row[32..36].copy_from_slice(&0.6f32.to_le_bytes());
        row[36..40].copy_from_slice(&0.1f32.to_le_bytes());
        row[48] = 127;
        row[51] = 0x59;
        write(&mut row, point);
        bytes.extend(row);
        row[24..28].copy_from_slice(&0.2f32.to_le_bytes());
        bytes.extend(row);
        row[48] = 128;
        bytes.extend(row);
        row[48] = 127;
        write(&mut row, point.with_x(0.));
        bytes.extend(row);
        write(&mut row, point.with_x(-point.x));
        bytes.extend(row);
        for id in [0u32, 1, 2] {
            bytes.extend(id.to_le_bytes());
        }
        let before = bytes.clone();
        ease(&mut bytes, &bind, &neck).unwrap();
        for i in [0, 1] {
            let at = 16 + i * VERTEX;
            let delta = xyz(&bytes[at..]) - point;
            assert!((delta.length() - EASE_M).abs() < 1e-6);
            assert!(delta.y > 0. && delta.z > 0.);
            bytes[at..at + 12].copy_from_slice(&before[at..at + 12]);
        }
        assert_eq!(before, bytes);
        ease(&mut bytes, &bind, &[]).unwrap();
        assert_eq!(before, bytes);
    }
}
