// SPDX-License-Identifier: Apache-2.0
//! Apply a rest edit to registered corners. Rotate normal differentials by
//! the same change of tangent frame as their authored base normals.
use crate::mapping::Head;
use anyhow::{Result, ensure};
use eo_agents::dna::Model;
use glam::{Quat, Vec3, Vec4};

pub fn xyz(data: &[u8]) -> Vec3 {
    let v = |i| f32::from_le_bytes(data[i..i + 4].try_into().unwrap());
    Vec3::new(v(0), v(4), v(8))
}

pub fn put(data: &mut [u8], p: Vec3) {
    for (b, x) in data[..12].chunks_exact_mut(4).zip(p.to_array()) {
        b.copy_from_slice(&x.to_le_bytes());
    }
}

fn turn(before: Vec3, after: Vec3) -> Result<Quat> {
    let Some(a) = before.try_normalize() else {
        return Ok(Quat::IDENTITY);
    };
    let Some(b) = after.try_normalize() else {
        anyhow::bail!("lost rest surface normal")
    };
    ensure!(a.dot(b) > 0., "inverted normal during rest fit");
    Ok(Quat::from_rotation_arc(a, b))
}

// The two sides of a narrow lip fold can share a shading normal even
// when their triangle normals point in opposite directions. Summing
// areas first makes their mean flip as the two widths change. Transfer
// the rotation of each triangle and weight it by its ORIGINAL area. All
// legal rotations are shorter than 90 degrees, in the same hemisphere.
pub(super) fn weighted_turn(a: Vec3, b: Vec3) -> Result<Vec4> {
    let q = turn(a, b)?;
    ensure!(q.w > 0., "ambiguous normal rotation");
    Ok(Vec4::from_array(q.to_array()) * a.length())
}

pub(super) fn orientation(sum: Vec4) -> Quat {
    if sum == Vec4::ZERO {
        // A corner belonging solely to zero-area faces has no tangent frame.
        Quat::IDENTITY
    } else {
        Quat::from_array(sum.normalize().to_array())
    }
}

pub fn apply(data: &mut [u8], head: &Head, model: &Model, new: &[Vec3]) -> Result<()> {
    let n = head.points.len();
    ensure!(
        new.len() == n
            && new
                .iter()
                .all(|p| p.is_finite() && p.abs().max_element() <= 3.),
        "fitted head dimensions"
    );
    let groups = head.normal_groups(model);
    let mut changes = vec![Vec4::ZERO; n];
    for &tri in &head.triangles {
        let normal = |p: &[Vec3]| {
            let [a, b, c] = tri.map(|i| p[i]);
            (b - a).cross(c - a)
        };
        let a = normal(&head.points);
        let b = normal(new);
        if a.length_squared() < 1e-23 {
            continue;
        }
        ensure!(
            a.dot(b) > 0. && b.length_squared() >= 0.04 * a.length_squared(),
            "fitted triangle {tri:?} reverses or collapses"
        );
        let weighted = weighted_turn(a, b)?;
        for i in tri {
            changes[groups[i]] += weighted;
        }
    }
    let mut rotations = Vec::with_capacity(n);
    let (points, rest) = data[16..].split_at_mut(52 * n);
    for (i, v) in points.chunks_exact_mut(52).enumerate() {
        let q = orientation(changes[groups[i]]);
        rotations.push(q);
        let normal = q * xyz(&v[12..]);
        ensure!(
            normal.is_finite() && (normal.length_squared() - 1.).abs() < 0.002,
            "bad fitted normal"
        );
        put(v, new[i]);
        put(&mut v[12..], normal);
    }
    let morphs = &mut rest[head.triangles.len() * 12..];
    for delta in morphs.chunks_exact_mut(32) {
        let i = u32::from_le_bytes(delta[..4].try_into()?) as usize;
        ensure!(i < n, "invalid morph vertex");
        let dn = rotations[i] * xyz(&delta[20..]);
        ensure!(
            dn.is_finite() && dn.length() <= 2.001,
            "invalid fitted normal change"
        );
        put(&mut delta[20..], dn);
    }
    Ok(())
}

pub fn translate(data: &mut [u8], points: &mut [Vec3], shift: Vec3) -> Result<()> {
    ensure!(
        shift.is_finite() && shift.length() <= 0.4,
        "invalid stature shift"
    );
    for (v, p) in data[16..].chunks_exact_mut(52).zip(points) {
        *p += shift;
        put(v, *p);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folded_lip_retains_its_direction_when_opposite_sides_trade_widths() {
        let a = Vec3::Y * 1.05e-7;
        let b = -Vec3::Y * 9.5e-8;
        let c = Quat::from_rotation_z(0.115) * Vec3::Y;
        let d = c * 9.5e-8;
        let e = -c * 1.05e-7;
        assert!(turn(a + b, d + e).is_err());
        let q = orientation(weighted_turn(a, d).unwrap() + weighted_turn(b, e).unwrap());
        assert!((q * Vec3::Y).distance(c) < 1e-6);
        assert!(weighted_turn(a, -a).is_err());
    }

    #[test]
    fn pose_normal_differentials_rotate_without_rescaling() {
        let a = Vec3::new(0.4, 0.2, 0.1).normalize();
        let b = Vec3::new(0.1, 0.2, 0.4).normalize();
        let rotation = turn(a, b).unwrap();
        let delta = Vec3::new(0.1, -0.2, 0.);
        assert!((rotation * a).distance(b) < 1e-6);
        assert!(((rotation * delta).length() - delta.length()).abs() < 1e-6);
        assert!(turn(a, -a).is_err());
    }
}
