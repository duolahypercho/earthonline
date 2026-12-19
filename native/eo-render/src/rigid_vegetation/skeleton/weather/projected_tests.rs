//! Real site wind tests. No sky, app or live-renderer dependency.
use super::*;
use crate::rigid_vegetation::{
    assembly::wind::directional::{Exposure, Provider},
    skeleton::Skeleton,
    source::VerifiedFig,
};
use anyhow::Context;
use glam::{DVec3, Mat3};

fn provider() -> Result<Provider> {
    let mut depth = [0.; 9];
    depth[1] = -2.0_f64.ln() / 0.4886025119;
    let row = Exposure {
        fit: None,
        projected: [2., 0.5, 0.5, 0., 0., 0.],
        offsets_m: [[0.1, 0.2, 0.3], [0.; 3], [0.; 3]],
        depth,
        analytic: true,
    };
    Provider::from_bake(&row, 1., 1., DVec3::ZERO)
}
fn element() -> Element {
    Element {
        axis: Vec3::Y,
        lever_m: Vec3::ZERO,
        apparent_m_s: Vec3::NEG_Z * 10.,
        area_m2: 1.,
        drag_coefficient: 1.,
        shedding: 0.,
    }
}
#[test]
fn signed_rotation_and_changing_flow_share_the_previous_attachment() -> Result<()> {
    let p = provider()?;
    // The site's local +X faces world -Z. The depth is directional in world XZ.
    let old = rotate_about(
        IDENTITY,
        Vec3::ZERO,
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
    );
    let to_parent = Mat3::IDENTITY;
    let base = Vec3::new(-0.1, 0.4, 0.03);
    let tip = Vec3::Y;
    let mut down = element();
    assert!(apply_projection(
        &p,
        old,
        base,
        tip,
        Vec3::NEG_Z,
        to_parent,
        &mut down
    )?);
    assert!((down.area_m2 - 0.5f32.sqrt()).abs() < 1e-6);
    let expected = Vec3::new(0.2, 1.3, -0.1) - base;
    assert!(down.lever_m.distance(expected) < 1e-6);
    let mut up = element();
    assert!(apply_projection(
        &p,
        old,
        base,
        tip,
        Vec3::Z,
        to_parent,
        &mut up
    )?);
    assert!((2. * down.area_m2 - up.area_m2).abs() < 1e-6);
    let mut torque = Torque::default();
    torque.accumulate_projected(down)?;
    let expected_drag = expected.cross(Vec3::NEG_Z) * (61.25 * down.area_m2);
    assert!(torque.drag.distance(expected_drag) < 2e-5);
    Ok(())
}

#[test]
fn matched_tip_velocity_has_no_torque_and_invalid_flow_fails_closed() -> Result<()> {
    let p = provider()?;
    let mut e = element();
    let tip = Vec3::Y;
    let base = Vec3::ZERO;
    let incoming = Vec3::new(2., 0., -3.);
    for v in [incoming - incoming, Vec3::X * 0.0005] {
        assert!(!apply_projection(
            &p,
            IDENTITY,
            base,
            tip,
            v,
            Mat3::IDENTITY,
            &mut e
        )?);
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(
            apply_projection(
                &p,
                IDENTITY,
                base,
                tip,
                Vec3::splat(invalid),
                Mat3::IDENTITY,
                &mut e
            )
            .is_err()
        );
    }
    assert_eq!(e.lever_m, Vec3::ZERO);
    assert_eq!(e.area_m2, 1.);
    Ok(())
}

#[test]
#[ignore = "requires installed, verified fig geometry"]
fn measured_loads_keep_the_surveyed_sweep_and_every_joint_across_frame_rates() -> Result<()> {
    let fig = VerifiedFig::load()?.context("missing verified fig")?;
    let source = Skeleton::from_fig(&fig)?;
    assert!(source.exposure.is_none());
    let rig = source.prepare_exposure(&fig)?;
    let loads = rig.loads.as_ref().unwrap();
    let n = fig.joints.len();
    assert_eq!(n, 637);
    assert_eq!(rig.exposure.as_ref().unwrap().len(), n);
    assert_eq!(
        loads
            .joints
            .iter()
            .filter(|l| l
                .parent
                .is_some_and(|p| l.parent_pivot_m.distance(loads.joints[p].tip_m) > 1e-4))
            .count(),
        237
    );
    for hz in [30usize, 60, 120] {
        let mut p = rig.bind_pose();
        let mut q = rig.bind_pose();
        let mut prior = None;
        let mut max_gap = 0f32;
        let mut max_offset = 0f32;
        let mut over = 0usize;
        let mut mobile = 0usize;
        let mut local = vec![Quat::IDENTITY; n];
        for frame in 0..hz * 9 {
            let input = Wind {
                seconds: frame as f32 / hz as f32,
                direction_xz: [0.4, -0.9],
                amplitude_m: if frame < hz { 0. } else { 0.59 },
                speed: 0.73,
                speed_m_s: match frame / hz {
                    1 => 0.,
                    2 => 3.4007835,
                    3..=5 => 9.8,
                    _ => 0.,
                },
            };
            let last = p.current().to_vec();
            for pose in [&mut p, &mut q] {
                rig.update(pose, -0.92530555, input, prior)?;
            }
            assert_eq!(p.current(), q.current());
            assert_eq!(p.previous(), q.previous());
            assert_eq!(last, p.previous());
            if frame < 2 * hz {
                assert!(p.current().iter().all(|&m| m == IDENTITY));
            }
            for (i, (j, l)) in fig.joints.iter().zip(&loads.joints).enumerate() {
                let pose = p.current()[i];
                let parent = j.parent.map_or(IDENTITY, |k| p.current()[k]);
                let base = l.parent_pivot_m;
                max_gap = max_gap.max(point(pose, base).distance(point(parent, base)));
                let turn =
                    Quat::from_mat3(&(linear(parent).transpose() * linear(pose))).normalize();
                let angle = turn.to_scaled_axis().length();
                assert!(angle <= j.angle_limit_rad + 1e-5);
                if j.angle_limit_rad > 0. {
                    assert!(
                        (local[i].conjugate() * turn).to_scaled_axis().length()
                            < 1.8 * j.angle_limit_rad
                    );
                    local[i] = turn;
                    if (4 * hz..6 * hz).contains(&frame) {
                        over += usize::from(angle > 0.999 * j.angle_limit_rad);
                        mobile += 1;
                    }
                }
                max_offset = max_offset.max(point(pose, l.tip_m).distance(l.tip_m));
                if let Some(g) = j.geometry {
                    let bounds = rig.swept()[i].context("missing branch bounds")?;
                    for mask in 0..8 {
                        let corner = Vec3::from_array(std::array::from_fn(|axis| {
                            if mask & (1 << axis) == 0 {
                                g.min[axis]
                            } else {
                                g.max[axis]
                            }
                        }));
                        let at = point(pose, corner);
                        for axis in 0..3 {
                            assert!(at[axis] >= bounds.min[axis] && at[axis] <= bounds.max[axis]);
                        }
                    }
                }
            }
            prior = Some(input);
        }
        assert!(max_gap < 2e-5 && max_offset > 0.0 && mobile > 0 && over * 20 < mobile);
        let before = p.current().to_vec();
        let invalid = Wind {
            speed_m_s: f32::NAN,
            ..prior.unwrap()
        };
        assert!(rig.update(&mut p, -0.92530555, invalid, prior).is_err());
        assert_eq!(before, p.current());
        eprintln!(
            "fig measured wind {hz} Hz max gap {max_gap}m, peak {max_offset}m, angle limit {over}/{mobile}"
        );
    }
    assert!(rig.prepare_exposure(&fig).is_err());
    Ok(())
}
