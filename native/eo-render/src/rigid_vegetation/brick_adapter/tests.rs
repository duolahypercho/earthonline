use super::super::{assembly::voxel::Cell, source::SURVEY_ROW};
use super::*;
use crate::cluster_geometry::submission::Key;

const PITCH: f32 = 0.125;
fn sample(pos: [i32; 3]) -> SurfaceVoxel {
    SurfaceVoxel {
        cell: Cell {
            position: pos,
            bone: 0,
            material: 5,
        },
        source_triangle: 7,
        barycentric: [0, 0],
        coverage: 1.,
        axis: [0., 1., 0.],
        axis_ratio: 1.,
        hit_normal: [0., 1., 0.],
        rank_one: true,
        hits: 1,
        valid_rays: 1,
    }
}

fn make_fixture() -> FigBricks {
    let samples = vec![sample([-2, 7, 3]), sample([-1, 7, 3])];
    let packed = voxel::motion_groups(&samples.iter().map(|s| s.cell).collect::<Vec<_>>()).unwrap();
    assert_eq!(packed.blocks.len(), 1);
    let parents = packed.sources.iter().copied().map(u32::from).collect();
    let swept = union(samples.iter().map(|s| cell_box(s.cell.position, PITCH))).unwrap();
    FigBricks {
        chunks: vec![Chunk {
            packed,
            samples,
            parents,
        }],
        runs: vec![Run {
            chunk: 0,
            range: 0..1,
            role: 5,
            attributes: 0..2,
            owners: vec![(0, swept)],
            swept,
        }],
        pitch_m: PITCH,
        revision: [7; 32],
        rig: [4; 32],
        joint_count: 1,
        swept,
    }
}

#[test]
fn checked_voxel_selects_only_its_occupied_cell_and_keeps_the_continuous_hit() {
    let fig = make_fixture();
    let c = &fig.chunks[0];
    let b = Brick::unpack(c.packed.blocks[0]).unwrap();
    let first = b.occupied.trailing_zeros();
    let read = |x: f32, v| {
        c.packed
            .reconstruct_voxel(
                0,
                &c.samples,
                PITCH,
                [x * PITCH, 7.5 * PITCH, 3.5 * PITCH],
                Pose::Bind,
                v,
            )
            .unwrap()
    };
    for (v, lo) in [(first, -2.), (first + 1, -1.)] {
        for edge in [lo, lo + 1.] {
            let sign = if edge == lo { -1. } else { 1. };
            for eps in [0., 0.5 / 1024., 1. / 1024.] {
                let x = edge + sign * eps;
                let h = read(x, v).unwrap();
                assert_eq!(h.surface.cell.position, [lo as i32, 7, 3]);
                assert_eq!(h.local[0].to_bits(), (x * PITCH).to_bits());
                assert_eq!(h.local, h.previous);
            }
            assert!(read(edge + sign * (1. / 1024. + 1. / 65536.), v).is_none());
        }
    }
    for outside in [first + 2, 63, 64, u32::MAX] {
        assert!(read(-1.5, outside).is_none());
    }
    assert!(read(-1.5, first + 1).is_none());
}

#[test]
fn receipts_fail_closed_for_stale_poses_bad_roles_points_or_owner() {
    let fig = make_fixture();
    let owner = Placement::selected(TREE_ID, SURVEY_ROW, [0.; 3], 0., [1.; 3]).unwrap();
    assert!(
        fig.at(&Placement {
            tree_id: TREE_ID + 1,
            ..owner
        })
        .is_none()
    );
    let site = fig.at(&owner).unwrap();
    let p = submission::Primitive {
        key: Key {
            source: SOURCE.into(),
            object: u64::from(TREE_ID),
            part: 5,
        },
        revision: fig.revision(),
        scene_id: 87,
        original_material: 0,
        resolved_material: 42,
        rigid: false,
    };
    let stamp = brick::Entry {
        scene_id: 87,
        material_id: 42,
        cluster_id: 11,
        page: MISSING,
        slot: MISSING,
        generation: 5,
        frame_serial: 37,
        first_word: 0,
        brick_count: 1,
        deformation_key: 29,
    };
    let words = &fig.blocks(0).unwrap()[0];
    let pages = Pages {
        visible: &[stamp],
        pinned: words,
        resident: &[],
    };
    let a = Active::rest(37, 29, 11);
    let h = brick::Hit {
        key: &p.key,
        revision: p.revision,
        visible_slot: 0,
        entry: stamp,
        local_brick: 0,
        position_m: [-1.5 * PITCH, 7.5 * PITCH, 3.5 * PITCH],
        reversed_depth: 0.,
    };
    let ray = brick::Intersection { voxel: 0, time: 1. };
    let resolved = site.resolve_traced(0, a, &h, &p, pages, ray).unwrap();
    assert_eq!(resolved.local, h.position_m);
    assert!(site.resolve(0, a, &h, &p, pages).is_some());
    for bad in [
        Active::rest(38, 29, 11),
        Active::rest(37, 30, 11),
        Active::rest(37, 29, 12),
    ] {
        assert!(site.resolve_traced(0, bad, &h, &p, pages, ray).is_none());
    }
    let joint = Joint {
        parent: None,
        pivot: [0.; 3],
        angle_limit_rad: 0.,
        geometry: None,
    };
    let palette = Skeleton::new(fig.rig, &[joint]).unwrap().bind_pose();
    assert!(
        site.resolve_traced(0, Active::posed(37, 30, 11, &palette), &h, &p, pages, ray)
            .is_none()
    );
    let unrelated = Skeleton::new([8; 32], &[joint]).unwrap().bind_pose();
    assert!(
        site.resolve(0, Active::posed(37, 29, 11, &unrelated), &h, &p, pages)
            .is_none()
    );
    for change in 0..6 {
        let mut other = p.clone();
        match change {
            0 => other.key.source = "unregistered".into(),
            1 => other.key.object += 1,
            2 => other.key.part = 4,
            3 => other.original_material = 5,
            4 => other.rigid = true,
            _ => other.revision = [8; 32],
        }
        let stale = brick::Hit {
            key: &other.key,
            revision: other.revision,
            ..h
        };
        assert!(site.resolve(0, a, &stale, &other, pages).is_none());
    }
    for t in [-1., f32::NAN, f32::INFINITY] {
        assert!(
            site.resolve_traced(0, a, &h, &p, pages, brick::Intersection { time: t, ..ray })
                .is_none()
        );
    }
    let mut corrupt = *words;
    corrupt[4] ^= 1;
    assert!(
        site.resolve(
            0,
            a,
            &h,
            &p,
            Pages {
                pinned: &corrupt,
                ..pages
            }
        )
        .is_none()
    );
    assert!(
        site.resolve(
            0,
            a,
            &h,
            &p,
            Pages {
                pinned: &words[..4],
                ..pages
            }
        )
        .is_none()
    );
    let shifted = brick::Hit {
        position_m: [-0.5 * PITCH, 7.5 * PITCH, 3.5 * PITCH],
        ..h
    };
    assert!(
        site.resolve_traced(0, a, &shifted, &p, pages, ray)
            .is_none()
    );
}

#[test]
fn occupied_boxes_cover_all_corners_under_saturated_rotations() {
    use glam::{Mat3, Quat, Vec3};
    let b = cell_box([-5, 42, 7], PITCH);
    let mut rig = [
        Joint {
            parent: None,
            pivot: [0.; 3],
            angle_limit_rad: 0.,
            geometry: None,
        },
        Joint {
            parent: Some(0),
            pivot: [0., 2.4, 0.],
            angle_limit_rad: 0.24,
            geometry: None,
        },
        Joint {
            parent: Some(1),
            pivot: [0.1, 4.1, -0.6],
            angle_limit_rad: 0.31,
            geometry: None,
        },
    ];
    let swept = run_bounds(&mut rig, &[(2, b)]).unwrap();
    for axis in [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::new(-3., 1., 4.).normalize(),
    ] {
        for sign in [-1., 1.] {
            let mut rot = Mat3::IDENTITY;
            let mut t = Vec3::ZERO;
            for j in &rig {
                let local = Mat3::from_quat(Quat::from_axis_angle(axis, sign * j.angle_limit_rad));
                let q = Vec3::from(j.pivot);
                t += rot * (q - local * q);
                rot *= local;
            }
            let rows = std::array::from_fn(|i| [rot.x_axis[i], rot.y_axis[i], rot.z_axis[i], t[i]]);
            let frame = transform(b, &rows).unwrap();
            assert!(contains(swept, frame));
            for mask in 0..8 {
                let p = Vec3::from_array(std::array::from_fn(|i| {
                    if mask & (1 << i) == 0 {
                        b.min[i]
                    } else {
                        b.max[i]
                    }
                }));
                let q = (rot * p + t).to_array();
                assert!(contains(frame, Bounds { min: q, max: q }));
            }
        }
    }
}
