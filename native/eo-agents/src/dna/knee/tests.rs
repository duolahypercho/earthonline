// SPDX-License-Identifier: Apache-2.0
use super::*;


fn pose(q: Quat, t: Vec3) -> [[f32; 4]; 3] {
    let m = Mat3::from_quat(q).to_cols_array_2d();
    std::array::from_fn(|i| [m[0][i], m[1][i], m[2][i], t[i]])
}

fn point(rows: &[[f32; 4]], p: Vec3) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        let [x, y, z, w] = rows[i];
        Vec3::new(x, y, z).dot(p) + w
    }))
}

/// Small, well-separated orthogonal test poses have a Gram matrix
/// indistinguishable from identity. They are not an asset profile.
fn fixture() -> (Knees, Vec<u8>, [Vec3; 55]) {
    let mut bind = [Vec3::ZERO; 55];
    let mut body = b"EOH1".to_vec();
    for x in [4u32, 6, 0] {
        body.extend_from_slice(&x.to_le_bytes());
    }
    for i in 0..4 {
        let side = i % 2;
        let knee = Vec3::new(if side == 0 { 0.1 } else { -0.1 }, 0.5, 0.);
        bind[THIGHS[side] + 1] = knee;
        let mut row = [0; 52];
        let p = knee + Vec3::Z * (0.04 + (i / 2) as f32 * 0.04);
        for (j, x) in p.to_array().into_iter().enumerate() {
            row[j * 4..j * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        row[16..20].copy_from_slice(&1f32.to_le_bytes());
        row[40] = (THIGHS[side] + 1) as u8;
        row[44] = 255;
        row[51] = 0x52;
        body.extend_from_slice(&row);
    }
    for i in [0u32, 1, 2, 1, 3, 2] {
        body.extend_from_slice(&i.to_le_bytes());
    }
    let legs = THIGHS.map(|thigh| {
        let knee = bind[thigh + 1];
        let mut response = [Response::IDENTITY; 5];
        response[0].translation = [0.01, 0., 0.];
        Leg {
            knee: knee.to_array(),
            drivers: [Quat::IDENTITY.to_array(); 3],
            curve: Curve {
                samples: [
                    [0., 0., 0., 1.],
                    [0., 0., 0.8, 0.6],
                    [0., 0., -0.8, 0.6],
                    [0., 0.8, 0., 0.6],
                    [0., -0.8, 0., 0.6],
                    [0., 0., 1., 0.],
                ],
                inverse: std::array::from_fn(|i| {
                    std::array::from_fn(|j| if i == j { 1. } else { 0. })
                }),
                radius: 0.25,
                threshold: 0.001,
            },
            helpers: std::array::from_fn(|i| Helper {
                pivot: (knee
                    + [
                        Vec3::Y * 0.13,
                        Vec3::NEG_Y * 0.14,
                        Vec3::Z * 0.05,
                        Vec3::NEG_Z * 0.05,
                    ][i])
                    .to_array(),
                orientation: Quat::from_rotation_y(0.6).to_array(),
                response: if i == 1 {
                    [Response::IDENTITY; 5]
                } else {
                    response
                },
            }),
        }
    });
    let weights = (0..4)
        .map(|i| {
            Some(KneeWeight {
                joints: [FIRST + 4 * (i % 2) + 2, 0, 0, 0],
                weights: [255, 0, 0, 0],
            })
        })
        .collect();
    let data = Data {
        dna: [1; 32],
        body: storage::hash(&body),
        bind: storage::bind_hash(&bind),
        legs,
    };
    (Knees { data, weights }, body, bind)
}

#[test]
fn parent_frame_translation_survives_different_child_axes() -> Result<()> {
    let (knees, _, _) = fixture();
    let helper = &knees.data.legs[0].helpers[2];
    let anchor = Vec3::new(0.1, 0.5, 0.);
    let pivot = Vec3::from_array(helper.pivot);
    let live = Vec3::new(-0.1, 0.2, 0.3);
    let parent = Quat::from_rotation_y(0.38);
    let rest = Quat::from_rotation_z(0.63);
    let m = helper.rows(anchor, live, parent, rest, [1., 0., 0., 0., 0.])?;
    let expected = live + parent * (pivot - anchor + rest * (Vec3::X * 0.01));
    assert!(point(&m, pivot).abs_diff_eq(expected, 1e-6));
    Ok(())
}

#[test]
fn palette_is_neutral_and_respects_twist_and_actor_space() -> Result<()> {
    let (knees, _, bind) = fixture();
    let mut rows = pose(Quat::IDENTITY, Vec3::ZERO).repeat(55);
    let neutral = knees.evaluate(&rows)?;
    for m in neutral.chunks_exact(3) {
        assert!(point(m, Vec3::ONE).abs_diff_eq(Vec3::ONE, 1e-6));
    }
    let upper = Quat::from_rotation_x(0.4);
    let foot = Quat::from_rotation_x(0.8);
    for (id, q) in [(47, upper), (48, upper), (49, foot)] {
        rows[3 * id..3 * id + 3].copy_from_slice(&pose(q, Vec3::ZERO));
    }
    let result = knees.evaluate(&rows)?;
    let pivot = Vec3::from_array(knees.data.legs[0].helpers[0].pivot);
    assert!(
        point(&result[0..3], pivot + Vec3::Y)
            .abs_diff_eq(upper * pivot + Quat::from_rotation_x(0.2) * Vec3::Y, 1e-6)
    );
    let lower = &knees.data.legs[0].helpers[1];
    let axis = Quat::from_array(lower.orientation) * Vec3::X;
    let expected = upper * Quat::from_axis_angle(axis, 0.2);
    let centre = Vec3::from_array(lower.pivot);
    assert!(
        point(&result[3..6], centre + Vec3::Y)
            .abs_diff_eq(upper * centre + expected * Vec3::Y, 1e-6)
    );
    let right = point(&result[12..15], bind[52]);
    assert!(right.abs_diff_eq(bind[52], 1e-6));
    let heading = Quat::from_rotation_y(1.2);
    let t = Vec3::new(0.14, -0.07, 0.1);
    for (i, m) in rows.chunks_exact_mut(3).enumerate() {
        let q = match i {
            47 | 48 => upper,
            49 => foot,
            _ => Quat::IDENTITY,
        };
        m.copy_from_slice(&pose(heading * q, t));
    }
    let moved = knees.evaluate(&rows)?;
    for (a, b) in result.chunks_exact(3).zip(moved.chunks_exact(3)) {
        assert!(point(b, Vec3::ONE).abs_diff_eq(heading * point(a, Vec3::ONE) + t, 2e-6));
    }
    assert!(knees.evaluate(&rows[..164]).is_err());
    rows[0][0] = f32::NAN;
    assert!(knees.evaluate(&rows).is_err());
    rows[0][0] = 0.;
    assert!(knees.evaluate(&rows).is_err());
    Ok(())
}

#[test]
fn malformed_payload_and_cross_binding_fail_closed() -> Result<()> {
    let (knees, body, bind) = fixture();
    let bytes = knees.encode()?;
    assert_eq!(Knees::decode(&bytes, &body, &bind)?, knees);
    for n in [0, 11, bytes.len() - 1] {
        assert!(Knees::decode(&bytes[..n], &body, &bind).is_err());
    }
    let mut bad = bytes.clone();
    bad[13] ^= 1;
    assert!(Knees::decode(&bad, &body, &bind).is_err());
    let mut other = bind;
    other[47] += Vec3::Y * 0.005;
    assert!(Knees::decode(&bytes, &body, &other).is_err());
    let mut changed = body.clone();
    changed[16] ^= 1;
    assert!(Knees::decode(&bytes, &changed, &bind).is_err());
    let offset = bytes.len() - 32 - 4 * 10;
    for (delta, value) in [(2, 59), (6, 254), (10, 0), (0, 255)] {
        let mut record = bytes.clone();
        record[offset + delta] = value;
        let n = record.len() - 32;
        let hash = storage::hash(&record[..n]);
        record[n..].copy_from_slice(&hash);
        assert!(Knees::decode(&record, &body, &bind).is_err());
    }
    Ok(())
}
