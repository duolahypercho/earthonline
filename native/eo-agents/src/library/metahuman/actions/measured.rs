// SPDX-License-Identifier: Apache-2.0
//! Exercise the sparse row pipeline on a triangle without any art.
//! The installed ensemble check below evaluates the same conditions on
//! the actual packed vertices that the renderer receives.
use super::super::expressions::ACTIONS;
use super::*;
use crate::library::Library;

fn triangle() -> Mesh {
    let bytes = super::super::validation_tests::corrective_head(&[AK_JAW_OPEN as u32, 0xa727]);
    super::super::decode_mesh(&bytes, true).unwrap()
}

fn frame() -> FaceFrame {
    FaceFrame {
        origin: Vec3::ZERO,
        scale: 1.0,
    }
}

fn motion(mesh: &Mesh, index: usize, key: usize) -> Vec3 {
    let Some(h) = mesh
        .morphs
        .headers
        .get(mesh.morphs.vertex_header[index] as usize)
    else {
        return Vec3::ZERO;
    };
    let i = h.delta_offset as usize;
    displacement(&mesh.morphs.deltas[i..i + h.delta_count as usize], key)
}

fn sample(start: impl Fn(usize) -> Vec<(u32, Vec3)>) -> Samples {
    let (src, target) = ("a".repeat(64), "b".repeat(64));
    let rows: Vec<_> = ACTIONS.iter().copied().map(start).collect();
    let bytes = Samples::encode(&src, &target, 3, &rows).unwrap();
    Samples::decode(&bytes, &src, &target, 3).unwrap()
}

#[test]
fn portrait_unsampled_keys_cannot_change_the_face() {
    let mut m = triangle();
    let before = motion(&m, 0, AK_JAW_OPEN);
    assert_ne!(before, Vec3::ZERO);
    assert!(prepare(&mut m, frame(), None).unwrap());
    assert_eq!(motion(&m, 0, AK_JAW_OPEN), before);
    assert_eq!(m.morphs.deltas.len(), 2);
    assert_ne!(motion(&m, 0, 0xa727), Vec3::ZERO);
    for key in ACTIONS.iter().chain(&PAIR_KEYS) {
        for i in 0..3 {
            assert_eq!(motion(&m, i, *key), Vec3::ZERO);
        }
    }
}

#[test]
fn portrait_lip_actions_respect_contact_and_preserve_teeth_and_globes() {
    let mut m = triangle();
    let signed = sample(|key| match key {
        AK_MOUTH_ROLL_LOWER => vec![(1, -0.004 * Vec3::Z)],
        AK_MOUTH_FUNNEL => vec![(0, 0.002 * Vec3::Y), (1, -0.002 * Vec3::Y)],
        AK_MOUTH_PUCKER => vec![(0, -0.001 * Vec3::X)],
        _ => vec![(0, 0.003 * Vec3::X)],
    });
    m.extra[2].attrs[3] = 0x58;
    assert!(prepare(&mut m, frame(), Some(&signed)).unwrap());
    assert_eq!(motion(&m, 0, AK_MOUTH_ROLL_LOWER), Vec3::ZERO);
    assert!(motion(&m, 1, AK_MOUTH_ROLL_LOWER).z < -0.002);
    assert!(motion(&m, 0, AK_MOUTH_FUNNEL).y > motion(&m, 1, AK_MOUTH_FUNNEL).y);
    assert!(motion(&m, 0, AK_MOUTH_PUCKER).x < 0.);
    assert!(motion(&m, 0, AK_MOUTH_STRETCH_L).x > 0.);
    for &key in ACTIONS {
        assert_eq!(motion(&m, 2, key), Vec3::ZERO);
    }
    for tag in [0x54, 0x55] {
        let mut bad = triangle();
        bad.extra[0].attrs[3] = tag;
        assert!(prepare(&mut bad, frame(), Some(&signed)).is_err());
    }
}

#[test]
fn portrait_lower_teeth_follow_the_jaw_while_only_the_tip_extends() {
    let mut m = triangle();
    for v in &mut m.extra {
        v.attrs[3] = 0x58;
    }
    let signed = sample(|key| match key {
        AK_TONGUE_OUT => vec![(1, 0.017 * Vec3::Z)],
        AK_JAW_LEFT => vec![(0, 0.004 * Vec3::X)],
        AK_JAW_RIGHT => vec![(0, -0.004 * Vec3::X)],
        _ => vec![(0, 0.004 * Vec3::Z)],
    });
    assert!(prepare(&mut m, frame(), Some(&signed)).unwrap());
    assert_eq!(motion(&m, 0, AK_TONGUE_OUT), Vec3::ZERO);
    assert_eq!(motion(&m, 0, AK_JAW_LEFT), -motion(&m, 0, AK_JAW_RIGHT));
    assert!(motion(&m, 0, AK_JAW_FORWARD).z > 0.003);
    assert!(motion(&m, 1, AK_TONGUE_OUT).z > 0.015);
    assert_eq!(motion(&m, 2, AK_TONGUE_OUT), Vec3::ZERO);
}

#[test]
fn portrait_lid_lifts_lashes_with_the_existing_blink() {
    let mut m = triangle();
    m.extra[1].attrs[3] = 0x87;
    m.extra[2].attrs[3] = 0x75;
    let up: Vec<_> = (0..3).map(|i| (i, Vec3::Y * 0.002)).collect();
    let left = sample(|key| {
        if key == AK_EYE_WIDE_L {
            up.clone()
        } else {
            vec![(2, -0.001 * Vec3::X)]
        }
    });
    assert!(prepare(&mut m, frame(), Some(&left)).unwrap());
    for i in 0..3 {
        assert!(motion(&m, i, AK_EYE_WIDE_L).y > 0.001);
        assert_eq!(motion(&m, i, AK_EYE_WIDE_R).y, 0.);
    }
}

// Check the loaded, quantized rows rather than a second implementation of
// the rig. The oral chart includes gum at the back of each dental arch.
// Only the enamel mask identifies a crown, not the dental material ID.
pub(in crate::library::metahuman) fn assert_fitted_action_surfaces(
    lib: &Library,
    id: u32,
    range: std::ops::Range<usize>,
) {
    let lead = lib.meta.hero_models.iter().find(|h| h.model == id).unwrap();
    let (face, body) = crate::people::unpack_hd_layer(lead.hd_head_layer);
    let maps = &lib.hd_heads[body as usize];
    let side = maps.body_res as usize;
    assert!(side >= 4);
    let colors = maps.body_albedo_rgba0();
    assert_eq!(colors.len(), side * side * 4);
    if face == 0 {
        let maps = &lib.hd_heads[face as usize];
        let n = (maps.res.min(2048) as usize).pow(2) * 4;
        if !maps.hair_albedo_bc3.is_empty() {
            assert_eq!(maps.hair_albedo_rgba0().len(), n);
            assert_eq!(maps.hair_aux_rgba0().len(), n);
        }
    }
    let mut arches = [0; 2];
    let mut tongue = [0; 2];
    let mut lips = [0; 2];
    let mut lids = [[0; 3]; 2];
    let mut globes = [0; 2];
    for i in range {
        let vertex = &lib.hero_extra[i];
        let row = lib
            .morph_headers
            .get(vertex.morph_vertex as usize)
            .map_or(&[][..], |h| {
                let start = h.delta_offset as usize;
                &lib.morph_deltas[start..start + h.delta_count as usize]
            });
        let d = |k| displacement(row, k);
        let pos = lib.vertices[i].pos;
        match vertex.attrs[3] {
            0x54 | 0x55 => {
                globes[(vertex.attrs[3] & 1) as usize] += 1;
                for &key in ACTIONS {
                    assert_eq!(d(key), Vec3::ZERO);
                }
            }
            0x58 if vertex.attrs[0] == 180 => {
                let [u, v] = vertex
                    .hd_uv
                    .map(|n| ((n as usize * (side / 4)) / 65535).min(side / 4 - 1));
                let alpha = colors[4 * (v * side + u + side / 4) + 3];
                if alpha < 128 {
                    continue;
                }
                for &key in ACTIONS {
                    if !matches!(key, AK_JAW_FORWARD | AK_JAW_LEFT | AK_JAW_RIGHT) {
                        assert_eq!(d(key), Vec3::ZERO, "enamel moved by action {key}");
                    }
                }
                if d(AK_JAW_OPEN).y < -0.012 {
                    assert!(d(AK_JAW_LEFT).x > 0.004 && d(AK_JAW_RIGHT).x < -0.004);
                    assert!(d(AK_JAW_FORWARD).z > 0.003);
                    arches[0] += 1;
                } else {
                    arches[1] += 1;
                }
            }
            0x58 if vertex.attrs[0] == 120 => {
                if d(AK_TONGUE_OUT).z > 0.015 {
                    tongue[0] += 1;
                }
                if d(AK_TONGUE_OUT) == Vec3::ZERO {
                    tongue[1] += 1;
                }
            }
            tag @ (0x11 | 0x87 | 0x75) => {
                let kind = match tag {
                    0x11 => 0,
                    0x87 => 1,
                    _ => 2,
                };
                for (side, (shut, open, far)) in [
                    (AK_EYE_BLINK_L, AK_EYE_WIDE_L, AK_EYE_WIDE_R),
                    (AK_EYE_BLINK_R, AK_EYE_WIDE_R, AK_EYE_WIDE_L),
                ]
                .into_iter()
                .enumerate()
                {
                    if d(shut).y < -0.001 && d(open).y > 0.001 && d(far).y.abs() < 0.0001 {
                        lids[side][kind] += 1;
                    }
                }
                if tag == 0x11
                    && (0.009..0.021).contains(&pos[0])
                    && d(AK_MOUTH_PUCKER).x < 0.
                    && d(AK_MOUTH_STRETCH_L).x > 0.
                {
                    if d(AK_JAW_OPEN).y > -0.008
                        && d(AK_MOUTH_ROLL_LOWER).z == 0.
                        && d(AK_MOUTH_FUNNEL).y > 0.001
                    {
                        lips[0] += 1;
                    }
                    if d(AK_JAW_OPEN).y < -0.020
                        && d(AK_MOUTH_ROLL_LOWER).z < -0.002
                        && d(AK_MOUTH_FUNNEL).y < -0.001
                    {
                        lips[1] += 1;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(globes.iter().all(|&n| n > 100), "eye surfaces {globes:?}");
    assert!(arches.iter().all(|&n| n > 500), "enamel {arches:?}");
    assert!(tongue.iter().all(|&n| n > 100), "tongue {tongue:?}");
    assert!(lips.iter().all(|&n| n > 64), "lip contact {lips:?}");
    assert!(
        lids.iter().flatten().all(|&n| n > 64),
        "blink regions {lids:?}"
    );
}
