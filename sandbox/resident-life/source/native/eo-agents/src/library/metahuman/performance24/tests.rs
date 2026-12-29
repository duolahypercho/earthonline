// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::{AgentVertex, HeroVertexExtra, people::CookedTier};
use serde_json::json;

fn clip() -> Vec<u8> {
    let mut bytes = b"EOA2".to_vec();
    bytes.extend([b'a'; 64]);
    bytes.extend([b'b'; 64]);
    bytes.extend(3u32.to_le_bytes());
    for key in keys() {
        bytes.extend((key as u32).to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0i16.to_le_bytes());
        bytes.extend(0i16.to_le_bytes());
        bytes.extend(500i16.to_le_bytes());
    }
    bytes
}

fn decode(bytes: &[u8]) -> Result<Samples> {
    Samples::decode(bytes, &"a".repeat(64), &"b".repeat(64), 3)
}

#[test]
fn performance24_rejects_incomplete_foreign_and_damaged_controls() {
    let bytes = clip();
    assert!(decode(&bytes).is_ok());
    for end in 0..bytes.len() {
        assert!(decode(&bytes[..end]).is_err());
    }
    for offset in [
        0,
        4,
        68,
        132,
        HEADER,
        HEADER + 4,
        HEADER + 8,
        bytes.len() - 18,
    ] {
        let mut bad = bytes.clone();
        bad[offset] ^= 4;
        assert!(decode(&bad).is_err());
    }
    let mut zero = bytes.clone();
    zero[HEADER + 12..HEADER + 18].fill(0);
    assert!(decode(&zero).is_err());
    let mut duplicate = bytes.clone();
    duplicate[HEADER + 4] = 2;
    duplicate.splice(
        HEADER + 18..HEADER + 18,
        bytes[HEADER + 8..HEADER + 18].iter().copied(),
    );
    assert!(decode(&duplicate).is_err());
    let mut extra = bytes;
    extra.push(0);
    assert!(decode(&extra).is_err());
}

#[test]
fn performance24_rejects_unbound_controls_and_mismatched_head_surfaces() {
    let channels: Vec<_> = ACTIONS
        .iter()
        .map(|&(key, raw)| {
            let strength = if matches!(key, AK_MOUTH_PRESS_L | AK_MOUTH_PRESS_R) {
                f64::from(0.15_f32)
            } else {
                1.
            };
            json!({"key":key, "raw":raw, "strength":strength})
        })
        .collect();
    let mut record = json!({"channels":channels});
    check_channels(&record).unwrap();
    record["channels"][10]["strength"] = json!(1);
    assert!(check_channels(&record).is_err());
    record["channels"][10]["strength"] = json!(f64::from(0.15_f32));
    record["channels"][0]["raw"][0] = json!("jawRight");
    assert!(check_channels(&record).is_err());

    let samples = decode(&clip()).unwrap();
    let mut head = vec![0; 16 + 3 * 52 + 3 * 4 + 32];
    head[..4].copy_from_slice(b"EOH2");
    head[4] = 3;
    head[8] = 3;
    head[12] = 1;
    head[16 + 51] = 0x11;
    let key = head.len() - 28;
    head[key] = AK_JAW_OPEN as u8;
    samples.validate_part(&head).unwrap();
    head[16 + 51] = 0x55;
    assert!(samples.validate_part(&head).is_err());
    head[16 + 51] = 0x11;
    head[key] = AK_JAW_LEFT as u8;
    assert!(samples.validate_part(&head).is_err());
}

fn row(mesh: &Mesh, i: usize) -> &[crate::HeroMorphDelta] {
    let h = mesh.morphs.headers[mesh.extra[i].morph_vertex as usize];
    let start = h.delta_offset as usize;
    &mesh.morphs.deltas[start..start + h.delta_count as usize]
}

#[test]
fn performance24_bakes_complete_rows_and_pair_residuals_once() {
    let samples = decode(&clip()).unwrap();
    let jaw = pack_morph_delta(AK_JAW_OPEN as u16, Vec3::Y * 0.002, Vec3::ZERO);
    let mut mesh = Mesh {
        tier: CookedTier {
            vertices: [Vec3::ZERO, Vec3::X * 0.01, Vec3::Y * 0.01]
                .into_iter()
                .map(|p| AgentVertex {
                    pos: p.to_array(),
                    ..Default::default()
                })
                .collect(),
            indices: vec![0, 1, 2],
            ..Default::default()
        },
        extra: vec![
            HeroVertexExtra {
                attrs: [0, 0, 0, 0x11],
                ..Default::default()
            };
            3
        ],
        morphs: finalize_morphs(vec![vec![jaw], vec![], vec![]]),
    };
    samples.apply(&mut mesh).unwrap();
    let data = row(&mesh, 0);
    assert_eq!(data[0], jaw);
    assert_eq!(data.len(), 1 + ACTIONS.len() + PAIRS.len());
    assert!(
        data[1..]
            .iter()
            .map(|d| d.shape_and_dx as u16 as usize)
            .eq(keys())
    );
    for &d in &data[1..] {
        let (key, dp, dn) = unpack_morph_delta(d);
        assert!(dp.distance(Vec3::Z * 0.001) < 1e-6);
        let (prior_p, prior_n) = if PAIRS.contains(&(key as usize)) {
            linear_part(data, key as usize)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        let v = (dp + prior_p).z / 0.01;
        let expected = Vec3::new(v, v, 1.).normalize() - Vec3::Z;
        assert!((dn + prior_n).distance(expected) < 0.001);
    }
    assert!(
        row(&mesh, 1)
            .iter()
            .all(|&d| unpack_morph_delta(d).1 == Vec3::ZERO)
    );
    assert!(samples.apply(&mut mesh).is_err());
}

#[test]
#[ignore = "requires EO_PERFORMANCE24 pointing at the local 24b sandbox"]
fn performance24_installed_group_and_individual_have_identical_verified_rows() {
    let root = std::path::PathBuf::from(std::env::var_os("EO_PERFORMANCE24").unwrap());
    let mut previous = None;
    for folder in ["shape24b/female/actor", "grp24b/actor"] {
        let cast_root = root.join(folder);
        let cast: Value =
            serde_json::from_slice(&std::fs::read(cast_root.join("cast.json")).unwrap()).unwrap();
        let actor: Actor = serde_json::from_value(cast["actors"][0].clone()).unwrap();
        let path = cast_root.join("1");
        let proof: Value =
            serde_json::from_slice(&actor.read(&path, "provenance.json", 4 << 20).unwrap())
                .unwrap();
        super::super::verify_licenses(&cast_root, &proof).unwrap();
        super::super::verify_collection_record(&actor, &proof).unwrap();
        let samples = read(&actor, &path, &proof).unwrap().unwrap();
        assert_eq!(samples.count, 47_071);
        assert_eq!(
            samples.rows.iter().map(|(_, row)| row.len()).sum::<usize>(),
            327_027
        );
        let head = actor.read(&path, "head.eom", 128 << 20).unwrap();
        let mut mesh = super::super::decode_mesh(&head, true).unwrap();
        let initial = mesh.morphs.deltas.len();
        samples.apply(&mut mesh).unwrap();
        assert!(mesh.morphs.deltas.len() >= initial + 327_027);
        assert!(!sparse_lip_contact(&mesh.morphs.deltas));
        for key in keys() {
            assert!(
                mesh.morphs
                    .deltas
                    .iter()
                    .any(|d| d.shape_and_dx as u16 as usize == key)
            );
        }
        if let Some(prev) = previous {
            assert_eq!(mesh.morphs.deltas, prev);
        }
        previous = Some(mesh.morphs.deltas);
    }
}
