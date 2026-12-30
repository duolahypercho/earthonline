// SPDX-License-Identifier: Apache-2.0
//! Optional measured scalp for the direct portrait. Keep the cache's EOHR v1
//! layout, but validate the vendor-specific payload before the permissive
//! legacy parser can clamp malformed fields. Control w is radius in mm.
use super::{Actor, Mesh, float, uint, valid_sha256, xyz};
use crate::{HeroStrandGroom, people};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::path::Path;

pub(super) const FILE: &str = "scalp.eohair";
const KNOTS: usize = 16;
const FLAGS: u32 = 3;
const HEADER: usize = 72;
const STRIDE: usize = 32 + 16 * KNOTS;
const CURVES: usize = 111_789;
const TRIANGLES: usize = 48_004;
const SOURCE: &str = "Hair_S_CurlyFade";

pub(super) fn read(actor: &Actor, folder: &Path, proof: &Value) -> Result<Option<HeroStrandGroom>> {
    let inputs = &proof["inputs"];
    let Some(hash) = actor.sha256.get(FILE) else {
        ensure!(inputs.get("scalp").is_none(), "missing scalp file digest");
        return Ok(None);
    };
    let record = &inputs["scalp"];
    let source = &inputs[SOURCE];
    ensure!(
        record["sha256"] == *hash
            && record["file"] == FILE
            && record["strands"] == CURVES
            && record["knots_per_strand"] == KNOTS
            && record["source_knots"] == 1_713_051
            && record["source"] == SOURCE
            && record["flags"] == FLAGS
            && record["radius_unit"] == "mm"
            && record["generator_sha256"]
                .as_str()
                .is_some_and(valid_sha256)
            && inputs["cooker_sha256"]["scalp.py"] == record["generator_sha256"]
            && source["curves"] == CURVES
            && source["publisher"] == "Epic Games"
            && source["sha256"]
                == "a46c971e9799570362ebe791725c5701f560bf4df8cda7bd10ed53e5c222d04c"
            && source["license_sha256"]
                == "f3335b8899e7f2498fb3a632e83914f4765073acdbe580432befd52575826134",
        "missing or inconsistent measured scalp provenance"
    );
    let data = actor.read(folder, FILE, HEADER + CURVES * STRIDE)?;
    validate(&data, CURVES, TRIANGLES)?;
    Ok(Some(people::parse_eohair(
        &data,
        format!("{}-scalp", actor.name),
    )?))
}

fn validate(bytes: &[u8], strands: usize, triangles: usize) -> Result<()> {
    // Counts come from the pinned source, never from a length in the file.
    ensure!(
        bytes.len() == HEADER + strands * STRIDE,
        "invalid measured scalp length"
    );
    let word = |i: usize| uint(&bytes[4 * i..]);
    ensure!(
        &bytes[..4] == people::EOHAIR_MAGIC
            && word(1) == people::EOHAIR_VERSION
            && word(2) == crate::EOHAIR_KIND_SCALP
            && word(3) == FLAGS
            && word(4) as usize == strands
            && word(5) as usize == KNOTS
            && word(6) == 0
            && word(7) as usize == triangles
            && word(17) == 0,
        "invalid measured scalp header"
    );
    let lo = xyz(&bytes[32..]);
    let hi = xyz(&bytes[44..]);
    let color = xyz(&bytes[56..]);
    ensure!(
        lo.cmple(hi).all()
            && lo.abs().max_element() <= 3.
            && hi.abs().max_element() <= 3.
            && color.is_finite()
            && color.min_element() >= 0.
            && color.max_element() <= 1.,
        "invalid measured scalp bounds or color"
    );
    let (roots, controls) = bytes[HEADER..].split_at(strands * 32);
    let mut previous = 0.;
    for (i, s) in roots.chunks_exact(32).enumerate() {
        let u = float(&s[4..]);
        let v = float(&s[8..]);
        let root = float(&s[12..]);
        let tip = float(&s[16..]);
        let priority = float(&s[28..]);
        ensure!(
            (uint(s) as usize) < triangles
                && (0.0..=1.0).contains(&u)
                && (0.0..=1.0 - u).contains(&v)
                && (5e-6..=0.001).contains(&root)
                && (2e-6..=root).contains(&tip)
                && float(&s[20..]) == 1.
                && (previous..1.).contains(&priority),
            "invalid measured scalp root {i}"
        );
        previous = priority;
    }
    for (i, knot) in controls.chunks_exact(16).enumerate() {
        let offset = xyz(knot);
        let mm = float(&knot[12..]);
        ensure!(
            offset.is_finite()
                && offset.length_squared() <= 1.
                && (i % KNOTS != 0 || offset == glam::Vec3::ZERO)
                && mm > 0.
                && mm <= 1.,
            "invalid measured scalp knot {i}"
        );
    }
    Ok(())
}

// The skin prefix is the index base used by both live skinning and the
// strand shader. No other assembled part can supply a root triangle.
pub(super) fn check_attachment(mesh: &Mesh, groom: &HeroStrandGroom) -> Result<()> {
    let skin = mesh
        .tier
        .indices
        .chunks_exact(3)
        .take_while(|tri| tri.iter().all(|&i| mesh.extra[i as usize].attrs[3] == 0x11))
        .count();
    ensure!(
        skin == groom.attach_tri_count as usize,
        "scalp root skin prefix mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EoHairStrand, HeroVertexExtra};

    #[test]
    fn metahuman_scalp_must_be_recorded_and_bound_to_a_verified_actor() {
        let mut actor: Actor = serde_json::from_value(serde_json::json!({
            "name":"record", "source":"local", "license":"test", "sha256":{},
            "hero":{"male":false,"head_center":[0,1.6,0,0.23],
                "eyes":[[-0.03,1.62,0.08,0.012],[0.03,1.62,0.08,0.012]],
                "hair_rgb":[0.1,0.1,0.1],"iris":1,"melanin":5,"res":1024}
        }))
        .unwrap();
        let root = Path::new(".");
        let proof = serde_json::json!({"inputs":{}});
        assert!(read(&actor, root, &proof).unwrap().is_none());
        assert!(read(&actor, root, &serde_json::json!({"inputs":{"scalp":{}}})).is_err());
        actor.sha256.insert(FILE.into(), "00".repeat(32));
        assert!(
            read(&actor, root, &proof)
                .unwrap_err()
                .to_string()
                .contains("provenance")
        );
        assert!(actor.validate().is_err());
    }

    fn fixture() -> HeroStrandGroom {
        let strand = EoHairStrand {
            tri_idx: 0,
            bary_u: 0.3,
            bary_v: 0.2,
            root_radius: 0.00004,
            tip_radius: 0.00002,
            stiffness: 1.,
            clump_seed_mel: 0,
            lod_priority: 0.25,
        };
        HeroStrandGroom {
            flags: FLAGS,
            strand_count: 1,
            verts_per_strand: KNOTS as u32,
            attach_tri_count: 1,
            strands: vec![strand],
            control_verts: (0..KNOTS)
                .map(|i| [0., 0., 0.001 * i as f32, 0.04])
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn metahuman_measured_scalp_preserves_radii_through_cache_codec() {
        let mut g = fixture();
        let bytes = people::write_eohair(&g);
        validate(&bytes, 1, 1).unwrap();
        let decoded = people::parse_eohair(&bytes, "scalp".into()).unwrap();
        assert_eq!(decoded.control_verts, g.control_verts);
        assert_eq!(people::write_eohair(&decoded), bytes);
        g.flags = 1;
        let legacy = people::write_eohair(&g);
        assert!(validate(&legacy, 1, 1).is_err());
        assert!(people::parse_eohair(&legacy, "old".into()).is_ok());
    }

    #[test]
    fn metahuman_measured_scalp_rejects_malformed_controls_before_normalization() {
        let bytes = people::write_eohair(&fixture());
        assert!(validate(&bytes[..bytes.len() - 1], 1, 1).is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(validate(&extra, 1, 1).is_err());
        for (i, value) in [
            (0, 0),
            (4, 2),
            (8, 1),
            (12, 0),
            (16, u32::MAX),
            (20, 17),
            (24, 1),
            (28, 0),
            (32, f32::NAN.to_bits()),
            (56, 2f32.to_bits()),
            (68, 1),
            (72, 1),
            (76, 0.99f32.to_bits()),
            (80, f32::NAN.to_bits()),
            (84, 0),
            (88, 0),
            (92, f32::INFINITY.to_bits()),
            (100, 1f32.to_bits()),
            (104, 0.1f32.to_bits()),
            (116, 0),
            (120, f32::NAN.to_bits()),
            (132, 1.1f32.to_bits()),
        ] {
            let mut invalid = bytes.clone();
            invalid[i..i + 4].copy_from_slice(&value.to_le_bytes());
            assert!(validate(&invalid, 1, 1).is_err(), "accepted offset {i}");
        }
    }

    #[test]
    fn metahuman_measured_scalp_only_attaches_to_the_face_prefix() {
        let mut mesh = Mesh {
            tier: Default::default(),
            extra: vec![HeroVertexExtra::default(); 4],
            morphs: Default::default(),
        };
        for v in &mut mesh.extra[..3] {
            v.attrs[3] = 0x11;
        }
        mesh.extra[3].attrs[3] = 0x54;
        mesh.tier.indices = vec![0, 1, 2, 0, 1, 3];
        check_attachment(&mesh, &fixture()).unwrap();
        mesh.tier.indices.swap(2, 5);
        assert!(check_attachment(&mesh, &fixture()).is_err());
    }
}
