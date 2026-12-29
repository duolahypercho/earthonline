// SPDX-License-Identifier: Apache-2.0
//! EOA2 source actions for the fitted 24b heads, adapted from the native
//! Portrait expression reader and action preparation. Load once per target,
//! then bake into the ordinary sparse morph table of each fitted appearance.

use super::{Actor, Mesh, valid_sha256};
use crate::morphs::*;
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::Value;
use std::path::Path;

pub(super) const FILE: &str = "expressions.eoa";
const MAX_BYTES: usize = 16 << 20;
const HEADER: usize = 136;
const RECORD: usize = 10;
const SCALE_M: f32 = 0.000002;
const COOKER: &str = "6c1e27f92561c98066042423162ad43cc19b51717f53cfaee56c1757211eeaf9";
const LICENSE: &str = "f3335b8899e7f2498fb3a632e83914f4765073acdbe580432befd52575826134";

// Canonical native key, ordered raw controls. The press rows were sampled
// at 0.15 strength. The displacement already includes that scale.
const ACTIONS: &[(usize, &[&str])] = &[
    (AK_JAW_LEFT, &["jawLeft"]),
    (AK_JAW_RIGHT, &["jawRight"]),
    (AK_JAW_FORWARD, &["jawFwd"]),
    (AK_TONGUE_OUT, &["tongueOut"]),
    (
        AK_MOUTH_FUNNEL,
        &[
            "mouthFunnelUL",
            "mouthFunnelUR",
            "mouthFunnelDL",
            "mouthFunnelDR",
        ],
    ),
    (
        AK_MOUTH_PUCKER,
        &[
            "mouthLipsPurseUL",
            "mouthLipsPurseUR",
            "mouthLipsPurseDL",
            "mouthLipsPurseDR",
        ],
    ),
    (AK_MOUTH_STRETCH_L, &["mouthStretchL"]),
    (AK_MOUTH_STRETCH_R, &["mouthStretchR"]),
    (AK_MOUTH_FROWN_L, &["mouthCornerDepressL"]),
    (AK_MOUTH_FROWN_R, &["mouthCornerDepressR"]),
    (AK_MOUTH_PRESS_L, &["mouthPressUL", "mouthPressDL"]),
    (AK_MOUTH_PRESS_R, &["mouthPressUR", "mouthPressDR"]),
    (
        AK_MOUTH_ROLL_LOWER,
        &["mouthLowerLipRollInL", "mouthLowerLipRollInR"],
    ),
    (
        AK_MOUTH_ROLL_UPPER,
        &["mouthUpperLipRollInL", "mouthUpperLipRollInR"],
    ),
    (AK_MOUTH_SHRUG_LOWER, &["jawChinRaiseDL", "jawChinRaiseDR"]),
    (AK_MOUTH_SHRUG_UPPER, &["jawChinRaiseUL", "jawChinRaiseUR"]),
    (AK_MOUTH_LEFT, &["mouthLeft"]),
    (AK_MOUTH_RIGHT, &["mouthRight"]),
    (AK_BROW_DOWN_L, &["browDownL"]),
    (AK_BROW_DOWN_R, &["browDownR"]),
    (AK_BROW_INNER_UP, &["browRaiseInL", "browRaiseInR"]),
    (AK_CHEEK_PUFF, &["mouthCheekBlowL", "mouthCheekBlowR"]),
    (AK_EYE_WIDE_L, &["eyeWidenL"]),
    (AK_EYE_WIDE_R, &["eyeWidenR"]),
    (AK_NOSE_SNEER_L, &["noseWrinkleL"]),
    (AK_NOSE_SNEER_R, &["noseWrinkleR"]),
];

// Funnel × pucker, bilateral press, and half-strength upper roll.
// These are residuals, not absolute poses.
const PAIRS: [usize; 3] = [0xae34, 0xb233, 0xb737];

fn keys() -> impl Iterator<Item = usize> {
    ACTIONS.iter().map(|&(key, _)| key).chain(PAIRS)
}

fn check_channels(record: &Value) -> Result<()> {
    let channels = record["channels"]
        .as_array()
        .context("missing EOA2 channels")?;
    ensure!(channels.len() == ACTIONS.len(), "incomplete EOA2 channels");
    for (channel, &(key, raw)) in channels.iter().zip(ACTIONS) {
        let strength = if matches!(key, AK_MOUTH_PRESS_L | AK_MOUTH_PRESS_R) {
            f64::from(0.15_f32)
        } else {
            1.
        };
        ensure!(
            channel["key"].as_u64() == Some(key as u64)
                && channel["strength"]
                    .as_f64()
                    .is_some_and(|v| (v - strength).abs() <= f64::EPSILON)
                && channel["raw"].as_array().is_some_and(|v| {
                    v.iter()
                        .map(Value::as_str)
                        .eq(raw.iter().copied().map(Some))
                }),
            "inconsistent EOA2 channel {key}"
        );
    }
    Ok(())
}

/// Called after the collection and its content-addressed licences have been
/// verified. Recheck the original head before fitting can change its bytes.
pub(super) fn read(actor: &Actor, root: &Path, proof: &Value) -> Result<Option<Samples>> {
    let inputs = &proof["inputs"];
    let Some(hash) = actor.sha256.get(FILE) else {
        ensure!(
            inputs.get("expression_samples").is_none(),
            "missing EOA2 digest"
        );
        return Ok(None);
    };
    let record = &inputs["expression_samples"];
    let face = &inputs["face"];
    let source = face["sha256"].as_str().context("missing expression rig")?;
    let head = actor
        .sha256
        .get("head.eom")
        .context("missing expression head")?;
    let part = &proof["parts"]["head.eom"];
    let count = part["vertices"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .context("missing expression vertex count")?;
    ensure!(
        record["sha256"] == *hash
            && record["source"] == source
            && record["target"] == *head
            && record["cooker_sha256"] == COOKER
            && part["sha256"] == *head
            && inputs["authored_rest"]["head_sha256"] == *head
            && inputs["identity"]["outputs"][0]["name"] == "head.eom"
            && inputs["identity"]["outputs"][0]["sha256"] == *head
            && face["publisher"] == "Epic Games"
            && face["license_sha256"] == LICENSE,
        "inconsistent EOA2 provenance"
    );
    check_channels(record)?;
    let bytes = actor.read(root, FILE, MAX_BYTES)?;
    let samples = Samples::decode(&bytes, source, head, count)?;
    let original = actor.read(root, "head.eom", 128 << 20)?;
    samples.validate_part(&original)?;
    Ok(Some(samples))
}

fn surface(role: u8) -> bool {
    matches!(role, 0x11 | 0x58 | 0x87 | 0x75)
}

pub(super) struct Samples {
    count: usize,
    rows: Vec<(usize, Vec<(usize, Vec3)>)>,
}

impl Samples {
    fn decode(bytes: &[u8], source: &str, head: &str, count: usize) -> Result<Self> {
        ensure!(
            valid_sha256(source) && valid_sha256(head) && (3..=1_000_000).contains(&count),
            "invalid EOA2 binding"
        );
        ensure!(
            (HEADER..=MAX_BYTES).contains(&bytes.len()) && bytes.starts_with(b"EOA2"),
            "invalid EOA2 header"
        );
        ensure!(
            &bytes[4..68] == source.as_bytes()
                && &bytes[68..132] == head.as_bytes()
                && super::uint(&bytes[132..]) as usize == count,
            "EOA2 belongs to another rig or head"
        );
        let mut data = &bytes[HEADER..];
        let mut rows = Vec::with_capacity(ACTIONS.len() + PAIRS.len());
        for key in keys() {
            let (header, rest) = data.split_at_checked(8).context("missing EOA2 action")?;
            ensure!(
                super::uint(header) as usize == key,
                "unexpected EOA2 key {key}"
            );
            let n = super::uint(&header[4..]) as usize;
            ensure!((1..=count).contains(&n), "invalid EOA2 action size");
            let (row, rest) = rest
                .split_at_checked(n * RECORD)
                .context("truncated EOA2 action")?;
            data = rest;
            let mut samples = Vec::with_capacity(n);
            let mut last = None;
            for entry in row.chunks_exact(RECORD) {
                let i = super::uint(entry) as usize;
                ensure!(
                    i < count && last.is_none_or(|old| old < i),
                    "unordered EOA2 vertex"
                );
                last = Some(i);
                let component =
                    |k: usize| i16::from_le_bytes([entry[k], entry[k + 1]]) as f32 * SCALE_M;
                let delta = Vec3::new(component(4), component(6), component(8));
                ensure!(
                    delta != Vec3::ZERO && delta.length() < 0.1,
                    "invalid EOA2 displacement"
                );
                samples.push((i, delta));
            }
            rows.push((key, samples));
        }
        ensure!(data.is_empty(), "trailing EOA2 data");
        Ok(Self { count, rows })
    }

    fn validate_part(&self, bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() >= 16 && bytes.starts_with(b"EOH2"),
            "EOA2 requires EOH2"
        );
        let n = super::uint(&bytes[4..]) as usize;
        let indices = super::uint(&bytes[8..]) as usize;
        let deltas = super::uint(&bytes[12..]) as usize;
        ensure!(
            n == self.count
                && (3..=6_000_000).contains(&indices)
                && indices % 3 == 0
                && deltas <= n * 8,
            "invalid EOA2 target dimensions"
        );
        let start = 16 + n * 52 + indices * 4;
        ensure!(
            bytes.len() == start + deltas * 32,
            "invalid EOA2 target length"
        );
        let mut jaw = false;
        for d in bytes[start..].chunks_exact(32) {
            let key = super::uint(&d[4..]) as usize;
            ensure!(
                !(VI_PP..=VI_U).contains(&key) && !keys().any(|k| k == key),
                "conflicting EOA2 key {key}"
            );
            jaw |= key == AK_JAW_OPEN;
        }
        ensure!(jaw, "EOA2 requires the authored jaw");
        for &(i, _) in self.rows.iter().flat_map(|(_, row)| row) {
            ensure!(
                surface(bytes[16 + i * 52 + 51]),
                "EOA2 targets an incompatible surface"
            );
        }
        Ok(())
    }
}

// The packed rows are what the shader sees. For a corrective, evaluate
// the combined pose using those rounded components, then subtract their
// normal contribution once. A diagonal is sampled at half strength.
fn linear_part(row: &[crate::HeroMorphDelta], pair: usize) -> (Vec3, Vec3) {
    let a = (pair >> 8) & 0x7f;
    let b = pair & 0xff;
    let mut p = Vec3::ZERO;
    let mut n = Vec3::ZERO;
    for &d in row {
        let (key, dp, dn) = unpack_morph_delta(d);
        if key as usize == a || key as usize == b {
            p += dp;
            n += dn;
        }
    }
    let w = if a == b { 0.5 } else { 1. };
    (p * w, n * w)
}

fn pack(key: usize, dp: Vec3, dn: Vec3) -> crate::HeroMorphDelta {
    if !PAIRS.contains(&key) {
        return pack_morph_delta(key as u16, dp, dn);
    }
    // The EOH2 decoder deliberately has a narrower corrective allowlist.
    // Only a checked EOA2 pair may use these extra IDs. Reuse its fp16
    // payload layout without accepting the IDs in arbitrary EOH2 meshes.
    let mut delta = pack_morph_delta(AK_JAW_OPEN as u16, dp, dn);
    delta.shape_and_dx = (delta.shape_and_dx & 0xffff_0000) | key as u32;
    delta
}

fn normals(positions: &[Vec3], triangles: &[[usize; 3]], out: &mut [Vec3]) {
    out.fill(Vec3::ZERO);
    for &ids in triangles {
        let [a, b, c] = ids.map(|i| positions[i]);
        let normal = (b - a).cross(c - a);
        for i in ids {
            out[i] += normal;
        }
    }
    for n in out {
        *n = n.normalize_or_zero();
    }
}

impl Samples {
    /// The collection retains the verified head as the first part. Preserve
    /// every authored delta and append only actions from this head's sidecar.
    pub(super) fn apply(&self, mesh: &mut Mesh) -> Result<()> {
        let count = self.count;
        let n = mesh.tier.vertices.len();
        let src = &mesh.morphs;
        ensure!(
            n >= count && mesh.extra.len() == n && src.vertex_header.len() == n,
            "incomplete fitted head"
        );
        ensure!(
            !src.deltas
                .iter()
                .any(|d| keys().any(|k| k == d.shape_and_dx as u16 as usize)),
            "EOA2 already applied or duplicate fitted control"
        );
        let mut rows = vec![Vec::new(); n];
        for (row, &header) in rows.iter_mut().zip(&src.vertex_header) {
            if header != u32::MAX {
                let h = src
                    .headers
                    .get(header as usize)
                    .context("missing fitted morph row")?;
                let start = h.delta_offset as usize;
                let end = start + h.delta_count as usize;
                row.extend_from_slice(
                    src.deltas
                        .get(start..end)
                        .context("truncated fitted morph row")?,
                );
            }
        }
        let compatible = |i: usize| i < count && surface(mesh.extra[i].attrs[3]);
        let mut triangles = Vec::new();
        for tri in mesh.tier.indices.chunks_exact(3) {
            let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if ids.into_iter().any(compatible) {
                ensure!(ids.into_iter().all(compatible), "mixed expression surfaces");
                triangles.push(ids);
            }
        }
        let positions: Vec<_> = mesh.tier.vertices[..count]
            .iter()
            .map(|v| Vec3::from(v.pos))
            .collect();
        let mut base = vec![Vec3::ZERO; count];
        let mut posed = base.clone();
        let mut moved = base.clone();
        let mut motion = base.clone();
        normals(&positions, &triangles, &mut base);
        for (key, samples) in &self.rows {
            motion.fill(Vec3::ZERO);
            for &(i, dp) in samples {
                ensure!(compatible(i), "EOA2 outside fitted head");
                motion[i] = dp;
            }
            let pair = PAIRS.contains(key);
            for i in 0..count {
                moved[i] = positions[i] + motion[i];
                if pair {
                    moved[i] += linear_part(&rows[i], *key).0;
                }
            }
            normals(&moved, &triangles, &mut posed);
            for i in 0..count {
                let mut dn = posed[i] - base[i];
                if pair {
                    dn -= linear_part(&rows[i], *key).1;
                }
                // Preserve the sampled position even on a flat surface.
                // Adjacent vertices need a row only for a visible normal change.
                if motion[i] != Vec3::ZERO || dn.length_squared() > 0.0001 {
                    rows[i].push(pack(*key, motion[i], dn));
                }
            }
        }
        mesh.morphs = finalize_morphs(rows);
        for (extra, &header) in mesh.extra.iter_mut().zip(&mesh.morphs.vertex_header) {
            extra.morph_vertex = header;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
