// SPDX-License-Identifier: Apache-2.0
//! Optional rest measurements in the source model's metre frame. Import them
//! before tangent generation. The cast still owns every index, weight, UV,
//! expression delta, material, strand and texture, including the shoe lasts.
//! V1 supplies measured replacements for a subset of the reference meshes.
//! V2 has complete, already fitted meshes and requires their exact bind.
use super::{hex_digest, read_limited, valid_sha256, xyz};
use crate::pose_pool::actor_retarget::ActorRest;
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde::Deserialize;
use std::path::Path;

mod ensemble;
pub(super) use ensemble::Ensemble;
#[cfg(test)]
mod tests;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sources {
    head_dna: String,
    body_dna: String,
    head_identity: String,
    body_identity: String,
    garment: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    cast_sha256: String,
    license_sha256: String,
    surfaces_sha256: String,
    knees_sha256: Option<String>,
    source: Sources,
    counts: [usize; 3],
    attribution: String,
}

pub(super) struct Fit {
    pub rest: ActorRest,
    pub digest: String,
    knee_payload: Option<(String, Vec<u8>)>,
    measured: [Vec<(usize, Vec3, Vec3)>; 3],
    shoe_offset: [Vec3; 2],
}

/// Body rows follow the head in a verified EOM assembly. The helper
/// palette is independent of the shared motion clips and the baked tiers.
#[derive(Clone, Debug)]
pub(super) struct KneeBinding {
    pub solve: std::sync::Arc<crate::dna::knee::Knees>,
    pub(super) offset: usize,
    // Absolute library vertex, source body row. The reduced stream includes
    // a few extra vertices which only feed the ray mesh.
    pub vertices: Vec<(u32, u16)>,
}

impl KneeBinding {
    pub fn record(&mut self, base: usize, extras: &[super::HeroVertexExtra],
                  sources: Option<&[u32]>) -> Result<()> {
        ensure!(sources.is_none_or(|s| s.len() == extras.len()), "invalid fitted vertex remap");
        let weights = self.solve.weights();
        let start = self.vertices.len();
        for (i, e) in extras.iter().enumerate() {
            let source = sources.map_or(i, |rows| rows[i] as usize);
            let Some(row) = source.checked_sub(self.offset) else { continue };
            if !matches!(weights.get(row), Some(Some(_))) {
                continue;
            }
            ensure!(matches!(e.attrs, [150, _, _, 0x52]) && e.morph_vertex == u32::MAX,
                "knee influence outside the registered body");
            self.vertices.push((u32::try_from(base + i)?, u16::try_from(row)?));
        }
        let count = self.vertices.len() - start;
        ensure!(count != 0 && (sources.is_some() || count == weights.iter().flatten().count()),
            "body lost registered knee weights");
        Ok(())
    }
}

const BIND: usize = 55 * 12;
const RECORD: usize = 4 + 12 + 12;
const VERTEX: usize = 52;

impl Fit {
    /// Fixed local filenames only. A fit is usable for exactly its source
    /// cast, material assignment, calibrated identity and licence record.
    pub fn read(
        dir: &Path,
        cast: &str,
        base: &[[f32; 3]],
        proof: &serde_json::Value,
    ) -> Result<Self> {
        let manifest = read_limited(&dir.join("fit.json"), 16 << 10)?;
        let meta: Manifest = serde_json::from_slice(&manifest).context("MetaHuman fit.json")?;
        let input = &proof["inputs"];
        let authored = input.get("authored_rest");
        let version = match (authored.is_some(), meta.knees_sha256.is_some()) {
            (false, false) => 1,
            (true, false) => 2,
            (true, true) => 3,
            _ => anyhow::bail!("knee correction requires an authored fit"),
        };
        ensure!(
            meta.version == version && meta.cast_sha256 == cast,
            "wrong fit version or source cast"
        );
        let src = &meta.source;
        for (key, digest) in [
            ("/face/sha256", &src.head_dna),
            ("/body/sha256", &src.body_dna),
            ("/identity/outputs/0/sha256", &src.head_identity),
            ("/identity/outputs/1/sha256", &src.body_identity),
            ("/garment/items/shirt_and_shorts/sha256", &src.garment),
            ("/body/license_sha256", &meta.license_sha256),
            ("/face/license_sha256", &meta.license_sha256),
            (
                "/garment/items/shirt_and_shorts/license_sha256",
                &meta.license_sha256,
            ),
        ] {
            ensure!(
                valid_sha256(digest)
                    && input.pointer(key).and_then(|v| v.as_str()) == Some(digest.as_str()),
                "fit provenance mismatch at {key}"
            );
        }
        ensure!(
            !meta.attribution.trim().is_empty()
                && hex_digest(&read_limited(&dir.join("LICENSE.txt"), 4 << 20)?)
                    == meta.license_sha256,
            "missing fit attribution or licence mismatch"
        );
        if let Some(record) = authored {
            // Bind and surfaces have to describe the same source solve. Do not allow
            // an overlay from a different export, even with plausible joint lengths.
            ensure!(
                meta.counts == [0; 3]
                    && record.get("knees_sha256").map(|s| s.as_str()) == meta.knees_sha256.as_deref().map(Some)
                    && record["bind_sha256"] == meta.surfaces_sha256
                    && record["body_dna_sha256"] == src.body_dna
                    && record["head_sha256"] == src.head_identity
                    && record["body_sha256"] == src.body_identity
                    && proof["parts"]["head.eom"]["sha256"] == src.head_identity
                    && proof["parts"]["body.eom"]["sha256"] == src.body_identity,
                "authored bind does not match the fitted parts"
            );
        } else {
            ensure!(
                meta.counts.iter().all(|n| (1..=250_000).contains(n)),
                "invalid fit row count"
            );
        }
        let knee_payload = if let Some(hash) = &meta.knees_sha256 {
            let data = read_limited(&dir.join("knees.bin"), 256 << 10)?;
            ensure!(valid_sha256(hash) && hex_digest(&data) == *hash, "unregistered knee payload");
            Some((src.body_dna.clone(), data))
        } else {
            None
        };
        let size = BIND + RECORD * meta.counts.iter().sum::<usize>();
        let raw = read_limited(&dir.join("surface.bin"), size)?;
        ensure!(
            raw.len() == size && hex_digest(&raw) == meta.surfaces_sha256,
            "wrong fit length or digest"
        );
        let source = std::array::from_fn(|i| xyz(&raw[i * 12..]).to_array());
        let base: [[f32; 3]; 55] = base.try_into().context("expected 55 bind pivots")?;
        let rest = if authored.is_some() {
            ActorRest::from_authored_metres(source, base)?
        } else {
            ActorRest::from_metres(source, base)?
        };
        let shoe_offset = [49, 53].map(|i| Vec3::from(rest.bind[i]) - Vec3::from(base[i]));
        let mut measured = [vec![], vec![], vec![]];
        let mut rows = raw[BIND..].chunks_exact(RECORD);
        for (group, &count) in measured.iter_mut().zip(&meta.counts) {
            for row in rows.by_ref().take(count) {
                let i = u32::from_le_bytes(row[..4].try_into().unwrap()) as usize;
                let p = xyz(&row[4..]) * rest.uniform_scale + rest.translation;
                let n = xyz(&row[16..]);
                ensure!(
                    group.last().is_none_or(|&(prev, _, _)| prev < i)
                        && p.is_finite()
                        && p.abs().max_element() < 3.
                        && (n.length_squared() - 1.).abs() < 0.002,
                    "invalid fit surface"
                );
                group.push((i, p, n));
            }
        }
        Ok(Self {
            rest,
            digest: hex_digest(&manifest),
            knee_payload,
            measured,
            shoe_offset,
        })
    }

    /// Both parts have passed the digest, slot and EOM bounds checks.
    pub fn bind_knees(&self, head: &[u8], body: &[u8]) -> Result<Option<KneeBinding>> {
        let Some((digest, bytes)) = &self.knee_payload else { return Ok(None) };
        let offset = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        let bind = std::array::from_fn(|i| Vec3::from(self.rest.bind[i]));
        let solve = crate::dna::knee::Knees::decode(bytes, body, &bind)?;
        let source: String = solve.source_sha256().iter().map(|b| format!("{b:02x}")).collect();
        ensure!(source == *digest, "mismatched knee DNA");
        Ok(Some(KneeBinding { solve: std::sync::Arc::new(solve), offset, vertices: Vec::new() }))
    }

    /// `check_slot` validates each original EOM before we reach this boundary.
    /// Only the lower neck from the head part may have measured substitutes.
    pub fn apply(&self, slot: usize, bytes: &mut [u8]) -> Result<()> {
        if self.rest.is_authored() {
            // Every position and normal (including shoe and neck) is in the
            // authored bind already. A v1 ankle shift would move the sole twice.
            return Ok(());
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let verts = &mut bytes[16..16 + n * VERTEX];
        let rest = &self.rest;
        match slot {
            0 | 2 | 3 => {
                for v in verts.chunks_exact_mut(VERTEX) {
                    let p = xyz(v) + rest.head_offset;
                    write(v, p);
                }
            }
            6 => {
                for v in verts.chunks_exact_mut(VERTEX) {
                    let side = (xyz(v).x < 0.) as usize;
                    let ankle = [49, 53][side];
                    ensure!(
                        (0..4).all(|i| v[44 + i] == 0 || (ankle..=ankle + 1).contains(&v[40 + i])),
                        "shoe requires an independent fit"
                    );
                    let p = xyz(v) + self.shoe_offset[side];
                    write(v, p);
                }
            }
            _ => {}
        }
        let group = match slot {
            0 => &self.measured[0],
            1 => &self.measured[1],
            4 | 5 => &self.measured[2],
            _ => return Ok(()),
        };
        ensure!(slot == 0 || group.len() == n, "incomplete source surface");
        for &(i, p, normal) in group {
            ensure!(i < n, "fit vertex out of range");
            let v = &mut verts[i * VERTEX..(i + 1) * VERTEX];
            if slot == 0 {
                ensure!(
                    v[51] == 17 && xyz(v).y < rest.bind[6][1] && p.y < rest.bind[6][1],
                    "rest override outside neck skin"
                );
            }
            ensure!(xyz(v).distance(p) <= 0.85, "rest offset out of bounds");
            write(v, p);
            write(&mut v[12..], normal);
        }
        Ok(())
    }
}

fn write(v: &mut [u8], p: Vec3) {
    for (dst, x) in v[..12].chunks_exact_mut(4).zip(p.to_array()) {
        dst.copy_from_slice(&x.to_le_bytes());
    }
}
