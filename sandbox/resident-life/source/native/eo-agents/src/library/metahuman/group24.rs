// SPDX-License-Identifier: Apache-2.0
//! Select one portrait from a version-two cast and its version-three fit index.
//! Actor and fit directories are numbered by source order, independently of
//! registry order. The fingerprint always covers the original unmodified files.

use super::{
    Actor, Cast, FaceKey, fit::Fit, hex_digest, read_limited, valid_sha256, validate_layers,
    verify_collection_record, verify_licenses,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub(super) struct Selection {
    pub(super) cast: Cast,
    pub(super) manifest: Vec<u8>,
    pub(super) source_index: usize,
    pub(super) actor_root: PathBuf,
    pub(super) fit_root: PathBuf,
    pub(super) fit_digest: String,
    pub(super) index_digest: String,
    pub(super) hair: String,
    pub(super) proof: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    version: u32,
    cast_sha256: String,
    targets: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    fit_sha256: String,
    hair: String,
}

impl Index {
    fn parse(bytes: &[u8], cast: &str, count: usize) -> Result<Self> {
        let index: Self = serde_json::from_slice(bytes).context("portrait fit index")?;
        ensure!(
            index.version == 3
                && valid_sha256(cast)
                && index.cast_sha256 == cast
                && (2..=8).contains(&count)
                && index.targets.len() == count,
            "wrong portrait index version, source cast or target count"
        );
        let mut fits = BTreeSet::new();
        for entry in &index.targets {
            ensure!(
                valid_sha256(&entry.fit_sha256) && fits.insert(&entry.fit_sha256),
                "invalid or duplicate portrait fit"
            );
            ensure!(
                matches!(
                    entry.hair.as_str(),
                    "source" | "bun" | "side-part" | "crop" | "ponytail" | "waves" | "lob"
                ),
                "each portrait requires a known fixed cut"
            );
        }
        Ok(index)
    }
}

fn validate_cast(cast: &Cast) -> Result<()> {
    let count = cast.actors.len();
    ensure!(
        cast.version == 2 && (2..=8).contains(&count),
        "expected a version-two fitted group"
    );
    ensure!(
        cast.pivots.len() == 55 && cast.pivots.iter().flatten().all(|n| n.is_finite()),
        "invalid group bind"
    );
    validate_layers(&cast.actors, true)?;
    let collection = cast
        .collection
        .as_ref()
        .context("missing portrait collection")?;
    let registry = collection.build(&cast.actors)?;
    ensure!(
        registry.len() == count,
        "expected exactly one look per portrait"
    );
    let mut names = BTreeSet::new();
    let mut heads = BTreeSet::new();
    for actor in &cast.actors {
        ensure!(names.insert(&actor.name), "duplicate portrait name");
        ensure!(
            actor
                .hero
                .as_ref()
                .is_some_and(|h| h.res == 4096 && h.body_res == 2048)
                && actor.sha256.contains_key(super::scalp::FILE),
            "expected 4K head, 2K body and measured scalp for {}",
            actor.name
        );
        ensure!(
            actor.sha256.values().all(|hash| valid_sha256(hash))
                && heads.insert(&actor.sha256["head.eom"]),
            "invalid component digest or duplicate fitted head"
        );
    }
    Ok(())
}

#[derive(Default)]
struct Identities {
    keys: Vec<FaceKey>,
    outputs: BTreeSet<String>,
}

impl Identities {
    fn record(&mut self, actor: &Actor, proof: &Value) -> Result<()> {
        let inputs = &proof["inputs"];
        if inputs.get("identity").is_some() {
            let face = FaceKey::from_provenance(proof).context("invalid fitted identity")?;
            ensure!(!self.keys.contains(&face), "duplicate fitted face");
            self.keys.push(face);
        }
        let source = &inputs["face"]["sha256"];
        let identity = if inputs.get("identity").is_some() {
            &inputs["identity"]["outputs"][0]["sha256"]
        } else {
            source
        };
        let output = identity
            .as_str()
            .filter(|s| valid_sha256(s))
            .context("invalid portrait identity digest")?;
        ensure!(
            self.outputs.insert(output.to_owned()),
            "duplicate portrait identity"
        );
        match (
            actor.sha256.get("expressions.eoa"),
            inputs.get("expression_samples"),
        ) {
            (Some(hash), Some(record)) => ensure!(
                record["sha256"] == *hash
                    && record["source"] == *source
                    && record["target"] == actor.sha256["head.eom"],
                "expression samples do not belong to this rig and head"
            ),
            (None, None) => (),
            _ => anyhow::bail!("expression payload and provenance must be paired"),
        }
        Ok(())
    }
}

fn validate_slots(slots: &[usize], count: usize) -> Result<()> {
    let mut seen = BTreeSet::new();
    ensure!(!slots.is_empty() && slots.iter().all(|&slot|
        (1..=count).contains(&slot) && seen.insert(slot)
    ), "expected distinct one-based portrait slots in range");
    Ok(())
}

pub(super) fn select(root: &Path, profile: &Path, slot: usize) -> Result<Selection> {
    select_many(root, profile, &[slot])?.pop().context("missing selected portrait")
}

/// Verify every actor and fit once before exposing any requested portraits.
/// Preserve source ordinals even when only a subset of the cast is assembled.
pub(super) fn select_many(root: &Path, profile: &Path, slots: &[usize]) -> Result<Vec<Selection>> {
    let manifest = read_limited(&root.join("cast.json"), 256 << 10)?;
    let cast: Cast = serde_json::from_slice(&manifest).context("portrait cast.json")?;
    validate_slots(slots, cast.actors.len())?;
    validate_cast(&cast)?;
    let cast_digest = hex_digest(&manifest);
    let bytes = read_limited(&profile.join("fit.json"), 16 << 10)?;
    let index = Index::parse(&bytes, &cast_digest, cast.actors.len())?;
    let collection = cast
        .collection
        .as_ref()
        .context("missing portrait collection")?;
    let mut identities = Identities::default();
    let mut selected = BTreeMap::new();
    for (i, (actor, entry)) in cast.actors.iter().zip(&index.targets).enumerate() {
        let folder = (i + 1).to_string();
        let actor_root = root.join(&folder);
        let fit_root = profile.join(&folder);
        let proof: Value =
            serde_json::from_slice(&actor.read(&actor_root, "provenance.json", 4 << 20)?)
                .with_context(|| format!("portrait {folder} provenance"))?;
        verify_collection_record(actor, &proof)?;
        collection.verify_fit(i, &proof["styles"])?;
        verify_licenses(root, &proof)?;
        identities.record(actor, &proof)?;
        let fit = Fit::read(&fit_root, &cast_digest, &cast.pivots, &proof)?;
        ensure!(
            fit.digest == entry.fit_sha256,
            "fit digest mismatch at portrait {folder}"
        );
        Fit::validate_pair(actor, &proof, Some(&fit))?;

        // Actor validation already restricts every key to a known filename.
        // Verify inactive alternatives too, without building GPU resources.
        for file in actor
            .sha256
            .keys()
            .filter(|file| file.as_str() != "provenance.json")
        {
            let limit = if file == "expressions.eoa" {
                16 << 20
            } else {
                128 << 20
            };
            actor
                .read(&actor_root, file, limit)
                .with_context(|| format!("portrait {folder} {file}"))?;
        }
        if slots.contains(&(i + 1)) {
            selected.insert(i, (actor_root, fit_root, proof));
        }
    }
    let index_digest = hex_digest(&bytes);
    let mut actors = cast.actors.into_iter().map(Some).collect::<Vec<_>>();
    slots.iter().map(|&slot| {
        let source_index = slot - 1;
        let (actor_root, fit_root, proof) = selected.remove(&source_index)
            .context("missing selected portrait")?;
        let one = collection.selection(source_index)?;
        let actor = actors[source_index].take().context("duplicate portrait")?;
        ensure!(one.build(std::slice::from_ref(&actor))?.len() == 1, "invalid selected look");
        let cast = Cast {
            version: cast.version, pivots: cast.pivots.clone(),
            actors: vec![actor], collection: Some(one),
        };
        let entry = &index.targets[source_index];
        Ok(Selection {
            cast, manifest: manifest.clone(), source_index, actor_root, fit_root,
            fit_digest: entry.fit_sha256.clone(), index_digest: index_digest.clone(),
            hair: entry.hair.clone(), proof,
        })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn portrait_group_requires_explicit_distinct_source_ordinals() {
        assert!(validate_slots(&[5, 1, 3], 5).is_ok());
        for slots in [&[][..], &[0, 1], &[1, 1], &[1, 6], &[usize::MAX]] {
            assert!(validate_slots(slots, 5).is_err());
        }
    }

    #[test]
    fn portrait_group_rejects_ambiguous_and_unbound_fit_indices() {
        let cast = "a".repeat(64);
        let index = json!({
            "version": 3, "cast_sha256": cast, "targets": [
                {"fit_sha256": "b".repeat(64), "hair": "lob"},
                {"fit_sha256": "c".repeat(64), "hair": "source"}
            ]
        });
        let parse = |value: &Value| Index::parse(&serde_json::to_vec(value).unwrap(), &cast, 2);
        assert!(parse(&index).is_ok());
        for (path, bad) in [
            ("/version", json!(2)),
            ("/cast_sha256", json!("0".repeat(64))),
            ("/targets/1/fit_sha256", json!("b".repeat(64))),
            ("/targets/1/fit_sha256", json!("B".repeat(64))),
            ("/targets/1/hair", json!("varied")),
            ("/targets/1/hair", json!("all")),
            ("/targets/1/hair", json!("../../lob")),
            ("/targets", json!([])),
        ] {
            let mut broken = index.clone();
            *broken.pointer_mut(path).unwrap() = bad;
            assert!(parse(&broken).is_err(), "{path}");
        }
        let mut extra = index.clone();
        extra["targets"][0]["path"] = json!("../1");
        assert!(parse(&extra).is_err());
    }

    #[test]
    fn portrait_group_checks_face_keys_and_sample_provenance() {
        let head = "1".repeat(64);
        let dna = "2".repeat(64);
        let samples = "3".repeat(64);
        let actor: Actor = serde_json::from_value(json!({
            "name": "test", "source": "origin", "license": "terms",
            "sha256": {"head.eom": head, "expressions.eoa": samples}
        }))
        .unwrap();
        let proof = json!({"inputs": {
            "face": {"sha256": dna},
            "identity": {"generator_sha256": "4".repeat(64), "seed": 1, "identity": 2,
                "outputs": [{"sha256": head}]},
            "expression_samples": {"source": dna, "target": head, "sha256": samples}
        }});
        let mut seen = Identities::default();
        seen.record(&actor, &proof).unwrap();
        let mut different = proof.clone();
        different["inputs"]["identity"]["seed"] = json!(3);
        assert!(seen.record(&actor, &different).is_err());
        for path in [
            "/inputs/identity/seed",
            "/inputs/expression_samples/target",
            "/inputs/expression_samples/source",
            "/inputs/expression_samples/sha256",
        ] {
            let mut broken = proof.clone();
            *broken.pointer_mut(path).unwrap() = Value::Null;
            assert!(
                Identities::default().record(&actor, &broken).is_err(),
                "{path}"
            );
        }
    }

    #[test]
    #[ignore = "requires the local authorized grp24b handoff"]
    fn portrait_group_selects_original_slot_without_rewriting_manifest() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("EO_GRP24B").context("supply the grp24b root")?);
        let actor = root.join("actor");
        let profile = root.join("fit");
        let selected = select(&actor, &profile, 3)?;
        assert_eq!(selected.source_index, 2);
        assert_eq!(selected.cast.version, 2);
        assert_eq!(selected.cast.actors.len(), 1);
        assert_eq!(selected.cast.actors[0].name, "Measured head 3");
        assert_eq!(selected.actor_root, actor.join("3"));
        assert_eq!(selected.fit_root, profile.join("3"));
        assert_eq!(selected.hair, "ponytail");
        assert_eq!(selected.manifest, std::fs::read(actor.join("cast.json"))?);
        assert_eq!(
            hex_digest(&selected.manifest),
            "4a0bb489a2e5991f20066a0b5304c58e9c9b895837804e0433b7eef6591f2e16"
        );
        assert_eq!(
            selected.index_digest,
            "9eb3bd9f6e0191080e0a903ecb431230d732f3a1c464d5e94c900eaa47d025ec"
        );
        assert_eq!(
            selected.fit_digest,
            "4bb200ecaa123c8f68e1e6870e6d69b0c82db82203d1fa1421f2e788a842ddee"
        );
        assert!(select(&actor, &profile, 0).is_err());
        assert!(select(&actor, &profile, 6).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires EO_REPO_ROOT, EO_GRP24B, EO_SHAPE24B and both motion packs"]
    fn portrait_group_installs_the_same_measured_walk_and_rejects_stale_knees() -> Result<()> {
        let path = |key: &str| {
            std::env::var_os(key)
                .map(PathBuf::from)
                .with_context(|| format!("supply {key}"))
        };
        let repo = path("EO_REPO_ROOT")?;
        let group = path("EO_GRP24B")?;
        let single = path("EO_SHAPE24B")?;
        let study = |root: &Path| {
            crate::library::cook_fitted_sample(&repo, &root.join("actor"), &root.join("fit"), 1)
        };
        let mut lib = study(&group)?;
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        let row = cast.selected_portrait.as_ref().unwrap();
        assert_eq!(row.slot, 1);
        assert_eq!(row.requested_hair, "lob");
        assert_eq!(
            row.index_sha256,
            "9eb3bd9f6e0191080e0a903ecb431230d732f3a1c464d5e94c900eaa47d025ec"
        );
        assert_eq!(
            cast.fit_sha256.as_deref(),
            Some("dab7dca1ff798a77291ca358bbf246281d9e95f9c995072f99378aca86db5e9e")
        );
        let model = cast.portrait_model().unwrap();
        let bind = cast.actor_bind(model).unwrap().to_vec();
        let skin = cast.knee_weights().collect::<Vec<_>>();
        assert_eq!(
            cast.knee_rig(model)
                .unwrap()
                .weights()
                .iter()
                .flatten()
                .count(),
            2708
        );
        assert!(skin.len() > 2708, "reduced resolution weights missing");
        assert_eq!(lib.meta.clip_frames[0], 792);
        cast.validate_knee_vertices(&lib)?;
        // A single stale row at the reduced resolution must fail the upload.
        let bad = skin.last().unwrap().0 as usize;
        lib.vertices[bad].pos[1] += 0.001;
        assert!(cast.validate_knee_vertices(&lib).is_err());
        let fingerprint = |library: &crate::library::Library| {
            eo_assets::glb::sha256_hex(bytemuck::cast_slice(&library.bones))
        };
        let original = fingerprint(&lib);
        drop(lib);
        let individual = study(&single)?;
        let cast = individual.meta.metahuman_actor.as_ref().unwrap();
        assert!(cast.selected_portrait.is_none());
        assert_eq!(
            cast.actor_bind(cast.portrait_model().unwrap()).unwrap(),
            bind.as_slice()
        );
        assert_eq!(fingerprint(&individual), original);
        cast.validate_knee_vertices(&individual)?;
        Ok(())
    }
}
