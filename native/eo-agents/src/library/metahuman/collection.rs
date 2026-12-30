// Copyright Epic Games, Inc. All Rights Reserved.
// Unreal Engine 5.9.0-release, commit 3eff67728f3af055923319b71972e86b39cc77bd.
// Modified Code. Licensed only under the Unreal Engine EULA in
// LICENSES/UnrealEngine-5.9.txt. See THIRD_PARTY_NOTICES.md for source paths.
//! Rust adaptation of the fitted, visible-body subset of the MetaHuman crowd
//! pipeline. The standalone cook has already fitted the items to their targets.
//! EO uses one opaque mesh and one skeletal clock per assembled representation.

mod geometry;

use super::{Actor, Mesh, decode_mesh};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub(super) const PARTS: [&str; 7] = [
    "head.eom",
    "body.eom",
    "hair.eom",
    "hair_alt.eom",
    "outfit.eom",
    "outfit_alt.eom",
    "shoes.eom",
];

// Each row owns one matched face/body material layer and its local fitted
// geometry. The same outfit key may have different geometry for every body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    head: String,
    body: String,
    grooms: [String; 2],
    garments: [String; 2],
    footwear: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Instance {
    name: String,
    head: String,
    body: String,
    hair: String,
    outfits: [String; 2],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Collection {
    version: u32,
    targets: Vec<Target>,
    #[serde(default)]
    looks_per_target: Option<u8>,
    #[serde(default)]
    instances: Vec<Instance>,
}

#[derive(Clone, Debug)]
struct Representation {
    name: String,
    target: usize,
    // BuildAndAddInstanceRepresentation orders meshes as face, visible
    // body, grooms, then selected outfits. The input is already EO Y-up.
    parts: [usize; 5],
}

#[derive(Clone, Debug)]
pub(crate) struct Registry {
    targets: usize,
    entries: Vec<Representation>,
}

fn valid_key(key: &str) -> bool {
    (1..=48).contains(&key.len())
        && key
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

impl Collection {
    pub(super) fn verify_fit(&self, index: usize, styles: &serde_json::Value) -> Result<()> {
        let fit = self.targets.get(index).context("missing fitted target")?;
        let key = |field: &str, prefix: &str| -> Result<String> {
            let ordinal = styles
                .get(field)
                .and_then(|n| n.as_u64())
                .filter(|&n| n < 8)
                .context("missing or invalid fitted style")?;
            Ok(format!("{prefix}-{ordinal}"))
        };
        ensure!(
            fit.head == format!("head-{}", index + 1)
                && fit.body == format!("body-{}", index + 1)
                && fit.grooms == [key("hair", "hair")?, key("hair_alt", "hair")?]
                && fit.garments == [key("outfit", "outfit")?, key("outfit_alt", "outfit")?]
                && fit.footwear == key("shoes", "shoes")?,
            "collection item keys disagree with fitted source records"
        );
        Ok(())
    }

    pub(super) fn build(&self, actors: &[Actor]) -> Result<Registry> {
        ensure!(self.targets.len() == actors.len(), "missing fitted target");
        let registry = self.register()?;
        for actor in actors {
            ensure!(
                PARTS.iter().all(|file| actor.sha256.contains_key(*file)),
                "{} has an incomplete item table",
                actor.name
            );
        }
        Ok(registry)
    }

    fn register(&self) -> Result<Registry> {
        ensure!(
            self.version == 1 && (1..=8).contains(&self.targets.len()),
            "unsupported crowd collection"
        );
        let generated;
        let instances = if let Some(count) = self.looks_per_target {
            ensure!(
                self.instances.is_empty(),
                "choose generated or explicit instances"
            );
            generated = self.generate(count)?;
            &generated
        } else {
            &self.instances
        };
        ensure!(
            (1..=32).contains(&instances.len()),
            "expected 1 to 32 instances"
        );
        let mut heads = BTreeMap::new();
        let mut bodies = BTreeSet::new();
        for (index, fit) in self.targets.iter().enumerate() {
            ensure!(
                [&fit.head, &fit.body, &fit.footwear]
                    .into_iter()
                    .chain(&fit.grooms)
                    .chain(&fit.garments)
                    .all(|k| valid_key(k)),
                "invalid item key"
            );
            ensure!(
                heads.insert(&fit.head, index).is_none() && bodies.insert(&fit.body),
                "ambiguous fitted target"
            );
            ensure!(
                fit.grooms[0] != fit.grooms[1]
                    && fit.garments[0] != fit.garments[1]
                    && !fit.garments.contains(&fit.footwear),
                "ambiguous item geometry"
            );
        }

        // InitializeMetaHumanInstanceRegistry. Register once, outside the
        // pedestrian loop. A broken local collection fails as a unit.
        let mut entries = Vec::with_capacity(instances.len());
        let mut names = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut used = BTreeSet::new();
        for choice in instances {
            ensure!(
                valid_key(&choice.name) && names.insert(&choice.name),
                "invalid or duplicate instance name"
            );
            let target = *heads.get(&choice.head).context("unbuilt head")?;
            let parts = self.targets[target]
                .assemble(choice)
                .with_context(|| format!("assembling {}", choice.name))?;
            ensure!(
                seen.insert((target, parts[2], parts[3].min(parts[4]))),
                "duplicate crowd assembly"
            );
            used.insert(target);
            entries.push(Representation {
                name: choice.name.clone(),
                target,
                parts,
            });
        }
        ensure!(
            used.len() == self.targets.len(),
            "unreferenced fitted target"
        );
        Ok(Registry {
            targets: self.targets.len(),
            entries,
        })
    }
}

impl Collection {
    // Specialize CrowdEditorPipeline::BuildCollection's per-head combination
    // enumeration to one fitted hair slot. Unlike a strands-only face bake,
    // both of our options are meshes and share the same face material. EO
    // also enumerates the independently fitted garment. An empty option is
    // excluded because the local inventory only contains fully dressed looks.
    fn generate(&self, count: u8) -> Result<Vec<Instance>> {
        ensure!(
            matches!(count, 1 | 2 | 4),
            "unsupported number of looks per target"
        );
        let mut result = Vec::with_capacity(usize::from(count) * self.targets.len());
        for garment in 0..2 {
            for groom in 0..2 {
                // The primary models keep their old indices as the collection
                // grows. Each consecutive bank covers every fitted head once.
                let look = 2 * garment + groom;
                if (count == 1 && look != 0) || (count == 2 && garment != groom) {
                    continue;
                }
                for t in &self.targets {
                    result.push(Instance {
                        name: format!("{}-look-{look}", t.head),
                        head: t.head.clone(),
                        body: t.body.clone(),
                        hair: t.grooms[groom].clone(),
                        outfits: [t.garments[garment].clone(), t.footwear.clone()],
                    });
                }
            }
        }
        Ok(result)
    }
}

impl Target {
    fn assemble(&self, selection: &Instance) -> Result<[usize; 5]> {
        // AreSlotSelectionsAllowed checks CompatibleBody before assembly.
        ensure!(selection.body == self.body, "head/body fit mismatch");
        // AssembleCollection looks up each outfit by the selected body, and
        // each groom by the selected head. No cross-target file fallback.
        let hair = self
            .grooms
            .iter()
            .position(|k| k == &selection.hair)
            .context("hair has no geometry for the selected head")?;
        let mut parts = [0, 1, 2 + hair, 0, 0];
        for (item, slot) in selection.outfits.iter().zip(&mut parts[3..]) {
            *slot = if item == &self.footwear {
                6
            } else {
                4 + self
                    .garments
                    .iter()
                    .position(|k| k == item)
                    .context("outfit has no geometry for the selected body")?
            };
        }
        ensure!(
            (parts[3] == 6) != (parts[4] == 6),
            "clothed crowd instances require one outfit and one footwear item"
        );
        Ok(parts)
    }
}

impl Registry {
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn targets(&self) -> usize {
        self.targets
    }

    pub(super) fn name(&self, slot: usize) -> &str {
        &self.entries[slot].name
    }

    pub(super) fn target(&self, slot: usize) -> usize {
        self.entries[slot].target
    }

    // MetaHumanMassIdentityInitializer::Execute first uses the appearance
    // provider, then advances through a prebuilt pool on invalid handles.
    // Derive the fallback cursor from the resident's stable wardrobe code.
    // Mutating a global cursor would change identities on cell reentry.
    #[cfg(test)]
    pub(super) fn acquire(&self, outfit: u32, provider: usize) -> usize {
        if provider < self.len() {
            provider
        } else {
            ((outfit & 0x00ff_ffff) as usize + 1) % self.len()
        }
    }

    /// A head is used by at most one resident at a time. Keep one look per
    /// head so alternatives never duplicate the entire skinned body on GPU.
    /// `decode` still verifies the discarded garment and groom files.
    pub(super) fn one_per_head(&mut self, seed: Option<u64>) {
        self.entries = (0..self.targets)
            .map(|target| {
                let mut looks = self.entries.iter().filter(|look| look.target == target);
                let count = looks.clone().count();
                // The registry validates that every target has an appearance.
                // Cycle the uncorrelated garment and groom choices across heads.
                let phase = seed.map_or(0, |key| {
                    let roll = crate::wardrobe::splitmix64(key ^ target as u64);
                    (roll % count as u64) as usize
                });
                let pick = ((target ^ (target >> 1)) + phase) % count;
                looks.nth(pick).unwrap().clone()
            })
            .collect();
    }

    // Place the first look for each fitted target first. If that
    // target also has a second cut of clothing, pair it with a different
    // frame and groom. A sparse pack need not supply every combination.
    pub(super) fn paired_outfits(&mut self, seed: u64) {
        let all = self.entries.clone();
        self.one_per_head(Some(seed));
        for main in 0..self.targets {
            let primary = &self.entries[main];
            let top = |e: &Representation| e.parts[3].min(e.parts[4]);
            if let Some(other) = all.iter()
                .filter(|e| e.target == primary.target && top(e) != top(primary))
                .max_by_key(|e| e.parts[2] != primary.parts[2])
            {
                self.entries.push(other.clone());
            }
        }
    }

    pub(super) fn decode(
        &self,
        slot: usize,
        actor: &Actor,
        root: &Path,
        fit: Option<&super::fit::Fit>,
        replace_hair: bool,
        samples: Option<&super::expressions::Samples>,
    ) -> Result<(Mesh, Option<super::fit::KneeBinding>)> {
        let entry = self.entries.get(slot).context("unregistered appearance")?;
        // Verify even an unequipped alternative once when installing a subset.
        if !self.entries[..slot]
            .iter()
            .any(|e| e.target == entry.target)
        {
            for (part, file) in PARTS.iter().enumerate() {
                if !self
                    .entries
                    .iter()
                    .any(|e| e.target == entry.target && e.parts.contains(&part))
                {
                    let bytes = actor.read(root, file, geometry::MAX_BYTES)?;
                    geometry::check_slot(part, &bytes)?;
                }
            }
        }
        let mut remaining = geometry::MAX_BYTES;
        let mut meshes = Vec::with_capacity(entry.parts.len());
        for &part in &entry.parts {
            let file = PARTS[part];
            let mut bytes = actor
                .read(root, file, remaining)
                .with_context(|| format!("{} {file}", entry.name))?;
            remaining = remaining
                .checked_sub(bytes.len())
                .context("assembled mesh too large")?;
            geometry::check_slot(part, &bytes).with_context(|| format!("{} {file}", entry.name))?;
            if part == 0 && let Some(samples) = samples {
                samples.validate_part(&bytes)?;
            }
            if replace_hair && matches!(part, 2 | 3) {
                continue;
            }
            if let Some(fit) = fit {
                fit.apply(part, &mut bytes).with_context(|| format!("source rest for {file}"))?;
            }
            meshes.push(bytes);
        }
        let bytes = geometry::join(&meshes)?;
        let knees = if let Some(fit) = fit {
            ensure!(entry.parts.starts_with(&[0, 1]), "fitted actor requires head then body");
            fit.bind_knees(&meshes[0], &meshes[1])?
        } else {
            None
        };
        drop(meshes);
        let mesh = decode_mesh(&bytes, true).with_context(|| format!("decoding {}", entry.name))?;
        Ok((mesh, knees))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fitted(id: u32) -> Target {
        Target {
            head: format!("face{id}"),
            body: format!("body{id}"),
            grooms: ["bun".into(), "short".into()],
            garments: ["jacket".into(), "jumper".into()],
            footwear: "boots".into(),
        }
    }

    fn collection() -> Collection {
        let targets = vec![fitted(1), fitted(2)];
        let mut instances = vec![];
        for t in &targets {
            for hair in &t.grooms {
                for garment in &t.garments {
                    instances.push(Instance {
                        name: format!("{}-{hair}-{garment}", t.head),
                        head: t.head.clone(),
                        body: t.body.clone(),
                        hair: hair.clone(),
                        outfits: [garment.clone(), t.footwear.clone()],
                    });
                }
            }
        }
        Collection {
            version: 1,
            targets,
            looks_per_target: None,
            instances,
        }
    }

    #[test]
    fn resident_variants_keep_the_primary_look_and_use_complementary_parts() {
        for seed in [0, 37, 42, u64::MAX] {
            let mut single = collection().register().unwrap();
            single.one_per_head(Some(seed));
            let mut pairs = collection().register().unwrap();
            pairs.paired_outfits(seed);
            assert_eq!(pairs.len(), 2 * single.len());
            for i in 0..single.len() {
                let a = &pairs.entries[i];
                let b = &pairs.entries[i + single.len()];
                assert_eq!(a.parts, single.entries[i].parts);
                assert_eq!(a.target, b.target);
                assert_ne!(a.parts[2], b.parts[2]);
                assert_ne!(a.parts[3], b.parts[3]);
                assert_eq!(a.parts[4], b.parts[4]);
            }
        }
        let mut sparse = collection();
        sparse.instances.retain(|v| v.head == "face2" || v.outfits[0] == "jacket");
        let mut pairs = sparse.register().unwrap();
        pairs.paired_outfits(42);
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs.target(2), 1);
    }

    #[test]
    fn metahuman_collection_assembles_head_and_body_specific_fits() {
        let c = collection();
        let r = c.register().unwrap();
        assert_eq!((r.targets(), r.len()), (2, 8));
        let selected = r
            .entries
            .iter()
            .map(|e| (e.target, e.parts))
            .collect::<BTreeSet<_>>();
        assert_eq!(selected.len(), 8);
        assert_eq!(r.entries[0].parts, [0, 1, 2, 4, 6]);
        assert_eq!(r.entries[7].parts, [0, 1, 3, 5, 6]);
        for id in (0..8).rev() {
            assert_eq!(r.acquire(123, id), id);
            assert_eq!(r.acquire(id as u32, usize::MAX), (id + 1) % 8);
        }
    }

    #[test]
    fn metahuman_slot_keys_must_match_recorded_fit() {
        let mut c = collection();
        c.targets[0] = Target {
            head: "head-1".into(),
            body: "body-1".into(),
            grooms: ["hair-0".into(), "hair-3".into()],
            garments: ["outfit-0".into(), "outfit-2".into()],
            footwear: "shoes-0".into(),
        };
        let styles = serde_json::json!({"hair":0,"hair_alt":3,"outfit":0,"outfit_alt":2,"shoes":0});
        assert!(c.verify_fit(0, &styles).is_ok());
        assert!(c.verify_fit(0, &serde_json::Value::Null).is_err());
        c.targets[0].grooms.swap(0, 1);
        assert!(c.verify_fit(0, &styles).is_err());
    }

    #[test]
    fn metahuman_generated_looks_keep_the_same_actor_as_capacity_changes() {
        let mut c = collection();
        c.looks_per_target = Some(4);
        assert!(c.register().is_err());
        c.instances.clear();
        for count in [1, 2, 4] {
            c.looks_per_target = Some(count);
            let r = c.register().unwrap();
            assert_eq!(r.len(), 2 * usize::from(count));
            for i in 0..r.len() {
                assert_eq!(r.target(i), i % 2);
            }
            assert_eq!(r.entries[0].parts, [0, 1, 2, 4, 6]);
            if count == 4 {
                assert_eq!(r.entries[2].parts, [0, 1, 3, 4, 6]);
                assert_eq!(r.entries[4].parts, [0, 1, 2, 5, 6]);
                assert_eq!(r.entries[6].parts, [0, 1, 3, 5, 6]);
            }
        }
        c.looks_per_target = Some(3);
        assert!(c.register().is_err());
    }

    #[test]
    fn metahuman_collection_rejects_bad_fits_before_install() {
        for field in [
            "body",
            "hair",
            "garment",
            "shoes",
            "duplicate",
            "name",
            "missing",
        ] {
            let mut c = collection();
            let v = &mut c.instances[0];
            match field {
                "body" => v.body = "body2".into(),
                "hair" => v.hair = "missing".into(),
                "garment" => v.outfits[0] = "missing".into(),
                "shoes" => v.outfits[1] = "jumper".into(),
                "duplicate" => v.outfits[0] = "jumper".into(),
                "name" => v.name = "../escape".into(),
                _ => c.instances.truncate(4),
            }
            assert!(c.register().is_err(), "allowed {field}");
        }
    }
}
