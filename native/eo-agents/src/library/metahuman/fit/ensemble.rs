// SPDX-License-Identifier: Apache-2.0
//! Every target in a version-two cast supplies a separately verified bind.
//! The outer index binds the order and hair choices to the cast. Each numbered
//! directory retains the ordinary license, measurement and source checks.

use super::{Fit, hex_digest, read_limited, valid_sha256};
use crate::PortraitHair;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::Path;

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

pub(in crate::library::metahuman) struct Ensemble {
    pub digest: String,
    rows: Vec<(String, PortraitHair)>,
}

impl Ensemble {
    pub fn read(dir: &Path, cast: &str, count: usize) -> Result<Self> {
        let bytes = read_limited(&dir.join("fit.json"), 16 << 10)?;
        Self::parse(&bytes, cast, count)
    }

    fn parse(bytes: &[u8], cast: &str, count: usize) -> Result<Self> {
        let index: Index = serde_json::from_slice(bytes).context("portrait fit index")?;
        ensure!(
            index.version == 3
                && index.cast_sha256 == cast
                && (2..=super::super::MAX_NAMED_ACTORS).contains(&count)
                && index.targets.len() == count,
            "wrong portrait fit index version, cast or target count"
        );
        let mut rows = Vec::with_capacity(count);
        let mut unique = BTreeSet::new();
        for entry in index.targets {
            ensure!(
                valid_sha256(&entry.fit_sha256) && unique.insert(entry.fit_sha256.clone()),
                "invalid or duplicate portrait fit"
            );
            let hair = entry.hair.parse()?;
            ensure!(
                !matches!(hair, PortraitHair::All | PortraitHair::Varied),
                "each portrait requires a fixed cut"
            );
            rows.push((entry.fit_sha256, hair));
        }
        Ok(Self {
            digest: hex_digest(bytes),
            rows,
        })
    }

    pub fn load(
        &self,
        dir: &Path,
        target: usize,
        cast: &str,
        pivots: &[[f32; 3]],
        proof: &serde_json::Value,
    ) -> Result<Fit> {
        // Collection instance order can differ from source order.
        let fit = Fit::read(&dir.join((target + 1).to_string()), cast, pivots, proof)?;
        self.check(target, &fit.digest)?;
        Ok(fit)
    }

    fn check(&self, target: usize, digest: &str) -> Result<()> {
        let row = self.rows.get(target).context("missing portrait fit")?;
        ensure!(
            row.0 == digest,
            "fit digest mismatch at portrait {}",
            target + 1
        );
        Ok(())
    }

    pub fn hair(&self, target: usize) -> PortraitHair {
        self.rows[target].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn indexed_fits_are_ordered_unique_and_bound_to_one_cast() {
        let cast = "1".repeat(64);
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let input = json!({
            "version":3, "cast_sha256":cast, "targets":[
                {"fit_sha256":a, "hair":"lob"},
                {"fit_sha256":b, "hair":"source"}
            ]
        });
        let bytes = serde_json::to_vec(&input).unwrap();
        let index = Ensemble::parse(&bytes, &cast, 2).unwrap();
        index.check(0, &a).unwrap();
        index.check(1, &b).unwrap();
        assert_eq!(index.hair(0), PortraitHair::Lob);
        assert_eq!(index.hair(1), PortraitHair::Source);
        assert!(index.check(0, &b).is_err());
        assert!(index.check(2, &b).is_err());
        assert!(Ensemble::parse(&bytes, &cast, 1).is_err());
        assert!(Ensemble::parse(&bytes, &cast, 3).is_err());
        assert!(Ensemble::parse(&bytes, &a, 2).is_err());
        for (key, replacement) in [
            ("fit_sha256", a.as_str()),
            ("fit_sha256", "invalid"),
            ("hair", "all"),
            ("hair", "varied"),
            ("hair", "bad"),
            ("path", "./elsewhere"),
        ] {
            let mut bad = input.clone();
            bad["targets"][1][key] = json!(replacement);
            assert!(Ensemble::parse(&serde_json::to_vec(&bad).unwrap(), &cast, 2).is_err());
        }
    }
}
