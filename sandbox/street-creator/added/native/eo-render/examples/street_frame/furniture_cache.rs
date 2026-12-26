//! Reuse only the engine's base library, before patch-specific meshes
//! and signs are added. Check live assets on every launch, including cache hits.
use anyhow::{Context, Result, ensure};
use eo_assets::{AssetRef, glb};
use eo_props::{JsProps, data::StreetProp};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub struct Cache {
    pub root: PathBuf,
    _lock: fs::File,
}

impl Cache {
    pub fn open(output: &Path, repo: &Path, source: &JsProps) -> Option<Self> {
        match Self::verified(output, repo, source) {
            Ok(cache) => Some(cache),
            Err(err) => {
                eprintln!("native furniture: uncached cook ({err:#})");
                None
            }
        }
    }

    fn verified(output: &Path, repo: &Path, source: &JsProps) -> Result<Self> {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let sandbox = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()?;
        let output = output.canonicalize()?;
        ensure!(output.starts_with(sandbox), "outside sandbox");
        let root = output.join("furniture");
        let mut mkdir = fs::DirBuilder::new();
        mkdir.mode(0o700);
        if !root.exists() {
            mkdir.create(&root)?;
        }
        let meta = root.symlink_metadata()?;
        ensure!(
            meta.is_dir() && meta.permissions().mode() & 0o077 == 0,
            "untrusted cache directory"
        );
        // The engine writes fixed temporary names. A second process can still
        // use the normal uncached path while the first has this lock.
        let lock = fs::File::open(&root)?;
        lock.try_lock()?;
        let mut key = Sha256::new();
        // The procedural stand-ins read their dimensions from this table.
        let standards = repo.join("scripts/world-data/sources/california-street-standards.json");
        if standards.try_exists()? {
            key.update(fs::read(standards)?);
        }
        for prop in source.street_props.values() {
            check(repo, prop, &mut key)?;
        }
        if let Some(signals) = eo_props::signal_models::active() {
            check(repo, &signals.lenses.file, &mut key)?;
            check(repo, &signals.ped_faces.file, &mut key)?;
            // Head dimensions and lens placement are provenance inputs too.
            key.update(fs::read(repo.join(eo_props::signal_models::PROVENANCE))?);
        }
        if let Some(wall) = eo_props::wall_meter::active() {
            check(repo, &wall.prop, &mut key)?;
            check(repo, &wall.recessed, &mut key)?;
        }
        if let Some(emb) = eo_props::embarcadero_props::try_load(repo) {
            for prop in [
                &emb.lamp,
                &emb.cafe_patio,
                &emb.tree_grate,
                &emb.great_seal,
                &emb.market_stall,
                &emb.departures_sign,
                &emb.bay_patio,
                &emb.bronze_plaque,
                &emb.gourmet_counter,
                &emb.bistro_set,
            ] {
                check(repo, prop, &mut key)?;
            }
            key.update(fs::read(
                repo.join(eo_props::embarcadero_props::PROVENANCE),
            )?);
            if let Some(lamp) = eo_props::overhead::try_load_chinatown_lamp(repo) {
                check(repo, &lamp, &mut key)?;
                key.update(lamp.sha256.as_bytes());
            }
        }
        let atlas = &source.consts["vegetationAtlas"];
        let path = repo
            .join("public")
            .join(atlas["url"].as_str().context("vegetation URL")?);
        let provenance: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../public/assets/vegetation/ez-vegetation-v1.provenance.json"
        ))?;
        let row = &provenance["atlas"];
        ensure!(
            path.file_name().and_then(|name| name.to_str()) == row["file"].as_str()
                && glb::sha256_hex(&fs::read(path)?)
                    == row["sha256"].as_str().context("atlas hash")?,
            "vegetation atlas mismatch"
        );
        let digest: String = key.finalize().iter().map(|v| format!("{v:02x}")).collect();
        let root = root.join(digest);
        for dir in [&root, &root.join("props")] {
            if dir.try_exists()? {
                ensure!(dir.symlink_metadata()?.is_dir(), "invalid cache directory");
            }
        }
        if root.join("props").is_dir() {
            for entry in fs::read_dir(root.join("props"))? {
                ensure!(entry?.file_type()?.is_file(), "invalid cache entry");
            }
        }
        println!("native furniture: verified sources, local cache");
        Ok(Self { root, _lock: lock })
    }
}

fn check(repo: &Path, prop: &StreetProp, key: &mut Sha256) -> Result<()> {
    let path = repo.join(&prop.path);
    // Missing optional files use Earth’s own fallback. Keep that
    // library distinct from one with the file restored.
    let present = path.try_exists()?;
    key.update([present as u8]);
    if !present {
        return Ok(());
    }
    let asset = AssetRef {
        url: format!("/{}", prop.path.trim_start_matches("public/")),
        sha256: prop.sha256.clone(),
        bytes: prop.bytes,
        storey: None,
    };
    glb::read_verified(&path, &asset)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_optional_asset_changes_key_and_stale_bytes_reject_cache() -> Result<()> {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        let bytes = include_bytes!("furniture_cache.rs");
        let mut prop = StreetProp {
            path: "examples/street_frame/furniture_cache.rs".into(),
            sha256: glb::sha256_hex(bytes),
            bytes: bytes.len() as u64,
            triangles: None,
            dimensions_m: None,
        };
        let mut present = Sha256::new();
        check(repo, &prop, &mut present)?;
        prop.sha256 = "0".repeat(64);
        assert!(check(repo, &prop, &mut Sha256::new()).is_err());
        prop.path = "examples/street_frame/optional-missing.glb".into();
        let mut missing = Sha256::new();
        check(repo, &prop, &mut missing)?;
        assert_ne!(present.finalize(), missing.finalize());
        Ok(())
    }
}
