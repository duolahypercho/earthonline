//! The per-tile plan cache (design 3.2, 10.3): stage F0 (doors and openings
//! only) and stage F1 (full plans) per 128 m kit tile, each under a key of its
//! tracked inputs only (P11: no `external/` digest), built near the camera and
//! never for the whole world at launch.

use serde::{Deserialize, Serialize};

/// A kit tile (128 m) index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TileKey {
    pub tx: i32,
    pub tz: i32,
}

/// The inputs a stage's key is made from (design 10.3).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KeyParts {
    pub frontage_source_hash: String,
    pub kit_source_hash: String,
    pub kit_inputs_key: String,
    pub parcels_digest: String,
    /// F1 only.
    pub street_world_source_hash: String,
    pub street_options_tag: String,
    pub one_ground_tag: String,
    pub rulebook_digest: String,
    pub survey_digest: String,
    pub areas_digest: String,
    pub switches_tag: String,
}

/// Every building's plan in one tile.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TilePlans {
    pub tile: Option<TileKey>,
    pub plans: Vec<crate::FrontagePlan>,
}

use crate::areas::AreaSource;
use crate::input::{FrontageGround, FrontageInput, Rows};
use crate::survey::SurveySource;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A stage of the cache (design 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Doors and openings only (`frontage-f0`).
    F0,
    /// Full plans (`frontage`).
    F1,
}

impl Stage {
    pub fn folder(self) -> &'static str {
        match self {
            Stage::F0 => "frontage-f0",
            Stage::F1 => "frontage",
        }
    }
}

impl KeyParts {
    /// The stage's key (design 10.3): F0 from the kit and parcel inputs, F1
    /// from the F0 key plus the street, ground, rows, survey, areas and
    /// switches. No `external/` digest enters either (P11).
    pub fn key(&self, stage: Stage) -> String {
        let mut h = Sha256::new();
        h.update(crate::FRONTAGE_VERSION.as_bytes());
        for part in [&self.frontage_source_hash, &self.kit_source_hash, &self.kit_inputs_key, &self.parcels_digest] {
            h.update(part.as_bytes());
            h.update([0u8]);
        }
        if stage == Stage::F1 {
            for part in [
                &self.street_world_source_hash,
                &self.street_options_tag,
                &self.one_ground_tag,
                &self.rulebook_digest,
                &self.survey_digest,
                &self.areas_digest,
                &self.switches_tag,
            ] {
                h.update(part.as_bytes());
                h.update([0u8]);
            }
        }
        h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect()
    }
}

/// The file of one tile's plans under a cache root.
pub fn tile_path(root: &Path, stage: Stage, key: &str, tile: TileKey) -> PathBuf {
    root.join(stage.folder()).join(key).join(format!("{}_{}.bin", tile.tx, tile.tz))
}

/// Read a tile's cached plans (None: absent, unreadable or another format).
pub fn load(path: &Path) -> Option<TilePlans> {
    let bytes = std::fs::read(path).ok()?;
    let mut text = String::new();
    flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut text).ok()?;
    serde_json::from_str(&text).ok()
}

/// Write a tile's plans (gzip JSON, written to a temporary name then renamed
/// so a reader never sees half a file).
pub fn save(path: &Path, plans: &TilePlans) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let json = serde_json::to_vec(plans).map_err(std::io::Error::other)?;
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut gz = flate2::write::GzEncoder::new(std::fs::File::create(&tmp)?, flate2::Compression::default());
        gz.write_all(&json)?;
        gz.finish()?;
    }
    std::fs::rename(tmp, path)
}

/// Plan a tile's buildings (stage F1): every building whose record the tile
/// anchors, in record order. Each plan depends only on its own inputs, so a
/// tile's plans are the same whichever tiles are planned with it (gate G15).
pub fn plan_tile(tile: TileKey, inputs: &[&FrontageInput], ground: &dyn FrontageGround, rows: &Rows, survey: &dyn SurveySource, areas: &dyn AreaSource) -> TilePlans {
    let mut sorted: Vec<&&FrontageInput> = inputs.iter().collect();
    sorted.sort_by(|a, b| a.record_id.cmp(&b.record_id).then(a.building.cmp(&b.building)));
    TilePlans { tile: Some(tile), plans: sorted.into_iter().map(|i| crate::plan_building(i, ground, rows, survey, areas)).collect() }
}

/// The tile's plans from the cache, or planned and written (with
/// `--no-frontage-cache`, always planned and never written).
#[allow(clippy::too_many_arguments)]
pub fn tile_plans(root: &Path, key: &str, tile: TileKey, inputs: &[&FrontageInput], ground: &dyn FrontageGround, rows: &Rows, survey: &dyn SurveySource, areas: &dyn AreaSource) -> TilePlans {
    let path = tile_path(root, Stage::F1, key, tile);
    if crate::switches::cache() {
        if let Some(p) = load(&path) {
            return p;
        }
    }
    let plans = plan_tile(tile, inputs, ground, rows, survey, areas);
    if crate::switches::cache() {
        let _ = save(&path, &plans);
    }
    plans
}
