//! (`--planet-trees`) A package's mapped trees: read once from its own verified
//! extract, then placed on each cut's ground in the cut's frame.
use super::osm::{self, Blocked, TreeBlocks};
use anyhow::{Context, Result, ensure};
use eo_assets::region::OsmSource;
use eo_data::planet::{Ecef, GeoPos, LocalFrame, Stream};
use eo_props::{veg_region::Catalog, veg_stand_in};
use eo_render::planet::Plant;
use serde_json::json;
use std::{collections::BTreeMap, io::Read, path::Path};

const LIMIT: u64 = 16 * 1024 * 1024;

struct Tree {
    survey: GeoPos,
    plant: Plant,
}

pub(super) struct Plants {
    trees: Vec<Tree>,
    /// What the map held and why some are not placed.
    report: serde_json::Value,
}

impl Plants {
    pub(super) fn open(path: &Path, meta: &OsmSource) -> Result<Self> {
        let mut bytes = Vec::new();
        osm::source_file(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= LIMIT as usize && eo_assets::glb::sha256_hex(&bytes) == meta.sha256,
            "OSM source size or digest mismatch"
        );
        Self::read(&bytes, meta.frame()?)
    }

    /// `frame` is the survey's own. The region whose plant list fills what the
    /// map does not say comes from its origin alone.
    pub(super) fn read(bytes: &[u8], frame: LocalFrame) -> Result<Self> {
        let at = frame.world([0.; 3]).geodetic().context("survey origin")?;
        let catalog = Catalog::get();
        let city = catalog.place(at.lat(), at.lon()).context("no plant list for this place")?;
        let survey = osm::tree_survey(bytes, frame)?;
        let blocks: TreeBlocks = osm::tree_blocks(bytes, frame)?;
        let (mut building, mut carriageway, mut stall, mut not_drawn) = (0u32, 0u32, 0u32, 0u32);
        let mut steps = BTreeMap::new();
        let mut trees = Vec::new();
        for t in veg_stand_in::planted(catalog, &survey, &city.region) {
            match blocks.at(t.pos) {
                Some(Blocked::Building) => building += 1,
                Some(Blocked::Carriageway) => carriageway += 1,
                Some(Blocked::ParkingStall) => stall += 1,
                None => {
                    let s = &t.stand_in;
                    let Some(street) = s.street.clone() else {
                        not_drawn += 1;
                        continue;
                    };
                    *steps.entry(s.step.name()).or_insert(0u32) += 1;
                    let survey = frame.world([t.pos[0], 0., t.pos[1]]).geodetic().context("tree position")?;
                    trees.push(Tree {
                        survey: GeoPos::new(survey.lat(), survey.lon(), 0.).context("tree position")?,
                        plant: Plant {
                            pos: [0.; 3],
                            yaw: ((t.seed >> 8) & 0xffff) as f32 / 65536. * std::f32::consts::TAU,
                            height_m: t.height_m,
                            crown_m: t.crown_m,
                            variant: (t.seed & 255) as u32,
                            survey_row: s.row,
                            street,
                        },
                    });
                }
            }
        }
        let report = json!({
            "region": city.region,
            "mapped_trees": survey.trees.len(),
            "mapped_rows": survey.rows.len(),
            "in_a_building": building,
            "in_a_carriageway": carriageway,
            "in_a_parking_stall": stall,
            "no_model": not_drawn,
            "model_found_by": steps,
        });
        eprintln!("planet trees: {} to place, {report}", trees.len());
        Ok(Self { trees, report })
    }

    /// Stand each tree on `ground` (the surface height in metres at a place,
    /// None off the resident tiles), dropping those at or below still water.
    fn stand(&self, frame: LocalFrame, water_m: f64, mut ground: impl FnMut(GeoPos) -> Option<f64>) -> (Vec<Plant>, serde_json::Value) {
        let (mut off_ground, mut in_water) = (0u32, 0u32);
        let mut out = Vec::with_capacity(self.trees.len());
        for t in &self.trees {
            let Some(h) = ground(t.survey) else {
                off_ground += 1;
                continue;
            };
            if h <= water_m + 0.01 {
                in_water += 1;
                continue;
            }
            let Some(foot) = GeoPos::new(t.survey.lat(), t.survey.lon(), h) else {
                off_ground += 1;
                continue;
            };
            let pos = frame.local(foot.ecef()).map(|v| v as f32);
            out.push(Plant { pos, ..t.plant.clone() });
        }
        let mut report = self.report.clone();
        report["no_resident_ground"] = json!(off_ground);
        report["in_water"] = json!(in_water);
        (out, report)
    }

    /// On the same surface the walk island and the drawn ground use.
    pub(super) fn place(&self, stream: &Stream, frame: LocalFrame) -> (Vec<Plant>, serde_json::Value) {
        self.stand(frame, stream.store().geoid_m(), |p| {
            stream.detail_surface(p).and_then(Ecef::geodetic).map(|p| p.height())
        })
    }
}

#[cfg(test)]
mod tests;
