//! The live settings with scope (eo-data `scoped`) of this run: the layer it starts with
//! (`--settings-layer`), the city its places are in, and the blocks a point names. The live
//! editor (play/live/settings.rs) changes them.

use anyhow::{Context, Result, anyhow, ensure};
use eo_assets::material_live::{self, LiveRecords, Store};
use eo_assets::material_record::Reach;
use eo_data::geo::GeoFrame;
use eo_data::scoped::{Here, Layer, block_point};
use crate::block_at::Streets;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The city this game draws, by its folder under `public/data`: every place in it is in `city/sf`.
pub(crate) const CITY: &str = "sf";

/// The layer this run started with, and its file.
static START: OnceLock<(PathBuf, Layer)> = OnceLock::new();

struct Plan {
    streets: Streets,
    frame: GeoFrame,
}
static PLAN: OnceLock<Option<Plan>> = OnceLock::new();

/// Hand over the city the run has loaded, so a block is found without reading it again.
pub(crate) fn set_city(city: &eo_data::City) {
    PLAN.get_or_init(|| Some(Plan { streets: Streets::new(&city.roads), frame: GeoFrame::of_city(&city.meta) }));
}

/// What holds everywhere in this city, for a thing's own `Here` to start from.
pub(crate) fn in_city(_: &LiveRecords) -> Here<'static> {
    Here { city: Some(CITY), ..Default::default() }
}

/// The outline of the block the point `id` is in.
pub(crate) fn block(id: &str) -> Option<Vec<[f64; 2]>> {
    let plan = PLAN.get_or_init(|| {
        let city = eo_data::DataPaths::discover().and_then(|p| eo_data::City::load(&p)).inspect_err(|e| eprintln!("live settings: no blocks: {e:#}")).ok()?;
        Some(Plan { streets: Streets::new(&city.roads), frame: GeoFrame::of_city(&city.meta) })
    });
    let plan = plan.as_ref()?;
    let [lat, lon] = block_point(id).ok()?;
    let ring = plan.streets.block(plan.frame.plan_xz(lat, lon))?;
    Some(ring.iter().map(|p| plan.frame.lat_lon(p[0], p[1])).map(|(lat, lon)| [lat, lon]).collect())
}

/// The settings' table, and how a block is found, in `s`.
fn join(s: &mut LiveRecords) -> Result<()> {
    s.add_settings()?;
    s.set_find(Box::new(|kind, id| if kind == Reach::Block { block(id) } else { None }));
    Ok(())
}

/// The process's store with the settings in it.
pub(crate) fn store() -> Result<Store> {
    let mut s = material_live::store();
    join(&mut s)?;
    Ok(s)
}

/// What the run started with.
pub(crate) fn start() -> Option<&'static Layer> {
    START.get().map(|(_, layer)| layer)
}

/// (`--settings-layer <file>`) Start with the edits a file holds, as the live editor's
/// `settings.save` writes them.
pub(crate) fn load(path: &str) -> Result<()> {
    let path = Path::new(path);
    if let Some((first, _)) = START.get() {
        ensure!(first == path, "--settings-layer: one file, not {} and {}", first.display(), path.display());
        return Ok(());
    }
    let read = || -> Result<Layer> {
        let layer = Layer::parse(&std::fs::read_to_string(path)?)?;
        store()?.set_layer(layer.clone())?;
        Ok(layer)
    };
    let layer = read().with_context(|| format!("--settings-layer {}", path.display()))?;
    eprintln!("live settings: {} scopes from {}", layer.at.len(), path.display());
    START.set((path.to_owned(), layer)).map_err(|_| anyhow!("--settings-layer: read twice at once"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block named by its own middle is the same block, in the city the game ships.
    #[test]
    fn a_point_in_the_mission_names_its_block() {
        let ring = block("37.7599,-122.4215").expect("Valencia and 18th Street, San Francisco");
        let middle = eo_data::scoped::point_in(&ring).unwrap();
        let again = block(&format!("{},{}", middle[0], middle[1])).unwrap();
        assert_eq!(ring, again);
        let side = |k: usize| ring.iter().map(|p| p[k]).fold(f64::MIN, f64::max) - ring.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
        assert!((0.0005..0.004).contains(&side(0)) && (0.0005..0.004).contains(&side(1)), "{ring:?}");
        assert!(block("37.70,-123.20").is_none(), "the open sea");
        let mut s = LiveRecords::default();
        join(&mut s).unwrap();
        let at = r#"{"block/37.7599,-122.4215": {"wall/weather.wear": 0.9}}"#;
        s.set_layer(Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() }).unwrap();
        let wear = |at| s.resolve_number("wall/weather.wear", &eo_data::scoped::Here { at: Some(at), ..Default::default() }, 0.25).unwrap();
        assert_eq!((wear(middle), wear([middle[0] + 0.01, middle[1]])), (0.9, 0.25));
    }
}
