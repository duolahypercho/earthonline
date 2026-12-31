//! The live settings with scope (eo-data `scoped`) of this run: the layer it starts with
//! (`--settings-layer`), the city and climate its places are in, and the blocks a point names. The live
//! editor (play/live/settings.rs) changes them.

use crate::block_at::Streets;
use anyhow::{Context, Result, anyhow, ensure};
use eo_assets::material_live::{self, LiveRecords, Store};
use eo_assets::material_record::Reach;
use eo_data::geo::GeoFrame;
use eo_data::scoped::{Here, Layer, block_point};
use eo_props::veg_region::climate::Grid;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The city this game draws, by its folder under `public/data`: every place in it is in `city/sf`.
pub(crate) const CITY: &str = "sf";

/// The layer this run started with, and its file.
static START: OnceLock<(PathBuf, Layer)> = OnceLock::new();
static RESUMED: OnceLock<Layer> = OnceLock::new();

struct Plan {
    streets: Streets,
    frame: GeoFrame,
    centre: [f64; 2],
}
static PLAN: OnceLock<Option<Plan>> = OnceLock::new();

impl Plan {
    fn of(city: &eo_data::City) -> Self {
        let c = &city.meta.center;
        Self { streets: Streets::new(&city.roads), frame: GeoFrame::of_city(&city.meta), centre: [c.lat, c.lon] }
    }
}

/// Hand over the city the run has loaded, so a block is found without reading it again.
pub(crate) fn set_city(city: &eo_data::City) {
    PLAN.get_or_init(|| Some(Plan::of(city)));
}

fn plan() -> Option<&'static Plan> {
    PLAN.get_or_init(|| {
        let city = eo_data::DataPaths::discover().and_then(|p| eo_data::City::load(&p)).inspect_err(|e| eprintln!("live settings: no blocks and no climate: {e:#}")).ok()?;
        Some(Plan::of(&city))
    })
    .as_ref()
}

/// The Koeppen-Geiger class of the city this run draws, such as `Csb`. One for all of it, read at
/// its centre: the map's cells are 28 km, so a class can change along a straight line in a city.
pub(crate) fn climate() -> Option<&'static str> {
    let [lat, lon] = plan()?.centre;
    Some(Grid::get().at(lat, lon)?.koppen)
}

/// Whether some place on Earth has this class.
pub(crate) fn is_climate(class: &str) -> bool {
    let grid = Grid::get();
    let [w, h] = grid.size();
    (0..w * h).any(|i| grid.cell(i).koppen == class)
}

/// What holds everywhere in this city, for a thing's own `Here` to start from. The climate is
/// looked up only when an edit names one.
pub(crate) fn in_city(s: &LiveRecords) -> Here<'static> {
    let asked = s.layer().at.keys().any(|scope| scope.contains("climate/"));
    Here { city: Some(CITY), climate: if asked { climate() } else { None }, ..Default::default() }
}

/// The outline of the block the point `id` is in.
pub(crate) fn block(id: &str) -> Option<Vec<[f64; 2]>> {
    let plan = plan()?;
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
    RESUMED.get().or_else(|| START.get().map(|(_, layer)| layer))
}

/// The supervisor restores editor fields after the first frame. Install the scoped
/// layer now so startup-only settings take effect before the agent library is cooked.
pub(crate) fn resume(layer: Layer) -> Result<()> {
    store()?.set_layer(layer.clone())?;
    RESUMED.set(layer).map_err(|_| anyhow!("live settings: resumed twice"))
}

/// Startup layers and live edits must agree about which draw paths exist.
pub(crate) fn check_optics(scope: &str, name: &str) -> Result<()> {
    if !eo_data::optics::relevant(name) { return Ok(()) }
    if let Some(id) = scope.strip_prefix("object/") {
        ensure!(eo_render::surface_optics::enabled(), "{scope}: remove --no-surface-optics and restart to use individual surface settings");
        static ARGS: OnceLock<Vec<String>> = OnceLock::new();
        let raw = ARGS.get_or_init(|| std::env::args().collect());
        let available = |feature: &str| crate::last_switch_in(raw, feature) != Some(false);
        match eo_data::optics::target(id)? {
            eo_data::optics::Target::Car { id, .. } => {
                ensure!(available("car-day-glass") && available("car-materials") && available("agents"), "{scope}: car parts need --car-day-glass, --car-materials and agents");
                ensure!(crate::agents::one_car::CarName::parse(id).is_some(), "{scope}: use a car id from player.cars");
            }
            eo_data::optics::Target::Window(_) => {
                ensure!(available("hybrid-rooms") && available("window-glass"), "{scope}: window keys need hybrid rooms and window glass");
            }
            _ => {}
        }
    }
    if name.starts_with("window/glass.") && !scope.starts_with("object/") {
        ensure!(eo_render::rooms::real_windows(), "{scope}: window/glass needs --real-windows");
    }
    Ok(())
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
        for (scope, e) in &layer.at {
            for name in e.values.keys() {
                check_optics(scope, name)?;
            }
        }
        eo_render::surface_optics::check_capacity(&layer)?;
        let mut settings = store()?;
        if settings.set_layer(layer.clone())? {
            eo_render::surface_optics::stage(&settings);
        }
        Ok(layer)
    };
    let layer = read().with_context(|| format!("--settings-layer {}", path.display()))?;
    eprintln!("live settings: {} scopes from {}", layer.at.len(), path.display());
    START.set((path.to_owned(), layer)).map_err(|_| anyhow!("--settings-layer: read twice at once"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn individual_glass_works_without_room_schedule_flags() {
        for scope in ["object/window/12345", "object/surface/1,2,3/1,1,1"] {
            for field in ["sides", "frost", "opacity", "reflect", "tint", "tv", "dirt"] {
                check_optics(scope, &format!("window/glass.{field}")).unwrap();
            }
        }
        check_optics("object/car/player/front-left", "surface/optics.frost").unwrap();
    }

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
