//! The waterfront corridor's kill switches (`eo-app --no-<feature>`): each
//! restores the previous output when off. Process-wide, set once at start-up
//! before the landmark set is built (as `eo_agents::motion::set_enabled`).

use std::sync::atomic::{AtomicBool, Ordering};

static FERRY_BUILDING: AtomicBool = AtomicBool::new(true);

/// The Ferry Building (ferry_building.rs) in place of its record's plain box
/// (`--no-ferry-building`: the box, as before).
pub fn ferry_building() -> bool {
    FERRY_BUILDING.load(Ordering::Relaxed)
}

pub fn set_ferry_building(on: bool) {
    FERRY_BUILDING.store(on, Ordering::Relaxed);
}

static FERRY_PHOTO_FRONTAGE: AtomicBool = AtomicBool::new(true);

/// The switch that restores the frontage as it was before it was matched to photos.
pub const FERRY_PHOTO_FRONTAGE_SWITCH: &str = "--no-ferry-photo-frontage";

/// The Ferry Building frontage matched to open-licence photographs
/// (ferry-building.json sources `commons-ferry-2024`, `commons-ferry-2022`): the
/// sandstone and the tower in the tints fitted to them (`stone`, `towerFinish`), and the forecourt apron welded flush to the walk it
/// meets, its lip within California Building Code 11B-303.2
/// (`--no-ferry-photo-frontage`: the slate-blue tints and the 10 mm weld, as before).
pub fn ferry_photo_frontage() -> bool {
    FERRY_PHOTO_FRONTAGE.load(Ordering::Relaxed)
}

pub fn set_ferry_photo_frontage(on: bool) {
    FERRY_PHOTO_FRONTAGE.store(on, Ordering::Relaxed);
}

static PLAZA_SURVEYS: AtomicBool = AtomicBool::new(true);

/// `--no-plaza-surveys` (eo-app): the plaza paving's surveyed records off.
pub const PLAZA_SURVEYS_SWITCH: &str = "--no-plaza-surveys";

/// The plazas whose paving was read from a photograph (plaza.rs `surveys`,
/// data/plaza-surveys.json): their style and slabs from the record
/// (`--no-plaza-surveys`: the style from the OSM tag or the id's hash, drawn
/// as that style's pavers, as before).
pub fn plaza_surveys() -> bool {
    PLAZA_SURVEYS.load(Ordering::Relaxed)
}

pub fn set_plaza_surveys(on: bool) {
    PLAZA_SURVEYS.store(on, Ordering::Relaxed);
}

static TRAM_TRACKS: AtomicBool = AtomicBool::new(true);
static QUAY_RAILING: AtomicBool = AtomicBool::new(true);

/// The streetcar rails of the corridor (tram.rs; `--no-tram-tracks`: none, as before).
pub fn tram_tracks() -> bool {
    TRAM_TRACKS.load(Ordering::Relaxed)
}

pub fn set_tram_tracks(on: bool) {
    TRAM_TRACKS.store(on, Ordering::Relaxed);
}

static RAIL_TUNNEL_FILTER: AtomicBool = AtomicBool::new(true);
static TRANSIT_STOPS: AtomicBool = AtomicBool::new(false);

/// The street-running rail stops' boarding islands (transit_stops.rs, data/sf-rail-platforms.json,
/// checked against the transit feeds; `--transit-stops`, opt-in: off, no island, as before).
pub fn transit_stops() -> bool {
    TRANSIT_STOPS.load(Ordering::Relaxed)
}

pub fn set_transit_stops(on: bool) {
    TRANSIT_STOPS.store(on, Ordering::Relaxed);
}
static SUBWAY: AtomicBool = AtomicBool::new(false);

/// The underground stations (subway_deck.rs: Embarcadero's walkable
/// blockout, its stairwells opened in the sidewalk; `--subway`, opt-in until
/// matched captures and the visual gate pass; off: no station, as before).
/// A world switch: the client and the server must agree.
pub fn subway() -> bool {
    SUBWAY.load(Ordering::Relaxed)
}

pub fn set_subway(on: bool) {
    SUBWAY.store(on, Ordering::Relaxed);
}

/// (`--subway`) The street wells lit by the sky they see through their openings (the deck's sky bake, subway_well.rs);
/// off (`--no-well-daylight`): no bake, the wells' surfaces lit as open ground.
static WELL_DAYLIGHT: AtomicBool = AtomicBool::new(true);

pub fn well_daylight() -> bool {
    WELL_DAYLIGHT.load(Ordering::Relaxed)
}

pub fn set_well_daylight(on: bool) {
    WELL_DAYLIGHT.store(on, Ordering::Relaxed);
}

/// (`--subway`) The escalators run (subway_well.rs `Well::conveyor`): their belts carry a body standing on them and
/// the city's vertex shader runs their steps; off (`--no-running-escalators`): still, as before.
static RUNNING_ESCALATORS: AtomicBool = AtomicBool::new(true);

pub fn running_escalators() -> bool {
    RUNNING_ESCALATORS.load(Ordering::Relaxed)
}

pub fn set_running_escalators(on: bool) {
    RUNNING_ESCALATORS.store(on, Ordering::Relaxed);
}

/// A lift car finished inside as a transit lift's is (lift_car.rs: panels, handrails, operating panel, lit
/// ceiling, studded floor, drawn by eo-render's lift finishes); off (`--no-lift-interior`): the plain car, as before.
static LIFT_INTERIOR: AtomicBool = AtomicBool::new(true);

pub fn lift_interior() -> bool {
    LIFT_INTERIOR.load(Ordering::Relaxed)
}

pub fn set_lift_interior(on: bool) {
    LIFT_INTERIOR.store(on, Ordering::Relaxed);
}

static SUBWAY_ART: AtomicBool = AtomicBool::new(false);

/// The stations drawn as their baked art (eo-app `--subway-art`, with
/// `--subway`: station.rs loads the Blender model public/assets/stations/),
/// so the deck draws only what the art leaves out, its street entrances
/// (`subway_deck::build`). Drawing only: the walk, the barriers and the
/// layout are the same either way.
pub fn subway_art() -> bool {
    SUBWAY_ART.load(Ordering::Relaxed)
}

pub fn set_subway_art(on: bool) {
    SUBWAY_ART.store(on, Ordering::Relaxed);
}

/// The corridor's street rails leave out the rail ways that run underground
/// (tram.rs, data/sf-rail-tunnels.json: the Central Subway under
/// Stockton Street and the Muni Metro under Market Street and The Embarcadero)
/// (`--no-rail-tunnel-filter`: drawn in the street with the rest, as before).
pub fn rail_tunnel_filter() -> bool {
    RAIL_TUNNEL_FILTER.load(Ordering::Relaxed)
}

pub fn set_rail_tunnel_filter(on: bool) {
    RAIL_TUNNEL_FILTER.store(on, Ordering::Relaxed);
}

/// The guard rail on the Embarcadero's quay wall (waterfront.rs `quay_railing`; `--no-quay-railing`: none, as before).
pub fn quay_railing() -> bool {
    QUAY_RAILING.load(Ordering::Relaxed)
}

pub fn set_quay_railing(on: bool) {
    QUAY_RAILING.store(on, Ordering::Relaxed);
}

static FERRY_BUILDING_DETAIL: AtomicBool = AtomicBool::new(true);
static RAIL_FINISH: AtomicBool = AtomicBool::new(true);
static CORRIDOR_PALMS: AtomicBool = AtomicBool::new(true);
static GUARD_DETAIL: AtomicBool = AtomicBool::new(true);
static PIER_SHEDS: AtomicBool = AtomicBool::new(true);

/// The Ferry Building's second pass (ferry_building.rs `Detail`): sandstone
/// ashlar at its course size, banded rustication, deep reveals, keystones,
/// modillion cornice, granite plinth, weathering, the tower's balustrades
/// (`--no-ferry-building-detail`: the first pass, as before).
pub fn ferry_building_detail() -> bool {
    FERRY_BUILDING_DETAIL.load(Ordering::Relaxed)
}

pub fn set_ferry_building_detail(on: bool) {
    FERRY_BUILDING_DETAIL.store(on, Ordering::Relaxed);
}

/// The rails' finish (tram.rs): a worn running band, oxidised gauge and field
/// sides and a grimed flangeway (`--no-rail-finish`: one bare-steel head, as before).
pub fn rail_finish() -> bool {
    RAIL_FINISH.load(Ordering::Relaxed)
}

pub fn set_rail_finish(on: bool) {
    RAIL_FINISH.store(on, Ordering::Relaxed);
}

/// The Canary Island date palms of the Embarcadero and the Ferry Building
/// plaza (palms.rs; `--no-corridor-palms`: none, as before).
pub fn corridor_palms() -> bool {
    CORRIDOR_PALMS.load(Ordering::Relaxed)
}

pub fn set_corridor_palms(on: bool) {
    CORRIDOR_PALMS.store(on, Ordering::Relaxed);
}

/// The quay guard's second pass (waterfront.rs `quay_railing_with`): the
/// corridor's quay on its own top at the drawn carpet's level (`quay_lift`,
/// so the guard's 42 in stand over the walk, not over a raised shelf), a kick
/// plate on the coping, base plates, and pickets the wire pass draws
/// coverage-faded (`--no-guard-detail`: the first pass on the JS crest, as before).
pub fn guard_detail() -> bool {
    GUARD_DETAIL.load(Ordering::Relaxed)
}

pub fn set_guard_detail(on: bool) {
    GUARD_DETAIL.store(on, Ordering::Relaxed);
}

/// The Ferry Plaza's gate sheds as steel canopies over their gangway
/// pavilions (waterfront.rs `ferry_sheds`; `--no-pier-sheds`: the JS's boxes, as before).
pub fn pier_sheds() -> bool {
    PIER_SHEDS.load(Ordering::Relaxed)
}

pub fn set_pier_sheds(on: bool) {
    PIER_SHEDS.store(on, Ordering::Relaxed);
}

static RAIL_POLISH: AtomicBool = AtomicBool::new(true);

/// The rails' polish (tram.rs): the running band burnished bare steel
/// (metalness 1, roughness 0.2) and bituminous sealant joints either side of
/// each rail (`--no-rail-polish`: the second pass's worn band, as before).
pub fn rail_polish() -> bool {
    RAIL_POLISH.load(Ordering::Relaxed)
}

pub fn set_rail_polish(on: bool) {
    RAIL_POLISH.store(on, Ordering::Relaxed);
}

static FERRY_BUILDING_RELIEF: AtomicBool = AtomicBool::new(true);

/// The Ferry Building's third pass (ferry_building.rs `Relief`): the cornices'
/// occlusion on the wall under them, darker reveals, the glazing one pane per
/// light with its own room tone or a blind and at a near-mirror roughness,
/// frames standing proud of the glass round the fanlights too, and voussoirs
/// of their own tone in the archivolts (`--no-facade-relief`: the second pass, as before).
pub fn ferry_building_relief() -> bool {
    FERRY_BUILDING_RELIEF.load(Ordering::Relaxed)
}

pub fn set_ferry_building_relief(on: bool) {
    FERRY_BUILDING_RELIEF.store(on, Ordering::Relaxed);
}

static PALM_DETAIL: AtomicBool = AtomicBool::new(true);

/// The corridor palms' second pass (palms.rs): a tree well of decomposed
/// granite with its edge and the trunk's occlusion, root initials at the
/// foot, the leaf-base scars as a diamond lattice in the trunk, senescent
/// lower leaves and the spear, and unsurveyed palms varied in size and lean
/// (`--no-palm-detail`: the first pass, as before).
pub fn palm_detail() -> bool {
    PALM_DETAIL.load(Ordering::Relaxed)
}

pub fn set_palm_detail(on: bool) {
    PALM_DETAIL.store(on, Ordering::Relaxed);
}

static PALM_LEAF_ALBEDO: AtomicBool = AtomicBool::new(false);

/// (`--palm-leaf-albedo`, opt-in) The corridor palms' live leaflets at a measured leaf's
/// reflectance (palms.rs `leaf_linear`: LOPEX93's fresh-leaf luminance, the chroma of the
/// Embarcadero palms' leaflets in four SF photographs) and the crown's shade no longer baked into
/// their colour (the renderer's shadow maps and screen occlusion draw it). Off: the INFERRED
/// colours with the shade baked in, as before.
pub fn palm_leaf_albedo() -> bool {
    PALM_LEAF_ALBEDO.load(Ordering::Relaxed)
}

pub fn set_palm_leaf_albedo(on: bool) {
    PALM_LEAF_ALBEDO.store(on, Ordering::Relaxed);
}

/// The Golden Gate shore-ground pass (iteration 2) and its parts, read from
/// the command line (`eo-app --no-<name>`; main.rs passes the names through):
/// `--no-gg2-ground` turns every part off at once, restoring the ground,
/// beaches and waterfront as they were before the pass.
pub const SHORE_GROUND_SWITCHES: [&str; 7] = ["beach-sand-limit", "sand-albedo", "rocks", "riprap", "pier-lines", "ground-steps", "season-seam"];

/// The terrain-surface track's switch names (the roll-up first, full
/// `--no-` names); eo-app accepts them. `gg3_ground(<name without --no->)`
/// reads one; `--no-gg3-ground` and `--no-gg3` turn every part off.
pub const GG3_SWITCHES: &[&str] = &["--no-gg3-ground", "--no-facet-normal-fix", "--no-terrain-detail", "--no-terrain-materials", "--no-bluff-soil", "--no-bank-grade", "--no-sand-detail2"];

/// Whether the terrain-surface part `name` (a `GG3_SWITCHES` name without
/// `--no-`, not the roll-up) is on: off with `--no-<name>`, the roll-up
/// `--no-gg3-ground` or every track's `--no-gg3`.
pub fn gg3_ground(name: &str) -> bool {
    static ARGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    gg3_ground_in(ARGS.get_or_init(|| std::env::args().collect()), name)
}

/// `gg3_ground` over a given argument list.
pub fn gg3_ground_in(args: &[String], name: &str) -> bool {
    debug_assert!(GG3_SWITCHES[1..].iter().any(|s| s.strip_prefix("--no-") == Some(name)), "unknown terrain-surface switch {name}");
    !args.iter().any(|a| a == "--no-gg3-ground" || a == "--no-gg3" || a.strip_prefix("--no-") == Some(name))
}

/// Whether the shore-ground part `name` (one of `SHORE_GROUND_SWITCHES`) is on.
pub fn shore_ground(name: &str) -> bool {
    static ARGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    shore_ground_in(ARGS.get_or_init(|| std::env::args().collect()), name)
}

/// The native cache folder as eo-app's `cache_dir` finds it (`--no-cache`:
/// none; `--cache <dir>`; else `EO_NATIVE_CACHE`, else the workspace's
/// `cache`, as eo-assets `default_cache_dir`), read from the command line,
/// for the loads the landmark build repeats beside main.rs's (the shore field).
pub fn cache_dir() -> Option<std::path::PathBuf> {
    cache_dir_in(&std::env::args().collect::<Vec<_>>(), std::env::var_os("EO_NATIVE_CACHE"))
}

/// `cache_dir` over a given argument list and `EO_NATIVE_CACHE`.
pub fn cache_dir_in(args: &[String], env: Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    if args.iter().any(|a| a == "--no-cache") {
        return None;
    }
    if let Some(i) = args.iter().rposition(|a| a == "--cache") {
        return args.get(i + 1).map(std::path::PathBuf::from);
    }
    Some(env.map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../cache")))
}

/// `shore_ground` over a given argument list.
pub fn shore_ground_in(args: &[String], name: &str) -> bool {
    debug_assert!(SHORE_GROUND_SWITCHES.contains(&name), "unknown shore-ground switch {name}");
    !args.iter().any(|a| a == "--no-gg2-ground" || a.strip_prefix("--no-") == Some(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shore_ground_switches_turn_off_alone_or_together() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for n in SHORE_GROUND_SWITCHES {
            assert!(shore_ground_in(&args(&["eo-app"]), n));
            assert!(!shore_ground_in(&args(&["eo-app", "--no-gg2-ground"]), n));
            assert!(!shore_ground_in(&args(&["eo-app", &format!("--no-{n}")]), n));
        }
        assert!(shore_ground_in(&args(&["eo-app", "--no-rocks"]), "riprap"));
    }

    #[test]
    fn the_terrain_surface_switches_turn_off_alone_or_together() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for full in &GG3_SWITCHES[1..] {
            let n = full.strip_prefix("--no-").unwrap();
            assert!(gg3_ground_in(&args(&["eo-app"]), n));
            assert!(!gg3_ground_in(&args(&["eo-app", "--no-gg3-ground"]), n));
            assert!(!gg3_ground_in(&args(&["eo-app", "--no-gg3"]), n));
            assert!(!gg3_ground_in(&args(&["eo-app", full]), n));
            // another part's switch, or round 2's roll-up, leaves it on
            assert!(gg3_ground_in(&args(&["eo-app", "--no-gg2-ground"]), n));
        }
        assert!(gg3_ground_in(&args(&["eo-app", "--no-terrain-detail"]), "facet-normal-fix"));
    }

    #[test]
    fn the_cache_folder_follows_the_app() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(cache_dir_in(&args(&["eo-app", "--no-cache"]), Some("e".into())), None);
        assert_eq!(cache_dir_in(&args(&["eo-app", "--cache", "c"]), Some("e".into())), Some("c".into()));
        assert_eq!(cache_dir_in(&args(&["--cache", "c", "--cache", "d"]), Some("e".into())), Some("d".into()));
        assert_eq!(cache_dir_in(&args(&["--no-cache", "--cache", "c"]), Some("e".into())), None);
        assert_eq!(cache_dir_in(&args(&["eo-app"]), Some("e".into())), Some("e".into()));
        assert!(cache_dir_in(&args(&["eo-app"]), None).is_some_and(|p| p.ends_with("../cache")));
    }
}

static RECORD_HEIGHTS: AtomicBool = AtomicBool::new(false);

/// (BU2) The authored skyline and waterfront buildings fitted to the building
/// record's lidar: each one whose survey describes its whole footprint is
/// rebuilt at the height whose top-down median, cell by 50 cm cell above the
/// local ground, equals the survey's (skyline.rs `fit_to_lidar`). Off by
/// default (`--record-heights`; off: the authored heights, as before).
pub fn record_heights() -> bool {
    RECORD_HEIGHTS.load(Ordering::Relaxed)
}

pub fn set_record_heights(on: bool) {
    RECORD_HEIGHTS.store(on, Ordering::Relaxed);
}

static SHOP_DEPTH: AtomicBool = AtomicBool::new(false);

/// (BU7/IN7) The skyline towers' arcade storefronts as clear glass over a lit
/// sales floor (shopfront.rs). Off by default (`--shop-depth`; off: the dark
/// tinted pane, as before).
pub fn shop_depth() -> bool {
    SHOP_DEPTH.load(Ordering::Relaxed)
}

pub fn set_shop_depth(on: bool) {
    SHOP_DEPTH.store(on, Ordering::Relaxed);
}

static FERRY_ARCHITECTURE: AtomicBool = AtomicBool::new(false);

/// Authentic Ferry Building Beaux-Arts architectural pass (ferry_building.rs):
/// 3-bay pavilion portals + giant diamond-lattice arches + flanking triple upper
/// windows + solid stepped parapet & flagpoles, diamond-lattice fanlight tracery
/// and pale-cream 3-bay casements across all nave arches, iconic rooftop
/// `PORT OF SAN FRANCISCO` open-lattice steel sign, live 4-face moving clock hands,
/// and bayward cantilevered steel-and-glass mezzanine promenade
/// (`--ferry-architecture` / `--no-ferry-architecture`; enabled natively by default at
/// `eo-app` startup across all launch modes, off in bare library tests unless set).
pub fn ferry_architecture() -> bool {
    FERRY_ARCHITECTURE.load(Ordering::Relaxed)
}

pub fn set_ferry_architecture(on: bool) {
    FERRY_ARCHITECTURE.store(on, Ordering::Relaxed);
}

static TRANSIT_STOP_FURNITURE: AtomicBool = AtomicBool::new(true);

/// Reusable citywide rail boarding island architecture (transit_stops.rs):
/// CA-standards detectable warning yellow tactile edge strips, curved bronze-ribbed
/// glass transit shelters (where `shelter == 1`), slatted timber/steel benches
/// (where `bench == 1`), tubular safety guardrails, and stop pylons
/// (`--no-transit-stop-furniture`: bare kerbed slabs, as before).
pub fn transit_stop_furniture() -> bool {
    TRANSIT_STOP_FURNITURE.load(Ordering::Relaxed)
}

pub fn set_transit_stop_furniture(on: bool) {
    TRANSIT_STOP_FURNITURE.store(on, Ordering::Relaxed);
}

static CORRIDOR_PLAZA_ARCH: AtomicBool = AtomicBool::new(false);

/// Civic plaza & promenade architectural furniture (plaza_architecture.rs):
/// reusable architectural light-beacon towers, spherical granite bollards,
/// tubular crosswalk guide rails, curved wayfinding pylons, slatted promenade
/// benches, and flush steel sidewalk utility hatches
/// (`--corridor-plaza-arch` / `--no-corridor-plaza-arch`; enabled natively by default at
/// `eo-app` startup across all launch modes, off in bare library tests unless set).
pub fn corridor_plaza_arch() -> bool {
    CORRIDOR_PLAZA_ARCH.load(Ordering::Relaxed)
}

pub fn set_corridor_plaza_arch(on: bool) {
    CORRIDOR_PLAZA_ARCH.store(on, Ordering::Relaxed);
}

static FERRY_INTERIOR: AtomicBool = AtomicBool::new(false);

/// Walkable 200 m Ferry Building Great Nave Interior (ferry_interior.rs):
/// open west/east central portal pass-throughs, polished dark-slate 1F concourse,
/// triple-height sunlit light wells with curved riveted steel arch trusses and
/// continuous vaulted glass skylight, 2F 1898 speckled marble mosaic floor with
/// California Great Seal medallion and glass/oak mezzanine bridges, grand central
/// stone staircases, 32 distinct artisan marketplace stalls, real interior
/// lighting volumes, reflection probes, and ~2700K milk-glass pendant practicals
/// (`--ferry-interior` / `--no-ferry-interior`; enabled natively by default at
/// `eo-app` startup across all launch modes; `--no-ferry-interior` restores exact
/// exterior-only baseline).
pub fn ferry_interior() -> bool {
    FERRY_INTERIOR.load(Ordering::Relaxed)
}

/// (`--true-sources`, eo-render `true_sources`) Set once at start-up: the landmarks' own
/// surfaces take their materials' real albedo.
pub fn set_true_sources(on: bool) {
    TRUE_SOURCES.store(on, Ordering::Relaxed);
}

pub fn true_sources() -> bool {
    TRUE_SOURCES.load(Ordering::Relaxed)
}

static TRUE_SOURCES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_ferry_interior(on: bool) {
    FERRY_INTERIOR.store(on, Ordering::Relaxed);
}

static MARKET_CORRIDOR_LOOK: AtomicBool = AtomicBool::new(false);

/// Market Street 1:1 vlog-referenced corridor lookdev & architectural fidelity:
/// edge-aligned skyline tower frames (fixing rotated overhangs on 101 Market / 1 Market),
/// Financial District granite forecourt plazas with flush 1.05 m sage-slate border runners,
/// upgraded JCDecaux Morris kiosks (hunter-green enamel, metallic brass crown, multi-color
/// backlit SF poster drums, curved reflective glass), removal of empty concrete tree-well
/// rings, downtown paved-corridor weed exclusion, calibrated 4K terracotta herringbone brick
/// shading, and grazing-angle Beaux-Arts recessed window reveals
/// (`--market-corridor-look` / `--no-market-corridor-look`; opt-in, off by default).
pub fn market_corridor_look() -> bool {
    MARKET_CORRIDOR_LOOK.load(Ordering::Relaxed)
}

pub fn set_market_corridor_look(on: bool) {
    MARKET_CORRIDOR_LOOK.store(on, Ordering::Relaxed);
}
