//! Earth Online native (landmarks): the browser game's hand-built landmarks
//! and the city's built edges and open spaces as plain meshes, ported from
//! its generators. No GPU; `eo-render::landmarks` draws what this builds.
//!
//! | Rust | JS source of truth (branch) |
//! | --- | --- |
//! | `geometry` | src/world/landmarks/landmark-geometry.js (main) |
//! | `suspension` | src/world/landmarks/suspension-bridge.js (main) |
//! | `golden_gate` | golden-gate-bridge.js, golden-gate-bridge-site.js (main) |
//! | `bay_bridge` | bay-bridge-west.js, bay-bridge-west-site.js (main) |
//! | `set` | landmark-registry.js, landmark-generators.js `buildLandmark` (draws merged by `draw`), landmark-set.js's near/far rules (main) |
//!
//! Every JS design value is read from `data/landmarks-js.json`
//! (the earlier browser version's exporter); every California street value
//! (the decks' barrier and markings) through `eo_data::CaStandards`.

pub mod access;
pub mod access_sky;
pub mod bay_bridge;
pub mod bridge_roads;
pub mod data;
pub mod dolores_landmarks;
pub mod dolores_life;
pub mod dolores_park;
pub mod dragon_gate;
pub mod embarcadero_detail;
pub mod features;
pub mod flora2; // the second flora pass: the Battery Spencer knoll's bare chert, the Baker bluff's serpentinite rock and boulders
pub mod flora; // the flora pass: the scrub by species, the grassland's season, chert and serpentinite ground, flowers
pub mod ferry_building;
pub mod ferry_interior;
pub mod filbert_steps; // Telegraph Hill Filbert Street Steps (`--no-filbert-steps`, `--no-filbert-steps-cache`)
pub mod fillmore_geary_detail; // Fillmore St Bridge & Geary Blvd underpass 1:1 architecture (`--no-fillmore-geary-detail`)
pub mod floating_docks;
pub mod geometry;
pub mod headland; // (`--headland-scrub`) coastal headlands seen from far off
pub mod hill_rock; // the hill rock outcrops and blocks (the coarse vegetation layer's third part)
pub mod golden_gate;
pub mod ground_cover;
pub mod grove; // the groves round Coit and Sutro towers
pub mod inland_water; // all 72 SF inland water bodies (lakes, lagoons, ponds, reservoirs, basins)
pub mod lift_car; // a lift car's interior as a transit lift's is finished (`--no-lift-interior`)
pub mod lights;
pub mod night_balance; // (`--night-balance`) landmark lights held to a ratio of the street's
pub mod market_street_detail; // Market Street corridor photorealism & 1:1 SF streetscape (`--no-market-street-detail`)
pub mod palace;
pub mod palms;
pub mod park;
pub mod park_buildings;
pub mod park_canopy;
pub mod park_ground_cover;
pub mod park_habitat;
pub mod park_lakes;
pub mod park_margins;
pub mod park_verge_life;
pub mod park_surface;
pub mod conservatory;
pub mod conservatory_garden;
pub mod park_relief;
pub mod park_trails;
pub mod park_upper_track;
pub mod polo_hedge;
mod park_verges;
pub mod plaza;
pub mod plaza_architecture;
pub mod promenade;
pub mod rocks; // the shore's boulders and the seawall's armour stone
pub mod russian_hill_detail; // Russian Hill steep streetscape & hillside architectural detail (`--no-russian-hill-detail`)
pub mod set;
pub mod shore;
pub mod shopfront; // (`--shop-depth`) the room behind an authored storefront
pub mod skyline; // the named skyline towers
pub mod stockton_tunnel_detail; // Stockton Tunnel South Portal & Stockton St 1:1 corridor (`--no-stockton-tunnel`)
pub mod trains;
pub mod subway; // the underground stations: plan (OSM indoor mapping) and cited dimensions
pub mod subway_deck; // their walkable blockout (stage 2)
pub mod subway_well; // their street wells as built (stage 3)
pub mod suspension;
pub mod towers;
pub mod towers2; // the landmark buildings' second generators
pub mod towers3; // their third pass (projector floodlights, the base truss, the fluted shaft, the lattice) and fourth (`towers4_on`)
pub mod tram;
pub mod transit_schedule; // where a line's vehicles are at the clock's instant, from the timetable feed (VH6 truth step)
pub mod transit_stops; // the street rail stops' boarding islands (`--transit-stops`)
pub mod vegetation; // the coastal tree stands, ground vegetation and hill rock (empty for now)
pub mod waterfront;

pub use data::LandmarksJs;

static TOWERS3_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static TOWERS4_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_towers3_on(on: bool) {
    TOWERS3_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_towers4_on(on: bool) {
    TOWERS4_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The landmark buildings' and skyline towers' third pass (towers2.rs and
/// skyline.rs under `v3`; eo-render's projector floodlights, glazing and
/// night windows): on unless `--no-towers3` disabled it.
pub fn towers3_on() -> bool {
    TOWERS3_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// The fourth pass (towers3.rs, skyline.rs and grove.rs under `v4`;
/// eo-render's facade relief shadows, spandrels and LED field): on unless
/// `--no-towers4` disabled it (and only with the third pass).
pub fn towers4_on() -> bool {
    towers3_on() && TOWERS4_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which pass the switches leave on: 2 (`--no-towers3`), 3 (`--no-towers4`) or 4.
pub fn towers_level() -> u8 {
    if !towers3_on() {
        2
    } else if !towers4_on() {
        3
    } else {
        4
    }
}
pub use geometry::{Frozen, GroundGrid, MeshArrays};
pub use inland_water::InlandWater;
pub use set::{Draw, Landmark, LandmarkSet, Role};

/// A collider box (`{ part, x, z, y0, y1, hx, hz, yaw }`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Collider {
    pub part: String,
    pub x: f64,
    pub z: f64,
    pub y0: f64,
    pub y1: f64,
    pub hx: f64,
    pub hz: f64,
    pub yaw: f64,
}

/// What a generator returns (`{ id, version, groups, far, skirt, colliders, stats }`).
#[derive(Clone, Debug)]
pub struct Built {
    pub id: String,
    pub version: String,
    /// In the generator's own key order.
    pub groups: Vec<(String, Frozen)>,
    pub far: Frozen,
    pub skirt: Frozen,
    pub colliders: Vec<Collider>,
    pub stats: serde_json::Value,
}

/// A light a landmark carries, in the record layout of the street lamps
/// (`eo_props::furniture::LampLight`, field for field, without the props'
/// lamp `Model`), so the night lighting gathers both the same way; on the GPU
/// it is `eo_render::props::GpuLampLight`. The JS bridges carry none (no
/// tower, aviation, cable or deck light in landmark-registry.js or the
/// generators), so the set's list is empty until a JS source adds one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandmarkLight {
    /// A near-field emitting mesh supplies the visible source at this position.
    pub meshed_lens: bool,
    /// A shielded light mounted under the upper deck of a road bridge.
    pub covered_road: bool,
    /// The luminaire; the source sits `source_lift_m` above it.
    pub pos: [f64; 3],
    /// What it stands on (a tower leg's foot, a deck).
    pub base: [f64; 3],
    pub colour_linear: [f32; 3],
    /// Candela.
    pub intensity: f32,
    /// Windowed cutoff, metres from the lifted source.
    pub range_m: f32,
    pub decay: f32,
    /// Cone half-angle (rad; pi for a point light) and penumbra fraction.
    pub angle: f32,
    pub penumbra: f32,
    pub source_lift_m: f32,
}

/// Opt-in procedural-slot suppression flags & world-space placement anchors
/// for `--park-aaa-assets` (Conservatory of Flowers & Dutch/Murphy Windmills).
///
/// Every bit defaults to `0` (all procedural meshes intact). Only slots whose
/// replacement GLB actually loaded from disk are set before landmark build,
/// guaranteeing zero double geometry and automatic per-slot procedural fallback
/// when optional external CC0 models are absent.
pub mod park_aaa {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};

    /// West Wing Aquatic Pool giant *Victoria amazonica* platters (`victoria_lily_pad-v1.glb`).
    pub const SUPPRESS_VICTORIA_PADS: u32 = 1 << 0;
    /// West Wing & Central Palm Dome water-lily blooms (`victoria_lily_flower-v1.glb`).
    pub const SUPPRESS_LILY_FLOWERS: u32 = 1 << 1;
    /// Central Palm Dome octagonal basin lily pads (`victoria_lily_pad-v1.glb`).
    pub const SUPPRESS_BASIN_PADS: u32 = 1 << 2;
    /// East Wing staging-bench orchid terracotta pots (`orchid_terracotta_hero-v1.glb`).
    pub const SUPPRESS_EAST_ORCHID_POTS: u32 = 1 << 3;
    /// East Wing staging-bench non-orchid pots (Poly Haven CC0 potted botanicals & clay planters).
    pub const SUPPRESS_EAST_CC0_POTS: u32 = 1 << 4;
    /// Conservatory 3 Victorian slatted visitor benches (`conservatory_victorian_bench-v1.glb`).
    pub const SUPPRESS_VICTORIAN_BENCHES: u32 = 1 << 5;
    /// Conservatory floor drain grates / plaques at lived-in watering clutter spots (`conservatory_watering_clutter-v1.glb`).
    pub const SUPPRESS_WATERING_CLUTTER: u32 = 1 << 6;
    /// West Wing foreground rockery fern clusters (`highland_fern_cluster-v1.glb` / `fern_02`).
    pub const SUPPRESS_WEST_FERNS: u32 = 1 << 7;
    /// West Wing foreground basalt boulders replaced by scanned Poly Haven mossy boulders (`rock_moss_set_02`).
    pub const SUPPRESS_WEST_ROCKERY_FRONT: u32 = 1 << 8;
    /// Dutch & Murphy Windmill procedural 48-cog spoked crown gearwheel (`windmill_crown_gear-v1.glb`).
    pub const SUPPRESS_WINDMILL_GEAR: u32 = 1 << 9;
    /// Dutch & Murphy Windmill 4 procedural forged-iron shaft binding collars (`windmill_iron_collar-v1.glb`).
    pub const SUPPRESS_WINDMILL_COLLARS: u32 = 1 << 10;
    /// Conservatory South Vestibule foreground planter specimens replaced by CC0 potted tropicals.
    pub const SUPPRESS_VESTIBULE_PLANTERS: u32 = 1 << 11;

    static SUPPRESSED: AtomicU32 = AtomicU32::new(0);

    #[cfg(test)]
    thread_local! {
        static TEST_SUPPRESSED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }

    pub fn suppressed() -> u32 {
        #[cfg(test)]
        if let Some(mask) = TEST_SUPPRESSED.with(|c| c.get()) {
            return mask;
        }
        SUPPRESSED.load(Ordering::Relaxed)
    }

    pub fn set_suppressed(mask: u32) {
        SUPPRESSED.store(mask, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn with_test_suppressed<T>(mask: u32, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<u32>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_SUPPRESSED.with(|c| c.set(self.0));
            }
        }
        let prev = TEST_SUPPRESSED.with(|c| c.replace(Some(mask)));
        let _guard = Reset(prev);
        f()
    }

    #[inline]
    pub fn is_suppressed(bit: u32) -> bool {
        (SUPPRESSED.load(Ordering::Relaxed) & bit) != 0
    }

    /// World-space placement anchor matching right-handed Y-up `R_y(yaw)` GLB orientation.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct PlacementAnchor {
        pub pos: [f64; 3],
        pub yaw: f64,
        pub scale: [f64; 3],
        pub variant: u32,
    }

    /// Exact world-space Conservatory interior anchor coordinates recorded directly
    /// from `conservatory_interior::build_structures` so GLBs sit flush on every
    /// water surface, brick walk, staging bench shelf, stone planter, and rock ledge.
    #[derive(Clone, Debug, Default)]
    pub struct ConservatoryAnchors {
        pub site_yaw: f64,
        pub floor_y: f64,
        pub west_victoria_pads: Vec<PlacementAnchor>,
        pub basin_pads: Vec<PlacementAnchor>,
        pub lily_flowers: Vec<PlacementAnchor>,
        pub east_orchid_pots: Vec<PlacementAnchor>,
        pub east_cc0_pots: Vec<PlacementAnchor>,
        pub benches: Vec<PlacementAnchor>,
        pub watering_clutter: Vec<PlacementAnchor>,
        pub west_ferns: Vec<PlacementAnchor>,
        pub west_boulders: Vec<PlacementAnchor>,
        pub vestibule_planters: Vec<PlacementAnchor>,
        pub dome_planter_accents: Vec<PlacementAnchor>,
    }

    /// Exact world-space Windmill ground-chamber anchors recorded directly from
    /// `park_buildings::windmill_structures` for Dutch & Murphy Windmills.
    #[derive(Clone, Debug)]
    pub struct WindmillAnchor {
        pub name: &'static str,
        pub is_murphy: bool,
        pub center: [f64; 2],
        pub floor_y: f64,
        pub door_yaw: f64,
        pub gear_pos: [f64; 3],
        pub gear_radius_m: f64,
        pub collar_positions: [[f64; 3]; 4],
        pub floor_props: Vec<PlacementAnchor>,
    }

    #[derive(Default)]
    struct AnchorStore {
        conservatory: Option<ConservatoryAnchors>,
        windmills: Vec<WindmillAnchor>,
    }

    fn store() -> &'static Mutex<AnchorStore> {
        static STORE: OnceLock<Mutex<AnchorStore>> = OnceLock::new();
        STORE.get_or_init(|| Mutex::new(AnchorStore::default()))
    }

    pub fn clear_anchors() {
        let mut s = store().lock().unwrap_or_else(|e| e.into_inner());
        s.conservatory = None;
        s.windmills.clear();
    }

    pub fn record_conservatory_anchors(anchors: ConservatoryAnchors) {
        let mut s = store().lock().unwrap_or_else(|e| e.into_inner());
        s.conservatory = Some(anchors);
    }

    pub fn record_windmill_anchor(anchor: WindmillAnchor) {
        let mut s = store().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = s.windmills.iter_mut().find(|w| w.name == anchor.name) {
            *existing = anchor;
        } else {
            s.windmills.push(anchor);
        }
    }

    pub fn snapshot_anchors() -> (Option<ConservatoryAnchors>, Vec<WindmillAnchor>) {
        let s = store().lock().unwrap_or_else(|e| e.into_inner());
        (s.conservatory.clone(), s.windmills.clone())
    }
}
