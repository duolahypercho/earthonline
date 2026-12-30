//! the CC0 scanned sets (eo-assets `cc0`) on the GPU-driven path.
//!
//! * Six texture arrays in group 0 of the city pipelines (bindings 17-19,
//!   23-25): the material sets at 4096 px by default (2048 px with `--no-cc0-4k`
//!   / `--cc0-res 2048`; albedo BC7 sRGB, normal BC5, RHM BC7: roughness,
//!   occlusion, height, metalness) and the decal sets at 1024 px, mips down to
//!   one block, one anisotropic repeat sampler (20).
//! * A per-material table (21, 4 vec4 a material, indexed like the material
//!   table): which set(s) a material draws, the multiplier that keeps the
//!   material's own mean colour (the kit bake's mean, or the vertex colour),
//!   the paint-state driver, normal strength, parallax depth, crevice grime.
//!   The JS-ported per-building appearance (tint, paint, wear, weathering,
//!   ageing) still drives every wall: the scans replace the base maps only.
//! * A per-layer table (22, 3 vec4 a layer): the scans' measured means and
//!   repeat size, which the street and ground shading normalise by so their
//!   delivered tone stays the JS one.
//! * The street decal grid (26: 8 x 8 toroidal tile slots, a header and 32 x
//!   32 cells each) and the decal records (27), written per street tile with
//!   its near pack (cc0_decals.rs).
//!
//! Everything is allocated by `attach` (once, when the downloads are present
//! and the adapter has BC compression); until every layer is resident the
//! `RUN_ON` bit is clear and every material draws as before.

use crate::authored::{F_BLEND, F_GLASS, F_TEXTURED, F_UV0_MAPS, F_VERTEX_COLOUR, MaterialTable};
use crate::cc0_decals::{CELLS, MAX_DECALS};
use crate::landmarks::{
    SURFACE_AUTHORED, SURFACE_CONCRETE, SURFACE_FIN_CURTAIN, SURFACE_FLOODLIT_FAR,
    SURFACE_GILDED_CLADDING, SURFACE_HIGH_SHIFT, SURFACE_PAINTED_STEEL, SURFACE_PRECAST,
    SURFACE_SEAWALL, SURFACE_SHIFT,
};
use eo_assets::cc0 as ac;
use crate::virtual_texture as vt;
use std::sync::{OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Runtime switches (frame uniform `copy_step.w`; cc0.wgsl `CC0_RUN_*`).
pub const RUN_ON: u32 = 1;
pub const RUN_WALLS: u32 = 2;
pub const RUN_STREET: u32 = 4;
pub const RUN_GROUND: u32 = 8;
pub const RUN_DECALS: u32 = 16;
pub const RUN_POM: u32 = 32;
pub const RUN_TILING: u32 = 64;
pub const RUN_GRIME: u32 = 128;
pub const RUN_STAINS: u32 = 256;
/// Use the measured kerb frame for scoring. An unclassified concrete scan supplies its own finish.
pub const RUN_WALK_SCORING: u32 = 512;
pub const RUN_DEFAULT: u32 = RUN_WALLS | RUN_STREET | RUN_GROUND | RUN_DECALS | RUN_POM | RUN_TILING | RUN_GRIME | RUN_STAINS;

/// vec4s per material / per layer in the tables.
pub const MAT_VEC4: usize = 4;
/// Opt-in regional membrane finish. The material code's mode/drive
/// (bits 0..7) and shared substrate/wear tags (bits 8..13) remain distinct.
pub const MEMBRANE_ROOF_BIT: u32 = 1 << 14;
/// The finish is one a masonry wall is built of (`stone_wall`), read with `--trim-on-masonry`.
pub const STONE_WALL_BIT: u32 = 1 << 15;
pub const PLANET_ROOF_LAP_SWITCHES: &[&str] = &["--planet-roof-laps", "--no-planet-roof-laps"];
pub const LAYER_VEC4: usize = 3;
/// Toroidal street-tile slots of the decal grid (8 x 8 tiles of 128 m: wider
/// than the 310 m near-pack drop radius on either side).
pub const SLOT_SIDE: i32 = 8;
pub const SLOTS: u32 = (SLOT_SIDE * SLOT_SIDE) as u32;
/// vec4<u32> words of the grid: one header per slot, then 32 x 32 cells per slot.
pub const GRID_VEC4: u64 = SLOTS as u64 * (1 + (CELLS * CELLS) as u64);
/// The street-life decals' own cells (street_life.rs, `--street-life`): after
/// the decal grid, the same 32 x 32 cells a slot, so they never take a cell
/// entry from the wear decals. Allocated only with the level on at attach.
pub const LIFE_GRID_VEC4: u64 = SLOTS as u64 * (CELLS * CELLS) as u64;
pub const DECAL_VEC4: u64 = SLOTS as u64 * MAX_DECALS as u64 * 2;

/// Material modes (cc0.wgsl).
pub const MODE_PAINTED: u32 = 1; // the scan's luminance detail; the colour is the material's
pub const MODE_NATURAL: u32 = 2; // the scan's colour, its mean the material's
pub const MODE_DETAIL: u32 = 3; // a vertex-colour material: the scan's detail around the vertex colour
pub const MODE_PLAZA: u32 = 4; // plaza paving: the set by the style's vertex colour
pub const MODE_SAND: u32 = 5; // a sand sheet: dry and wet sand by height over the sea

/// Paint-state drivers: which per-building driver picks set B over set A.
pub const DRIVE_NONE: u32 = 0;
pub const DRIVE_PAINT: u32 = 1;
pub const DRIVE_WEAR: u32 = 2;

/// The terrain surface pass's material sets, after the shared ones (layer
/// `MATERIAL_SETS.len() + k`, CC0_L_<ID>): the CC0 coastal rock scan the
/// steep ground draws (`--no-terrain-materials`: not loaded, the arrays as
/// before). Not in `layer_of`: no other material draws them.
pub const TERRAIN_SETS: [ac::SetDef; 1] = [ac::SetDef { id: "seaside_rock", kind: ac::SetKind::Material, scale: ac::Scale::Site, rough_default: 0.8 }];

/// Whether the terrain's sets are loaded (the terrain materials are on).
pub fn terrain_sets_on() -> bool {
    eo_landmarks::features::gg3_ground("terrain-materials")
}

/// The CC0 set A uses (Poly Haven, owner-approved 2026-11-30; `native/tools/fetch-cc0.mjs`),
/// each its own opt-in switch (eo-app sets them before the GPU starts, `set_set_a`). A set is
/// loaded, after the terrain's, only with the use that draws it, and each use's shader code
/// is compiled in only with it (`// sf:` blocks, look.rs `sf_select`): without them the arrays,
/// the material table, the shaders and every pixel are as before.
/// `--roof-bitumen`: flat roofs bitumen where the paint is fresh, tar and gravel where it aged.
pub const SET_A_ROOF_BITUMEN: u32 = 1;
/// `--stucco-wear`: the worn buildings' stucco as the weathered plaster scan.
pub const SET_A_STUCCO_WEAR: u32 = 2;
/// `--asphalt-cracks`: the carriageway's cracked patches as the weathered asphalt scan.
pub const SET_A_ASPHALT_CRACKS: u32 = 4;
/// `--leaf-litter`: the ground under trees and scrub as fallen leaves.
pub const SET_A_LEAF_LITTER: u32 = 8;
/// `--trail-ground`: bare earth's second state as the stony trail scan.
pub const SET_A_TRAIL_GROUND: u32 = 16;
/// `--room-plaster`: walls and ceilings of walk-in rooms as a scanned painted wall.
pub const SET_A_ROOM_PLASTER: u32 = 32;
/// `--smooth-trim`: painted doors, casings, sashes and rails (`painted-white`), ledges, heads and caps
/// (`cast-stone-trim`) as the same scanned paint.
pub const SET_A_SMOOTH_TRIM: u32 = 64;
// (`aerial_asphalt_01` and `rocky_terrain_02` were fetched for far streets and far hillsides
// and are not drawn: at the distances they would draw, their tone varies 4-6 % (measured on
// their 2k maps at 0.5-5 m a texel), under what a frame shows.)
/// Each use's switch name (eo-app parses `--<name>` and `--no-<name>`).
pub const SET_A_SWITCHES: [(&str, u32); 7] = [
    ("roof-bitumen", SET_A_ROOF_BITUMEN),
    ("stucco-wear", SET_A_STUCCO_WEAR),
    ("asphalt-cracks", SET_A_ASPHALT_CRACKS),
    ("leaf-litter", SET_A_LEAF_LITTER),
    ("trail-ground", SET_A_TRAIL_GROUND),
    ("room-plaster", SET_A_ROOM_PLASTER),
    ("smooth-trim", SET_A_SMOOTH_TRIM),
];
/// Every set A switch on a command line: `SET_A_SWITCHES`' `--<name>` and `--no-<name>`, and
/// eo-landmarks `rocks::scan`'s `--rock-variety` (the four more rock scans). eo-app's parsers
/// accept them in every mode; none is in a tier, and only `SET_A_PLAY_LOOK`'s are in the play look.
pub const SET_A_FLAGS: [&str; 16] = [
    "--roof-bitumen",
    "--no-roof-bitumen",
    "--stucco-wear",
    "--no-stucco-wear",
    "--asphalt-cracks",
    "--no-asphalt-cracks",
    "--leaf-litter",
    "--no-leaf-litter",
    "--trail-ground",
    "--no-trail-ground",
    "--room-plaster",
    "--no-room-plaster",
    "--smooth-trim",
    "--no-smooth-trim",
    "--rock-variety",
    "--no-rock-variety",
];

/// The set A uses the play look draws (`--play`, `--play-look`) since the gated merge of
/// 2026-11-30, each the blind A/B's pick over main in matched play-look captures: the leaf litter
/// (preferred 3, the same 1) and the asphalt cracks (preferred 1, the same 2). Each `--no-` form
/// still turns it off; plain runs and the tiers keep main's frame.
pub const SET_A_PLAY_LOOK: u32 = SET_A_ASPHALT_CRACKS | SET_A_LEAF_LITTER;

/// The set A uses a command line turns on (`SET_A_*` bits): each the last of its `--<name>` and
/// `--no-<name>`; when neither is there, on in the play look for `SET_A_PLAY_LOOK`'s, else off.
pub fn set_a_from_args(args: &[String]) -> u32 {
    let play_look = args.iter().any(|a| a == "--play" || a == "--play-look");
    let profiles = args.iter().rev().find(|a| matches!(a.as_str(), "--sf-street-profiles" | "--no-sf-street-profiles"))
        .is_some_and(|a| a == "--sf-street-profiles");
    SET_A_SWITCHES.iter().fold(0, |bits, (name, bit)| {
        let (on, off) = (format!("--{name}"), format!("--no-{name}"));
        match args.iter().rev().find(|a| **a == on || **a == off) {
            Some(a) if *a == on => bits | bit,
            Some(_) => bits,
            None if profiles && *bit == SET_A_ASPHALT_CRACKS => bits | bit,
            None if play_look && SET_A_PLAY_LOOK & bit != 0 => bits | bit,
            None => bits,
        }
    })
}
const fn set_a(id: &'static str) -> ac::SetDef {
    ac::SetDef { id, kind: ac::SetKind::Material, scale: ac::Scale::Site, rough_default: 0.8 }
}
/// Set A's sets in layer order, each with the uses that load it (any of them).
pub const SET_A_SETS: [(u32, ac::SetDef); 6] = [
    (SET_A_ROOF_BITUMEN, set_a("bitumen")),
    (SET_A_STUCCO_WEAR, set_a("plastered_wall_02")),
    (SET_A_ASPHALT_CRACKS, set_a("asphalt_04")),
    (SET_A_LEAF_LITTER, set_a("forest_leaves_04")),
    (SET_A_TRAIL_GROUND, set_a("rocky_trail")),
    (SET_A_ROOM_PLASTER | SET_A_SMOOTH_TRIM, set_a("beige_wall_001")),
];

static SET_A_ON: AtomicU32 = AtomicU32::new(0);
static GARAGE_FLOOR: crate::own_switch::Switch = crate::own_switch::Switch::new(true);
static GARAGE_PATINA: crate::own_switch::Switch = crate::own_switch::Switch::new(true);

/// (`--no-garage-floor`) Off: restores the earlier `deck-concrete` finish (`concrete_floor_worn_001`,
/// `MODE_NATURAL`, `#8f8b84`, flat-roof seams included). Set before `material_table` runs.
pub fn set_garage_floor(on: bool) {
    GARAGE_FLOOR.store(on, Ordering::Relaxed);
}

/// Garage deck floor scan & wear (with `--garage-deck-finish`; on unless `--no-garage-floor`).
pub fn garage_floor() -> bool {
    GARAGE_FLOOR.load(Ordering::Relaxed)
}

/// (`--no-garage-patina`) Off: disables garage interior concrete patina (removes exterior precast
/// V-grooves on painted beams/columns, adds deck-base grime, bumper scuffs, soffit formwork patina,
/// and traffic-worn stall paint).
pub fn set_garage_patina(on: bool) {
    GARAGE_PATINA.store(on, Ordering::Relaxed);
}

pub fn garage_patina() -> bool {
    GARAGE_PATINA.load(Ordering::Relaxed)
}

static SKIRT_PANELS: crate::own_switch::Switch = crate::own_switch::Switch::new(false);

/// `--skirt-panels` (off in every run, tier and the play look; `--no-skirt-panels` keeps the
/// skirts as before): the kit foundation skirts' bays (cc0.wgsl `kit_skirt`, `SF_AAA_DETAIL`)
/// drawn as the open references show them (Russian Hill Vallejo crest City retaining walls,
/// San Francisco base storeys): a flat panel cast a few centimetres in, its face the wall's
/// concrete a shade lighter, and thin pour-lift joints. It drops the dark recessed "garage /
/// vent" rectangles and the broad 2.2 m bands, which no reference wall shows. Shader only (no
/// kit tile tag). Set before the city's shaders are made.
pub fn set_skirt_panels(on: bool) {
    SKIRT_PANELS.store(on, Ordering::Relaxed);
}

/// Whether `--skirt-panels` is on.
pub fn skirt_panels() -> bool {
    SKIRT_PANELS.load(Ordering::Relaxed)
}

/// The set A uses on (`SET_A_*` bits): set before the city's shaders and arrays are made.
pub fn set_set_a(bits: u32) {
    SET_A_ON.store(bits, Ordering::Relaxed);
}

pub fn set_a_uses() -> u32 {
    SET_A_ON.load(Ordering::Relaxed)
}

/// Set A's loaded sets, in layer order.
fn set_a_loaded_for(on: u32) -> impl Iterator<Item = &'static ac::SetDef> {
    SET_A_SETS.iter().filter(move |(b, _)| on & b != 0).map(|(_, d)| d)
}

fn set_a_loaded() -> impl Iterator<Item = &'static ac::SetDef> {
    set_a_loaded_for(set_a_uses())
}

/// (`--subway-art`, eo-app station.rs) The stations' sets, after set A's loaded ones: the 4K
/// marble of Embarcadero's floors and wall cladding (`Marble012`, ambientCG gives no size: a
/// nominal metre; the station's own table sets each material's repeat), the 4K plaster its
/// track walls take (loaded here only when set A has not loaded it), the 4K brushed stainless
/// steel (`Metal009`) for transit hardware, the 4K yellow ADA truncated-dome platform warning
/// tiles (`TactilePaving003`), and the 4K raw architectural cast concrete (`Concrete042A`) for
/// William Mitchell's brutalist wall reliefs and platform coping edges. Granite001B
/// is also used on its own by City Hall with `--dome-cladding`.
pub use ac::STATION_SETS;

static STATION_ON: crate::own_switch::Switch = crate::own_switch::Switch::new(false);

/// The stations' sets on: set before the city's shaders and arrays are made.
pub fn set_station_sets(on: bool) {
    STATION_ON.store(on, Ordering::Relaxed);
}

pub fn station_sets_on() -> bool {
    STATION_ON.load(Ordering::Relaxed)
}

const DRESSED_GRANITE: &str = "Granite001B";

/// City Hall's Raymond granite (towers3.rs). The honed scan has no baked
/// block seams across shafts and mouldings. A base-only CC0 installation
/// still has granite_wall. Choose once so array sizes, uploads and material
/// indices agree even if optional downloads finish while the city is open.
fn city_hall_granite() -> Option<&'static str> {
    static SET: OnceLock<Option<&'static str>> = OnceLock::new();
    *SET.get_or_init(|| {
        if !eo_landmarks::towers::dome_cladding_enabled() {
            return None;
        }
        let present = ac::root().is_some_and(|root| {
            ac::Cc0Manifest::get().asset(DRESSED_GRANITE).is_some_and(|a| {
                a.files.iter().filter(|f| f.role != "archive").all(|f| {
                    std::fs::metadata(root.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
                })
            })
        });
        Some(if present { DRESSED_GRANITE } else { "granite_wall" })
    })
}

/// Share just the granite with City Hall when station textures are off.
fn station_scans(set_a: u32, on: bool, hall: Option<&'static str>) -> impl Iterator<Item = &'static ac::SetDef> {
    STATION_SETS.iter().filter(move |d| (on || Some(d.id) == hall) && !set_a_loaded_for(set_a).any(|a| a.id == d.id))
}

fn station_loaded_for(set_a: u32, on: bool) -> impl Iterator<Item = &'static ac::SetDef> {
    station_scans(set_a, on, city_hall_granite())
}

fn station_loaded() -> impl Iterator<Item = &'static ac::SetDef> {
    station_loaded_for(set_a_uses(), station_sets_on())
}

/// (`--gas-station`, eo-app gas_station.rs) Dedicated 4K CC0 PBR sets for the
/// photoreal fuel dispensers and drive-through car-wash machinery: brushed
/// stainless steel, embossed steel diamond treadplate, powder-coated painted
/// sheet metal, molded matte black rubber, and woven soft-cloth wash fabric.
/// Shared users request individual layers. The full set follows `--gas-station`.
pub const GAS_STATION_SETS: [ac::SetDef; 5] = [
    ac::SetDef { id: "Metal049A", kind: ac::SetKind::Material, scale: ac::Scale::Metres([0.8, 0.8]), rough_default: 0.28 },
    ac::SetDef { id: "DiamondPlate008C", kind: ac::SetKind::Material, scale: ac::Scale::Metres([0.6, 0.6]), rough_default: 0.36 },
    ac::SetDef { id: "Metal029", kind: ac::SetKind::Material, scale: ac::Scale::Metres([0.9, 0.9]), rough_default: 0.30 },
    ac::SetDef { id: "Rubber004", kind: ac::SetKind::Material, scale: ac::Scale::Metres([0.45, 0.45]), rough_default: 0.82 },
    ac::SetDef { id: "Fabric030", kind: ac::SetKind::Material, scale: ac::Scale::Metres([0.35, 0.35]), rough_default: 0.88 },
];

static GAS_STATION_ON: crate::own_switch::Switch = crate::own_switch::Switch::new(false);

/// The gas station's 4K machinery sets on: set before the city's shaders and arrays are made.
/// (`--kit-scan-gaps`, SU2) kit finishes that drew only their 512 px kit bake take the scan
/// class of the kit finish of the same kind and use: `signal-red` (kind `flat`, `facade-painted`,
/// painted trim, fascia, doors and bulkheads) draws as `painted-white` does (same kind, same
/// envClass in kit-material-specs.json). Off: the table as before.
static KIT_SCAN_GAPS: crate::own_switch::Switch = crate::own_switch::Switch::new(false);

pub fn set_kit_scan_gaps(on: bool) {
    KIT_SCAN_GAPS.store(on, Ordering::Relaxed);
}

pub fn kit_scan_gaps_on() -> bool {
    KIT_SCAN_GAPS.load(Ordering::Relaxed)
}

pub fn set_gas_station_sets(on: bool) {
    GAS_STATION_ON.store(on, Ordering::Relaxed);
}

pub fn gas_station_sets_on() -> bool {
    GAS_STATION_ON.load(Ordering::Relaxed)
}

// The cool dome shares the unjointed micrograin, never the other
// machinery maps. Choose the optional layer before building any tables.
const CLADDING_GRAIN: &str = "Metal029";
static CLADDING_GRAIN_ON: AtomicBool = AtomicBool::new(false);

pub fn set_cladding_grain(on: bool) {
    let present = on && ac::root().is_some_and(|root| {
        ac::Cc0Manifest::get().asset(CLADDING_GRAIN).is_some_and(|a| {
            a.files.iter().filter(|f| f.role != "archive").all(|f| {
                std::fs::metadata(root.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
            })
        })
    });
    CLADDING_GRAIN_ON.store(present, Ordering::Relaxed);
}

fn machinery_scans(station: bool, grain: bool) -> impl Iterator<Item = &'static ac::SetDef> {
    GAS_STATION_SETS.iter().filter(move |d| station || (grain && d.id == CLADDING_GRAIN))
}

fn enterable_fabric_present() -> bool {
    // The availability decision is part of the physical array layout.
    // A download that finishes while playing belongs to the next launch.
    static PRESENT: OnceLock<bool> = OnceLock::new();
    crate::kit::enterable_houses()
        && crate::enterable::house_interior_detail()
        && *PRESENT.get_or_init(|| ac::root().is_some_and(|root| {
            ac::Cc0Manifest::get().asset("Fabric030").is_some_and(|a| {
                a.files.iter().filter(|f| f.role != "archive").all(|f| {
                    std::fs::metadata(root.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
                })
            })
        }))
}

// Vehicles share the existing verified BC7/BC5 layers. Missing optional
// scans leave the analytic vehicle material usable on a clean checkout.
static VEHICLE_SCANS: AtomicU32 = AtomicU32::new(0);
pub fn set_vehicle_scans(enabled: bool) {
    let mut mask = 0;
    if enabled && let Some(root) = ac::root() {
        for (i,d) in GAS_STATION_SETS.iter().enumerate() {
            if matches!(d.id, "Rubber004" | "Fabric030" | "Metal049A")
                && ac::Cc0Manifest::get().asset(d.id).is_some_and(|a| {
                    a.files.iter().filter(|f| f.role != "archive").all(|f|
                        std::fs::metadata(root.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes))
                }) { mask |= 1 << i; }
        }
    }
    VEHICLE_SCANS.store(mask, Ordering::Relaxed);
}

fn gas_station_loaded() -> impl Iterator<Item = &'static ac::SetDef> {
    let station = gas_station_sets_on();
    let grain = CLADDING_GRAIN_ON.load(Ordering::Relaxed);
    let fabric = enterable_fabric_present();
    let vehicle = VEHICLE_SCANS.load(Ordering::Relaxed);
    GAS_STATION_SETS.iter().enumerate().filter_map(move |(i,d)|
        (station || (grain && d.id == CLADDING_GRAIN) || (fabric && d.id == "Fabric030") || (vehicle & (1<<i) != 0)).then_some(d))
}

#[test]
fn cladding_grain_is_independent_of_machinery_and_not_duplicated() {
    let ids = |s, g| machinery_scans(s, g).map(|d| d.id).collect::<Vec<_>>();
    assert!(ids(false, false).is_empty());
    assert_eq!(ids(false, true), vec!["Metal029"]);
    assert_eq!(ids(true, false), ids(true, true));
    assert_eq!(ids(true, true).iter().filter(|id| **id == CLADDING_GRAIN).count(), 1);
}

fn terrain_layers() -> usize {
    if terrain_sets_on() { TERRAIN_SETS.len() } else { 0 }
}

fn material_layers_for(set_a: u32, station_on: bool) -> usize {
    ac::MATERIAL_SETS.len() + terrain_layers() + set_a_loaded_for(set_a).count() + station_loaded_for(set_a, station_on).count()
}

static UV4K_MATERIALS: RwLock<Vec<String>> = RwLock::new(Vec::new());

/// Opt-in 4K PBR `uv4k` material keys for Fillmore St / Geary Expressway
/// (`public/assets/landmarks/fillmore-geary/fillmore-geary-pbr4k.provenance.json`).
pub const UV4K_GEARY_CONCRETE: &str = "fillmore-geary-uv/geary-concrete";
pub const UV4K_GEARY_ASPHALT: &str = "fillmore-geary-uv/geary-asphalt";
pub const UV4K_FILLMORE_GLASS: &str = "fillmore-geary-uv/fillmore-blue-glass";
pub const UV4K_AGED_SIGN_DETAIL: &str = "fillmore-geary-uv/geary-aged-sign";
pub const UV4K_BRIDGE_DECK: &str = "fillmore-geary-uv/fillmore-bridge-deck";
pub const UV4K_SF_SIDEWALK: &str = "fillmore-geary-uv/sf-sidewalk-concrete";
pub const UV4K_ADA_DOME: &str = "fillmore-geary-uv/ada-tactile-dome";
pub const UV4K_PARKING_ASPHALT: &str = "fillmore-geary-uv/sf-parking-asphalt";
pub const FILLMORE_GEARY_UV4K_KEYS: [&str; 8] = [
    UV4K_GEARY_CONCRETE,
    UV4K_GEARY_ASPHALT,
    UV4K_FILLMORE_GLASS,
    UV4K_AGED_SIGN_DETAIL,
    UV4K_BRIDGE_DECK,
    UV4K_SF_SIDEWALK,
    UV4K_ADA_DOME,
    UV4K_PARKING_ASPHALT,
];

/// Register opt-in 4K UV0 PBR material keys (e.g. `gas-station-uv/...`, `fillmore-geary-uv/...`)
/// whose layers append after `GAS_STATION_SETS` in the 4K BC7/BC5 CC0 material arrays.
/// Deduplicates while preserving registration order. Empty by default (zero VRAM / shader cost).
pub fn set_uv4k_materials(names: Vec<String>) {
    let mut dedup = Vec::with_capacity(names.len());
    for n in names {
        if !dedup.contains(&n) {
            dedup.push(n);
        }
    }
    if let Ok(mut w) = UV4K_MATERIALS.write() {
        *w = dedup;
    }
}

/// Append additional opt-in 4K UV0 PBR material keys (deduplicated) after any already registered.
pub fn append_uv4k_materials(names: impl IntoIterator<Item = String>) {
    if let Ok(mut w) = UV4K_MATERIALS.write() {
        for n in names {
            if !w.contains(&n) {
                w.push(n);
            }
        }
    }
}

/// Registered opt-in 4K UV0 material keys in layer order.
pub fn uv4k_materials() -> Vec<String> {
    UV4K_MATERIALS.read().map(|r| r.clone()).unwrap_or_default()
}

/// First layer index of the opt-in 4K UV0 materials in `cc0_albedo/normal/rhm`.
pub fn uv4k_base_layer() -> usize {
    material_layers_for(set_a_uses(), station_sets_on()) + gas_station_loaded().count()
}

/// Layer index of a registered 4K UV0 material key (`gas-station-uv/...`, `fillmore-geary-uv/...`), if any.
pub fn uv4k_layer_of(name: &str) -> Option<u32> {
    // rows that share a packed layer are named `<layer's key>|pack|<own name>`
    let name = name.split_once("|pack|").map_or(name, |p| p.0);
    let list = UV4K_MATERIALS.read().ok()?;
    let idx = list.iter().position(|n| n == name)?;
    let base = uv4k_base_layer();
    Some(vt::register(base + idx, base + list.len()) as u32)
}

/// Material array layers: the shared sets, then the terrain's when on, then set A's loaded ones,
/// then the stations', then the gas station's opt-in 4K machinery sets, then any opt-in 4K UV0 maps.
pub fn material_layers() -> usize {
    uv4k_base_layer() + UV4K_MATERIALS.read().map(|r| r.len()).unwrap_or(0)
}

/// (`--texture-stream`, Priority 5 / SU2) Mip-tail atlas grid per slice (8x8 = 64 layers per slice at mat_res/8).
pub const STREAM_TAIL_GRID: usize = 8;
pub const STREAM_TAIL_CELLS: usize = STREAM_TAIL_GRID * STREAM_TAIL_GRID;

/// Number of mip-tail atlas slices needed to keep all material layers resident from frame 1.
pub fn stream_tail_slices() -> usize {
    material_layers().div_ceil(STREAM_TAIL_CELLS).max(1)
}

/// Number of full-resolution (4K/2K) slices in the bounded `--texture-stream` VRAM pool.
pub fn stream_pool_slots() -> usize {
    let total = material_layers();
    if !crate::pbr_pipeline::texture_stream() {
        return total;
    }
    let per_set = 3 * array_bytes(ac::material_res(), 1);
    let budget_bytes = crate::pbr_pipeline::texture_pool_mb() as u64 * 1_000_000;
    let tails = stream_tail_slices();
    let max_slices = (budget_bytes / per_set.max(1)) as usize;
    max_slices.saturating_sub(tails).clamp(4.min(total), total)
}

/// Actual allocated slices in the `cc0_albedo`/`cc0_normal`/`cc0_rhm` GPU arrays.
pub fn gpu_material_slices() -> usize {
    if crate::pbr_pipeline::texture_stream() {
        (stream_tail_slices() + stream_pool_slots()).min(material_layers())
    } else if vt::enabled() {
        material_layers() - vt::layout().sets() + vt::layout().slices
    } else {
        material_layers()
    }
}

/// Validate the final allocation, including the ordinary fallback and
/// separate decal array, before creating textures on a limited device.
pub fn check_allocation(limits: &wgpu::Limits, material_count: usize) -> Result<(), String> {
    let mat = gpu_material_slices();
    let decals = decal_layers();
    for (name, side, layers) in [("materials", ac::material_res(), mat), ("decals", ac::DECAL_RES, decals)] {
        if side > limits.max_texture_dimension_2d || layers > limits.max_texture_array_layers as usize {
            return Err(format!("CC0 {name} need {side}px x {layers} layers, adapter supports {}px x {} layers",
                limits.max_texture_dimension_2d, limits.max_texture_array_layers));
        }
    }
    let prefix = if vt::enabled() { vt::layout().bytes() } else { 0 };
    let grid = GRID_VEC4 + if crate::street_life::level() > 0 { LIFE_GRID_VEC4 } else { 0 };
    let cap = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
    for (name, size) in [
        ("materials", prefix + (material_count.max(1) * MAT_VEC4 * 16) as u64),
        ("layers", ((material_layers() + decals) * LAYER_VEC4 * 16) as u64),
        ("grid", grid * 16),
        ("decals", DECAL_VEC4 * 16),
    ] {
        if size > cap {
            return Err(format!("CC0 {name} need a {size} byte storage binding, adapter supports {cap}"));
        }
    }
    Ok(())
}

#[test]
fn full_cc0_allocation_checks_arrays_and_storage_after_fallback() {
    crate::pbr_pipeline::with_mask(0, || {
        let mut limits = wgpu::Limits::default();
        check_allocation(&limits, 8).unwrap();
        limits.max_texture_array_layers = 4;
        assert!(check_allocation(&limits, 8).is_err());
        limits.max_texture_array_layers = 256;
        limits.max_texture_dimension_2d = 512;
        assert!(check_allocation(&limits, 8).is_err());
        limits.max_texture_dimension_2d = 8192;
        limits.max_storage_buffer_binding_size = 1024;
        assert!(check_allocation(&limits, 8).is_err());
    });
}

/// Priority score for promoting a material layer into the bounded 4K streaming pool:
/// streets, sidewalks, primary walls, stone, brick, concrete, and lawns get top residency.
pub fn stream_layer_priority(layer: usize) -> u32 {
    let id = ac::MATERIAL_SETS.get(layer).map(|d| d.id).unwrap_or("");
    match id {
        "worn_asphalt" | "road_damaged" | "clean_asphalt" | "dirty_concrete" | "concrete_floor_worn_001" => 100,
        "white_stucco" | "red_bricks_04" | "brick_wall_006" | "concrete_wall_008" | "granite_wall" => 90,
        "white_sandstone_blocks_02" | "cobblestone_floor_08" | "herringbone_pavement" | "patterned_concrete_pavers" => 85,
        "Grass004" | "leafy_grass" | "blue_metal_plate" | "WoodSiding009" | "Planks010" => 80,
        _ => 40,
    }
}

/// Bounded LRU/priority residency table for `--texture-stream`.
/// Maps each logical material layer `0..total_layers` to either a full-res 4K pool slice
/// (`>= tail_slices`) or `None` (sampled seamlessly from its 512 px mip-tail cell in slice `layer / 64`).
#[derive(Clone, Debug)]
pub struct StreamResidency {
    pub total_layers: usize,
    pub tail_slices: usize,
    pub pool_slots: usize,
    /// `Some(gpu_slice)` when resident at full 4K in the pool; `None` when tail-only.
    pub slot_of: Vec<Option<usize>>,
    /// Owner layer of each pool slot (`0..pool_slots`).
    pub owners: Vec<Option<usize>>,
    pub last_used: Vec<u64>,
    pub tick: u64,
}

impl StreamResidency {
    pub fn new(total_layers: usize, tail_slices: usize, pool_slots: usize) -> Self {
        Self {
            total_layers,
            tail_slices,
            pool_slots,
            slot_of: vec![None; total_layers],
            owners: vec![None; pool_slots],
            last_used: vec![0; pool_slots],
            tick: 0,
        }
    }

    /// Assign or touch a layer in the bounded 4K pool, evicting the lowest-priority / LRU victim if full.
    /// Returns `Some(gpu_slice)` if this layer should upload full-res 4K into `gpu_slice`.
    pub fn request(&mut self, layer: usize, priority: u32) -> Option<usize> {
        if layer >= self.total_layers || self.pool_slots == 0 {
            return None;
        }
        self.tick += 1;
        if let Some(slice) = self.slot_of[layer] {
            let s = slice - self.tail_slices;
            self.last_used[s] = self.tick;
            return None; // already resident at full 4K
        }
        if let Some(free) = self.owners.iter().position(|o| o.is_none()) {
            let gpu_slice = self.tail_slices + free;
            self.owners[free] = Some(layer);
            self.last_used[free] = self.tick;
            self.slot_of[layer] = Some(gpu_slice);
            return Some(gpu_slice);
        }
        // Evict only if the requester has strictly higher priority than the weakest resident slot.
        let mut victim: Option<(usize, u32, u64)> = None;
        for (s, owner) in self.owners.iter().enumerate() {
            if let Some(ol) = *owner {
                let op = stream_layer_priority(ol);
                if op < priority {
                    let cand = (s, op, self.last_used[s]);
                    if victim.is_none_or(|v| (cand.1, cand.2) < (v.1, v.2)) {
                        victim = Some(cand);
                    }
                }
            }
        }
        let (s, _, _) = victim?;
        if let Some(old_owner) = self.owners[s].take() {
            self.slot_of[old_owner] = None;
        }
        let gpu_slice = self.tail_slices + s;
        self.owners[s] = Some(layer);
        self.last_used[s] = self.tick;
        self.slot_of[layer] = Some(gpu_slice);
        Some(gpu_slice)
    }

    /// Encode the residency float stored in `cc0_layers[layer * 3 + 1].w`.
    /// `>= 1.0` => full-res GPU slice index; `<= 0.0` => tail-only (slice `layer / 64`).
    pub fn layer_w(&self, layer: usize) -> f32 {
        match self.slot_of.get(layer).copied().flatten() {
            Some(slice) => slice as f32,
            None => -((layer / STREAM_TAIL_CELLS) as f32 + 1.0),
        }
    }

    pub fn resident_4k_count(&self) -> usize {
        self.owners.iter().filter(|o| o.is_some()).count()
    }
}

/// Decal/detail 1024 px array layer count: 14 wear decals + 8 close-range micro-detail maps when `--detail-layer` is on.
pub fn decal_layers() -> usize {
    ac::DECAL_SETS.len() + if crate::pbr_pipeline::detail_layer() { ac::DETAIL_LAYER_COUNT } else { 0 }
}

/// Scanned material and decal definitions before virtual registration.
/// Authored UV4K layers follow these definitions.
pub(crate) fn unregistered_sets() -> Vec<(ac::SetKind, u32, ac::SetDef)> {
    let mut v = ac::all_sets();
    if terrain_sets_on() {
        v.extend(TERRAIN_SETS.iter().enumerate().map(|(k, d)| (ac::SetKind::Material, (ac::MATERIAL_SETS.len() + k) as u32, *d)));
    }
    let base = ac::MATERIAL_SETS.len() + terrain_layers();
    v.extend(set_a_loaded().enumerate().map(|(k, d)| (ac::SetKind::Material, (base + k) as u32, *d)));
    let base = base + set_a_loaded().count();
    v.extend(station_loaded().enumerate().map(|(k, d)| (ac::SetKind::Material, (base + k) as u32, *d)));
    let base = base + station_loaded().count();
    v.extend(gas_station_loaded().enumerate().map(|(k, d)| (ac::SetKind::Material, (base + k) as u32, *d)));
    v
}

/// Every set the runtime loads, with the same remap as the material table
/// and shader constants.
pub fn all_sets() -> Vec<(ac::SetKind, u32, ac::SetDef)> {
    let mut v = unregistered_sets();
    if vt::enabled() {
        let count = material_layers();
        for (kind, layer, _) in &mut v {
            if *kind == ac::SetKind::Material {
                *layer = vt::register(*layer as usize, count) as u32;
            }
        }
    }
    v
}

fn layer_of_for(id: &str, set_a: u32, station_on: bool) -> Option<u32> {
    if let Some(i) = ac::MATERIAL_SETS.iter().position(|d| d.id == id) {
        return Some(i as u32);
    }
    let base = ac::MATERIAL_SETS.len() + terrain_layers();
    if let Some(k) = set_a_loaded_for(set_a).position(|d| d.id == id) {
        return Some((base + k) as u32);
    }
    let base = base + set_a_loaded_for(set_a).count();
    station_loaded_for(set_a, station_on).position(|d| d.id == id).map(|k| (base + k) as u32)
}

/// A material set's layer: the shared sets, then set A's, stations', gas station's (the terrain's
/// are drawn by the terrain pass alone).
pub fn layer_of(id: &str) -> Option<u32> {
    let i = source_layer(id)?;
    Some(if vt::enabled() { vt::register(i as usize, material_layers()) as u32 } else { i })
}

fn source_layer(id: &str) -> Option<u32> {
    let (set_a, station_on) = (set_a_uses(), station_sets_on());
    if let Some(l) = layer_of_for(id, set_a, station_on) {
        return Some(l);
    }
    let base = material_layers_for(set_a, station_on);
    gas_station_loaded().position(|d| d.id == id).map(|k| (base + k) as u32)
}

pub fn decal_layer_of(id: &str) -> Option<u32> {
    ac::DECAL_SETS.iter().position(|d| d.id == id).map(|i| i as u32)
}

/// How a material class draws from the sets: set A, set B (the other paint or
/// wear state), mode, driver, normal strength, parallax depth (m), crevice
/// grime, contrast (1 = the scan's own variance around the material's mean).
#[derive(Clone, Copy, Debug)]
pub struct ClassUse {
    pub a: &'static str,
    pub b: Option<&'static str>,
    pub mode: u32,
    pub drive: u32,
    pub normal: f32,
    pub pom_m: f32,
    pub grime: f32,
    pub contrast: f32,
}

const fn cu(a: &'static str, b: Option<&'static str>, mode: u32, drive: u32, normal: f32, pom_m: f32, grime: f32, contrast: f32) -> ClassUse {
    ClassUse { a, b, mode, drive, normal, pom_m, grime, contrast }
}

/// Whether a kit finish is one a wall of brick, block, stone, tile or concrete is built of. A door,
/// a painted casing, a metal frame and a cast trim are not.
fn stone_wall(finish: &str) -> bool {
    matches!(
        finish,
        "brick-running-bond" | "brick-common-bond" | "brick-buff" | "painted-block" | "cast-stone" | "limestone-ashlar"
            | "concrete-precast" | "painted-concrete" | "terracotta" | "glazed-tile"
    )
}

/// The kit finishes the sets replace (kit-material-specs.json names, as the
/// JS uses each: painted timber is drawn as clapboard; brick, stone and
/// concrete keep their scan colour around the kit's mean; painted/anodized
/// metals and trim use `MODE_PAINTED` for 4K PBR micro-detail around their
/// kit mean). Finishes not listed (glass, canvas, signage, lamp lens) keep
/// their kit maps.
pub fn kit_class(name: &str) -> Option<ClassUse> {
    let set_a = set_a_uses();
    Some(match name {
        // (`--roof-bitumen`) a flat roof bitumen while the building's paint is fresh, its tar and
        // gravel once the paint has aged (the per-building paint driver and threshold)
        "asphalt-roof" if set_a & SET_A_ROOF_BITUMEN != 0 => cu("bitumen", Some("tarred_gravel"), MODE_NATURAL, DRIVE_PAINT, 1.05, 0.0, 0.25, 1.0),
        // (`--stucco-wear`) a worn building's stucco as the weathered plaster scan's luminance under its paint
        "painted-stucco" | "float-finish-stucco" | "scanned-painted-plaster" if set_a & SET_A_STUCCO_WEAR != 0 => {
            cu("white_stucco", Some("plastered_wall_02"), MODE_PAINTED, DRIVE_WEAR, 1.15, 0.005, 0.36, 1.00)
        }
        "painted-clapboard" | "wood-siding" => cu("WoodSiding009", Some("Planks010"), MODE_PAINTED, DRIVE_PAINT, 1.25, 0.011, 0.55, 0.98),
        "cedar-shingle" => cu("WoodSiding011", None, MODE_NATURAL, DRIVE_NONE, 1.18, 0.011, 0.55, 0.95),
        "painted-shingle" => cu("WoodSiding011", None, MODE_PAINTED, DRIVE_NONE, 1.15, 0.009, 0.48, 0.85),
        "composition-shingle" => cu("WoodSiding011", None, MODE_PAINTED, DRIVE_NONE, 1.08, 0.009, 0.35, 0.88),
        // (The worn plaster scan's peeled patches read as camouflage under the paint: one stucco set.)
        "painted-stucco" | "float-finish-stucco" | "scanned-painted-plaster" => cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 1.15, 0.005, 0.36, 1.00),
        // (`--room-plaster`) a roller-painted plaster wall's own stipple under the room's paint: relief 0.40
        // beside photographs of painted walls (0.3 to 0.6 fits; the scan at full strength is too rough)
        "interior-smooth-plaster" if set_a & SET_A_ROOM_PLASTER != 0 => cu("beige_wall_001", None, MODE_PAINTED, DRIVE_NONE, 0.40, 0.0, 0.0, 1.0),
        // (`--house-cycles-pbr`) Silky matte Venetian/painted architectural interior plaster:
        // ultra-low micro-normal, negligible grime & contrast so room walls, ceilings, coves,
        // and arches have zero exterior stucco grain or vertical panel seams.
        "interior-smooth-plaster" => cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.035, 0.0, 0.015, 0.035),
        // (`--smooth-trim`) painted wood and metal is smooth, its dirt in the creases, as photographs of
        // painted windows and doors show it. The stucco set brought its pits, and with its layer a wall's
        // floor joints, tooth and cracks (cc0.wgsl). Relief 0.25 of the scan's: chosen, not measured.
        // `cast-stone-trim` is the ledges, garage heads, caps and window heads of houses: moulded and
        // painted, not cast in a form. Its scan is a site wall's, with that wall's scratches and pits.
        "painted-white" | "cast-stone-trim" if set_a & SET_A_SMOOTH_TRIM != 0 => cu("beige_wall_001", None, MODE_PAINTED, DRIVE_NONE, 0.25, 0.0, 0.16, 1.0),
        "painted-white" => cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.50, 0.002, 0.16, 0.62),
        // (`--kit-scan-gaps`) the same paint over the same scan as `painted-white`
        "signal-red" if kit_scan_gaps_on() => return kit_class("painted-white"),
        "painted-block" => cu("concrete_block_wall", None, MODE_PAINTED, DRIVE_NONE, 1.05, 0.007, 0.45, 0.80),
        "brick-running-bond" => cu("red_bricks_04", None, MODE_NATURAL, DRIVE_NONE, 1.15, 0.014, 0.55, 1.0),
        "brick-common-bond" => cu("brick_wall_006", None, MODE_NATURAL, DRIVE_NONE, 1.15, 0.014, 0.55, 1.0),
        "brick-buff" => cu("yellow_bricks", None, MODE_NATURAL, DRIVE_NONE, 1.15, 0.014, 0.50, 1.0),
        // Cast stone is moulded and dressed smooth: smooth concrete with subtle architectural panel micro-relief.
        "cast-stone" => cu("concrete_wall_008", None, MODE_NATURAL, DRIVE_NONE, 0.85, 0.004, 0.35, 0.80),
        "limestone-ashlar" => cu("white_sandstone_blocks_02", None, MODE_NATURAL, DRIVE_NONE, 0.9, 0.010, 0.4, 0.8),
        "cast-stone-trim" => cu("concrete_wall_008", None, MODE_NATURAL, DRIVE_NONE, 0.70, 0.002, 0.24, 0.68),
        "concrete-precast" => cu("concrete_wall_008", Some("wood_textured_concrete"), MODE_NATURAL, DRIVE_WEAR, 1.05, 0.006, 0.42, 0.95),
        "corrugated-metal" => cu("corrugated_iron_02", None, MODE_NATURAL, DRIVE_NONE, 1.15, 0.014, 0.25, 0.90),
        "standing-seam-metal" => cu("box_profile_metal_sheet", None, MODE_NATURAL, DRIVE_NONE, 1.15, 0.012, 0.25, 0.82),
        "painted-steel" | "painted-steel-light" | "painted-steel-mid" => {
            cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.72, 0.0, 0.24, 0.78)
        }
        "anodized-aluminium" => cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.42, 0.0, 0.14, 0.55),
        "perforated-metal" => cu("box_profile_metal_sheet", None, MODE_PAINTED, DRIVE_NONE, 0.90, 0.006, 0.30, 0.85),
        "glazed-tile" => cu("rectangular_facade_tiles", None, MODE_NATURAL, DRIVE_NONE, 1.10, 0.006, 0.32, 0.88),
        "terracotta" => cu("rectangular_facade_tiles", None, MODE_NATURAL, DRIVE_NONE, 1.05, 0.008, 0.35, 0.88),
        "sectional-garage-door" => cu("painted_metal_shutter", None, MODE_PAINTED, DRIVE_NONE, 1.10, 0.008, 0.35, 0.88),
        "asphalt-roof" => cu("tarred_gravel", None, MODE_NATURAL, DRIVE_NONE, 1.05, 0.0, 0.25, 1.0),
        "membrane-roof" => cu("concrete_floor_worn_001", None, MODE_NATURAL, DRIVE_NONE, 0.65, 0.0, 0.25, 0.70),
        // (`--garage-deck-finish`, `--no-garage-floor` off) a garage's cast-in-place deck: the dirty
        // concrete scan's luminance under the deck's grey (its blotches read as stains; no kit finish
        // but this one draws it, so cc0.wgsl knows a garage floor by it and gives it a garage floor's
        // wear, not a flat roof's seams), its grime a little heavier than a roof's (tyres, oil, dust)
        "deck-concrete" if garage_floor() => cu("dirty_concrete", None, MODE_PAINTED, DRIVE_NONE, 0.9, 0.0, 0.40, 0.44),
        "deck-concrete" => cu("concrete_floor_worn_001", None, MODE_NATURAL, DRIVE_NONE, 0.9, 0.0, 0.38, 0.9),
        // (`--plain-front-paths`) a house's path and driveway: the sidewalk's own scan, in its own colours
        // (MODE_NATURAL; by the mode cc0.wgsl tells it from a garage's floor)
        crate::front_yard::POURED => cu("dirty_concrete", None, MODE_NATURAL, DRIVE_NONE, 0.9, 0.0, 0.35, 0.80),
        // (`--garage-ceiling`) a garage's painted soffit and beams: cast-in-place concrete off its
        // plywood forms, painted, the cast concrete scan's luminance under the paint
        "painted-concrete" => cu("concrete_wall_008", None, MODE_PAINTED, DRIVE_NONE, 1.0, 0.004, 0.5, 0.9),
        "clay-barrel-tile" => cu("clay_roof_tiles_02", None, MODE_NATURAL, DRIVE_NONE, 1.10, 0.022, 0.35, 0.95),
        // (`--gas-station`) the fuel station's photovoltaic roof array and photoreal
        // pump / car-wash machinery finishes: routed through opt-in 4K CC0 sets.
        "solar-panel" => cu("SolarPanel001", None, MODE_PAINTED, DRIVE_NONE, 0.75, 0.0, 0.0, 0.85),
        "brushed-stainless" if gas_station_sets_on() => cu("Metal049A", None, MODE_NATURAL, DRIVE_NONE, 0.65, 0.0, 0.10, 0.72),
        "diamond-plate" if gas_station_sets_on() => cu("DiamondPlate008C", None, MODE_NATURAL, DRIVE_NONE, 1.30, 0.004, 0.24, 0.92),
        "enamel-metal" if gas_station_sets_on() => cu("Metal029", None, MODE_PAINTED, DRIVE_NONE, 0.26, 0.0, 0.12, 0.28),
        "molded-rubber" if gas_station_sets_on() => cu("Rubber004", None, MODE_NATURAL, DRIVE_NONE, 0.95, 0.002, 0.16, 0.75),
        "wash-cloth" if gas_station_sets_on() => cu("Fabric030", None, MODE_PAINTED, DRIVE_NONE, 1.05, 0.003, 0.10, 0.85),
        "forecourt-asphalt" if gas_station_sets_on() => cu("worn_asphalt", None, MODE_PAINTED, DRIVE_NONE, 1.25, 0.004, 0.30, 0.96),
        "wet-concrete" if gas_station_sets_on() => cu("concrete_floor_worn_001", None, MODE_PAINTED, DRIVE_NONE, 0.92, 0.003, 0.24, 0.80),
        "wet-wash-tile" if gas_station_sets_on() => cu("rectangular_facade_tiles", None, MODE_NATURAL, DRIVE_NONE, 0.72, 0.003, 0.14, 0.72),
        _ => return None,
    })
}

fn surface_kind_of(flags: u32) -> u32 {
    ((flags >> SURFACE_SHIFT) & 7) | ((flags >> SURFACE_HIGH_SHIFT) & 8)
}

/// Structure keys that never draw a scan by design: far stand-ins, skirts, wire cables,
/// glazing/openings, night-only fixtures, and foliage.
pub fn structure_excluded(key: &str) -> bool {
    key.ends_with(":far")
        || key.contains(":far-")
        || key.ends_with("-far")
        || key.ends_with(":skirt")
        || key.ends_with(":cables")
        || key.ends_with(":glass")
        || key.contains(":glass")
        || key.contains("-glass")
        || key.ends_with(":windows")
        || key.ends_with(":openings")
        || key.ends_with("-night")
        || key.contains(":beacon-")
        || key.ends_with(":crowns")
        || key.ends_with(":trunks")
        || key.ends_with(":leaves")
}

/// Tag-driven 4K CC0 mapping for bridges, landmarks, open-space structures,
/// parks, plazas, seawalls, and road-bridge steel (`landmarks.rs` &
/// `structures.rs` keys + `GpuMaterial::flags`).
///
/// Reuses existing shared 4K CC0 layers by `surface` kind (`painted-steel`,
/// `concrete`, `seawall`, `precast`, `gilded-cladding`) or standard material
/// tag (`:orange`, `:steel`, `:metal`, `:concrete`, `:precast`, `:stone`,
/// `:granite`, `:brick`, `:stucco`, `:wood`, `:park`, `:grass`, `:planting`,
/// `:plaza`, `:sand`, `:asphalt`, `seawall`, `pier`, `abutment`, `anchorage`).
/// Excludes glass, blended meshes, far silhouettes, foundation skirts, wire
/// cables, curtain walls, authored procedural window towers, and foliage.
pub fn structure_class_for(key: &str, flags: u32) -> Option<ClassUse> {
    if flags & (F_GLASS | F_BLEND) != 0 {
        return None;
    }
    let surf = surface_kind_of(flags);
    if matches!(surf, SURFACE_FLOODLIT_FAR | SURFACE_FIN_CURTAIN | SURFACE_AUTHORED) {
        return None;
    }
    if structure_excluded(key) {
        return None;
    }
    // Open-space coastal sand, planting, shore armour/boulders, and ferry pier decks.
    if key.ends_with(":sand") {
        return Some(cu("coast_sand_04", Some("damp_beach_sand"), MODE_SAND, DRIVE_NONE, 1.0, 0.0, 0.0, 1.0));
    }
    // Curated Mission Dolores Park & surrounding landmark vertex-colored structures
    // (matched before generic `:planting` / `contains("promenade")` so walkways, cedar planks,
    // poured-rubber play pads, courts, and mosaic dome each receive authentic CC0 scans).
    if key.contains("dolores-park:") {
        if key.ends_with(":walkways") || key.ends_with(":brushed-concrete") {
            // Leave off `concrete_floor_worn_001` (which triggers `cc0_promenade_scoring`
            // diagonal X-joints in `cc0.wgsl`); `draw.wgsl` optic tag `-8` renders seamless
            // troweled broom-finish California concrete with zero grid lines or puddle blobs.
            return None;
        }
        if key.ends_with(":promenade-concrete") {
            // `white_stucco` gives fine mineral cast-concrete micro-tooth without triggering
            // `cc0_promenade_scoring`'s 45-degree X-grid on stairs, wing walls, or plinths.
            return Some(cu("white_stucco", None, MODE_DETAIL, DRIVE_NONE, 0.62, 0.0, 0.10, 0.36));
        }
        if key.ends_with(":promenade-wood") || key.ends_with(":wood") || key.ends_with(":cedar") {
            return Some(cu("Planks010", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.22, 0.72));
        }
        if key.contains(":play-pads") {
            return Some(cu("gravel_floor_03", None, MODE_DETAIL, DRIVE_NONE, 0.42, 0.0, 0.05, 0.26));
        }
        if key.ends_with(":courts") {
            return Some(cu("clean_asphalt", None, MODE_DETAIL, DRIVE_NONE, 0.42, 0.0, 0.06, 0.26));
        }
        if key.ends_with(":court-lines") {
            return Some(cu("clean_asphalt", None, MODE_DETAIL, DRIVE_NONE, 0.25, 0.0, 0.02, 0.16));
        }
    }
    if key.contains("dolores-landmarks:") {
        if key.ends_with(":mosaic") {
            return Some(cu("rectangular_facade_tiles", None, MODE_DETAIL, DRIVE_NONE, 0.92, 0.0, 0.12, 0.52));
        }
        if key.ends_with(":dark") {
            return Some(cu("concrete_wall_008", None, MODE_DETAIL, DRIVE_NONE, 0.45, 0.0, 0.18, 0.35));
        }
    }
    if key == "structure:access:coit-gallery:coit-concrete:interior" {
        return Some(cu("wood_textured_concrete", None, MODE_DETAIL, DRIVE_NONE, 0.72, 0.0, 0.16, 0.42));
    }
    if key.starts_with("structure:access:") {
        if key.contains(":well-floor") {
            if crate::look::shader_features().station_patina {
                // Seamless 4K rough architectural concrete (`Concrete042A`: zero baked slab-grid seams
                // that would cut diagonally across Market St's 45-degree stairwells) for worn stairs & landings.
                return Some(cu("Concrete042A", None, MODE_DETAIL, DRIVE_NONE, 1.05, 0.0, 0.38, 0.85));
            }
            // Fine mineral concrete grain for street-well landings & stair treads (rectilinear joints drawn in draw.wgsl tag -11).
            return Some(cu("white_stucco", None, MODE_DETAIL, DRIVE_NONE, 0.78, 0.0, 0.22, 0.52));
        }
        if key.contains(":well-wall") {
            if crate::look::shader_features().station_patina {
                return Some(cu("wood_textured_concrete", None, MODE_DETAIL, DRIVE_NONE, 1.25, 0.0, 0.52, 0.96));
            }
            // Board-formed architectural concrete texture for street-well walls & curved underground portal throats.
            return Some(cu("wood_textured_concrete", None, MODE_DETAIL, DRIVE_NONE, 1.15, 0.0, 0.40, 0.85));
        }
    }
    if key.ends_with(":planting") {
        return Some(cu("park_dirt", None, MODE_DETAIL, DRIVE_NONE, 1.0, 0.0, 0.0, 0.9));
    }
    // the shore's rock (eo-landmarks rocks.rs): the armour's quarried stone and the boulders, the scan's detail round the vertex tone
    if key == "structure:shore-rocks:armour" {
        return Some(cu("granite_wall", None, MODE_DETAIL, DRIVE_NONE, 1.0, 0.0, 0.4, 0.9));
    }
    if key == "structure:shore-rocks:boulders" {
        return Some(cu("seaside_rock", None, MODE_DETAIL, DRIVE_NONE, 1.0, 0.0, 0.4, 0.9));
    }
    if key.contains("ferry-pier-deck") {
        return Some(cu("concrete_wall_008", None, MODE_DETAIL, DRIVE_NONE, 0.8, 0.0, 0.3, 0.8));
    }
    // Ferry Building night-floodlit masonry & painted-tower structures (`--ferry-architecture`):
    // bind their exact 4K CC0 PBR sets so daytime sandstone/trim/tower matches the kit finishes
    // 1:1 while `F_LM_FLOOD` (`lm_flood3`) sculpts the columns, arches, wings & clock shaft at night.
    if key.starts_with("structure:ferry-building:") && key.ends_with(":flood") {
        if key == "structure:ferry-building:stone:flood" {
            return Some(cu("white_sandstone_blocks_02", None, MODE_DETAIL, DRIVE_NONE, 0.21, 0.002, 0.16, 0.24));
        }
        if key == "structure:ferry-building:trim:flood" || key == "structure:ferry-building:tower-trim:flood" {
            return Some(cu("concrete_wall_008", None, MODE_DETAIL, DRIVE_NONE, 0.50, 0.0, 0.20, 0.45));
        }
        if key == "structure:ferry-building:tower:flood" || key == "structure:ferry-building:sash:flood" {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.45, 0.0, 0.16, 0.35));
        }
    }
    // Walkable 200 m Ferry Building Great Nave Interior (`--ferry-interior`, `ferry_interior.rs`):
    // route each merged architectural bucket to its exact 4K CC0 PBR scan, preferring loaded
    // station sets (`Concrete042A`, `Marble012`, `Metal009`, `plastered_wall_02`) when active and
    // falling back seamlessly to always-resident 4K `MATERIAL_SETS` in `MODE_PAINTED` so:
    // - polished 1F dark-slate concrete (`floor-concrete`) routes to 4K `Concrete042A` (or
    //   `concrete_wall_008` fallback) with crisp subtle concrete micro-texture layered over
    //   `LM_FERRY_CONCRETE_FLOOR` saw-cut joints & hairline shrinkage cracks;
    // - 2F 1898 speckled Venetian marble tesserae mosaic (`floor-marble`) routes to 4K `Marble012`
    //   (or limestone-ashlar `white_sandstone_blocks_02` fallback) with ultra-light blend so
    //   `LM_FERRY_MOSAIC_FLOOR` tesserae & settlement cracks stay razor sharp;
    // - 1F/2F pale buff glazed pressed Roman brick (`brick`) uses clean uniform `brick_wall_006`
    //   at gentle `0.22` normal / `0.8 mm` POM (paired with `rough 0.56` in `landmarks.rs`);
    // - honey-oak handrails & slats (`wood`) use continuous-grain `WoodSiding009` with zero plank
    //   butt-joint seam notches across round cylindrical handrails.
    if key.starts_with("structure:ferry-interior:") {
        if key.ends_with(":floor-concrete") {
            let set = if layer_of("Concrete042A").is_some() { "Concrete042A" } else { "concrete_wall_008" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.14, 0.0, 0.02, 0.24));
        }
        if key.ends_with(":floor-marble") {
            let set = if layer_of("Marble012").is_some() { "Marble012" } else { "white_sandstone_blocks_02" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.08, 0.0, 0.0, 0.16));
        }
        if key.ends_with(":brick") {
            return Some(cu("brick_wall_006", None, MODE_PAINTED, DRIVE_NONE, 0.22, 0.0008, 0.05, 0.30));
        }
        if key.ends_with(":vault-plaster") {
            let set = if layer_of("plastered_wall_02").is_some() { "plastered_wall_02" } else { "concrete_wall_008" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.36, 0.0, 0.08, 0.34));
        }
        if key.ends_with(":steel") {
            let set = if layer_of("Metal009").is_some() { "Metal009" } else { "blue_metal_plate" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.46, 0.0, 0.16, 0.58));
        }
        if key.ends_with(":brass") {
            let set = if layer_of("Metal009").is_some() { "Metal009" } else { "blue_metal_plate" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.22, 0.0, 0.06, 0.30));
        }
        if key.ends_with(":wood") {
            return Some(cu("WoodSiding009", None, MODE_PAINTED, DRIVE_NONE, 0.38, 0.0, 0.06, 0.44));
        }
        if key.ends_with(":tile-accent") {
            return Some(cu("rectangular_facade_tiles", None, MODE_PAINTED, DRIVE_NONE, 0.40, 0.002, 0.06, 0.42));
        }
        if key.ends_with(":pendant-opal") {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.08, 0.0, 0.0, 0.10));
        }
        return None;
    }
    // Stockton Tunnel South Portal & Sutter-to-Bush corridor civil streetscape:
    // route every surface to its substrate-matched 4K CC0 PBR scan with strong tangent
    // normals, calibrated POM relief, and rich urban roughness breakup (never flat untagged vertex color!).
    if key.starts_with("structure:stockton-tunnel:") {
        if key.ends_with(":bus-pad") {
            // Weathered broomed poured-concrete Muni 30/45 bus pad & downtown hardscape courtyards.
            let set = if layer_of("dirty_concrete").is_some() {
                "dirty_concrete"
            } else if layer_of("concrete_floor_worn_001").is_some() {
                "concrete_floor_worn_001"
            } else {
                "concrete_wall_008"
            };
            return Some(cu(set, None, MODE_DETAIL, DRIVE_NONE, 1.28, 0.0025, 0.42, 0.96));
        }
        if key.ends_with(":red-lane") {
            // Gritty anti-skid SFMTA terracotta-red Muni transit-only asphalt coating.
            let set = if layer_of("worn_asphalt").is_some() { "worn_asphalt" } else { "clean_asphalt" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 1.38, 0.003, 0.34, 0.95));
        }
        if key.ends_with(":crosswalk") {
            // Weathered thermoplastic MUTCD yellow school crosswalk bars & white 'BUS ONLY' stencils.
            let set = if layer_of("worn_asphalt").is_some() { "worn_asphalt" } else { "clean_asphalt" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 1.18, 0.0, 0.26, 0.88));
        }
        if key.ends_with(":curb-granite") {
            // Dressed SF granite curbs, curved 429 Stockton bus bulb & scuffed red towaway curb paint.
            return Some(cu("granite_wall", None, MODE_DETAIL, DRIVE_NONE, 1.18, 0.0025, 0.38, 0.92));
        }
        if key.ends_with(":coping") {
            // Painted teal-green architectural cast-concrete Bush St stairwell coping.
            let set = if layer_of("Concrete042A").is_some() { "Concrete042A" } else { "concrete_wall_008" };
            return Some(cu(set, None, MODE_DETAIL, DRIVE_NONE, 1.10, 0.0, 0.36, 0.88));
        }
        if key.ends_with(":tactile") {
            // Federal Yellow ADA truncated-dome detectable warning mats at Sutter/Stockton curb ramps.
            let set = if layer_of("TactilePaving003").is_some() { "TactilePaving003" } else { "gravel_floor_03" };
            return Some(cu(set, None, MODE_DETAIL, DRIVE_NONE, 1.15, 0.0, 0.24, 0.78));
        }
        if key.ends_with(":steel") {
            // Galvanized stairwell guardrails, cast-iron SF storm drain grates & stainless ramp bulkheads.
            let set = if layer_of("Metal009").is_some() { "Metal009" } else { "blue_metal_plate" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.78, 0.0, 0.28, 0.84));
        }
        if key.ends_with(":court") {
            // Textured acrylic athletic rooftop play court (Notre Dame 566 Bush).
            return Some(cu("gravel_floor_03", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.22, 0.80));
        }
        if key.ends_with(":emissive") {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.10, 0.0, 0.0, 0.12));
        }
    }
    // Enterable Sunset stucco-row residential interior architectural & furniture finishes (`house_furnishings.rs`):
    // authentic 4K CC0 PBR micro-detail around exact vertex colours, zero exterior peeling/weathering.
    if key.starts_with("structure:stucco-house:") {
        if key.ends_with(":oak") {
            return Some(cu("Planks010", None, MODE_PAINTED, DRIVE_NONE, 0.36, 0.0, 0.06, 0.42));
        }
        if key.ends_with(":furniture-oak") {
            return Some(cu("Planks010", None, MODE_PAINTED, DRIVE_NONE, 0.54, 0.0, 0.08, 0.50));
        }
        if key.ends_with(":upholstery") {
            let set = if layer_of("Fabric030").is_some() { "Fabric030" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.92, 0.002, 0.14, 0.58));
        }
        if key.ends_with(":rug") {
            let set = if layer_of("Fabric030").is_some() { "Fabric030" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 1.15, 0.003, 0.18, 0.72));
        }
        if key.ends_with(":plaster") {
            // Smooth SF painted lathe-and-plaster walls & ceilings: fine micro-grain only,
            // never gritty exterior stucco bump or blotching.
            let set = if layer_of("plastered_wall_02").is_some() { "plastered_wall_02" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.06, 0.0, 0.03, 0.06));
        }
        if key.ends_with(":trim") {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.14, 0.0, 0.03, 0.15));
        }
        if key.ends_with(":tile") {
            // Smooth glazed 1941 bath/kitchen ceramic tile (Marble012 when resident, else smooth
            // low-bump glaze — never porous cast concrete).
            let set = if layer_of("Marble012").is_some() { "Marble012" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.10, 0.0, 0.03, 0.10));
        }
        if key.ends_with(":garage-floor") {
            let set = if layer_of("dirty_concrete").is_some() { "dirty_concrete" } else { "concrete_wall_008" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.85, 0.0, 0.30, 0.42));
        }
        if key.ends_with(":garage-wall") {
            let set = if layer_of("plastered_wall_02").is_some() { "plastered_wall_02" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.42, 0.0, 0.10, 0.34));
        }
        if key.ends_with(":ceramic") {
            // Ultra-smooth glazed porcelain/ceramic fixtures & surfaces.
            let set = if layer_of("Marble012").is_some() { "Marble012" } else { "white_stucco" };
            return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.06, 0.0, 0.02, 0.06));
        }
        if key.ends_with(":foliage") {
            return Some(cu("leafy_grass", None, MODE_PAINTED, DRIVE_NONE, 0.68, 0.0, 0.12, 0.58));
        }
        if key.ends_with(":concrete") {
            return Some(cu("concrete_wall_008", None, MODE_PAINTED, DRIVE_NONE, 0.48, 0.0, 0.14, 0.46));
        }
        if key.ends_with(":brass") {
            return Some(cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.34, 0.0, 0.08, 0.38));
        }
        if key.ends_with(":dark-metal") {
            return Some(cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.46, 0.0, 0.10, 0.42));
        }
        if key.ends_with(":lamp") {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.06, 0.0, 0.0, 0.08));
        }
        return None;
    }
    // Harry Bridges Plaza civic furniture & Embarcadero transit boarding island architectural materials:
    // route each specialized surface to its authentic 4K CC0 PBR scan rather than coarse generic fallbacks.
    if key.contains("corridor-plaza:") {
        if key.ends_with(":granite") {
            return Some(cu("granite_wall", None, MODE_DETAIL, DRIVE_NONE, 0.88, 0.0, 0.30, 0.80));
        }
        if key.ends_with(":concrete") {
            // Smooth fluted architectural cast concrete (beacon shafts), not board-formed timber shuttering.
            return Some(cu("concrete_wall_008", None, MODE_DETAIL, DRIVE_NONE, 0.84, 0.0, 0.30, 0.78));
        }
        if key.ends_with(":wood") {
            // Oiled hardwood bench slats (`Planks010`), not house clapboard siding.
            return Some(cu("Planks010", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.24, 0.76));
        }
    }
    if key.contains("transit:tactile-warning") {
        // Federal Yellow ADA truncated-dome tactile strips: matte textured mineral/elastomer micro-relief
        // (`gravel_floor_03`), never board-formed wood concrete.
        return Some(cu("gravel_floor_03", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.18, 0.48));
    }
    if key.contains("transit:bench-wood") {
        return Some(cu("Planks010", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.24, 0.76));
    }
    // Golden Gate Bridge, Bay Bridge (West & East Span), Sutro Tower, and road-bridge painted steel.
    // Fillmore Street Bridge interlocking concrete pavers (`fillmore_geary_detail.rs`):
    // bind 4K `patterned_concrete_pavers` in `MODE_DETAIL` directly so authentic SF charcoal-grey
    // paver albedos (~0.18-0.22 linear, Photo 11) are preserved without hitting `MODE_PLAZA`'s
    // `> 0.60` cobblestone/concrete luma cutoff.
    if key.contains("fillmore-geary:bridge-pavers") {
        return Some(cu("patterned_concrete_pavers", None, MODE_DETAIL, DRIVE_NONE, 0.90, 0.0, 0.30, 0.85));
    }
    if surf == SURFACE_PAINTED_STEEL
        || key.ends_with(":orange")
        || key.ends_with(":steel")
        || key.ends_with("-steel")
        || key.contains(":steel:")
    {
        return Some(cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.65, 0.0, 0.25, 0.75));
    }
    // Landmark metal & gilded dome cladding (e.g. Transamerica metal, City Hall dome).
    if surf == SURFACE_GILDED_CLADDING
        || key.ends_with(":metal")
        || key.contains(":metal:")
        || key.ends_with(":metallic")
        || key.contains(":metallic:")
    {
        return Some(cu("blue_metal_plate", None, MODE_PAINTED, DRIVE_NONE, 0.50, 0.0, 0.18, 0.65));
    }
    // The thin exposed rafters need a square wood scan with a roughness map.
    if key == "structure:dragon-gate:wood" {
        return Some(cu("Planks010", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.22, 0.72));
    }
    let parsed_tags = eo_assets::material_tags::parse_material_tags(key);
    let has_aged_wear = matches!(
        parsed_tags.wear,
        eo_assets::material_tags::WearTier::Aged | eo_assets::material_tags::WearTier::Rusty
    );
    // Tagged architectural stone, granite, masonry, stucco, and timber.
    if key.ends_with(":honed-granite") {
        // (`--market-corridor-look`) Seamless 4K honed granite/stone slab surface (`Concrete042A`
        // fallback `white_stucco`) in `MODE_PAINTED`: preserves calibrated slab vertex tone while
        // bypassing `cc0_promenade_scoring`'s 45-degree World-XZ grid and Dolores Park curb darkening.
        let set = if layer_of("Concrete042A").is_some() { "Concrete042A" } else { "white_stucco" };
        return Some(cu(set, None, MODE_PAINTED, DRIVE_NONE, 0.24, 0.0, 0.14, 0.42));
    }
    if !has_aged_wear {
        if key.ends_with(":granite") || key.contains(":granite:") {
            return Some(cu("granite_wall", None, MODE_DETAIL, DRIVE_NONE, 0.90, 0.0, 0.35, 0.85));
        }
        if key.ends_with(":stone") || key.contains(":stone:") {
            return Some(architectural_stone(key, city_hall_granite()));
        }
        if key.ends_with(":brick") || key.contains(":brick:") {
            return Some(cu("red_bricks_04", None, MODE_DETAIL, DRIVE_NONE, 1.00, 0.0, 0.40, 0.88));
        }
        if key.ends_with(":stucco") || key.contains(":stucco:") {
            return Some(cu("white_stucco", None, MODE_PAINTED, DRIVE_NONE, 0.85, 0.0, 0.28, 0.85));
        }
        if key.ends_with(":wood") || key.contains(":wood:") {
            return Some(cu("WoodSiding009", None, MODE_DETAIL, DRIVE_NONE, 0.95, 0.0, 0.35, 0.88));
        }
    }
    // Parks, turf, plazas, and asphalt surfaces.
    if key.ends_with(":park") || key.contains(":park:") || key.ends_with(":grass") || key.contains(":grass:") {
        return Some(cu("Grass004", None, MODE_DETAIL, DRIVE_NONE, 0.90, 0.0, 0.0, 0.88));
    }
    if key.ends_with(":plaza") || key.contains(":plaza:") {
        return Some(cu("patterned_concrete_pavers", None, MODE_PLAZA, DRIVE_NONE, 0.90, 0.0, 0.30, 0.85));
    }
    if key.ends_with(":asphalt") || key.contains(":asphalt:") {
        return Some(cu("clean_asphalt", None, MODE_DETAIL, DRIVE_NONE, 0.85, 0.0, 0.20, 0.85));
    }
    // Landmark precast concrete (e.g. Transamerica Pyramid precast).
    if surf == SURFACE_PRECAST || key.ends_with(":precast") || key.contains(":precast:") {
        return Some(cu("concrete_wall_008", None, MODE_DETAIL, DRIVE_NONE, 0.80, 0.0, 0.30, 0.80));
    }
    // Bridge concrete (piers, anchorages, pylons, abutments), quay walls, seawalls, and waterfront concrete.
    if surf == SURFACE_CONCRETE
        || surf == SURFACE_SEAWALL
        || key == "seawall"
        || key.contains("seawall")
        || key == "structure:waterfront:concrete"
        || key.contains("quay-fill")
        || key.contains("promenade")
        || key.contains("apron")
        || key.ends_with(":concrete")
        || key.contains(":concrete:")
        || key.contains("pier")
        || key.contains("abutment")
        || key.contains("anchorage")
    {
        return Some(cu("wood_textured_concrete", None, MODE_DETAIL, DRIVE_NONE, 0.8, 0.0, 0.3, 0.8));
    }
    // Earth-wide unified semantic tag fallback (`eo_assets::material_tags`):
    // any tagged asset material (`:painted-metal`, `:cast-iron`, `:bronze`, `:rusted-metal`,
    // `:corten`, `:fabric`, `:terracotta`, `:plaster`, `:rubber`, `:plastic`, etc., plus
    // `:clean` / `:aged` / `:rusty` modifiers) automatically resolves its 4K CC0 scan set.
    let parsed = eo_assets::material_tags::parse_material_tags(key);
    if let Some(b) = parsed.cc0_binding() {
        let set = if layer_of(b.primary_set).is_some() {
            b.primary_set
        } else {
            b.fallback_set
        };
        let mode = if b.painted_mode { MODE_PAINTED } else { MODE_DETAIL };
        return Some(cu(set, None, mode, DRIVE_NONE, b.normal_strength, b.pom_m, b.grime, b.contrast));
    }
    None
}

/// Landmark and open-space materials (landmarks.rs keys).
/// (The paved plazas and the waterfront apron are laid in the street's footway
/// layer and drawn by the street material: cc0.wgsl `cc0_street_concrete`.)
pub fn structure_class(key: &str) -> Option<ClassUse> {
    structure_class_for(key, 0)
}

fn architectural_stone(key: &str, hall: Option<&'static str>) -> ClassUse {
    // MODE_DETAIL normalises each channel to retain the model's cool grey.
    let scan = match (key, hall) {
        ("landmark:city-hall:stone", Some(scan)) => scan,
        _ => "white_sandstone_blocks_02",
    };
    cu(scan, None, MODE_DETAIL, DRIVE_NONE, 0.85, 0.0, 0.32, 0.82)
}

/// The scans' measures, per layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerInfo {
    pub mean_rgb: [f32; 3],
    pub mean_rough: f32,
    pub mean_ao: f32,
    pub mean_height: f32,
    pub size_m: [f32; 2],
}

impl LayerInfo {
    pub fn from_set(s: &ac::CookedSet) -> Self {
        Self { mean_rgb: s.mean_rgb, mean_rough: s.mean_rough, mean_ao: s.mean_ao, mean_height: s.mean_height, size_m: s.size_m }
    }
    pub fn luma(&self) -> f32 {
        0.2126 * self.mean_rgb[0] + 0.7152 * self.mean_rgb[1] + 0.0722 * self.mean_rgb[2]
    }
}

// For raw scans on the ground, start at the same conservative relief as
// the wet concrete and forecourt finishes. Kit depths override these values.
// Missing height is distinct from a genuine flat height channel.
fn scan_relief_m(id: &str) -> f32 {
    if ac::Cc0Manifest::get().asset(id).and_then(|a| a.file("height")).is_none() {
        return 0.0;
    }
    if id.contains("asphalt") || id == "road_damaged" { 0.004 } else { 0.003 }
}

/// The per-layer table (material layers, then decal layers), optionally carrying `--texture-stream` pool slots.
pub fn layer_table_with_residency(mats: &[LayerInfo], decals: &[LayerInfo], residency: Option<&StreamResidency>) -> Vec<[f32; 4]> {
    let mut v = vec![];
    for (idx, l) in mats.iter().enumerate() {
        let slot_w = residency.map_or(0.0, |r| r.layer_w(idx));
        v.push([l.mean_rgb[0], l.mean_rgb[1], l.mean_rgb[2], l.luma()]);
        v.push([l.mean_rough, l.mean_ao, l.mean_height, slot_w]);
        v.push([1.0 / l.size_m[0].max(0.01), 1.0 / l.size_m[1].max(0.01), l.size_m[0], l.size_m[1]]);
    }
    for l in decals {
        v.push([l.mean_rgb[0], l.mean_rgb[1], l.mean_rgb[2], l.luma()]);
        v.push([l.mean_rough, l.mean_ao, l.mean_height, 0.0]);
        v.push([1.0 / l.size_m[0].max(0.01), 1.0 / l.size_m[1].max(0.01), l.size_m[0], l.size_m[1]]);
    }
    v
}

/// The per-layer table (material layers, then decal layers).
pub fn layer_table(mats: &[LayerInfo], decals: &[LayerInfo]) -> Vec<[f32; 4]> {
    layer_table_with_residency(mats, decals, None)
}

/// Negative optic tag encoded into `cc0_mats[i * 4].y` (ignored by `cc0.wgsl`, which only
/// reads `e0.y` when `>= 0.0`) so `draw.wgsl` can apply dedicated PBR finishes to Dolores Park
/// & landmark vertex-colored materials under `--dolores-optics`.
pub fn structure_optic_tag(name: &str) -> f32 {
    if name.starts_with("structure:access:") {
        if name.contains(":stainless") {
            return -10.0;
        }
        if name.contains(":well-floor") {
            return -11.0;
        }
        if name.contains(":well-wall") && crate::look::shader_features().station_patina {
            return -12.0;
        }
    }
    if name.contains("fillmore-geary:") {
        if name.contains(":median-concrete:") || name.contains(":tactile-yellow:") {
            return -14.0;
        }
        if name.contains(":planter-soil:") || name.ends_with(":planting") {
            return -15.0;
        }
        if name.contains(":courtyard-brick:") || name.ends_with(":brick") {
            return -16.0;
        }
        if name.contains(":bridge-concrete:") {
            return -17.0;
        }
        if name.contains(":parking-asphalt:") || name.contains(":parking-lot:") {
            return -18.0;
        }
        if name.contains(":sf-sidewalk:") || name.contains(":park-path:") {
            return -19.0;
        }
    }
    if name.ends_with(":planting") || name.contains(":planting:") {
        return -15.0;
    }
    if name.ends_with(":brick") || name.contains(":brick:") {
        return -16.0;
    }
    if !crate::look::dolores_optics_enabled() {
        return -1.0;
    }
    if name.contains("dolores-landmarks:") {
        if name.ends_with(":glass") {
            return -2.0;
        }
        if name.ends_with(":mosaic") {
            return -3.0;
        }
        if name.ends_with(":copper-dome") {
            return -4.0;
        }
    } else if name.contains("dolores-park:") {
        if name.ends_with(":glass") {
            return -2.0;
        }
        if name.ends_with(":red-steel") {
            return -5.0;
        }
        if name.ends_with(":dark-metal") {
            return -6.0;
        }
        if name.ends_with(":chrome") {
            return -7.0;
        }
        if name.ends_with(":walkways") || name.ends_with(":brushed-concrete") {
            return -8.0;
        }
        if name.ends_with(":lamp-globes") {
            return -9.0;
        }
    }
    -1.0
}

/// The per-material table. `kit_means[l]`: linear mean of kit map layer l
/// (the bake each kit material drew before); `layers`: the material sets.
/// A kit material keeps its bake's mean colour: natural sets are scaled
/// channel by channel to it, painted sets contribute luminance only.
pub fn material_table(mt: &MaterialTable, kit_means: &[[f32; 3]], layers: &[LayerInfo]) -> (Vec<[f32; 4]>, usize) {
    let mut v = vec![[-1.0f32, -1.0, 0.0, 0.0]; mt.gpu.len() * MAT_VEC4];
    let mut mapped = 0;
    let encode_tags = crate::pbr_pipeline::tag_materials() || crate::pbr_pipeline::smooth_uv();
    let mark_membrane_roofs = crate::look::shader_features().planet_roof_laps;
    for (i, g) in mt.gpu.iter().enumerate() {
        let name = mt.names.get(i).map(|s| s.as_str()).unwrap_or("");
        let tag_bits = if encode_tags {
            let p = eo_assets::material_tags::parse_material_tags(name);
            (p.surface.id() << 8) | (p.wear.id() << 12)
        } else {
            0
        };
        if tag_bits != 0 {
            // Preserve semantic `(surface_tag, wear_tier)` in `cc0_mats[i * 4 + 1].w` bits `8..=13`
            // even for materials that do not bind a CC0 scan (`draw.wgsl` reads them collision-free
            // of `landmarks.rs` flag bits `25..=31`).
            v[i * MAT_VEC4 + 1][3] = tag_bits as f32;
        }
        if g.flags & F_UV0_MAPS != 0 {
            if let Some(l4) = uv4k_layer_of(name) {
                v[i * MAT_VEC4] = [l4 as f32, 0.0, 0.0, 1.0];
                mapped += 1;
            }
            continue;
        }
        // (`<finish>*<k>~<c>`: a kit finish drawn k times larger, its scan's variation times c.)
        let (base, mut rep, contrast) = crate::authored::kit_repeat(name.split('@').next().unwrap_or(""));
        if name == "structure:ferry-building:stone:flood" {
            rep = eo_landmarks::ferry_building::spec().detail.ashlar_scale();
        }
        let (rep, contrast) = (rep as f32, contrast as f32);
        let textured_kit = g.flags & F_TEXTURED != 0 && g.flags & F_GLASS == 0 && g.layer >= 0;
        let optic_tag = if g.flags & F_VERTEX_COLOUR != 0 { structure_optic_tag(name) } else { -1.0 };
        let (c, kit_mean) = if textured_kit {
            match (kit_class(base), kit_means.get(g.layer as usize)) {
                (Some(c), Some(m)) => {
                    let m = if base == "deck-concrete" && !garage_floor() {
                        eo_assets::kit::hex_to_linear("#8f8b84").unwrap().map(|v| v as f32)
                    } else {
                        *m
                    };
                    (c, m)
                }
                _ => continue,
            }
        } else if g.flags & F_VERTEX_COLOUR != 0 {
            match structure_class_for(name, g.flags) {
                Some(c) => (c, [1.0, 1.0, 1.0]),
                None => {
                    if optic_tag < -1.5 {
                        v[i * MAT_VEC4] = [-1.0, optic_tag, 0.0, 0.0];
                    }
                    continue;
                }
            }
        } else if crate::pbr_pipeline::tag_materials()
            && g.flags & (F_GLASS | F_BLEND | F_UV0_MAPS) == 0
            && g.layer < 0
            && eo_assets::material_tags::parse_material_tags(name).cc0_binding().is_some()
        {
            // (`--tag-materials`) Any non-kit tagged GLB / world material (e.g. `railing:cast-iron:rusty`,
            // `collar:bronze:aged`, `bench:wood`, `base:concrete`) automatically binds its matching 4K CC0
            // scanned PBR texture set without per-asset Rust wiring.
            match structure_class_for(name, g.flags) {
                Some(c) => (c, [1.0, 1.0, 1.0]),
                None => continue,
            }
        } else {
            continue;
        };
        let Some(la) = layer_of(c.a) else { continue };
        let lb = c.b.and_then(layer_of);
        let mul = |l: u32| -> [f32; 3] {
            let li = &layers[l as usize];
            match c.mode {
                MODE_PAINTED => kit_mean.map(|k| (k / li.luma().max(1e-3)).clamp(0.02, 50.0)),
                _ => [0, 1, 2].map(|k| (kit_mean[k] / li.mean_rgb[k].max(1e-3)).clamp(0.02, 50.0)),
            }
        };
        let la_info = &layers[la as usize];
        let ma = mul(la);
        let mb = lb.map(mul).unwrap_or(ma);
        v[i * MAT_VEC4] = [la as f32, lb.map(|l| l as f32).unwrap_or(optic_tag), 1.0 / (la_info.size_m[0] * rep), 1.0 / (la_info.size_m[1] * rep)];
        // Use the kit finish. A deck authored as membrane receives laps.
        // A deck-concrete finish can share this scan and retains its treatment.
        let roof_bit = if mark_membrane_roofs && textured_kit && base == "membrane-roof" {
            MEMBRANE_ROOF_BIT
        } else {
            0
        };
        let stone_bit = if textured_kit && stone_wall(base) { STONE_WALL_BIT } else { 0 };
        v[i * MAT_VEC4 + 1] = [ma[0], ma[1], ma[2], ((c.mode | c.drive << 4) | tag_bits | roof_bit | stone_bit) as f32];
        // (A scaled finish is dressed stone at a larger course, not a larger rough
        // block: its relief keeps the scan's height, so its slopes ease by the scale.)
        // Under `--ferry-architecture`, the Ferry Building's scaled Colusa sandstone
        // (`limestone-ashlar*3.300~...`, `rep > 2.5`) is smooth dressed architectural
        // ashlar with fine hairline joints rather than rough rock-faced quarry blocks.
        let dressed_ferry_stone = base == "limestone-ashlar"
            && rep > 2.5
            && eo_landmarks::features::ferry_architecture();
        let (eff_normal, eff_pom, eff_grime) = if dressed_ferry_stone {
            ((c.normal / rep.sqrt()) * 0.42, 0.002_f32, 0.16_f32)
        } else {
            (c.normal / rep.sqrt(), c.pom_m, c.grime)
        };
        v[i * MAT_VEC4 + 2] = [mb[0], mb[1], mb[2], eff_normal];
        v[i * MAT_VEC4 + 3] = [eff_pom, eff_grime, c.contrast * contrast, lb.map(|l| 1.0 / (layers[l as usize].size_m[0] * rep)).unwrap_or(0.0)];
        mapped += 1;
    }
    (v, mapped)
}

/// (SU2 audit) Which registered materials draw a scan and, for the rest, why not: read
/// from the table `material_table` wrote (a row's first word >= 0 draws a scan), so the
/// audit and the shader cannot disagree. Counts registered materials, not pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coverage {
    pub total: usize,
    /// A scan is drawn (kit class, structure class, or a 4K UV0 set).
    pub mapped: usize,
    /// Glass and blended materials: no scan by design.
    pub glass: usize,
    /// Kit-textured (a 512 px kit bake at `qualityResolution.high`) with no scan class: base name -> materials.
    pub kit_no_scan: std::collections::BTreeMap<String, usize>,
    /// Vertex-coloured, excluded by design (`structure_excluded`: far stand-ins, night, foliage, wires).
    pub vertex_excluded: usize,
    /// Vertex-coloured with no structure class: first two name parts -> materials.
    pub vertex_no_scan: std::collections::BTreeMap<String, usize>,
    /// Glb UV0 maps with no 4K layer (drawn with the model's own maps).
    pub uv0_own_maps: usize,
    /// Neither textured nor vertex-coloured (a flat factor colour): first two name parts -> materials.
    pub flat: std::collections::BTreeMap<String, usize>,
}

impl Coverage {
    pub fn unmapped(&self) -> usize {
        self.total - self.mapped - self.glass
    }
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "total": self.total, "mapped": self.mapped, "glass": self.glass, "unmapped": self.unmapped(),
            "kit_no_scan": self.kit_no_scan, "vertex_excluded": self.vertex_excluded, "vertex_no_scan": self.vertex_no_scan,
            "uv0_own_maps": self.uv0_own_maps, "flat": self.flat,
        })
    }
}

fn coverage_group(name: &str) -> String {
    let base = name.split('@').next().unwrap_or("");
    base.split(':').take(2).collect::<Vec<_>>().join(":")
}

/// The coverage of a table `material_table` returned for `mt`.
pub fn coverage(mt: &MaterialTable, table: &[[f32; 4]]) -> Coverage {
    let mut c = Coverage { total: mt.gpu.len(), ..Default::default() };
    for (i, g) in mt.gpu.iter().enumerate() {
        let name = mt.names.get(i).map(|s| s.as_str()).unwrap_or("");
        if table.get(i * MAT_VEC4).is_some_and(|e| e[0] >= 0.0) {
            c.mapped += 1;
        } else if g.flags & (F_GLASS | F_BLEND) != 0 {
            c.glass += 1;
        } else if g.flags & F_UV0_MAPS != 0 {
            c.uv0_own_maps += 1;
        } else if g.flags & F_TEXTURED != 0 && g.layer >= 0 {
            let (base, _, _) = crate::authored::kit_repeat(name.split('@').next().unwrap_or(""));
            *c.kit_no_scan.entry(base.to_string()).or_default() += 1;
        } else if g.flags & F_VERTEX_COLOUR != 0 && structure_excluded(name.split('@').next().unwrap_or("")) {
            c.vertex_excluded += 1;
        } else if g.flags & F_VERTEX_COLOUR != 0 {
            *c.vertex_no_scan.entry(name.split('@').next().unwrap_or("").to_string()).or_default() += 1;
        } else {
            *c.flat.entry(coverage_group(name)).or_default() += 1;
        }
    }
    c
}

/// The Golden Gate tide station's high waters over mean sea level, real
/// metres (NOAA 9414290; one definition, in eo-landmarks ground_cover, which
/// the shore's stones read too).
pub use eo_landmarks::ground_cover::{MHHW_OVER_MSL_M, MHW_OVER_MSL_M};

/// The shore ground pass's sand constants (shore_surface.wgsl `lm_beach`,
/// cc0.wgsl `cc0_beach`): on (`--no-sand-albedo` off), the measured wet-sand
/// ratio, the tide's high-water heights over the sea at the drawn height
/// scale (the ground over the sea is drawn `height_scale` times its height),
/// and the foreshore's slope the bands' height is read on (eo-water
/// `BEACH_FORESHORE_SLOPE`, the slope the carpet lays the beach at: rise over
/// run in the drawn world).
pub fn shore_ground_wgsl(on: bool, height_scale: f64) -> String {
    format!(
        "const GG2_SAND: bool = {on};\nconst GG2_WET_SAND_RATIO: f32 = {:.4};\nconst GG2_SAND_MHW_M: f32 = {:.4};\nconst GG2_SAND_MHHW_M: f32 = {:.4};\nconst GG2_FORESHORE_SLOPE: f32 = {:.6};\n",
        eo_landmarks::ground_cover::WET_SAND_RATIO,
        MHW_OVER_MSL_M * height_scale,
        MHHW_OVER_MSL_M * height_scale,
        eo_water::field::BEACH_FORESHORE_SLOPE
    )
}

/// The Fort Point seawall's coursed granite (`lm_seawall`; `--no-riprap` off
/// with the armour in front of it): the walls inside the revetment's box
/// (eo-landmarks rocks.rs `REVETMENT_BOX_SURVEYED`, drawn at the ground
/// plan), granite ashlar in courses of `ASHLAR_COURSE_M` and blocks of
/// `ASHLAR_BLOCK_M` (INFERRED: 2 ft courses, 4-6 ft stones, no survey of the
/// 1869 wall's coursing was read), drawn at the height and plan scales, in the
/// granite scan's mean albedo (rocks.rs `ARMOUR_ALBEDO`).
pub const ASHLAR_COURSE_M: f64 = 0.61;
pub const ASHLAR_BLOCK_M: [f64; 2] = [1.22, 1.83];

pub fn ashlar_wgsl(on: bool, plan: f64, hs: f64) -> String {
    let b = eo_landmarks::rocks::REVETMENT_BOX_SURVEYED.map(|v| v * plan);
    let g = eo_landmarks::rocks::ARMOUR_ALBEDO;
    format!(
        "const GG2_ASHLAR: bool = {on};\nconst GG2_ASHLAR_BOX: vec4<f32> = vec4<f32>({:.2}, {:.2}, {:.2}, {:.2});\nconst GG2_ASHLAR_COURSE_M: f32 = {:.4};\nconst GG2_ASHLAR_BLOCK_M: vec2<f32> = vec2<f32>({:.4}, {:.4});\nconst GG2_GRANITE: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\n",
        b[0], b[1], b[2], b[3], ASHLAR_COURSE_M * hs, ASHLAR_BLOCK_M[0] * plan, ASHLAR_BLOCK_M[1] * plan, g[0], g[1], g[2]
    )
}

/// The terrain-surface pass's switches as WGSL constants (eo-landmarks
/// `features::gg3_ground`; each `--no-<name>` restores the round-2 output):
/// `GG3_FACET_FIX` (draw.wgsl `shade`'s normal orientation).
/// `GG3_MATERIALS` (cc0.wgsl `gg3_terrain`, with the grass in the far
/// layer's green and golden albedos, farshore.rs, by the season).
pub fn gg3_ground_wgsl(on: &dyn Fn(&str) -> bool) -> String {
    let (g, y) = (crate::farshore::FAR_GRASS_GREEN, crate::farshore::FAR_GRASS_GOLDEN);
    format!(
        "const GG3_FACET_FIX: bool = {};\nconst GG3_SAND2: bool = {};\nconst GG3_SAND_SLOPE_FULL: f32 = {:.4};\nconst GG3_MATERIALS: bool = {};\nconst GG3_GRASS_GREEN: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\nconst GG3_GRASS_GOLDEN: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\nconst GG3_MATERIAL_ALPHA: f32 = {:.1};\n",
        on("facet-normal-fix"),
        on("sand-detail2"),
        crate::scene::terrain_detail::SAND_SLOPE_FULL,
        on("terrain-materials"),
        g[0], g[1], g[2], y[0], y[1], y[2],
        crate::scene::terrain_detail::MATERIAL_ALPHA as f32
    ) + &format!(
        // the second flora pass (eo_landmarks::flora2): the knoll's and the bluff's codes in
        // the grass byte (terrain_detail.rs `knoll_material`, `Materials::material`).
        "const FL2_KNOLL: bool = {};\nconst FL2_BLUFF: bool = {};\nconst FL2_KNOLL_RELIEF: bool = {};\nconst FL2_BLUFF_GRASS: f32 = {:.3};\n",
        eo_landmarks::flora2::flora2().knoll,
        eo_landmarks::flora2::flora2().bluff_rock,
        eo_landmarks::flora2::flora2().relief,
        eo_landmarks::flora2::BLUFF_GRASS,
    )
}

/// WGSL constants: switches, layer indices, the decal grid's layout, the
/// SF scoring grid (`caMetric('sidewalk-scoring-grid-sf')`).
pub fn wgsl_constants(scoring_m: f32) -> String {
    let mut s = String::from("\n// generated by cc0.rs wgsl_constants\n");
    s.push_str(&crate::ground2::wgsl_constants()); // the paving branch of cc0_ground_sets
    s.push_str(&shore_ground_wgsl(eo_landmarks::features::shore_ground("sand-albedo"), eo_data::groundscale::height_scale()));
    s.push_str(&ashlar_wgsl(eo_landmarks::features::shore_ground("riprap"), eo_data::groundscale::scale(), eo_data::groundscale::height_scale()));
    s.push_str(&gg3_ground_wgsl(&|n| eo_landmarks::features::gg3_ground(n)));
    for (k, v) in [
        ("ON", RUN_ON),
        ("WALLS", RUN_WALLS),
        ("STREET", RUN_STREET),
        ("GROUND", RUN_GROUND),
        ("DECALS", RUN_DECALS),
        ("POM", RUN_POM),
        ("TILING", RUN_TILING),
        ("GRIME", RUN_GRIME),
        ("STAINS", RUN_STAINS),
        ("WALK_SCORING", RUN_WALK_SCORING),
        ("HEX_SKIP", crate::hex_skip::RUN_HEX_SKIP),
    ] {
        s.push_str(&format!("const CC0_RUN_{k}: u32 = {v}u;\n"));
    }
    if crate::look::shader_features().planet_roof_laps {
        s.push_str(&format!("const CC0_MEMBRANE_ROOF_BIT: u32 = {MEMBRANE_ROOF_BIT}u;\n"));
    }
    if crate::trim_on_masonry::wanted() {
        s.push_str(&format!("const CC0_STONE_WALL_BIT: u32 = {STONE_WALL_BIT}u;\n"));
    }
    let count = material_layers();
    for (i, d) in ac::MATERIAL_SETS.iter().enumerate() {
        let i = vt::register(i, count);
        s.push_str(&format!("const CC0_L_{}: i32 = {i};\n", d.id.to_uppercase()));
    }
    s.push_str("fn cc0_registered_layer(source: i32) -> i32 { switch source {\n");
    for i in 0..ac::MATERIAL_SETS.len() {
        let layer = vt::register(i, count);
        if layer != i {
            s.push_str(&format!("case {i}: {{ return {layer}; }}\n"));
        }
    }
    s.push_str("default: { return source; } } }\n");
    for (i, d) in ac::DECAL_SETS.iter().enumerate() {
        s.push_str(&format!("const CC0_D_{}: i32 = {i};\n", d.id.to_uppercase()));
    }
    for (k, d) in TERRAIN_SETS.iter().enumerate() {
        // (a layer index past the arrays when the terrain's sets are off: never sampled then, GG3_MATERIALS false)
        s.push_str(&format!("const CC0_L_{}: i32 = {};\n", d.id.to_uppercase(), vt::register(ac::MATERIAL_SETS.len() + k, count)));
    }
    // (set A) a loaded set's layer; a set not loaded is -1, read only by code its use compiles in
    if set_a_uses() != 0 {
        for (_, d) in SET_A_SETS.iter() {
            s.push_str(&format!("const CC0_L_{}: i32 = {};\n", d.id.to_uppercase(), layer_of(d.id).map_or(-1, |l| l as i32)));
        }
    }
    // Optional station scans may follow terrain and set A. The railway
    // uses their resolved indices, never a fixed layer or a duplicate array.
    for id in ["Marble012", "Metal009", "Concrete042A", "TactilePaving003", "Rubber004"] {
        let layer = layer_of(id).map_or(-1, |i| i as i32);
        s.push_str(&format!("const RAIL_{}: i32 = {layer};\n", id.to_uppercase()));
    }
    s.push_str(&format!("const VEHICLE_BRUSHED: i32 = {};\n", layer_of("Metal049A").map_or(-1, |l| l as i32)));
    // Cloth can be shared by several consumers.
    s.push_str(&format!("const CC0_L_FABRIC030: i32 = {};\n", layer_of("Fabric030").map_or(-1, |l| l as i32)));
    let grain = if CLADDING_GRAIN_ON.load(Ordering::Relaxed) {
        layer_of(CLADDING_GRAIN).map_or(-1, |l| l as i32)
    } else {
        -1
    };
    s.push_str(&format!("const CC0_L_CLADDING_GRAIN: i32 = {grain};\n"));
    let detail_base = if crate::pbr_pipeline::detail_layer() { ac::DECAL_SETS.len() as i32 } else { -1 };
    s.push_str(&format!("const CC0_DETAIL_BASE: i32 = {detail_base};\n"));
    if crate::look::shader_features().clump_sward {
        for (c_name, key) in [
            ("LUSH", "clump-sward/lush"),
            ("WORN", "clump-sward/worn"),
            ("MULCH", "clump-sward/mulch"),
        ] {
            let l = uv4k_layer_of(key).map_or(-1, |i| i as i32);
            s.push_str(&format!("const CC0_L_CLUMP_SWARD_{c_name}: i32 = {l};\n"));
        }
    }
    // Opt-in Fillmore/Geary 4K PBR `uv4k` layer indices (`0xFFFFFFFFu` when unloaded: zero regression).
    for (const_name, key) in [
        ("CC0_L_GEARY_CONCRETE", UV4K_GEARY_CONCRETE),
        ("CC0_L_GEARY_ASPHALT", UV4K_GEARY_ASPHALT),
        ("CC0_L_FILLMORE_GLASS", UV4K_FILLMORE_GLASS),
        ("CC0_L_AGED_SIGN_DETAIL", UV4K_AGED_SIGN_DETAIL),
        ("CC0_L_BRIDGE_DECK", UV4K_BRIDGE_DECK),
        ("CC0_L_SF_SIDEWALK", UV4K_SF_SIDEWALK),
        ("CC0_L_ADA_DOME", UV4K_ADA_DOME),
        ("CC0_L_PARKING_ASPHALT", UV4K_PARKING_ASPHALT),
    ] {
        match uv4k_layer_of(key) {
            Some(l) => s.push_str(&format!("const {const_name}: u32 = {l}u;\n")),
            None => s.push_str(&format!("const {const_name}: u32 = 0xFFFFFFFFu;\n")),
        }
    }
    s.push_str(&format!("const CC0_MAT_LAYERS: u32 = {}u;\n", material_layers()));
    s.push_str(&format!("const CC0_HEX_SKIP: bool = {};\nconst CC0_HEIGHT_MAX_AT: u32 = {}u;\n", crate::hex_skip::asked(), (material_layers() + decal_layers()) * LAYER_VEC4));
    // Derive coverage from this exact layer registry, including optional sets.
    // Keep the table ABI unchanged so a running game can switch pipelines.
    if crate::pbr_pipeline::material_parallax() {
        let mut depths = std::collections::BTreeMap::<u32, Vec<String>>::new();
        for (kind, i, def) in all_sets() {
            if kind != ac::SetKind::Material { continue; }
            let depth = scan_relief_m(def.id);
            if depth > 0. {
                depths.entry(depth.to_bits()).or_default().push(i.to_string());
            }
        }
        s.push_str("fn cc0_scan_depth(layer: i32) -> f32 { switch layer {\n");
        for (bits, layers) in depths {
            s.push_str(&format!("case {}: {{ return {}; }}\n", layers.join(", "), f32::from_bits(bits)));
        }
        s.push_str("default: { return 0.; } } }\n");
    }
    s.push_str(&format!(
        "const CC0_SLOT_SIDE: i32 = {SLOT_SIDE};\nconst CC0_SLOTS: u32 = {SLOTS}u;\nconst CC0_CELLS: u32 = {}u;\nconst CC0_MAX_DECALS: u32 = {}u;\nconst CC0_TILE_M: f32 = {:.1};\n",
        CELLS,
        MAX_DECALS,
        eo_street::STREET_TILE_M
    ));
    s.push_str(&format!("const CC0_SCORING_M: f32 = {scoring_m:.6};\n"));
    // The plaza styles' tones (plaza-paving.js, landmarks-js.json openSpace.colors), linear as the street decodes them.
    let os = &eo_landmarks::LandmarksJs::get().open_space.colors;
    for (k, name) in [("BRICK", "plazaBrick"), ("STONE", "plazaStone"), ("CONCRETE", "plazaConcrete")] {
        let c = os.get(name).and_then(|h| eo_assets::kit::hex_to_linear(h)).unwrap_or([-1.0; 3]);
        s.push_str(&format!("const CC0_PLAZA_{k}: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n", c[0], c[1], c[2]));
    }
    for (k, v) in [("PAINTED", MODE_PAINTED), ("NATURAL", MODE_NATURAL), ("DETAIL", MODE_DETAIL), ("PLAZA", MODE_PLAZA), ("SAND", MODE_SAND)] {
        s.push_str(&format!("const CC0_MODE_{k}: u32 = {v}u;\n"));
    }
    for (k, v) in [
        ("WHEEL", crate::cc0_decals::DK_WHEEL),
        ("OIL_LINE", crate::cc0_decals::DK_OIL_LINE),
        ("OIL_SPOT", crate::cc0_decals::DK_OIL_SPOT),
        ("PATCH", crate::cc0_decals::DK_PATCH),
        ("CRACK", crate::cc0_decals::DK_CRACK),
        ("MANHOLE", crate::cc0_decals::DK_MANHOLE),
        ("VAULT", crate::cc0_decals::DK_VAULT),
        ("GUM", crate::cc0_decals::DK_GUM),
        ("STAIN", crate::cc0_decals::DK_STAIN),
        ("WALK_CRACK", crate::cc0_decals::DK_WALK_CRACK),
        ("TYRE", crate::cc0_decals::DK_TYRE),
        ("GRATE", crate::cc0_decals::DK_GRATE),
        ("KERB_PAINT", crate::cc0_decals::DK_KERB_PAINT),
        ("WALK_EDGE", crate::cc0_decals::DK_WALK_EDGE),
        ("SURFACE", crate::cc0_decals::DK_SURFACE),
        ("LANE", crate::cc0_decals::DK_LANE),
        ("GARAGE_AISLE", crate::cc0_decals::DK_GARAGE_AISLE),
        ("GARAGE_STALL_ROW", crate::cc0_decals::DK_GARAGE_STALL_ROW),
        ("STATION_SCUFF", crate::cc0_decals::DK_STATION_SCUFF),
        ("STATION_VAULT_STREAK", crate::cc0_decals::DK_STATION_VAULT_STREAK),
        ("BRIDGE_DECK_WEAR", crate::cc0_decals::DK_BRIDGE_DECK_WEAR),
        ("BRIDGE_JOINT_GRIME", crate::cc0_decals::DK_BRIDGE_JOINT_GRIME),
        ("BRIDGE_RUST_STREAK", crate::cc0_decals::DK_BRIDGE_RUST_STREAK),
        ("PLAZA_PATINA", crate::cc0_decals::DK_PLAZA_PATINA),
        ("KERB_ZONE", crate::cc0_decals::DK_KERB_ZONE),
        ("KERB_NUMBER", crate::cc0_decals::DK_KERB_NUMBER),
        ("VENT", crate::cc0_decals::DK_VENT),
    ] {
        s.push_str(&format!("const CC0_DK_{k}: u32 = {v}u;\n"));
    }
    // (`--world-decals`, `--no-world-decals`) generalized Y-banded station, bridge & landmark weathering decals
    {
        use crate::cc0_decals as d;
        s.push_str(&format!(
            "const CC0_WORLD_DECALS: bool = {};\nconst CC0_WD_Y_SHIFT: u32 = {}u;\nconst CC0_WD_Y_MASK: u32 = {}u;\nconst CC0_WD_Y_OFFSET: f32 = {:.4};\nconst CC0_WD_Y_STEP: f32 = {:.4};\nconst CC0_WD_BAND_SHIFT: u32 = {}u;\nconst CC0_WD_ALT: u32 = {}u;\nconst CC0_HEADER_WORLD_DECALS: u32 = {}u;\n",
            d::world_decals_enabled(),
            d::WORLD_DECAL_Y_SHIFT,
            d::WORLD_DECAL_Y_MASK,
            d::WORLD_DECAL_Y_OFFSET_M,
            d::WORLD_DECAL_Y_STEP_M,
            d::WORLD_DECAL_BAND_SHIFT,
            d::WORLD_DECAL_VARIANT_ALT,
            HEADER_WORLD_DECALS,
        ));
    }
    // (`--garage-floor-decals`, `--garage-patina`) garage aisle tyre tracks, stall oil drips & interior patina
    {
        use crate::cc0_decals as d;
        let deck_h = eo_kit::garages::registry().map(|r| r.floor_to_floor as f32).unwrap_or(3.0);
        s.push_str(&format!(
            "const CC0_GARAGE_FLOOR_DECALS: bool = {};\nconst CC0_GARAGE_PATINA: bool = {};\nconst CC0_GARAGE_DECK_H: f32 = {deck_h:.4};\nconst CC0_GARAGE_AISLE_ONE_WAY: u32 = {}u;\nconst CC0_GARAGE_ROW_PITCH_SHIFT: u32 = {}u;\nconst CC0_GARAGE_ROW_INWARD_NEG: u32 = {}u;\nconst CC0_HALF_TRACK_M: f32 = {:.4};\n",
            d::garage_floor_decals(), garage_patina(), d::GARAGE_AISLE_ONE_WAY, d::GARAGE_ROW_PITCH_SHIFT, d::GARAGE_ROW_INWARD_NEG, d::HALF_TRACK_M
        ));
    }
    // (`--skirt-panels`) the foundation skirts' bays as flat inset panels, no dark recesses
    s.push_str(&format!("const CC0_SKIRT_PANELS: bool = {};\n", skirt_panels()));
    // (`--road-wear`, `--pavement-age`) the parameters a lane or surface record carries above its kind.
    {
        use crate::cc0_decals as d;
        s.push_str(&format!(
            "const CC0_RW_AGE_SHIFT: u32 = {}u;\nconst CC0_RW_AGE_UNKNOWN: u32 = {}u;\nconst CC0_RW_PCI_SHIFT: u32 = {}u;\nconst CC0_RW_PCI_UNKNOWN: u32 = {}u;\nconst CC0_RW_STOP_POS: u32 = {}u;\nconst CC0_RW_STOP_NEG: u32 = {}u;\nconst CC0_RW_BUS: u32 = {}u;\n",
            d::RW_AGE_SHIFT, d::RW_AGE_UNKNOWN, d::RW_PCI_SHIFT, d::RW_PCI_UNKNOWN, d::RW_STOP_POS, d::RW_STOP_NEG, d::RW_BUS
        ));
    }
    // The carriageway's tone, and the kerb-face grime's reach (caMetric('curb-height-sf-standard')).
    s.push_str(&format!("const CC0_ASPHALT_ALBEDO: f32 = {ASPHALT_ALBEDO:.6};\nconst CC0_ASPHALT_REF_LUMA: f32 = {:.6};\nconst CC0_ASPHALT_DETAIL_GAIN: f32 = {ASPHALT_DETAIL_GAIN:.6};\n", asphalt_ref_luma()));
    let t = asphalt_tint();
    s.push_str(&format!("const CC0_ASPHALT_TINT: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\nconst CC0_ASPHALT_SPREAD: f32 = {ASPHALT_SPREAD:.6};\n", t[0], t[1], t[2]));
    s.push_str(&format!("const CC0_CURB_H: f32 = {:.6};\n", crate::cc0_decals::standards().curb_height_m));
    // The worn-paint scan's own stripe drawn at a standard line width (caMetric('line-width-local'), 4-6 in).
    s.push_str(&format!("const CC0_PAINT_STRIPE_M: f32 = {:.6};\n", crate::cc0_decals::standards().line_width_m.max(0.05)));
    s
}

/// The carriageway's albedo with the CC0 street on: aged asphalt pavement,
/// neutral grey. LBNL Heat Island Group (Cool Pavements): fresh asphalt
/// reflects 0.04-0.06 of sunlight, weathered asphalt about 0.10-0.18; San
/// Francisco resurfaces its streets on a cycle, so the street draws the
/// weathered band's lower end, and each street's class and age (the JS
/// palette and bleach) vary it as luminance around this.
pub const ASPHALT_ALBEDO: f32 = 0.10;
/// More of the asphalt scan's own fine variation (aggregate, binder) inside the carriageway.
pub const ASPHALT_DETAIL_GAIN: f32 = 1.6;
/// The JS class and age variation kept as luminance, compressed (an exponent
/// on its ratio to the residential mid-cycle): the JS spread (service at its
/// most bleached is 24 % over the mid) would carry the brightest streets past
/// the photographs' sunlit band.
pub const ASPHALT_SPREAD: f64 = 0.5;

/// The carriageway albedo (luminance) for a JS carriageway of linear luminance `js_luma`.
pub fn asphalt_albedo(js_luma: f64) -> f64 {
    ASPHALT_ALBEDO as f64 * (js_luma / asphalt_ref_luma() as f64).max(0.0).powf(ASPHALT_SPREAD)
}
/// How much of the noon rig's warmth the carriageway's grey cancels (0: a
/// neutral albedo; 1: a neutral sunlit radiance at noon). The renderer has no
/// white balance, so a neutral albedo under the warm key reads warm in the sun;
/// cancelling it pushes the shaded asphalt past the JS frames' blue band (the
/// sweep `delivered::cc0_carriageway_reads_dark_neutral_grey_in_sun` prints),
/// so the grey stays neutral.
pub const ASPHALT_SUN_NEUTRAL: f64 = 0.0;

/// The carriageway grey's chroma (luminance 1): neutral, or cooled by
/// `ASPHALT_SUN_NEUTRAL` of the noon key-plus-fill's warmth on an upward face.
pub fn asphalt_tint() -> [f32; 3] {
    asphalt_tint_with(ASPHALT_SUN_NEUTRAL)
}

/// `asphalt_tint` at a given share of the noon warmth cancelled.
pub fn asphalt_tint_with(share: f64) -> [f32; 3] {
    if share <= 0.0 {
        return [1.0; 3];
    }
    let f = eo_look::LookFrame::new(12.0);
    let env_class = eo_street::material::StreetMaterial::get().env_base.get("asphalt").copied().unwrap_or(1.0);
    let n = [0.0, 1.0, 0.0];
    let sh = eo_look::sh_eval(&f.env_sh, n);
    let nl = f.key_dir[1].max(0.0);
    let e = [0, 1, 2].map(|i| f.key[i] * nl + f.hemi_sky[i] + f.ambient[i] + sh[i] * f.rig.environment_intensity * env_class);
    let l = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2];
    let t = e.map(|c| (l / c.max(1e-9)).powf(share));
    let lt = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
    t.map(|c| (c / lt) as f32)
}

/// The JS carriageway's mean linear luminance the CC0 street rescales to
/// `ASPHALT_ALBEDO`: the residential class tint at the mid-cycle bleach
/// (street-surface-age.js) times the base fold, as the street shader draws it.
pub fn asphalt_ref_luma() -> f32 {
    let m = eo_street::material::StreetMaterial::get();
    let bleach = (m.surface_age.bleach_fresh + m.surface_age.bleach_aged) / 2.0;
    let srgb = m.asphalt_tint("residential").map(|v| ((v as f64 * bleach).round()) as u8);
    let base = m.pbr_sets.carriageway.base_mean_linear.unwrap_or([1.0; 3]);
    let lin = |v: u8| eo_look::math::srgb_to_linear(v as f64 / 255.0);
    let c = [lin(srgb[0]) * base[0], lin(srgb[1]) * base[1], lin(srgb[2]) * base[2]];
    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) as f32
}

/// The SF sidewalk scoring pitch from the California street standards table.
pub fn scoring_pitch_m() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        eo_data::DataPaths::discover()
            .ok()
            .and_then(|p| eo_data::CaStandards::load(&p).ok())
            .and_then(|s| s.metric("sidewalk-scoring-grid-sf").ok())
            .map(|v| v as f32)
            .unwrap_or(0.0)
    })
}

/// What `attach` allocates (once).
struct Res {
    vt: Option<vt::Gpu>,
    mat: [wgpu::Texture; 3],
    decal: [wgpu::Texture; 3],
    mats: wgpu::Buffer,
    layers: wgpu::Buffer,
    grid: wgpu::Buffer,
    decals: wgpu::Buffer,
}

/// What `make_draw_bg` binds (cloned handles).
pub struct Bind {
    pub mat: [wgpu::TextureView; 3],
    pub decal: [wgpu::TextureView; 3],
    pub mats: wgpu::Buffer,
    pub layers: wgpu::Buffer,
    pub grid: wgpu::Buffer,
    pub decals: wgpu::Buffer,
}

/// The backing for a logical material layer after the CC0 tables are published.
/// Virtual layers report their guaranteed pinned resolution; fine pages may
/// arrive or be evicted independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerSource {
    #[default]
    Unavailable,
    Full,
    StreamTail,
    Virtual,
    VirtualPinnedOnly,
    Neutral,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerStatus {
    pub source: LayerSource,
    /// Guaranteed resolution in pixels of the real source. Neutral fallback
    /// and missing layers have no real source resolution.
    pub resolution: Option<u32>,
}

impl LayerStatus {
    pub fn full(resolution: u32) -> Self {
        Self { source: LayerSource::Full, resolution: Some(resolution) }
    }

    pub fn stream_tail(full_resolution: u32) -> Self {
        Self {
            source: LayerSource::StreamTail,
            resolution: Some(full_resolution / STREAM_TAIL_GRID as u32),
        }
    }

    pub fn virtual_pack(pack: &eo_assets::virtual_texture::Pack) -> Self {
        if pack.fallback {
            return Self { source: LayerSource::Neutral, resolution: None };
        }
        Self {
            source: if pack.pageable() { LayerSource::Virtual } else { LayerSource::VirtualPinnedOnly },
            resolution: Some(eo_assets::virtual_texture::TILE as u32),
        }
    }

    pub fn ready(self) -> bool {
        self.resolution.is_some()
    }

    pub fn json(self) -> serde_json::Value {
        let source = match self.source {
            LayerSource::Unavailable => "unavailable",
            LayerSource::Full => "full",
            LayerSource::StreamTail => "stream_tail",
            LayerSource::Virtual => "virtual",
            LayerSource::VirtualPinnedOnly => "virtual_pinned_only",
            LayerSource::Neutral => "neutral",
        };
        serde_json::json!({"source": source, "resolution": self.resolution, "ready": self.ready()})
    }
}

pub struct Cc0Gpu {
    /// Bound in the arrays' place until every layer is written: an array bound
    /// before its layers are written would be zero-filled by wgpu at its first
    /// use (about 600 MB of clears in the first frame).
    placeholder: wgpu::Texture,
    /// Bound in the tables' and the decal grid's place until `attach`.
    dummy: wgpu::Buffer,
    // A writable placeholder must not alias the read-only CC0 bindings.
    vt_dummy: Option<wgpu::Buffer>,
    res: OnceLock<Res>,
    /// Derived only from the same verified soil and gravel records as the layer table.
    pub(crate) ground_means: OnceLock<[[f32; 3]; 2]>,
    pub(crate) trace_finish_means: OnceLock<[Option<[f32; 4]>; 4]>,
    pub(crate) turf_finish: OnceLock<([u32; 2], [f32; 4])>,
    pub sampler: wgpu::Sampler,
    /// Requested switches (`RUN_*` without `RUN_ON`).
    options: AtomicU32,
    /// Every layer resident and the tables written.
    on: AtomicBool,
    /// Actual source backing at the upload-complete table publication.
    material_status: OnceLock<Vec<LayerStatus>>,
    /// One plus the first of two completed, adjacent direct layers.
    pub(crate) early_ground: AtomicU32,
    /// VRAM allocated by `attach` (bytes).
    pub bytes: AtomicU64,
}

fn array_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn placeholder(d: &wgpu::Device, label: &str) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn storage(d: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    // COPY_SRC: the upload test reads the decal grid back.
    d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
}

pub const FORMATS: [wgpu::TextureFormat; 3] = [wgpu::TextureFormat::Bc7RgbaUnormSrgb, wgpu::TextureFormat::Bc5RgUnorm, wgpu::TextureFormat::Bc7RgbaUnorm];

/// BC7 and BC5 both store 16 bytes per 4-by-4 block, including partial blocks.
pub(crate) fn bc_level_bytes(width: u32, height: u32) -> u64 {
    u64::from(width.div_ceil(4)) * u64::from(height.div_ceil(4)) * 16
}

pub(crate) fn bc_array_mip_bytes(width: u32, height: u32, mips: u32, layers: usize) -> u64 {
    (0..mips)
        .map(|m| bc_level_bytes((width >> m).max(1), (height >> m).max(1)))
        .sum::<u64>() * layers as u64
}

/// Bytes of a square BC array with the engine's mip chain down to one block.
pub fn array_bytes(res: u32, layers: usize) -> u64 {
    bc_array_mip_bytes(res, res, ac::mip_count(res), layers)
}

fn texture_bc_bytes(texture: &wgpu::Texture) -> u64 {
    bc_array_mip_bytes(
        texture.width(), texture.height(), texture.mip_level_count(),
        texture.depth_or_array_layers() as usize,
    )
}

impl Cc0Gpu {
    pub fn new(d: &wgpu::Device) -> Self {
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cc0-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        Self {
            placeholder: placeholder(d, "cc0-placeholder"),
            dummy: storage(d, "cc0-dummy", 16),
            vt_dummy: vt::enabled().then(|| storage(d, "cc0-vt-dummy", vt::layout().bytes() + 16)),
            res: OnceLock::new(),
            ground_means: OnceLock::new(),
            trace_finish_means: OnceLock::new(),
            turf_finish: OnceLock::new(),
            sampler,
            options: AtomicU32::new(0),
            on: AtomicBool::new(false),
            material_status: OnceLock::new(),
            early_ground: AtomicU32::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    pub fn bind(&self) -> Bind {
        let p = || array_view(&self.placeholder);
        let Some(r) = self.res.get() else {
            let b = || self.dummy.clone();
            return Bind { mat: [p(), p(), p()], decal: [p(), p(), p()], mats: self.vt_dummy.clone().unwrap_or_else(b), layers: b(), grid: b(), decals: b() };
        };
        let on = self.on.load(Ordering::Relaxed);
        let v = |t: &wgpu::Texture| if on { array_view(t) } else { p() };
        Bind {
            // Exposing the entire unwritten array here would force wgpu
            // to zero every remaining layer. Decals stay on the placeholder.
            mat: match (on, self.early_ground.load(Ordering::Relaxed)) {
                (false, start @ 1..) => r.mat.each_ref().map(|tex| tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    base_array_layer: start - 1,
                    array_layer_count: Some(2),
                    ..Default::default()
                })),
                _ => [v(&r.mat[0]), v(&r.mat[1]), v(&r.mat[2])],
            },
            decal: [v(&r.decal[0]), v(&r.decal[1]), v(&r.decal[2])],
            mats: r.mats.clone(),
            layers: r.layers.clone(),
            grid: r.grid.clone(),
            decals: r.decals.clone(),
        }
    }

    pub fn attached(&self) -> bool {
        self.res.get().is_some()
    }

    pub fn install_virtual(&self, index: usize, pack: eo_assets::virtual_texture::Pack) {
        self.res.get().and_then(|r| r.vt.as_ref()).expect("VT attachment").install(index, pack);
    }

    pub fn note_virtual_detail_fallback(&self, id: &'static str) {
        if let Some(vt) = self.res.get().and_then(|r| r.vt.as_ref()) {
            vt.note_detail_fallback(id);
        }
    }

    pub(crate) fn virtual_reserve(&self, budget: u64) -> u64 {
        let Some(vt) = self.res.get().and_then(|r| r.vt.as_ref()) else { return 0 };
        if self.is_on() { vt.fine_reserve(budget) } else { vt.cold_reserve(budget) }
    }

    pub fn virtual_ready(&self) -> bool {
        self.res.get().and_then(|r| r.vt.as_ref()).is_none_or(vt::Gpu::ready)
    }

    pub(crate) fn active_vt(&self) -> Option<&vt::Gpu> {
        self.res.get()?.vt.as_ref().filter(|_| self.is_on())
    }

    pub fn virtual_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested":crate::pbr_pipeline::virtual_texturing(), "compiled":vt::enabled(),
            "active":self.active_vt().is_some(),
            "registration":vt::registration_report(),
            "cache":self.res.get().and_then(|r| r.vt.as_ref()).map(vt::Gpu::report),
            "allocation_ledger":self.virtual_allocation_ledger()
        })
    }

    fn virtual_allocation_ledger(&self) -> serde_json::Value {
        let logical = material_layers();
        let mut backing = [0_usize; 6];
        let mut full_4k = 0;
        for layer in 0..logical {
            let status = self.material_layer_status(layer as u32);
            let kind = match status.source {
                LayerSource::Unavailable => 0,
                LayerSource::Full => 1,
                LayerSource::StreamTail => 2,
                LayerSource::Virtual => 3,
                LayerSource::VirtualPinnedOnly => 4,
                LayerSource::Neutral => 5,
            };
            backing[kind] += 1;
            if status.source == LayerSource::Full && status.resolution == Some(4096) {
                full_4k += 1;
            }
        }
        let dummy_bytes = self.vt_dummy.as_ref().map_or(0, |buffer| buffer.size());
        let mut report = serde_json::json!({
            "logical_material_layers":logical, "attached":self.attached(),
            "backing":{
                "unavailable":backing[0], "full":backing[1], "full_4k":full_4k,
                "stream_tail":backing[2], "virtual_pageable":backing[3],
                "virtual_pinned_only":backing[4], "neutral":backing[5]
            },
            "vt_dummy_buffer_bytes":dummy_bytes,
            "payload_estimate_excludes_driver_overhead_and_shared_placeholders":true
        });
        if let Some(r) = self.res.get() {
            let texture = &r.mat[0];
            let physical = texture.depth_or_array_layers() as usize;
            let layout = r.vt.as_ref().map(vt::Gpu::layout_info);
            let atlas_slices = layout.map_or(0, |layout| layout.slices);
            let material_bytes: u64 = r.mat.iter().map(texture_bc_bytes).sum();
            let atlas_bytes = layout.map_or(0, |layout| layout.atlas_bytes());
            let decal_bytes: u64 = r.decal.iter().map(texture_bc_bytes).sum();
            let tables = r.mats.size() + r.layers.size() + r.grid.size() + r.decals.size();
            let vt_prefix = layout.map_or(0, |layout| layout.bytes());
            let ring_and_stamp = layout.map_or(0, |layout| layout.overhead() - layout.bytes());
            report["attached_estimate"] = serde_json::json!({
                "material_map_side":texture.width(), "material_mips":texture.mip_level_count(),
                "ordinary_slices":physical - atlas_slices, "atlas_slices":atlas_slices,
                "ordinary_material_bytes":material_bytes - atlas_bytes,
                "atlas_bytes":atlas_bytes, "material_array_bytes":material_bytes,
                "full_logical_material_array_bytes":3 * bc_array_mip_bytes(
                    texture.width(), texture.height(), texture.mip_level_count(), logical),
                "decal_array_bytes":decal_bytes,
                "ordinary_table_buffer_bytes":tables - vt_prefix, "vt_prefix_bytes":vt_prefix,
                "table_buffer_bytes_including_vt_prefix":tables,
                "vt_feedback_readback_and_stamp_bytes":ring_and_stamp,
                "estimated_total_bytes":material_bytes + decal_bytes + tables + ring_and_stamp + dummy_bytes,
                "existing_tracked_bytes":self.bytes.load(Ordering::Relaxed)
            });
        }
        report
    }

    pub fn retire_virtual_interest(&self) {
        if let Some(vt) = self.active_vt() { vt.retire(); }
    }

    /// Called once per upload pump, or directly by fixed-scene capture frames
    /// that intentionally freeze all other world uploads.
    pub fn pump_virtual(&self, q: &wgpu::Queue, budget: u64) -> (u64, u32) {
        self.pump_virtual_timed(q, budget, crate::upload::PumpWindow::new(crate::upload::DEFAULT_TIME_BUDGET))
    }

    pub(crate) fn pump_virtual_timed(
        &self, q: &wgpu::Queue, budget: u64, window: crate::upload::PumpWindow,
    ) -> (u64, u32) {
        let Some(r) = self.res.get() else { return (0, 0) };
        r.vt.as_ref().map_or((0, 0), |vt| vt.pump(q, &r.mat, budget, window))
    }

    /// The switches the frame uniform carries: the options, plus `RUN_ON` once ready.
    pub fn run_bits(&self) -> u32 {
        let o = self.options.load(Ordering::Relaxed);
        if self.on.load(Ordering::Relaxed) && o != 0 { o | RUN_ON | crate::hex_skip::run_bit() | crate::one_joint::run_bit() } else { 0 }
    }

    pub fn set_options(&self, bits: u32) {
        self.options.store(bits & !RUN_ON, Ordering::Relaxed);
    }

    pub fn options(&self) -> u32 {
        self.options.load(Ordering::Relaxed)
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// Publish the source backing after the runtime has completed its uploads
    /// and switched on the material table. A legacy finish-only caller has no
    /// residency report.
    pub fn publish_material_layer_status(&self, layers: Vec<LayerStatus>) {
        if self.is_on() {
            let _ = self.material_status.set(layers);
        }
    }

    /// Source backing for a logical registered material layer. Before
    /// publication (including failed startup), the result is unavailable.
    pub fn material_layer_status(&self, layer: u32) -> LayerStatus {
        self.material_status.get().and_then(|layers| layers.get(layer as usize))
            .copied().unwrap_or_default()
    }

    /// Array `k` (0-2 the material maps, 3-5 the decal maps), once attached:
    /// the upload stager's destination for `upload::Target::Cc0Texture`.
    pub fn array(&self, k: u8) -> Option<&wgpu::Texture> {
        let r = self.res.get()?;
        if k < 3 { r.mat.get(k as usize) } else { r.decal.get(k as usize - 3) }
    }

    /// The street decal grid and records (`upload::Target::Cc0Grid` / `Cc0Decals`), once attached.
    pub fn grid_buffer(&self) -> Option<&wgpu::Buffer> {
        self.res.get().map(|r| &r.grid)
    }

    pub fn decals_buffer(&self) -> Option<&wgpu::Buffer> {
        self.res.get().map(|r| &r.decals)
    }

    /// The per-material and per-layer tables (`finish`), once attached: the A/B of a set swaps rows.
    pub fn table_buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.res.get().map(|r| (&r.mats, &r.layers))
    }

    /// Allocate the arrays, tables and decal buffers (the caller rebinds group 0).
    pub fn attach(&self, d: &wgpu::Device, material_count: usize) -> u64 {
        if self.res.get().is_some() {
            return 0;
        }
        let tex = |label: &str, f: wgpu::TextureFormat, res: u32, layers: u32| -> wgpu::Texture {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers.max(1) },
                mip_level_count: ac::mip_count(res),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: f,
                // COPY_SRC: the upload test reads a banded mip back.
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let names = ["cc0-albedo", "cc0-normal", "cc0-rhm"];
        let dnames = ["cc0-decal-albedo", "cc0-decal-normal", "cc0-decal-rhm"];
        let mat_res = ac::material_res();
        let mat_slices = gpu_material_slices();
        let dec_layers = decal_layers();
        let mat = [0, 1, 2].map(|k| tex(names[k], FORMATS[k], mat_res, mat_slices as u32));
        let decal = [0, 1, 2].map(|k| tex(dnames[k], FORMATS[k], ac::DECAL_RES, dec_layers as u32));
        let mats = (material_count.max(1) * MAT_VEC4 * 16) as u64;
        // (`--hex-weight-skip`: after the rows, a word a material layer)
        let layers = ((material_layers() + dec_layers) * LAYER_VEC4 * 16 + if crate::hex_skip::asked() { material_layers().div_ceil(4) * 16 } else { 0 }) as u64;
        // the street life's own cells after the grid, with its level on (none by default)
        let life = crate::street_life::level() > 0;
        let grid_vec4 = GRID_VEC4 + if life { LIFE_GRID_VEC4 } else { 0 };
        let prefix = if vt::enabled() { vt::layout().bytes() } else { 0 };
        let buffer = storage(d, "cc0-mats", mats + prefix);
        let r = Res {
            vt: vt::enabled().then(|| vt::Gpu::new(d, (mat_slices - vt::layout().slices) as u32, buffer.clone())),
            mat,
            decal,
            mats: buffer,
            layers: storage(d, "cc0-layers", layers),
            grid: storage(d, "cc0-grid", grid_vec4 * 16),
            decals: storage(d, "cc0-decals", DECAL_VEC4 * 16),
        };
        let bytes = 3 * (array_bytes(mat_res, mat_slices) + array_bytes(ac::DECAL_RES, dec_layers)) + mats + layers + grid_vec4 * 16 + DECAL_VEC4 * 16;
        let bytes = bytes + if vt::enabled() { vt::layout().overhead() + vt::layout().bytes() + 16 } else { 0 };
        if self.res.set(r).is_err() {
            return 0;
        }
        LIFE_CELLS.store(life, Ordering::Relaxed);
        self.bytes.store(bytes, Ordering::Relaxed);
        DECALS_WANTED.store(self.options() & RUN_DECALS != 0, Ordering::Relaxed);
        bytes
    }

    /// Bytes of the material arrays, the decal arrays, and the tables + decal grid and records.
    pub fn bytes_by_part(&self) -> (u64, u64, u64) {
        let Some(r) = self.res.get() else {
            return (0, 0, 0);
        };
        let mat = 3 * array_bytes(r.mat[0].width(), gpu_material_slices());
        let dec = 3 * array_bytes(ac::DECAL_RES, decal_layers());
        let total = self.bytes.load(Ordering::Relaxed);
        (mat, dec, total.saturating_sub(mat + dec))
    }

    /// One budgeted write on the direct path (`--no-upload-ring`; on the
    /// staged path the stager copies the arrays' bands and the grid itself):
    /// for a texture `offset` is the band's first byte in the mip, at a whole
    /// block row.
    pub fn write(&self, q: &wgpu::Queue, target: crate::upload::Target, offset: u64, data: &[u8]) {
        let Some(r) = self.res.get() else { return };
        match target {
            crate::upload::Target::Cc0Texture { array, layer, mip } => {
                let Some(t) = self.array(array).and_then(|t| crate::UploadTexture::of(t, mip as u32, layer as u32)) else { return };
                let row = t.row_bytes();
                let rows = (data.len() as u64 / row).max(1) as u32;
                let y0 = (offset / row) as u32;
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: t.texture, mip_level: t.mip, origin: wgpu::Origin3d { x: 0, y: y0 * t.block, z: t.layer }, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: Some(rows) },
                    wgpu::Extent3d { width: t.width.next_multiple_of(t.block), height: rows * t.block, depth_or_array_layers: 1 },
                );
            }
            crate::upload::Target::Cc0Grid => q.write_buffer(&r.grid, offset, data),
            crate::upload::Target::Cc0Decals => q.write_buffer(&r.decals, offset, data),
            _ => {}
        }
    }

    /// (`--texture-stream`) Upload one material layer's 512 px..4 px mip tail into its
    /// dedicated 8x8 cell inside the resident mip-tail atlas slice (`layer / 64`).
    pub fn write_stream_tail(&self, q: &wgpu::Queue, layer: usize, set: &ac::CookedSet) {
        let Some(r) = self.res.get() else { return };
        let tail_slice = (layer / STREAM_TAIL_CELLS) as u32;
        let cell = layer % STREAM_TAIL_CELLS;
        let cx = (cell % STREAM_TAIL_GRID) as u32;
        let cy = (cell / STREAM_TAIL_GRID) as u32;
        let full_res = r.mat[0].width();
        let cell_base = full_res / STREAM_TAIL_GRID as u32; // 512 for 4K, 256 for 2K
        // Mip 3 of `set` has width == `cell_base`, mip 4 == `cell_base / 2`, ..., down to 4x4.
        let src_start = 3usize;
        for map in 0..3usize {
            let tex = &r.mat[map];
            let mips = &set.maps[map];
            for (dst_mip, src_mip) in (src_start..mips.len()).enumerate() {
                let w = (cell_base >> dst_mip).max(4);
                let data = &mips[src_mip];
                let row_bytes = w * 4; // BC7 / BC5: 16 bytes per 4x4 block -> 4 bytes per texel-width row of blocks
                let rows = w / 4;
                if data.len() < (row_bytes * rows) as usize {
                    continue;
                }
                q.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: dst_mip as u32,
                        origin: wgpu::Origin3d { x: cx * w, y: cy * w, z: tail_slice },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(rows) },
                    wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 },
                );
            }
        }
    }

    /// Where the words of [`crate::hex_skip`] lie in the layer table, in bytes.
    fn height_max_at() -> u64 {
        ((material_layers() + decal_layers()) * LAYER_VEC4 * 16) as u64
    }

    /// (`--hex-weight-skip`) The largest height of each scan in `most`, by material layer.
    pub fn write_height_max(&self, q: &wgpu::Queue, most: &[(u32, f32)]) {
        let Some(r) = self.res.get().filter(|_| crate::hex_skip::asked()) else { return };
        for &(layer, most) in most.iter().filter(|(l, _)| (*l as usize) < material_layers()) {
            let word = crate::hex_skip::short_of_one(most);
            q.write_buffer(&r.layers, Self::height_max_at() + 4 * u64::from(layer), bytemuck::bytes_of(&word));
        }
    }

    /// Every scan counts as the whole range again.
    pub fn clear_height_max(&self, q: &wgpu::Queue) {
        let Some(r) = self.res.get().filter(|_| crate::hex_skip::asked()) else { return };
        let zeros = vec![0u8; material_layers().div_ceil(4) * 16];
        q.write_buffer(&r.layers, Self::height_max_at(), &zeros);
    }

    /// Write both tables and switch the sets on (the caller rebinds group 0: `Renderer::cc0_finish`).
    pub fn finish(&self, q: &wgpu::Queue, mats: &[[f32; 4]], layers: &[[f32; 4]]) {
        let Some(r) = self.res.get() else { return };
        let offset = if r.vt.is_some() { vt::layout().bytes() } else { 0 };
        if offset + (mats.len() * 16) as u64 <= r.mats.size() {
            q.write_buffer(&r.mats, offset, bytemuck::cast_slice(mats));
        }
        if (layers.len() * 16) as u64 <= r.layers.size() {
            q.write_buffer(&r.layers, 0, bytemuck::cast_slice(layers));
        }
        self.on.store(true, Ordering::Relaxed);
        self.early_ground.store(0, Ordering::Relaxed);
    }

    /// Clear the slot headers (at attach: before any tile writes one).
    pub fn clear_headers(&self, q: &wgpu::Queue) {
        let Some(r) = self.res.get() else { return };
        let empty: Vec<[u32; 4]> = vec![empty_header(); SLOTS as usize];
        q.write_buffer(&r.grid, 0, bytemuck::cast_slice(&empty));
    }
}

/// Whether street tiles place decals (set when the decal buffers are attached with decals on).
pub static DECALS_WANTED: AtomicBool = AtomicBool::new(false);

/// Whether the grid buffer holds the street life's cells (`LIFE_GRID_VEC4`; set at attach).
pub static LIFE_CELLS: AtomicBool = AtomicBool::new(false);

/// The toroidal slot of a street tile.
pub fn slot_of(key: (i32, i32)) -> u32 {
    (key.0.rem_euclid(SLOT_SIDE) + SLOT_SIDE * key.1.rem_euclid(SLOT_SIDE)) as u32
}

/// Byte offsets in the grid buffer: a slot's header, its cells; in the decal buffer: its records.
pub fn header_offset(slot: u32) -> u64 {
    slot as u64 * 16
}
pub fn cells_offset(slot: u32) -> u64 {
    (SLOTS as u64 + slot as u64 * (CELLS * CELLS) as u64) * 16
}
pub fn decals_offset(slot: u32) -> u64 {
    slot as u64 * MAX_DECALS as u64 * 2 * 16
}
/// A slot's street-life cells (after the decal grid; `LIFE_CELLS`).
pub fn life_cells_offset(slot: u32) -> u64 {
    (GRID_VEC4 + slot as u64 * (CELLS * CELLS) as u64) * 16
}

/// Tile header flag bit 0: slot is populated; bit 1: slot holds at least one world decal (`DK_STATION_SCUFF..=DK_PLAZA_PATINA`).
pub const HEADER_WORLD_DECALS: u32 = 2;

/// A tile slot header: tile key, decal count, validity/content flags.
pub fn header(key: (i32, i32), count: u32) -> [u32; 4] {
    let flags = 1u32 | if crate::cc0_decals::has_world_decals_in_tile(key) { HEADER_WORLD_DECALS } else { 0 };
    [key.0 as u32, key.1 as u32, count, flags]
}

pub fn empty_header() -> [u32; 4] {
    [0x8000_0000, 0x8000_0000, 0, 0]
}

/// The upload writes of one cooked set: every mip of its three maps, whole.
pub fn set_writes(kind: ac::SetKind, layer: u32, set: &mut ac::CookedSet) -> Vec<crate::upload::Write> {
    let base = if kind == ac::SetKind::Material { 0u8 } else { 3u8 };
    let mut out = vec![];
    for (map, mips) in set.maps.iter_mut().enumerate() {
        // Smallest mips first: a layer's coarse levels land before its finest.
        // Each mip whole: the upload queue bands it in block rows through the
        // stager under the pump's byte and time budget (hitch2).
        for (mip, data) in std::mem::take(mips).into_iter().enumerate().rev() {
            out.push(crate::upload::Write { target: crate::upload::Target::Cc0Texture { array: base + map as u8, layer: layer as u16, mip: mip as u8 }, offset: 0, data: crate::upload::Data::Bytes(data) });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc_estimate_rounds_partial_blocks_and_layers() {
        assert_eq!(bc_level_bytes(1, 1), 16);
        assert_eq!(bc_level_bytes(5, 7), 64);
        assert_eq!(bc_array_mip_bytes(5, 7, 3, 2), 192);
        assert_eq!(array_bytes(4096, 1), 22_369_616);
    }

    #[test]
    fn regional_roof_laps_mark_only_the_membrane_kit_finish() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let lib = eo_assets::kit::KitLibrary::load().expect("kit specs");
        let mut mt = MaterialTable::new();
        mt.register_kit_palette(&lib);
        let km = vec![[0.5; 3]; mt.layers.len()];
        let infos = vec![LayerInfo { mean_rgb: [0.5; 3], mean_rough: 0.8, mean_ao: 0.9,
            mean_height: 0.5, size_m: [2.; 2] }; material_layers()];
        let (off, n_off) = with_shader_features(ShaderFeatures::NONE,
            || material_table(&mt, &km, &infos));
        let (on, n_on) = with_shader_features(ShaderFeatures {
            planet_roof_laps: true, ..ShaderFeatures::NONE
        }, || material_table(&mt, &km, &infos));
        assert_eq!(n_off, n_on);
        let id = mt.by_name("membrane-roof").expect("membrane") as usize;
        let deck = mt.by_name("deck-concrete").expect("concrete deck") as usize;
        assert!(off[id * MAT_VEC4][0] >= 0.);
        assert_eq!(off[id * MAT_VEC4 + 1][3] as u32 & MEMBRANE_ROOF_BIT, 0);
        assert_eq!(on[deck * MAT_VEC4 + 1][3] as u32 & MEMBRANE_ROOF_BIT, 0);
        assert_eq!(on[id * MAT_VEC4 + 1][3] as u32 & MEMBRANE_ROOF_BIT, MEMBRANE_ROOF_BIT);
        for (i, (old, new)) in off.iter().zip(&on).enumerate() {
            let mut expected = *old;
            if i == id * MAT_VEC4 + 1 {
                expected[3] = ((old[3] as u32) | MEMBRANE_ROOF_BIT) as f32;
            }
            assert_eq!(*new, expected, "material table row {i}");
        }
    }

    #[test]
    fn stone_trim_is_for_the_finishes_of_masonry_walls() {
        let lib = eo_assets::kit::KitLibrary::load().expect("kit specs");
        let mut mt = MaterialTable::new();
        mt.register_kit_palette(&lib);
        let km = vec![[0.5; 3]; mt.layers.len()];
        let infos = vec![LayerInfo { mean_rgb: [0.5; 3], mean_rough: 0.8, mean_ao: 0.9,
            mean_height: 0.5, size_m: [2.; 2] }; material_layers()];
        let (table, _) = material_table(&mt, &km, &infos);
        let marked = |name: &str| {
            let id = mt.by_name(name).unwrap_or_else(|| panic!("no finish {name}")) as usize;
            table[id * MAT_VEC4 + 1][3] as u32 & STONE_WALL_BIT != 0
        };
        for wall in ["brick-running-bond", "limestone-ashlar", "cast-stone", "concrete-precast"] {
            assert!(marked(wall), "{wall}");
        }
        for other in ["wood-siding", "painted-steel", "painted-white", "cast-stone-trim", "scanned-painted-plaster", "sectional-garage-door"] {
            assert!(!marked(other), "{other}");
        }
    }

    /// (`--trim-on-masonry`) The shader's own `trim_wears`, run on the processor over the real
    /// material table. The course, its joints and the stone foot are all `trim_sheet_apply_wall`,
    /// which every wall reaches only through it.
    #[test]
    fn wood_siding_takes_no_course_no_joint_and_no_stone_foot() {
        use crate::look::{self, ShaderFeatures};
        use crate::pbr_pipeline as p;
        use wgpu::naga::{self, BinaryOperator as Op, Expression, Literal, Statement, UnaryOperator};
        let built = |on: bool| {
            crate::trim_on_masonry::FORCED.with(|s| s.set(Some(on)));
            let f = ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE };
            let out = p::with_mask(p::BIT_AGE_MODEL | p::BIT_TRIM_SHEETS, || {
                look::with_shader_features(f, || {
                    let source = look::city_shader_source_class(look::CITY_GENERAL);
                    let lib = eo_assets::kit::KitLibrary::load().expect("kit specs");
                    let mut mt = MaterialTable::new();
                    mt.register_kit_palette(&lib);
                    let km = vec![[0.5; 3]; mt.layers.len()];
                    let infos = vec![LayerInfo { mean_rgb: [0.5; 3], mean_rough: 0.8, mean_ao: 0.9,
                        mean_height: 0.5, size_m: [2.; 2] }; material_layers()];
                    let (table, _) = material_table(&mt, &km, &infos);
                    (source, mt, table)
                })
            });
            crate::trim_on_masonry::FORCED.with(|s| s.set(None));
            out
        };
        assert!(!built(false).0.contains("trim_wears"), "without the switch the shader is as before");
        let (source, mt, table) = built(true);
        // both places that call the trim ask first: the scanned wall and the wall with no scan
        for guard in ["stone_trim = stone_trim && trim_wears(", "pbr_trim = pbr_trim && trim_wears("] {
            assert_eq!(source.matches(guard).count(), 1, "{guard}");
        }
        assert!(!source.contains("if (s.metal < 0.35) {\n            trim_sheet_apply_wall("));

        let module = naga::front::wgsl::parse_str(&source).expect("city shader");
        let (_, function) = module.functions.iter().find(|(_, f)| f.name.as_deref() == Some("trim_wears")).expect("trim_wears");
        let returned = function.body.iter().find_map(|s| match s { Statement::Return { value } => *value, _ => None }).expect("returns");
        fn literal(l: Literal) -> f64 {
            match l {
                Literal::U32(v) => v.into(),
                Literal::I32(v) => v.into(),
                Literal::F32(v) => v.into(),
                Literal::Bool(v) => u8::from(v).into(),
                other => panic!("literal {other:?}"),
            }
        }
        fn eval(m: &naga::Module, f: &naga::Function, h: naga::Handle<Expression>, args: &[f64; 5]) -> f64 {
            match f.expressions[h] {
                Expression::Literal(l) => literal(l),
                Expression::Constant(c) => match m.global_expressions[m.constants[c].init] {
                    Expression::Literal(l) => literal(l),
                    ref other => panic!("constant {other:?}"),
                },
                Expression::FunctionArgument(i) => args[i as usize],
                Expression::Unary { op: UnaryOperator::LogicalNot, expr } => u8::from(eval(m, f, expr, args) == 0.0).into(),
                Expression::Binary { op, left, right } => {
                    let (a, b) = (eval(m, f, left, args), eval(m, f, right, args));
                    match op {
                        Op::Equal => u8::from(a == b).into(),
                        Op::NotEqual => u8::from(a != b).into(),
                        Op::Greater => u8::from(a > b).into(),
                        // of two booleans or two words
                        Op::And => ((a as u64) & (b as u64)) as f64,
                        Op::InclusiveOr => ((a as u64) | (b as u64)) as f64,
                        other => panic!("operator {other:?}"),
                    }
                }
                ref other => panic!("expression {other:?}"),
            }
        }
        // a wall of this finish, `height` m high, on a kit building (kind 5) or another (4)
        let wears = |finish: &str, kind: u32, height: f64| {
            let id = mt.by_name(finish).unwrap_or_else(|| panic!("no finish {finish}")) as usize;
            let code = (table[id * MAT_VEC4 + 1][3] + 0.5) as u32;
            let layer = table[id * MAT_VEC4][0] as i32;
            let painted = u8::from(code & 15 == MODE_PAINTED);
            eval(&module, function, returned, &[kind.into(), code.into(), painted.into(), layer.into(), height]) != 0.0
        };
        for siding in ["wood-siding", "painted-clapboard", "cedar-shingle", "painted-shingle"] {
            for (kind, height) in [(5, 2.0), (5, 12.0), (4, 12.0), (0, 12.0)] {
                assert!(!wears(siding, kind, height), "{siding}, kind {kind}, {height} m");
            }
        }
        for masonry in ["brick-running-bond", "limestone-ashlar", "cast-stone", "concrete-precast"] {
            assert!(wears(masonry, 5, 3.7), "{masonry}");
            assert!(wears(masonry, 4, 3.7), "{masonry}");
            assert!(!wears(masonry, 5, 3.6), "{masonry}: a kit part lower than a course");
        }
        // a kit door or casing takes none; off the kit too while it is drawn from the painted stucco scan
        assert!(!wears("painted-white", 5, 12.0));
        assert!(!wears("painted-white", 4, 12.0));
    }

    #[test]
    fn regional_roof_laps_shader_specialization_and_metric_gpu() {
        use crate::look::{self, ShaderFeatures, with_shader_features};
        let features = ShaderFeatures { planet_roof_laps: true, ..ShaderFeatures::NONE };
        for f in [ShaderFeatures::NONE, features] {
            with_shader_features(f, || {
                let source = look::city_shader_source();
                assert_eq!(source.contains("fn cc0_planet_roof_lap("), f.planet_roof_laps);
                wgpu::naga::front::wgsl::parse_str(&source)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            });
        }
        let source = with_shader_features(features, || look::sf_select(crate::wgsl!("cc0.wgsl")));
        let helper = source.split_once("fn cc0_planet_roof_allowed(").unwrap().1;
        let helper = helper.split_once("// A material with a scan").unwrap().0;
        let source = format!("const CC0_MEMBRANE_ROOF_BIT: u32 = {MEMBRANE_ROOF_BIT}u;\nfn cc0_planet_roof_allowed({helper}") + r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(1)
fn check() {
    let bits = CC0_MEMBRANE_ROOF_BIT;
    out[0] = vec4f(
        select(0., 1., cc0_planet_roof_allowed(5u, 0u, 0xffffffffu, bits, true, 1.)),
        select(0., 1., cc0_planet_roof_allowed(5u, 0u, 0u, bits, true, 1.)),
        select(0., 1., cc0_planet_roof_allowed(5u, 0u, 0xffffffffu, 0u, true, 1.)),
        select(0., 1., cc0_planet_roof_allowed(5u, 0u, 0xffffffffu, bits, false, 1.)));
    let wx = vec3f(0.02, 0., 0.);
    let wy = vec3f(0., 0., 0.02);
    let dx = vec2f(0.02, 0.);
    let dy = vec2f(0., 0.02);
    out[1] = vec4f(
        select(0., 1., cc0_planet_roof_metric(vec2f(12.), dx, dy, wx, wy)),
        select(0., 1., cc0_planet_roof_metric(vec2f(12.), dx * 2., dy, wx, wy)),
        select(0., 1., cc0_planet_roof_metric(vec2f(12.), vec2f(0.), dy, wx, wy)),
        select(0., 1., cc0_planet_roof_metric(vec2f(12.), vec2f(0., 0.02), vec2f(-0.02, 0.), wx, wy)));
    out[2] = cc0_planet_roof_lap(vec2f(0.01, 3.), dx, dy, 0.);
    out[3] = cc0_planet_roof_lap(vec2f(-0.01, 3.), dx, dy, 0.);
    out[4] = cc0_planet_roof_lap(vec2f(0.01, 3.), dx * 50., dy * 50., 0.);
    out[5] = cc0_planet_roof_lap(vec2f(0.525, 0.01), dx, dy, 0.);
    out[6] = cc0_planet_roof_lap(vec2f(1.575, 0.01), dx, dy, 0.);
    out[7] = cc0_planet_roof_lap(vec2f(3.4, 5.6), dx, dy, 0.);
    out[8] = vec4f(
        select(0., 1., cc0_planet_roof_allowed(5u, 0u, 0xffffffffu, bits, true, 0.8)),
        select(0., 1., cc0_planet_roof_allowed(4u, 0u, 0xffffffffu, bits, true, 1.)),
        select(0., 1., cc0_planet_roof_metric(vec2f(12.), dx, dx, wx, wy)),
        select(0., 1., cc0_planet_roof_metric(vec2f(1e7), dx, dy, wx, wy)));
}
"#;
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP regional roof lap GPU: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("regional-roof-laps"), source: wgpu::ShaderSource::Wgsl(source.into())
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check"),
            compilation_options: Default::default(), cache: None,
        });
        let size = 9 * 16;
        let output = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }]
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        assert_eq!(got[0], [1., 0., 0., 0.]);
        assert_eq!(got[1], [1., 0., 0., 1.]);
        assert!(got[2][0] > 0.99 && got[2][2] > 0.99);
        assert!(got[3][0] > 0.99 && got[3][2] < -0.99);
        assert_eq!(got[4], [0.; 4]);
        assert!(got[5][1] > 0.99 && got[5][3] > 0.99);
        assert_eq!(got[6], [0.; 4]);
        assert_eq!(got[7], [0.; 4]);
        assert_eq!(got[8], [0.; 4]);
    }

    #[test]
    fn material_layer_status_reports_guaranteed_source_resolution() {
        let missing = LayerStatus::default();
        assert!(!missing.ready());
        assert_eq!(missing.json()["source"], "unavailable");
        assert!(missing.json()["resolution"].is_null());

        let full = LayerStatus::full(4096);
        let tail = LayerStatus::stream_tail(4096);
        assert!(full.ready() && tail.ready());
        assert_eq!(full.json()["resolution"], 4096);
        assert_eq!(tail.json()["resolution"], 512);
        assert_eq!(LayerStatus::stream_tail(2048).resolution, Some(256));

        let pack = eo_assets::virtual_texture::unavailable_scan(&ac::MATERIAL_SETS[0]);
        let neutral = LayerStatus::virtual_pack(&pack);
        assert_eq!(neutral.source, LayerSource::Neutral);
        assert!(!neutral.ready());
        assert!(neutral.resolution.is_none());
    }

    #[test]
    fn scoring_pitch_reads_the_standards_table() {
        // caMetric('sidewalk-scoring-grid-sf'): 3 ft.
        assert!((scoring_pitch_m() - 0.914).abs() < 1e-3, "{}", scoring_pitch_m());
    }

    #[test]
    fn texture_stream_residency_bounds_pool_and_evicts_lower_priority() {
        let mut r = StreamResidency::new(59, 1, 4);
        assert_eq!(r.resident_4k_count(), 0);
        assert!(r.layer_w(0) < 0.0, "unpromoted layer must sample tail slice");
        // Fill 4 slots with low-priority layers (priority 40).
        for l in 0..4 {
            let slot = r.request(l, 40).expect("free slot");
            assert!((1..=4).contains(&slot));
            assert!(r.layer_w(l) >= 1.0);
        }
        assert_eq!(r.resident_4k_count(), 4);
        // Another low-priority layer cannot evict equal-priority resident slots.
        assert_eq!(r.request(10, 40), None);
        // High-priority road layer (100) evicts the lowest-priority slot cleanly
        // (layer 3 has base priority 40 vs layers 0..=2 with 80..=90).
        let evicted_slot = r.request(17, 100).expect("high priority evicts lowest-priority slot");
        assert_eq!(evicted_slot, 4);
        assert!(r.layer_w(3) < 0.0, "evicted layer falls back seamlessly to tail slice");
        assert_eq!(r.layer_w(17), 4.0);
    }

    /// The city shader with the CC0 code appended parses and validates (naga,
    /// on the CPU: a WGSL error would otherwise surface only when a renderer
    /// is made on a GPU).
    #[test]
    fn city_shader_with_cc0_parses_and_validates() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        use wgpu::naga;
        for (gfd, gp, wd, sp) in [(true, true, true, false), (false, true, true, true), (true, false, false, false)] {
            crate::cc0_decals::set_garage_floor_decals(gfd);
            crate::cc0_decals::set_world_decals_enabled(wd);
            set_garage_patina(gp);
            set_skirt_panels(sp);
            let src = crate::look::city_shader_source();
            assert!(src.contains(&format!("const CC0_GARAGE_FLOOR_DECALS: bool = {gfd};")));
            assert!(src.contains(&format!("const CC0_GARAGE_PATINA: bool = {gp};")));
            assert!(src.contains(&format!("const CC0_WORLD_DECALS: bool = {wd};")));
            assert!(src.contains(&format!("const CC0_SKIRT_PANELS: bool = {sp};")));
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("city shader (gfd={gfd}, gp={gp}, wd={wd}, sp={sp}): {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("city shader (gfd={gfd}, gp={gp}, wd={wd}, sp={sp}): {}", e.emit_to_string(&src)));
        }
        crate::cc0_decals::set_garage_floor_decals(true);
        crate::cc0_decals::set_world_decals_enabled(true);
        set_garage_patina(true);
        set_skirt_panels(false);
    }

    /// The set A switches: off in plain runs unless its own `--<name>` comes last; the play look
    /// (`--play`, `--play-look`) draws `SET_A_PLAY_LOOK`'s unless their `--no-` form comes last;
    /// the flag list is the uses' and the rock scans' (eo-landmarks reads `--rock-variety`).
    #[test]
    fn set_a_switches_are_off_unless_asked() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(set_a_from_args(&a(&["eo-app"])), 0);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--sf-street-profiles"])), SET_A_ASPHALT_CRACKS);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--sf-street-profiles", "--no-asphalt-cracks"])), 0);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--sf-street-profiles", "--no-sf-street-profiles"])), 0);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--quality", "hyper", "--street-pbr"])), 0);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--play"])), SET_A_PLAY_LOOK);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--play-look", "--quality", "hyper", "--street-pbr"])), SET_A_PLAY_LOOK);
        assert_eq!(set_a_from_args(&a(&["eo-app", "--play-look", "--no-leaf-litter", "--no-asphalt-cracks"])), 0);
        assert_eq!(SET_A_PLAY_LOOK, SET_A_LEAF_LITTER | SET_A_ASPHALT_CRACKS);
        assert_eq!(set_a_from_args(&a(&["x", "--roof-bitumen"])), SET_A_ROOF_BITUMEN);
        assert_eq!(set_a_from_args(&a(&["x", "--roof-bitumen", "--no-roof-bitumen"])), 0);
        assert_eq!(set_a_from_args(&a(&["x", "--no-leaf-litter", "--leaf-litter", "--trail-ground"])), SET_A_LEAF_LITTER | SET_A_TRAIL_GROUND);
        assert_eq!(set_a_from_args(&a(&["x", "--rock-variety"])), 0, "the rock scans are eo-landmarks'");
        let mut want: Vec<String> = SET_A_SWITCHES.iter().flat_map(|(n, _)| [format!("--{n}"), format!("--no-{n}")]).collect();
        want.extend(["--rock-variety".to_string(), "--no-rock-variety".to_string()]);
        assert_eq!(SET_A_FLAGS.to_vec(), want);
        let all = SET_A_SWITCHES.iter().fold(0, |m, (_, b)| m | b);
        assert_eq!(set_a_from_args(&SET_A_FLAGS.iter().step_by(2).map(|s| s.to_string()).collect::<Vec<_>>()), all);
        assert!(SET_A_SWITCHES.iter().all(|(_, b)| SET_A_SETS.iter().filter(|(uses, _)| uses & b != 0).count() == 1));
        assert_eq!(SET_A_SETS.iter().fold(0, |m, (uses, _)| m | uses), all);
    }

    #[test]
    fn chinatown_materials_use_registered_scans() {
        let mut set = eo_landmarks::LandmarkSet::default();
        eo_landmarks::dragon_gate::add(&mut set, &|_, _| 0.0);
        for s in set.structures {
            let class = match &s.kit {
                Some(name) => kit_class(name),
                None => structure_class(&format!("structure:{}", s.name)),
            }.expect("gate finish");
            assert!(layer_of(class.a).is_some(), "{}: {}", s.name, class.a);
        }
    }

    #[test]
    fn every_class_names_a_set() {
        for name in [
            "painted-clapboard",
            "wood-siding",
            "painted-stucco",
            "painted-white",
            "brick-running-bond",
            "concrete-precast",
            "asphalt-roof",
            "painted-steel",
            "painted-steel-light",
            "painted-steel-mid",
            "anodized-aluminium",
            "perforated-metal",
        ] {
            let c = kit_class(name).unwrap();
            assert!(layer_of(c.a).is_some(), "{name}: {}", c.a);
            assert!(c.b.is_none_or(|b| layer_of(b).is_some()));
        }
        assert_eq!(kit_class("painted-steel").unwrap().a, "blue_metal_plate");
        assert_eq!(kit_class("painted-steel-light").unwrap().mode, MODE_PAINTED);
        assert_eq!(kit_class("painted-steel-mid").unwrap().a, "blue_metal_plate");
        assert_eq!(kit_class("anodized-aluminium").unwrap().a, "blue_metal_plate");
        assert_eq!(kit_class("painted-white").unwrap().a, "white_stucco");
        let isp = kit_class("interior-smooth-plaster").expect("interior-smooth-plaster class");
        assert_eq!(isp.a, "white_stucco");
        assert_eq!(isp.mode, MODE_PAINTED);
        assert!(isp.normal <= 0.04 && isp.grime <= 0.02 && isp.contrast <= 0.04 && isp.pom_m == 0.0);
        assert_eq!(kit_class("perforated-metal").unwrap().a, "box_profile_metal_sheet");
        assert!(wgsl_constants(0.914).contains("CC0_L_WOODSIDING009"));
        assert!(wgsl_constants(0.914).contains("CC0_L_BLUE_METAL_PLATE"));
        assert!(wgsl_constants(0.914).contains("const GG2_SAND: bool"));
        assert_eq!(slot_of((-1, -1)), 63);
        assert_eq!(slot_of((8, 0)), 0);
    }

    #[test]
    fn city_hall_dressed_granite_is_opt_in_and_shared() {
        let key = "landmark:city-hall:stone";
        let granite = Some(DRESSED_GRANITE);
        assert_eq!(architectural_stone(key, None).a, "white_sandstone_blocks_02");
        assert_eq!(architectural_stone("structure:wall:stone", granite).a, "white_sandstone_blocks_02");
        let stone = architectural_stone(key, granite);
        assert_eq!((stone.a, stone.mode), ("Granite001B", MODE_DETAIL));
        let alone: Vec<_> = station_scans(0, false, granite).map(|s| s.id).collect();
        assert_eq!(alone, [stone.a]);
        for set_a in [0, SET_A_STUCCO_WEAR] {
            let shared: Vec<_> = station_scans(set_a, true, granite).map(|s| s.id).collect();
            assert_eq!(shared, station_scans(set_a, true, None).map(|s| s.id).collect::<Vec<_>>());
            assert_eq!(shared.iter().filter(|&&id| id == stone.a).count(), 1);
        }
        let fallback = Some("granite_wall");
        assert_eq!(station_scans(0, false, fallback).count(), 0);
        let fallback_stone = architectural_stone(key, fallback);
        assert_eq!(fallback_stone.a, "granite_wall");
        assert!(ac::MATERIAL_SETS.iter().any(|d| d.id == fallback_stone.a));
        let scan = ac::Cc0Manifest::get().asset(stone.a).unwrap();
        for role in ["albedo", "normal", "height", "roughness"] {
            assert!(ac::is_4k_resolution(&scan.file(role).expect(role).resolution));
        }
    }

    #[test]
    fn structure_class_routes_bridges_landmarks_parks_and_excludes_glass_and_far() {
        use crate::landmarks::{F_LANDMARK, surface_flags};

        let check = |key: &str, flags: u32, want_set: &str, want_mode: u32| {
            let c = structure_class_for(key, flags).unwrap_or_else(|| panic!("{key} (flags={flags:#x}) should map"));
            assert_eq!(c.a, want_set, "{key}");
            assert_eq!(c.mode, want_mode, "{key}");
            assert!(layer_of(c.a).is_some(), "{key}: layer_of({}) missing", c.a);
        };

        // Golden Gate Bridge & Bay Bridge West Span
        check("landmark:golden-gate-bridge:orange", F_LANDMARK | surface_flags(SURFACE_PAINTED_STEEL), "blue_metal_plate", MODE_PAINTED);
        check("landmark:golden-gate-bridge:concrete", F_LANDMARK | surface_flags(SURFACE_CONCRETE), "wood_textured_concrete", MODE_DETAIL);
        check("landmark:bay-bridge-west:steel", F_LANDMARK | surface_flags(SURFACE_PAINTED_STEEL), "blue_metal_plate", MODE_PAINTED);
        check("landmark:bay-bridge-west:concrete", F_LANDMARK | surface_flags(SURFACE_CONCRETE), "wood_textured_concrete", MODE_DETAIL);

        // Bay Bridge East Span & road-bridge steel (`structures.rs`)
        check(crate::structures::BRIDGE_STEEL_MATERIAL_NAME, 0, "blue_metal_plate", MODE_PAINTED);
        check(crate::structures::BRIDGE_STEEL_MATERIAL_NAME, crate::structures::bridge_steel_material().flags, "blue_metal_plate", MODE_PAINTED);

        // Landmarks, towers & civic structures
        check("landmark:sutro-tower:steel", F_LANDMARK | surface_flags(SURFACE_PAINTED_STEEL), "blue_metal_plate", MODE_PAINTED);
        check("landmark:coit-tower:concrete", F_LANDMARK | surface_flags(SURFACE_CONCRETE), "wood_textured_concrete", MODE_DETAIL);
        check("landmark:transamerica-pyramid:precast", F_LANDMARK | surface_flags(SURFACE_PRECAST), "concrete_wall_008", MODE_DETAIL);
        check("landmark:transamerica-pyramid:metal", F_LANDMARK, "blue_metal_plate", MODE_PAINTED);
        check("landmark:pavilion:metallic", F_LANDMARK, "blue_metal_plate", MODE_PAINTED);
        check("landmark:city-hall:stone", F_LANDMARK, "white_sandstone_blocks_02", MODE_DETAIL);
        check("landmark:city-hall:dome", F_LANDMARK | surface_flags(SURFACE_GILDED_CLADDING), "blue_metal_plate", MODE_PAINTED);

        // Parks, plazas, seawalls & shared tag conventions
        check("structure:ggp:park", 0, "Grass004", MODE_DETAIL);
        check("structure:ggp:grass", 0, "Grass004", MODE_DETAIL);
        check("structure:palace-of-fine-arts:granite", 0, "granite_wall", MODE_DETAIL);
        check("structure:palace-of-fine-arts:grass", 0, "Grass004", MODE_DETAIL);
        check("structure:palace-of-fine-arts:wood", 0, "WoodSiding009", MODE_DETAIL);
        check("structure:ocean-beach-seawall:planting", 0, "park_dirt", MODE_DETAIL);
        check("structure:ocean-beach-seawall:concrete", 0, "wood_textured_concrete", MODE_DETAIL);
        check("structure:civic:plaza", 0, "patterned_concrete_pavers", MODE_PLAZA);
        check("structure:fillmore-geary:bridge-pavers:plaza", 0, "patterned_concrete_pavers", MODE_DETAIL);
        check("structure:fillmore-geary:geary-shoulder:asphalt", 0, "clean_asphalt", MODE_DETAIL);
        check("structure:fillmore-geary:median-concrete:concrete", 0, "wood_textured_concrete", MODE_DETAIL);
        check("structure:fillmore-geary:webster-courtyard:grass", 0, "Grass004", MODE_DETAIL);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:geary-shoulder:asphalt"), -1.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:webster-courtyard:grass"), -1.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:median-concrete:concrete"), -14.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:tactile-yellow:precast"), -14.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:planter-soil:planting"), -15.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:courtyard-brick:brick"), -16.0);
        assert_eq!(structure_optic_tag("structure:fillmore-geary:bridge-concrete:precast"), -17.0);
        assert_eq!(structure_optic_tag("structure:ocean-beach-seawall:planting"), -15.0);
        assert_eq!(structure_optic_tag("structure:wall:brick"), -16.0);
        check("structure:wall:brick", 0, "red_bricks_04", MODE_DETAIL);
        check("structure:wall:stucco", 0, "white_stucco", MODE_PAINTED);
        check("structure:wall:granite", 0, "granite_wall", MODE_DETAIL);
        check("structure:wall:wood", 0, "WoodSiding009", MODE_DETAIL);
        check("structure:road:asphalt", 0, "clean_asphalt", MODE_DETAIL);

        // Exclusions: glass, blend, far stand-ins, skirts, cables, authored procedural window towers, foliage
        for (key, flags) in [
            ("landmark:golden-gate-bridge:far", F_LANDMARK | surface_flags(SURFACE_FLOODLIT_FAR)),
            ("landmark:golden-gate-bridge:skirt", F_LANDMARK),
            ("landmark:golden-gate-bridge:cables", F_LANDMARK | surface_flags(SURFACE_PAINTED_STEEL)),
            ("landmark:transamerica-pyramid:glass", F_LANDMARK),
            ("landmark:salesforce-tower:glass", F_LANDMARK | surface_flags(SURFACE_FIN_CURTAIN)),
            ("landmark:salesforce-tower:hull", F_LANDMARK | surface_flags(SURFACE_AUTHORED)),
            ("landmark:city-hall:windows", F_LANDMARK),
            ("landmark:golden-gate-bridge:orange", F_GLASS),
            ("landmark:golden-gate-bridge:orange", F_BLEND),
            ("landmark:grove-pioneer-park:crowns", F_LANDMARK),
            ("landmark:quay-guard:rails-far", F_LANDMARK),
            ("structure:ferry-gate-shed-glass-123", 0),
        ] {
            assert!(structure_class_for(key, flags).is_none(), "{key} (flags={flags:#x}) must be excluded");
        }
    }

    #[test]
    fn the_tide_heights_are_drawn_at_the_height_scale() {
        // MHW 0.643 m and MHHW 0.829 m over mean sea level, x 1.25 drawn
        let w = shore_ground_wgsl(true, 1.25);
        assert!((MHW_OVER_MSL_M - 0.643).abs() < 1e-9 && (MHHW_OVER_MSL_M - 0.829).abs() < 1e-9);
        assert!(w.contains("GG2_SAND_MHW_M: f32 = 0.80"), "{w}");
        assert!(w.contains("GG2_SAND_MHHW_M: f32 = 1.03"), "{w}");
        assert!(w.contains("GG2_WET_SAND_RATIO: f32 = 0.5000"));
        assert!(shore_ground_wgsl(false, 1.25).contains("GG2_SAND: bool = false"));
        // the bands read the carpet's foreshore (1:55): the high water 44 m drawn from the shoreline
        assert!(w.contains("GG2_FORESHORE_SLOPE: f32 = 0.018182"), "{w}");
        assert!((MHW_OVER_MSL_M * 1.25 / eo_water::field::BEACH_FORESHORE_SLOPE - 44.2).abs() < 0.1);
        // the ashlar's courses at the height scale, its blocks at the plan
        let a = ashlar_wgsl(true, 1.25, 1.25);
        assert!(a.contains("GG2_ASHLAR_COURSE_M: f32 = 0.7625"), "{a}");
        assert!(a.contains("vec2<f32>(1.5250, 2.2875)"), "{a}");
    }

    #[test]
    fn dolores_structure_classes_and_optic_tags_resolve() {
        assert!(structure_class("structure:dolores-park:walkways").is_none());
        assert!(structure_class("structure:dolores-park:brushed-concrete").is_none());
        for (key, want_set) in [
            ("structure:dolores-park:promenade-concrete", "white_stucco"),
            ("structure:dolores-park:promenade-wood", "Planks010"),
            ("structure:dolores-park:play-pads", "gravel_floor_03"),
            ("structure:dolores-park:courts", "clean_asphalt"),
            ("structure:dolores-landmarks:mosaic", "rectangular_facade_tiles"),
        ] {
            let c = structure_class(key).unwrap_or_else(|| panic!("missing class for {key}"));
            assert_eq!(c.a, want_set, "{key}");
            assert!(layer_of(c.a).is_some(), "{key}: {}", c.a);
        }
        crate::look::with_dolores_optics(true, || {
            assert_eq!(structure_optic_tag("structure:dolores-landmarks:glass"), -2.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:glass"), -2.0);
            assert_eq!(structure_optic_tag("structure:dolores-landmarks:mosaic"), -3.0);
            assert_eq!(structure_optic_tag("structure:dolores-landmarks:copper-dome"), -4.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:red-steel"), -5.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:dark-metal"), -6.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:chrome"), -7.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:walkways"), -8.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:lamp-globes"), -9.0);
        });
        crate::look::with_dolores_optics(false, || {
            assert_eq!(structure_optic_tag("structure:dolores-landmarks:glass"), -1.0);
            assert_eq!(structure_optic_tag("structure:dolores-park:walkways"), -1.0);
        });
    }

    #[test]
    fn garage_floor_switch_restores_old_deck_concrete() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let lib = eo_assets::kit::KitLibrary::load().expect("kit specs");
        let mut mt = MaterialTable::new();
        mt.register_kit_palette(&lib);
        let idx = mt.by_name("deck-concrete").expect("deck-concrete") as usize;
        let new_lin = eo_assets::kit::hex_to_linear("#9a968f").unwrap().map(|v| v as f32);
        let old_lin = eo_assets::kit::hex_to_linear("#8f8b84").unwrap().map(|v| v as f32);
        let kit_means = vec![new_lin; mt.layers.len()];
        let infos: Vec<LayerInfo> = (0..material_layers())
            .map(|i| LayerInfo { mean_rgb: [0.22 + 0.005 * i as f32, 0.21 + 0.005 * i as f32, 0.20 + 0.005 * i as f32], mean_rough: 0.8, mean_ao: 0.9, mean_height: 0.5, size_m: [2.0, 2.0] })
            .collect();

        set_garage_floor(true);
        let on_c = kit_class("deck-concrete").unwrap();
        assert_eq!((on_c.a, on_c.mode, on_c.grime, on_c.contrast), ("dirty_concrete", MODE_PAINTED, 0.40, 0.44));
        let (on_t, _) = material_table(&mt, &kit_means, &infos);
        let on_l = on_t[idx * MAT_VEC4][0] as u32;
        assert_eq!(on_l, layer_of("dirty_concrete").unwrap());
        let on_luma = infos[on_l as usize].luma();
        for k in 0..3 {
            assert!((on_t[idx * MAT_VEC4 + 1][k] * on_luma - new_lin[k]).abs() < 1e-4, "on channel {k}");
        }

        set_garage_floor(false);
        let off_c = kit_class("deck-concrete").unwrap();
        assert_eq!((off_c.a, off_c.mode, off_c.grime, off_c.contrast), ("concrete_floor_worn_001", MODE_NATURAL, 0.38, 0.9));
        let (off_t, _) = material_table(&mt, &kit_means, &infos);
        set_garage_floor(true);
        let off_l = off_t[idx * MAT_VEC4][0] as u32;
        assert_eq!(off_l, layer_of("concrete_floor_worn_001").unwrap());
        assert_eq!((off_t[idx * MAT_VEC4 + 1][3] as u32) & 15, MODE_NATURAL);
        for k in 0..3 {
            let delivered = off_t[idx * MAT_VEC4 + 1][k] * infos[off_l as usize].mean_rgb[k];
            assert!((delivered - old_lin[k]).abs() < 1e-4, "off channel {k}: {delivered} vs {}", old_lin[k]);
        }
    }

    #[test]
    fn station_sets_are_4k_verified_and_opt_in() {
        let man = ac::Cc0Manifest::get();
        for def in STATION_SETS {
            assert_eq!(def.kind, ac::SetKind::Material, "{}", def.id);
            let a = man.asset(def.id).unwrap_or_else(|| panic!("{} not in cc0-manifest.json", def.id));
            assert_eq!(a.licence, "CC0-1.0", "{}", a.id);
            assert!(a.file("albedo").is_some() && a.file("normal").is_some(), "{}", a.id);
            for f in &a.files {
                assert_eq!(f.sha256.len(), 64, "{} {}", a.id, f.path);
                assert!(f.bytes > 0, "{} {}", a.id, f.path);
                assert!(ac::is_4k_resolution(&f.resolution), "{} {} is {}, must be >= 4K", a.id, f.path, f.resolution);
            }
        }
        assert!(man.asset("Metal009").unwrap().file("metalness").is_some(), "Metal009 carries a metalness map");
        assert!(man.asset("TactilePaving003").unwrap().file("roughness").is_some(), "TactilePaving003 carries roughness");
        assert!(man.asset("Concrete042A").unwrap().file("ao").is_some(), "Concrete042A carries AO");

        assert!(!station_sets_on(), "STATION_SETS stays off by default");
        let base_layers = material_layers_for(0, false);
        assert!(layer_of_for("Marble012", 0, false).is_none());
        assert!(layer_of_for("Metal009", 0, false).is_none());
        assert!(layer_of_for("TactilePaving003", 0, false).is_none());
        assert!(layer_of_for("Concrete042A", 0, false).is_none());

        let on_layers = material_layers_for(0, true);
        assert_eq!(on_layers, base_layers + STATION_SETS.len());
        let marble = layer_of_for("Marble012", 0, true).expect("Marble012 layer");
        let plaster = layer_of_for("plastered_wall_02", 0, true).expect("plastered_wall_02 layer");
        let steel = layer_of_for("Metal009", 0, true).expect("Metal009 layer");
        let tactile = layer_of_for("TactilePaving003", 0, true).expect("TactilePaving003 layer");
        let concrete = layer_of_for("Concrete042A", 0, true).expect("Concrete042A layer");
        let grate = layer_of_for("painted_metal_shutter", 0, true).expect("painted_metal_shutter layer");
        for l in [marble, plaster, steel, tactile, concrete, grate] {
            assert!(l < on_layers as u32);
        }
        let station_layers = [marble, plaster, steel, tactile, concrete];
        for (i, a) in station_layers.iter().enumerate() {
            for b in &station_layers[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // Deduplication when set A already loads plastered_wall_02
        assert_eq!(material_layers_for(SET_A_STUCCO_WEAR, true), on_layers);
        assert!(layer_of_for("plastered_wall_02", SET_A_STUCCO_WEAR, true).is_some());
        assert!(layer_of_for("Metal009", SET_A_STUCCO_WEAR, true).is_some());
        assert!(layer_of_for("TactilePaving003", SET_A_STUCCO_WEAR, true).is_some());
        assert!(layer_of_for("Concrete042A", SET_A_STUCCO_WEAR, true).is_some());

        assert!(layer_of_for("Grate002", 0, true).is_none(), "Grate002 is a 1K street decal, not a 4K material layer");
        assert!(decal_layer_of("Grate002").is_some());
    }

    #[test]
    fn gas_station_4k_sets_are_strictly_opt_in() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_gas_station_sets(false);
        assert!(kit_class("wet-concrete").is_none());
        assert!(kit_class("wet-wash-tile").is_none());
        assert!(kit_class("enamel-metal").is_none());
        assert!(kit_class("brushed-stainless").is_none());
        assert!(layer_of("Metal029").is_none());

        set_gas_station_sets(true);
        for (name, want_set) in [
            ("enamel-metal", "Metal029"),
            ("brushed-stainless", "Metal049A"),
            ("diamond-plate", "DiamondPlate008C"),
            ("molded-rubber", "Rubber004"),
            ("wash-cloth", "Fabric030"),
            ("forecourt-asphalt", "worn_asphalt"),
            ("solar-panel", "SolarPanel001"),
            ("wet-concrete", "concrete_floor_worn_001"),
            ("wet-wash-tile", "rectangular_facade_tiles"),
        ] {
            let c = kit_class(name).unwrap_or_else(|| panic!("missing gas-station kit_class for {name}"));
            assert_eq!(c.a, want_set, "{name}");
            assert!(layer_of(c.a).is_some(), "{name}: layer {} missing", c.a);
        }
        set_gas_station_sets(false);
    }

    #[test]
    fn uv4k_materials_are_opt_in_and_map_cleanly() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_gas_station_sets(false);
        set_uv4k_materials(vec![]);
        let base_layers = material_layers();
        assert!(uv4k_layer_of("gas-station-uv/gas-uv-props-litter").is_none());

        set_gas_station_sets(true);
        set_uv4k_materials(vec![
            "gas-station-uv/gas-uv-props-litter".into(),
            "gas-station-uv/gas-uv-props-service".into(),
        ]);
        assert_eq!(material_layers(), base_layers + GAS_STATION_SETS.len() + 2);
        let l0 = uv4k_layer_of("gas-station-uv/gas-uv-props-litter").expect("l0");
        let l1 = uv4k_layer_of("gas-station-uv/gas-uv-props-service").expect("l1");
        assert_eq!(l1, l0 + 1);

        let mut mt = MaterialTable::new();
        let mut g = crate::authored::GpuMaterial::vertex_colour();
        g.flags = F_UV0_MAPS;
        g.layer = 0;
        let idx = mt.named("gas-station-uv/gas-uv-props-litter", g) as usize;
        let infos = vec![LayerInfo::default(); material_layers()];
        let (table, mapped) = material_table(&mt, &[], &infos);
        assert_eq!(mapped, 1);
        assert_eq!(table[idx * MAT_VEC4], [l0 as f32, 0.0, 0.0, 1.0]);

        set_uv4k_materials(vec![]);
        set_gas_station_sets(false);
        assert_eq!(material_layers(), base_layers);
    }

    #[test]
    fn fillmore_geary_uv4k_layer_constants_default_sentinel_and_resolve_cleanly() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_gas_station_sets(false);
        set_uv4k_materials(vec![]);
        let base_layers = material_layers();
        let off = wgsl_constants(0.914);
        for name in [
            "CC0_L_GEARY_CONCRETE",
            "CC0_L_GEARY_ASPHALT",
            "CC0_L_FILLMORE_GLASS",
            "CC0_L_AGED_SIGN_DETAIL",
            "CC0_L_BRIDGE_DECK",
            "CC0_L_SF_SIDEWALK",
            "CC0_L_ADA_DOME",
            "CC0_L_PARKING_ASPHALT",
        ] {
            assert!(off.contains(&format!("const {name}: u32 = 0xFFFFFFFFu;")), "{name} must default to 0xFFFFFFFFu");
        }

        // Register gas-station key + Fillmore/Geary keys via `append_uv4k_materials` (deduplicated).
        set_uv4k_materials(vec!["gas-station-uv/gas-uv-props-litter".into()]);
        append_uv4k_materials(FILLMORE_GEARY_UV4K_KEYS.iter().map(|s| (*s).to_string()));
        append_uv4k_materials(vec![UV4K_GEARY_CONCRETE.to_string()]);
        assert_eq!(material_layers(), base_layers + 1 + FILLMORE_GEARY_UV4K_KEYS.len());

        let on = wgsl_constants(0.914);
        for (const_name, key) in [
            ("CC0_L_GEARY_CONCRETE", UV4K_GEARY_CONCRETE),
            ("CC0_L_GEARY_ASPHALT", UV4K_GEARY_ASPHALT),
            ("CC0_L_FILLMORE_GLASS", UV4K_FILLMORE_GLASS),
            ("CC0_L_AGED_SIGN_DETAIL", UV4K_AGED_SIGN_DETAIL),
            ("CC0_L_BRIDGE_DECK", UV4K_BRIDGE_DECK),
            ("CC0_L_SF_SIDEWALK", UV4K_SF_SIDEWALK),
            ("CC0_L_ADA_DOME", UV4K_ADA_DOME),
            ("CC0_L_PARKING_ASPHALT", UV4K_PARKING_ASPHALT),
        ] {
            let l = uv4k_layer_of(key).expect(key);
            assert!((l as usize) < material_layers());
            assert!(on.contains(&format!("const {const_name}: u32 = {l}u;")), "{const_name} -> {l}u");
        }

        set_uv4k_materials(vec![]);
        assert_eq!(material_layers(), base_layers);
    }

    /// (`--kit-scan-gaps`) off: signal-red draws its kit bake; on: painted-white's class.
    #[test]
    fn kit_scan_gaps_is_opt_in() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_kit_scan_gaps(false);
        assert!(kit_class("signal-red").is_none());
        set_kit_scan_gaps(true);
        let (a, b) = (kit_class("signal-red").unwrap(), kit_class("painted-white").unwrap());
        assert_eq!((a.a, a.mode, a.normal, a.contrast), (b.a, b.mode, b.normal, b.contrast));
        set_kit_scan_gaps(false);
    }

    /// (SU2 audit) Every registered material lands in exactly one bucket, read from the table.
    #[test]
    fn coverage_sorts_every_material_once() {
        let mut mt = MaterialTable::new();
        let base = mt.gpu.len(); // the table's own built-in rows
        let mut kit = crate::authored::GpuMaterial::vertex_colour();
        kit.flags = F_TEXTURED;
        kit.layer = 0;
        mt.named("awning-canvas@x", kit);
        mt.named("brick-running-bond@y", kit);
        let mut glass = kit;
        glass.flags |= F_GLASS;
        mt.named("glass-shop@z", glass);
        mt.named("structure:foo:bar:baz", crate::authored::GpuMaterial::vertex_colour());
        let mut flat = crate::authored::GpuMaterial::vertex_colour();
        flat.flags = 0;
        mt.named("prop:bench", flat);
        let kit_means = vec![[0.3f32, 0.3, 0.3]];
        let infos = vec![LayerInfo { mean_rgb: [0.3; 3], size_m: [2.0, 2.0], ..Default::default() }; material_layers()];
        let (table, mapped) = material_table(&mt, &kit_means, &infos);
        let c = coverage(&mt, &table);
        assert_eq!(c.mapped, mapped);
        assert_eq!(c.total, base + 5);
        assert_eq!(c.mapped + c.glass + c.unmapped(), c.total);
        assert_eq!(c.mapped, 1, "brick draws its scan");
        assert_eq!(c.glass, 1);
        assert_eq!(c.kit_no_scan.get("awning-canvas"), Some(&1));
        assert_eq!(c.vertex_no_scan.get("structure:foo:bar:baz"), Some(&1));
        assert_eq!(c.flat.get("prop:bench"), Some(&1));
        assert_eq!(c.unmapped(), base + 3);
        let buckets = c.vertex_excluded + c.kit_no_scan.values().sum::<usize>() + c.vertex_no_scan.values().sum::<usize>() + c.flat.values().sum::<usize>() + c.uv0_own_maps;
        assert_eq!(buckets, c.unmapped(), "every unmapped row is in one bucket");
    }

    #[test]
    fn ferry_corridor_and_transit_structures_route_to_4k_cc0_sets() {
        for (key, want_set, want_mode) in [
            ("structure:corridor-plaza:granite", "granite_wall", MODE_DETAIL),
            ("structure:corridor-plaza:concrete", "concrete_wall_008", MODE_DETAIL),
            ("structure:corridor-plaza:steel", "blue_metal_plate", MODE_PAINTED),
            ("structure:corridor-plaza:metal", "blue_metal_plate", MODE_PAINTED),
            ("structure:corridor-plaza:wood", "Planks010", MODE_DETAIL),
            ("structure:transit:tactile-warning:concrete", "gravel_floor_03", MODE_DETAIL),
            ("structure:transit:shelter-frame:steel", "blue_metal_plate", MODE_PAINTED),
            ("structure:transit:shelter-roof:metal", "blue_metal_plate", MODE_PAINTED),
            ("structure:transit:bench-wood:wood", "Planks010", MODE_DETAIL),
            ("structure:transit:stop-sign:metal", "blue_metal_plate", MODE_PAINTED),
            ("landmark:waterfront-agriculture-bldg:facade:brick", "red_bricks_04", MODE_DETAIL),
            ("landmark:waterfront-agriculture-bldg:roof:precast", "concrete_wall_008", MODE_DETAIL),
            ("structure:ferry-building:stone:flood", "white_sandstone_blocks_02", MODE_DETAIL),
            ("structure:ferry-building:trim:flood", "concrete_wall_008", MODE_DETAIL),
            ("structure:ferry-building:tower:flood", "white_stucco", MODE_PAINTED),
            ("structure:ferry-building:tower-trim:flood", "concrete_wall_008", MODE_DETAIL),
            ("structure:ferry-building:sash:flood", "white_stucco", MODE_PAINTED),
        ] {
            let c = structure_class(key).unwrap_or_else(|| panic!("missing 4K CC0 class for {key}"));
            assert_eq!(c.a, want_set, "{key}");
            assert_eq!(c.mode, want_mode, "{key}");
            assert!(layer_of(c.a).is_some(), "{key}: layer_of({}) missing", c.a);
        }
        // Glass windscreens & ribbon glass blocks are excluded by design (F_GLASS / smooth dielectric).
        for key in ["structure:corridor-plaza:glass", "structure:transit:shelter-glass", "structure:ferry-building:ribbon-glass:glass-block"] {
            assert!(structure_class(key).is_none(), "{key} must stay excluded");
        }
        // Ferry Building kit finishes all bind 4K CC0 sets cleanly.
        for kit in ["limestone-ashlar", "cast-stone-trim", "cast-stone", "painted-white", "painted-steel", "asphalt-roof"] {
            let c = kit_class(kit).unwrap_or_else(|| panic!("missing kit_class for {kit}"));
            assert!(layer_of(c.a).is_some(), "{kit}: layer_of({}) missing", c.a);
        }
        // Dressed Colusa sandstone calibration applies ONLY to Ferry Building's scaled ashlar
        // (`rep > 2.5`) when `--ferry-architecture` is enabled; standard `limestone-ashlar`
        // and `--no-ferry-architecture` keep exact baseline normal/POM/grime.
        let mut mt = MaterialTable::new();
        let mut kit_m = crate::authored::GpuMaterial::vertex_colour();
        kit_m.flags = F_TEXTURED;
        kit_m.layer = 0;
        let idx_ferry = mt.named("limestone-ashlar*3.300~0.240", kit_m) as usize;
        let idx_std = mt.named("limestone-ashlar", kit_m) as usize;
        let kit_means = vec![[0.55f32, 0.50, 0.42]];
        let infos = vec![LayerInfo { mean_rgb: [0.5; 3], mean_rough: 0.8, mean_ao: 0.9, mean_height: 0.5, size_m: [2.0, 2.0] }; material_layers()];

        eo_landmarks::features::set_ferry_architecture(false);
        let (off_t, _) = material_table(&mt, &kit_means, &infos);
        eo_landmarks::features::set_ferry_architecture(true);
        let (on_t, _) = material_table(&mt, &kit_means, &infos);
        eo_landmarks::features::set_ferry_architecture(false);

        assert!(on_t[idx_ferry * MAT_VEC4 + 2][3] < off_t[idx_ferry * MAT_VEC4 + 2][3] * 0.5, "dressed sandstone normal should ease under --ferry-architecture");
        assert!((on_t[idx_ferry * MAT_VEC4 + 3][0] - 0.002).abs() < 1e-6, "dressed sandstone POM should ease to 2 mm");
        assert!((on_t[idx_ferry * MAT_VEC4 + 3][1] - 0.16).abs() < 1e-6, "dressed sandstone grime should ease to 0.16");
        assert_eq!(on_t[idx_std * MAT_VEC4 + 2], off_t[idx_std * MAT_VEC4 + 2], "unrelated limestone-ashlar buildings must remain unchanged");
        assert_eq!(on_t[idx_std * MAT_VEC4 + 3], off_t[idx_std * MAT_VEC4 + 3], "unrelated limestone-ashlar POM/grime must remain unchanged");
    }

    #[test]
    fn ferry_interior_buckets_route_to_resident_4k_cc0_sets() {
        // Without optional station sets (`--subway-art` off), every opaque interior bucket resolves
        // cleanly to an always-loaded 4K `MATERIAL_SETS` layer (and never trips promenade scoring on floors).
        for (key, want_set, want_mode) in [
            ("structure:ferry-interior:floor-concrete", "concrete_wall_008", MODE_PAINTED),
            ("structure:ferry-interior:floor-marble", "white_sandstone_blocks_02", MODE_PAINTED),
            ("structure:ferry-interior:brick", "brick_wall_006", MODE_PAINTED),
            ("structure:ferry-interior:vault-plaster", "concrete_wall_008", MODE_PAINTED),
            ("structure:ferry-interior:steel", "blue_metal_plate", MODE_PAINTED),
            ("structure:ferry-interior:brass", "blue_metal_plate", MODE_PAINTED),
            ("structure:ferry-interior:wood", "WoodSiding009", MODE_PAINTED),
            ("structure:ferry-interior:tile-accent", "rectangular_facade_tiles", MODE_PAINTED),
            ("structure:ferry-interior:pendant-opal", "white_stucco", MODE_PAINTED),
        ] {
            let c = structure_class(key).unwrap_or_else(|| panic!("missing 4K CC0 class for {key}"));
            assert_eq!(c.a, want_set, "{key}");
            assert_eq!(c.mode, want_mode, "{key}");
            assert!(layer_of(c.a).is_some(), "{key}: layer_of({}) missing", c.a);
        }
        let brick = structure_class("structure:ferry-interior:brick").expect("brick class");
        assert!((brick.normal - 0.22).abs() < 1e-5, "ferry-interior:brick normal must be gentle 0.22");
        let marble = structure_class("structure:ferry-interior:floor-marble").expect("marble class");
        assert!(marble.normal <= 0.10 && marble.contrast <= 0.20, "floor-marble fallback must stay ultra-light for shader tesserae");
        // When optional 4K station sets are enabled, concrete/marble/plaster/steel upgrade seamlessly.
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_station_sets(true);
        for (key, want_set) in [
            ("structure:ferry-interior:floor-concrete", "Concrete042A"),
            ("structure:ferry-interior:floor-marble", "Marble012"),
            ("structure:ferry-interior:vault-plaster", "plastered_wall_02"),
            ("structure:ferry-interior:steel", "Metal009"),
            ("structure:ferry-interior:brass", "Metal009"),
        ] {
            let c = structure_class(key).unwrap_or_else(|| panic!("missing station-upgraded class for {key}"));
            assert_eq!(c.a, want_set, "{key}");
            assert!(layer_of(c.a).is_some(), "{key}: layer_of({}) missing", c.a);
        }
        set_station_sets(false);
        // Clear glass skylight / balustrades / pastry cases stay excluded (blended Schlick Fresnel glazing).
        assert!(structure_class("structure:ferry-interior:clear-glass").is_none());
        assert!(structure_class_for("structure:ferry-interior:clear-glass", F_GLASS | F_BLEND).is_none());
    }

    #[test]
    fn tag_materials_auto_binds_4k_cc0_for_non_kit_glb_materials_and_restores_off() {
        let kit = eo_assets::kit::KitLibrary::load().expect("kit");
        let mut mt = MaterialTable::new();
        let make_mat = |name: &str, metallic: f32, roughness: f32| eo_assets::glb::CookedMaterial {
            extensions: Default::default(),
            extension_maps: Vec::new(),
            name: name.into(),
            base_color: [0.35, 0.32, 0.28, 1.0],
            metallic,
            roughness,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: eo_assets::glb::AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let i_iron = mt.resolve(&kit, &make_mat("hydrant:cast-iron:rusty", 0.0, 0.65)) as usize;
        let i_bronze = mt.resolve(&kit, &make_mat("collar:bronze:aged", 0.9, 0.35)) as usize;
        let i_wood = mt.resolve(&kit, &make_mat("bench:wood:aged", 0.0, 0.80)) as usize;
        let i_brick = mt.resolve(&kit, &make_mat("wall:brick:weathered", 0.0, 0.85)) as usize;
        let i_glass = mt.resolve(&kit, &make_mat("pane:glass", 0.0, 0.08)) as usize;
        let i_plain = mt.resolve(&kit, &make_mat("plain_untagged", 0.0, 0.5)) as usize;

        // `GpuMaterial.flags` stays completely free of landmark bits 25..=31 (`SURFACE_SHIFT` / `F_LANDMARK`).
        assert_eq!(mt.gpu[i_iron].flags & 0xfe00_0000, 0);
        assert_eq!(mt.gpu[i_wood].flags & 0xfe00_0000, 0);

        let kit_means = vec![[0.5; 3]; kit.specs.len().max(1)];
        let infos = vec![LayerInfo { mean_rgb: [0.5; 3], mean_rough: 0.8, mean_ao: 0.9, mean_height: 0.5, size_m: [2.0, 2.0] }; material_layers()];

        // Kill-switch parity: off leaves non-kit GLB factor materials untouched.
        let (off_t, off_mapped) = crate::pbr_pipeline::with_mask(0, || material_table(&mt, &kit_means, &infos));
        assert_eq!(off_mapped, 0);
        assert!(off_t[i_iron * MAT_VEC4][0] < 0.0);
        assert_eq!(off_t[i_iron * MAT_VEC4 + 1][3], 0.0);

        // `--tag-materials`: every tagged opaque non-kit GLB material binds its 4K CC0 set automatically
        // AND packs `(surface_tag, wear_tier)` into `cc0_mats[i * 4 + 1].w` bits `8..=13`.
        let (on_t, on_mapped) = crate::pbr_pipeline::with_mask(
            crate::pbr_pipeline::BIT_TAG_MATERIALS,
            || material_table(&mt, &kit_means, &infos),
        );
        assert_eq!(on_mapped, 4);
        assert_eq!(on_t[i_iron * MAT_VEC4][0], layer_of("blue_metal_plate").unwrap() as f32);
        assert_eq!(on_t[i_bronze * MAT_VEC4][0], layer_of("blue_metal_plate").unwrap() as f32);
        assert_eq!(on_t[i_wood * MAT_VEC4][0], layer_of("Planks010").unwrap() as f32);
        assert_eq!(on_t[i_brick * MAT_VEC4][0], layer_of("brick_wall_006").unwrap() as f32);
        let iron_code = (on_t[i_iron * MAT_VEC4 + 1][3] + 0.5) as u32;
        assert_eq!((iron_code >> 8) & 0xf, 3, "cast-iron tag ID");
        assert_eq!((iron_code >> 12) & 0x3, 3, "rusty wear tier");
        let bronze_code = (on_t[i_bronze * MAT_VEC4 + 1][3] + 0.5) as u32;
        assert_eq!((bronze_code >> 8) & 0xf, 11, "bronze-copper tag ID");
        assert_eq!((bronze_code >> 12) & 0x3, 2, "aged wear tier");
        assert!(on_t[i_glass * MAT_VEC4][0] < 0.0, "glass must never receive an opaque CC0 scan");
        assert!(on_t[i_plain * MAT_VEC4][0] < 0.0, "untagged material stays unmapped");
    }

    #[test]
    fn clump_sward_uv4k_constants_are_opt_in_and_match_layers() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let saved_uv4k = uv4k_materials();
        let off = crate::look::with_shader_features(
            crate::look::ShaderFeatures { clump_sward: false, ..crate::look::ShaderFeatures::NONE },
            || wgsl_constants(0.914),
        );
        assert!(!off.contains("CC0_L_CLUMP_SWARD_"), "clump-sward constants must stay omitted while off");

        set_uv4k_materials(Vec::new());
        let on_unregistered = crate::look::with_shader_features(
            crate::look::ShaderFeatures { clump_sward: true, ..crate::look::ShaderFeatures::NONE },
            || wgsl_constants(0.914),
        );
        for tag in ["LUSH", "WORN", "MULCH"] {
            assert!(
                on_unregistered.contains(&format!("const CC0_L_CLUMP_SWARD_{tag}: i32 = -1;")),
                "expected -1 for unregistered {tag}"
            );
        }

        let keys = vec![
            "clump-sward/lush".to_string(),
            "clump-sward/worn".to_string(),
            "clump-sward/mulch".to_string(),
        ];
        set_uv4k_materials(keys);
        let base = uv4k_base_layer() as i32;
        let on_registered = crate::look::with_shader_features(
            crate::look::ShaderFeatures { clump_sward: true, ..crate::look::ShaderFeatures::NONE },
            || wgsl_constants(0.914),
        );
        for (i, tag) in ["LUSH", "WORN", "MULCH"].iter().enumerate() {
            assert!(
                on_registered.contains(&format!("const CC0_L_CLUMP_SWARD_{tag}: i32 = {};", base + i as i32)),
                "expected layer {} for {tag}",
                base + i as i32
            );
        }
        set_uv4k_materials(saved_uv4k);
    }

    #[test]
    fn stucco_house_plaster_tile_and_ceramic_are_smooth_and_glazed() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        set_station_sets(false);

        let plaster = structure_class("structure:stucco-house:plaster").expect("plaster class");
        assert!(plaster.normal <= 0.08, "interior plaster bump must stay smooth, got {}", plaster.normal);
        assert!(plaster.grime <= 0.04, "interior plaster grime must stay subtle, got {}", plaster.grime);
        assert!(plaster.contrast <= 0.08, "interior plaster contrast must stay clean, got {}", plaster.contrast);
        assert!(layer_of(plaster.a).is_some(), "plaster fallback set must be resident");

        let tile = structure_class("structure:stucco-house:tile").expect("tile class");
        assert_ne!(tile.a, "concrete_wall_008", "glazed bath tile must not fall back to porous concrete");
        assert!(tile.normal <= 0.12 && tile.contrast <= 0.12);
        assert!(layer_of(tile.a).is_some(), "tile fallback set must be resident");

        let ceramic = structure_class("structure:stucco-house:ceramic").expect("ceramic class");
        assert_ne!(ceramic.a, "concrete_wall_008", "glazed ceramic must not fall back to porous concrete");
        assert!(ceramic.normal <= 0.08 && ceramic.contrast <= 0.08);
        assert!(layer_of(ceramic.a).is_some(), "ceramic fallback set must be resident");

        set_station_sets(true);
        assert_eq!(structure_class("structure:stucco-house:tile").unwrap().a, "Marble012");
        assert_eq!(structure_class("structure:stucco-house:ceramic").unwrap().a, "Marble012");
        set_station_sets(false);
    }
}
