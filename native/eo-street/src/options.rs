//! The street surface options, as the browser game's stream tiles compile with
//! them: `resolveStreetSurfaceOptions(city, streetTileSurfaceOptions(city))`
//! (src/world/streets/street-surface-v2.js, src/world/stream/street-tile-mesh.js),
//! written by the earlier browser version's exporter into `data/street-options.json`.
//!
//! There are no street dimensions written as literals in this crate (the
//! CLAUDE.md `caMetric()` rule). Every number below is read from that file;
//! the ones the JS reads through `caMetric` are re-derived here from the cited
//! table (`scripts/world-data/sources/california-street-standards.json`, the
//! source the JS table is generated from) by [`standards_check`], and the test
//! `standards` proves both equal.

use anyhow::{Context, Result, anyhow};
use eo_data::CaStandards;
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;

pub const OPTIONS_JSON: &str = include_str!("../data/street-options.json");

static SF_STREET_PROFILES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_sf_street_profiles(enabled: bool) {
    SF_STREET_PROFILES.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub fn sf_street_profiles() -> bool {
    SF_STREET_PROFILES.load(std::sync::atomic::Ordering::Relaxed)
}

static PAVEMENT_DISTRESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before loading props and compiling the city pipeline.
pub fn set_pavement_distress(enabled: bool) {
    PAVEMENT_DISTRESS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub fn pavement_distress() -> bool {
    PAVEMENT_DISTRESS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Size of a broken piece in a fatigue crack (FHWA LTPP distress manual,
/// asphalt fatigue cracking, pieces under 0.3 m). Shared with street_pbr.
pub const FATIGUE_PIECE_M: f64 = 0.2;

/// Interior of a broken gutter edge in street_pbr.wgsl. Use the same f32
/// coordinates and wrapping integer hash on both sides of tile boundaries.
/// Stay well inside the chipped lip, including its surface noise.
pub fn gutter_opening(x: f64, z: f64) -> bool {
    let cell = FATIGUE_PIECE_M as f32 * 2.0;
    let (u, v) = (x as f32 / cell, z as f32 / cell);
    let i = u.floor();
    let j = v.floor();
    let h = (i as i32 as u32).wrapping_mul(0x9e37_79b9)
        ^ (j as i32 as u32).wrapping_mul(0x85eb_ca6b);
    ((h ^ (h >> 16)) & 7) == 3 && (u - i - 0.5).abs().max((v - j - 0.5).abs()) < 0.31
}

#[cfg(test)]
#[test]
fn gutter_openings_are_sparse_and_do_not_cross_cell_edges() {
    let step = FATIGUE_PIECE_M * 2.0;
    let mut openings = 0;
    for i in -100..100 {
        for j in -100..100 {
            let x = i as f64 * step;
            let z = (j as f64 + 0.5) * step;
            assert!(!gutter_opening(x, z));
            if gutter_opening(x + step * 0.5, z) {
                openings += 1;
                assert!(gutter_opening(x + step * 0.25, z));
            }
        }
    }
    assert!((4000..6000).contains(&openings));
}

static PAVEMENT_REPAIRS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Select the street geometry before building the world (matched native captures).
pub fn set_pavement_repairs(enabled: bool) {
    PAVEMENT_REPAIRS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Clone, Debug)]
pub struct StreetOptions {
    pub pavement_repairs: bool,
    pub(crate) surveyed_junction: Option<std::sync::Arc<crate::mesh::surveyed_junction::Survey>>,
    pub(crate) driveway: crate::driveway::Dimensions,
    // vertical construction
    pub road_lift: f64,
    pub cross_slope: f64,
    pub gutter_width: f64,
    pub gutter_depth: f64,
    pub curb_face_height: f64,
    pub curb_top_width: f64,
    pub curb_top_fall: f64,
    pub sidewalk_cross_slope: f64,
    pub min_sidewalk_width: f64,
    /// Legal maximum vehicle width (CVC 35100(a), `vehicle-width-max`), metres.
    pub vehicle_width_max: f64,
    // verge bank and frontage
    pub verge_reach: f64,
    pub verge_grade_tan: f64,
    pub verge_min_reach: f64,
    pub verge_max_drop: f64,
    pub verge_undercut: f64,
    pub ground_sink: f64,
    pub frontage_reach: f64,
    pub frontage_step: f64,
    pub frontage_past_line: f64,
    // sampling, nodes and corners
    pub max_step: f64,
    pub node_snap: f64,
    pub infer_nodes: bool,
    pub corner_radius: f64,
    pub corner_min_angle_deg: f64,
    pub corner_max_angle_deg: f64,
    pub corner_arc_step_deg: f64,
    // kerb ramps
    pub ramp_width: f64,
    pub ramp_target_slope: f64,
    pub ramp_run: f64,
    pub ramp_flare_run: f64,
    pub ramp_lip_height: f64,
    pub ramp_lift: f64,
    // paint
    pub marking_lift: f64,
    pub junction_paint_lift: f64,
    pub edge_line_width: f64,
    pub centre_line_width: f64,
    pub centre_line_gap: f64,
    pub lane_line_width: f64,
    pub dash_mark: f64,
    pub dash_gap: f64,
    pub dash_mark_fast: f64,
    pub dash_gap_fast: f64,
    pub twltl_dash_mark: f64,
    pub twltl_dash_gap: f64,
    pub min_marked_half_width: f64,
    pub parking_lanes: bool,
    pub parking_max_class_rank: f64,
    pub parking_max_lane_width: f64,
    pub parking_moving_lane_min: f64,
    pub parking_min_width: f64,
    pub parking_max_width: f64,
    pub parking_line_width: f64,
    pub parking_stall_pitch: f64,
    pub edge_line_min_class_rank: f64,
    pub crosswalk_band_depth: f64,
    pub crosswalk_edge_inset: f64,
    pub crosswalk_clearance: f64,
    pub stop_bar_depth: f64,
    pub stop_bar_clearance: f64,
    pub stop_bar_edge_inset: f64,
    pub marking_box_clearance: f64,
    pub marking_solid_approach: f64,
    pub crossing_stripe_pitch: f64,
    pub crossing_stripe_width: f64,
    pub crossing_min_stripes: f64,
    pub driving_side_sign: f64,
    pub pave_grade_separated: bool,
    pub yield_clear_fraction: f64,
    pub presentation_duplicate_cover: f64,
    pub presentation_duplicate_half_slack: f64,
    pub exclude_highways: HashSet<String>,
    pub unmarked_highways: HashSet<String>,
    // CA MUTCD 3B.02 centre-line warrant (`centerline-warrant`)
    pub centre_shall_lanes: f64,
    pub centre_traveled_way_min: f64,
    pub centre_may_traveled_way_min: f64,
    // derived by the JS (ground-datum.js, lane-assignment.js, yard-floor-rule.js, ...)
    pub footway_lift: f64,
    pub open_ground_lift: f64,
    pub frontage_lift: f64,
    pub sidewalk_clear_path_min: f64,
    pub twltl_solid_to_broken: f64,
    pub line_width_local: [f64; 2],
    pub walk_probe_m: f64,
    pub bank_step_m: f64,
    pub bank_reach_m: f64,
    pub ramp_running_slope_max: f64,
    /// OSM ways of two-way streets tagged with 3+ moving lanes (sf-centre-lines.generated.js).
    pub multi_lane_two_way: Vec<u64>,
    pub floor_probe_stations: usize,
    pub front_grade_max_relief_m: f64,
    pub front_clamp_m: f64,
    pub archetype_foundation_skirt_m: f64,
    pub foundation_embed_m: f64,
    /// Joins with the grade-separated roads (`crate::joins`), handed in by a
    /// host that builds them (eo-app with `--structures`). None, the default
    /// and what `parse` reads: the street is drawn exactly as without them.
    /// Landing elevations requested by the connected bridge profiles, in the game frame.
    pub landings: Vec<([f64; 2], crate::joins::Rise)>,
    pub structures: Option<std::sync::Arc<crate::joins::StructureJoins>>,
    /// (`--street-tapers`) a run joined end to end with a narrower one (a
    /// plain joint: no junction, no trim) narrows to its width over the
    /// lane-reduction taper (`caMetric('lane-reduction-taper')` at the prima
    /// facie speed, CA MUTCD 3B.12), kerb, gutter and crown with it, its
    /// building line held, instead of a kerb jog and a lip across the road at
    /// the joint (`StreetWorld::half_at`). Off, the default: as before. The
    /// collision world reads the drawn street, so client and server must
    /// agree (the handshake compares it, eo-net `structures_code`).
    pub tapers: bool,
    /// (`--bikeways`, crate::bikeway) each kerbside bike lane drawn as the
    /// city's bike network says it is built: green only where painted green,
    /// a raised concrete island or tubular markers in its buffer, diagonal
    /// buffer markings, a two-way bikeway's centre line, the bicycle symbol
    /// and arrow after each intersection. Off, the default: as before. The
    /// island is part of the collision world (the handshake compares it).
    pub bikeways: bool,
    /// (`--bike-lane-green`, with `--bikeways`) the bike lane's green colored
    /// pavement drawn at the standards' colour: its linear albedo written as
    /// the sRGB bytes the street shader decodes (`bikeway::srgb_bytes`). Off:
    /// as before, the linear values written as they are and decoded a second
    /// time (a near-black green at about a fifth of `bikeway::GREEN_LUMINANCE`).
    pub bike_lane_green: bool,
    /// (`--survey-parking`, `StreetCity::apply_parking_survey`) a kerbside bike
    /// lane's side that the city's parking regulations or meters show cars park
    /// along, and that the street data drew with no parking lane, given one
    /// outside the lane's buffer (traffic | parking | buffer or island | bike
    /// lane | kerb), the carriageway widened by it and each footway narrowed by
    /// half of it (the building line held). Off, the default: as before.
    pub survey_parking: bool,
    /// (`--midblock-crossings`, `StreetWorld::plan_midblock`) each signalised,
    /// beaconed or flashing crossing between junctions (DataSF Traffic
    /// Signals' MIDBLOCK devices) drawn: a continental crosswalk across the
    /// run, kerb ramps both sides, limit lines for the traffic arriving, the
    /// lane lines and a bike lane's island broken across it. Off: as before.
    pub midblock: bool,
    /// (`--lot-surface`, `lots::LotSet`) the open-air car parks drawn as
    /// paving with their stalls (laid out from the lot survey and the CBC's
    /// accessible spaces) instead of the aerial map's asphalt tone on the
    /// terrain. Off, the default: as before.
    pub lot_surface: bool,
    /// (`--no-lot-oil`, with `--lot-surface`) the oil drips under the lots' stalls. On by default with the lots.
    pub lot_oil: bool,
    /// (`--kerb-stalls`, `StreetWorld::plan_kerb_stalls`, parking plan P10) the metered kerbs'
    /// parallel stalls marked (T and L marks, from the city's meter inventory). Off, the
    /// default: as before.
    pub kerb_stalls: bool,
    /// (`--streetscape` / `--no-streetscape`) Opt-in worldwide `eo-streetscape`
    /// layout, per-vertex `VertexSemantics`, bound `StreetContract`, roadside
    /// zones, zero-fight surface cleanup, and retaining-wall verge closure.
    /// Off by default so the legacy `eo-street` builder stays the untouched fallback.
    pub streetscape: bool,
    /// (`--no-auto-merge`, under `--streetscape`) Automatically snap/merge converging,
    /// building-unobstructed, grade-feasible, modal-compatible near-miss endpoints in Phase I
    /// `CityStreetTopology`. On (`true`) by default; ignored when `--streetscape` is off.
    pub auto_merge_gaps: bool,
    /// (`--no-procedural-signs`, under `--streetscape`) Emit procedural traffic signs
    /// (`SignSpec`) in S7 and fill missing signs in `eo-props` behind SF's surveyed inventory.
    /// On (`true`) by default; ignored when `--streetscape` is off.
    pub procedural_signs: bool,
    /// (`--no-streetscape-traffic-laws`, under `--streetscape`) Stream full `StreetContract`
    /// traffic laws (`ApproachControl`, signs, signal heads, rail crossings, keep-clear boxes,
    /// ramp meters, queue loops, crossbikes) into `eo-sim` via `StreetContract::merge_from`.
    /// On (`true`) by default; ignored when `--streetscape` is off.
    pub streetscape_traffic_laws: bool,
    /// (`--market-brick`, crate::special_paving) Market Street's footways
    /// between the cross streets the standards table cites laid in red brick
    /// herringbone, as surveyed, instead of scored concrete. Colour and the
    /// renderer's footway terms only: no vertex moves (the collision world and
    /// the kit's floors are unchanged). Off, the default: as before.
    pub market_brick: bool,
    /// (`--sidewalk-blend` / `--no-sidewalk-blend`) Automatic walkable
    /// sidewalk-to-ground blending, flush 2 m ground-overlay attachment, and
    /// overlap-free lot/frontage corridor clipping. Off by default so turning
    /// it off restores exact previous mesh output byte-for-byte.
    pub sidewalk_blend: bool,
    /// Match each sidewalk to its own curb face and attach the paved frontage
    /// to nearby walls in the shared streetscape builder. Off by default.
    pub surveyed_frontages: bool,
    /// Add posts and diagonal paint on mapped, buffered kerbside tracks.
    pub bike_separators: bool,
    /// (`--driveway-cuts` / `--no-driveway-cuts`) Real 3D depressed driveway,
    /// drive-through, and surface parking-lot curb cuts with flared wings and
    /// red-curb tips fed into `eo-streetscape`. Off by default.
    pub driveway_cuts: bool,
    /// (`--real-paving` / `--no-real-paving`) Planet-ready 3-tier street,
    /// sidewalk, plaza, and curb paving material resolution (OSM tags ->
    /// cited regional overlay -> `Rulebook` palette + per-block slab variation).
    /// Off by default.
    pub real_paving: bool,
    /// (`--switchback-streets` / `--no-switchback-streets`) Universal Z-style
    /// serpentine switchback roadway, concentric rounded curb rims, curved
    /// retaining walls, and watertight teardrop planter terraces in `eo-streetscape`.
    /// Off by default so existing output is 100% preserved when disabled.
    pub switchback_streets: bool,
    /// (`--real-switchbacks` / `--no-real-switchbacks`) Localized 1:1 real-world
    /// serpentine brick/concrete switchbacks, flanking stairs, curved architectural
    /// retaining walls, and terraced gardens activated ONLY on switchback tiles
    /// without enabling full citywide `--streetscape`. Off by default (`medium`
    /// pays 0.000 ms); enabled in `--play-look`.
    pub real_switchbacks: bool,
    /// (`--urban-curb-edges`) Paved sidewalk outer edges close onto lower ground
    /// with a crisp vertical concrete `Layer::CurbFace` retaining edge instead of
    /// projecting a sloped `Layer::Verge` ramp wedge outward. Uncurbed / no-walk
    /// embankments keep `Layer::Verge`. Off by default so the `medium` default
    /// and existing verge-bank tests stay unchanged.
    pub urban_curb_edges: bool,
    /// (`--underpass-bridge-fix` / `--no-underpass-bridge-fix`, env `EO_UNDERPASS_BRIDGE_FIX`)
    /// General parallel grade-separated trench-side walk clipping, terrain-cap &
    /// overlay protection against sawtooth spikes, and vertical cast-concrete
    /// retaining skirts under floating kerbless frontage edges. On by default;
    /// `--no-underpass-bridge-fix` restores exact legacy behavior for A/B checks.
    pub underpass_bridge_fix: bool,
    /// (`--fillmore-geary-detail` / `--no-fillmore-geary-detail`, env `EO_FILLMORE_GEARY_DETAIL`)
    /// Fillmore St Bridge & Geary Blvd corridor native markings, Geary Rapid `38/38R` red bus
    /// lanes, concrete bus pads, Webster/Steiner green bike lanes & bike boxes, SFMTA colored
    /// curbs, dark running-bond brick bridge sidewalks, 4-corner pale concrete aprons, ADA ramps,
    /// and aligned continental crosswalks. On by default when `underpass_bridge_fix` is on.
    pub fillmore_geary_detail: bool,
    /// (`--ground-banks` / `--no-ground-banks`) Where the street ground sheet's open edge stands
    /// above what is drawn beside it (the eye sees under the sheet), close it with a bank of the
    /// same ground down to the paving or the terrain below. Off by default.
    pub ground_banks: bool,
}

/// The words every parser takes for [`StreetOptions::ground_banks`].
pub fn accepts(s: &str) -> bool {
    s == "--ground-banks" || s == "--no-ground-banks"
}

/// `--urban-curb-edges` for every street world this process builds (as `set_tapers`).
static URBAN_CURB_EDGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_urban_curb_edges(on: bool) {
    URBAN_CURB_EDGES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn urban_curb_edges() -> bool {
    URBAN_CURB_EDGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--market-brick` for every street world this process builds (as `set_tapers`).
static MARKET_BRICK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_market_brick(on: bool) {
    MARKET_BRICK.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn market_brick() -> bool {
    MARKET_BRICK.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--streetscape` / `--no-streetscape` for every street world this process builds (default: false).
static STREETSCAPE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_streetscape(on: bool) {
    STREETSCAPE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape() -> bool {
    STREETSCAPE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--streetscape-far-lod` / `--no-streetscape-far-lod` (under `--streetscape`, default: false).
///
/// Off (the default), the static far and coarse street levels (`far_tile_mesh`,
/// `coarse_tile_mesh`, cooked for every tile of the city at startup) are drawn by the
/// default street builder even under `--streetscape`; only the near level streamed round
/// the camera is the `eo-streetscape` layout. On, the far and coarse levels are cooked from
/// a full `eo-streetscape` Phase II tile solve each, as before: measured 2026-12-08, that
/// cook took 268 s of `--bench` startup (`startup: street tiles`) against 0.25 s, and over
/// 76 tiles sampled across the city its far and coarse levels held 11x and 9x the default
/// builder's triangles.
static STREETSCAPE_FAR_LOD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_streetscape_far_lod(on: bool) {
    STREETSCAPE_FAR_LOD.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_far_lod() -> bool {
    STREETSCAPE_FAR_LOD.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--auto-merge` / `--no-auto-merge` (under `--streetscape`, default: true).
static AUTO_MERGE_GAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_auto_merge_gaps(on: bool) {
    AUTO_MERGE_GAPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn auto_merge_gaps() -> bool {
    AUTO_MERGE_GAPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--procedural-signs` / `--no-procedural-signs` (under `--streetscape`, default: true).
static PROCEDURAL_SIGNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_procedural_signs(on: bool) {
    PROCEDURAL_SIGNS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn procedural_signs() -> bool {
    PROCEDURAL_SIGNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--streetscape-traffic-laws` / `--no-streetscape-traffic-laws` (under `--streetscape`, default: true).
static STREETSCAPE_TRAFFIC_LAWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_streetscape_traffic_laws(on: bool) {
    STREETSCAPE_TRAFFIC_LAWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_traffic_laws() -> bool {
    STREETSCAPE_TRAFFIC_LAWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--sidewalk-blend` / `--no-sidewalk-blend` for every street world this process builds (default: false).
static SIDEWALK_BLEND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_sidewalk_blend(on: bool) {
    SIDEWALK_BLEND.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn sidewalk_blend() -> bool {
    SIDEWALK_BLEND.load(std::sync::atomic::Ordering::Relaxed)
}

static SURVEYED_FRONTAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_surveyed_frontages(on: bool) {
    SURVEYED_FRONTAGES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn surveyed_frontages() -> bool {
    SURVEYED_FRONTAGES.load(std::sync::atomic::Ordering::Relaxed)
}

static BIKE_SEPARATORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_bike_separators(on: bool) {
    BIKE_SEPARATORS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn bike_separators() -> bool {
    BIKE_SEPARATORS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--driveway-cuts` / `--no-driveway-cuts` for every street world this process builds (default: false).
static DRIVEWAY_CUTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_driveway_cuts(on: bool) {
    DRIVEWAY_CUTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn driveway_cuts() -> bool {
    DRIVEWAY_CUTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--real-paving` / `--no-real-paving` for every street world this process builds (default: false).
static REAL_PAVING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_real_paving(on: bool) {
    REAL_PAVING.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn real_paving() -> bool {
    REAL_PAVING.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--switchback-streets` / `--no-switchback-streets` for every street world this process builds (default: false).
static SWITCHBACK_STREETS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_switchback_streets(on: bool) {
    SWITCHBACK_STREETS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn switchback_streets() -> bool {
    SWITCHBACK_STREETS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--real-switchbacks` / `--no-real-switchbacks` for every street world this process builds (default: false).
static REAL_SWITCHBACKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub const REAL_SWITCHBACKS_SWITCHES: &[&str] = &["--real-switchbacks", "--no-real-switchbacks"];

pub fn set_real_switchbacks(on: bool) {
    REAL_SWITCHBACKS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn real_switchbacks() -> bool {
    REAL_SWITCHBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn real_switchbacks_last_given(args: &[String]) -> Option<bool> {
    let mut state = None;
    for a in args {
        if a == "--real-switchbacks" {
            state = Some(true);
        } else if a == "--no-real-switchbacks" {
            state = Some(false);
        }
    }
    state
}

pub fn set_real_switchbacks_from_args(args: &[String]) {
    set_real_switchbacks(real_switchbacks_last_given(args).unwrap_or(false));
}

/// `--survey-parking` for every street world this process builds (as `set_tapers`).
static SURVEY_PARKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--midblock-crossings` for every street world this process builds.
static MIDBLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_survey_parking(on: bool) {
    SURVEY_PARKING.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn survey_parking() -> bool {
    SURVEY_PARKING.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_midblock(on: bool) {
    MIDBLOCK.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn midblock() -> bool {
    MIDBLOCK.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--lot-surface` for every street world this process builds.
static LOT_SURFACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_lot_surface(on: bool) {
    LOT_SURFACE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn lot_surface() -> bool {
    LOT_SURFACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-lot-oil` for every street world this process builds (on unless switched off).
static LOT_OIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_lot_oil(on: bool) {
    LOT_OIL.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn lot_oil() -> bool {
    LOT_OIL.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--kerb-stalls` for every street world this process builds.
static KERB_STALLS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_kerb_stalls(on: bool) {
    KERB_STALLS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn kerb_stalls() -> bool {
    KERB_STALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--bikeways` for every street world this process builds (as `set_tapers`).
static GUTTER_PAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--gutter-pan` for every street world this process builds: the gutter pan's
/// width and depression from the standards table (`gutter-pan-state-highway`:
/// 2 ft at 8.33 %, a 51 mm drop, the values `eo-streetscape` already builds)
/// in place of the options file's 0.45 m and 10 mm. The road datum stays; the
/// kerb face stays the SF 6 in over the deeper invert, so the derived walk
/// level (`footway_lift`) comes down by the added depth (41 mm), and with it
/// everything seated on the walk. (Raising the road instead was measured on
/// the corridor's tiles: sunken gaps +5 %, against -6 % this way.)
pub fn set_gutter_pan(on: bool) {
    GUTTER_PAN.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn gutter_pan() -> bool {
    GUTTER_PAN.load(std::sync::atomic::Ordering::Relaxed)
}

static BIKEWAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_bikeways(on: bool) {
    BIKEWAYS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn bikeways() -> bool {
    BIKEWAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--bike-lane-green` for every street world this process builds (as `set_bikeways`).
static BIKE_LANE_GREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_bike_lane_green(on: bool) {
    BIKE_LANE_GREEN.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn bike_lane_green() -> bool {
    BIKE_LANE_GREEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--street-tapers` for every street world this process builds (eo-app,
/// eo-server, before the first build); every `StreetOptions::parse` reads it,
/// so the drawn street, the props world and the collision world agree.
static TAPERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_tapers(on: bool) {
    TAPERS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tapers() -> bool {
    TAPERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--pad-cap-hull` for every street world this process builds: a
/// junction holds the 8 m ground carpet down only under its pad (the hull of
/// its approach mouths, `TERRAIN_CAP_MARGIN_M` past it), not over the whole
/// disc out to its farthest mouth (a slip lane's long trim made the disc 130 m
/// across, the ground dug 26 m under the streets crossing it). Opt-in (S16):
/// on, the ground stands 1.9 m over Octavia Boulevard's carriageway at Market
/// Street, where the disc held it down.
static PAD_CAP_HULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_pad_cap_hull(on: bool) {
    PAD_CAP_HULL.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn pad_cap_hull() -> bool {
    PAD_CAP_HULL.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-streetscape-level-sections` for every street world this process builds:
/// (`--streetscape`) a ground street's paving is laid from the ground along its centreline
/// (`StreetWorldSampler::sample_street_datum`), not the ground under each vertex, so its
/// carriageway falls across by its crown and its walk by its cross slope only. On by
/// default; off restores paving that follows the hillside across (roads tilted 10 % and
/// walks 4 % on SF side slopes).
static STREETSCAPE_LEVEL_SECTIONS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_streetscape_level_sections(on: bool) {
    STREETSCAPE_LEVEL_SECTIONS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_level_sections() -> bool {
    STREETSCAPE_LEVEL_SECTIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-streetscape-close-kerbs` for every street world this process builds: (`--streetscape`)
/// a kerb top or walk edge left open over the carriageway (a corner return, a ramp's flank)
/// gets its kerb face down to the paving. On by default; off restores the open lip.
static STREETSCAPE_CLOSE_KERBS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_streetscape_close_kerbs(on: bool) {
    STREETSCAPE_CLOSE_KERBS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_close_kerbs() -> bool {
    STREETSCAPE_CLOSE_KERBS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-streetscape-apron-ownership` for every street world this process builds:
/// (`--streetscape`) a frontage apron or bank behind a walk covers only the ground nearer its
/// own walk edge than any walk edge facing it (across a thin lot, a corner lot, a gap between
/// two blocks), and stops where it would run under any paving the tile draws (a lot, a
/// junction corner, a ramp), so two never lie on one point at two levels. On by default; off
/// restores skirts running on to their building or reach over each other and the paving.
static STREETSCAPE_APRON_OWNERSHIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_streetscape_apron_ownership(on: bool) {
    STREETSCAPE_APRON_OWNERSHIP.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_apron_ownership() -> bool {
    STREETSCAPE_APRON_OWNERSHIP.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--streetscape-verge-banks` for every street world this process builds:
/// (`--streetscape`) open ground falling away behind a walk, no further than `vergeMaxDrop`
/// and with room, gets an earth bank at the verge grade (`gradedBankReach`, the default
/// builder's `bank`) down to it. Opt-in (S16): off, every such edge keeps the coping cap and
/// concrete wall the park seams are checked for (Golden Gate Park's walls became banks).
static STREETSCAPE_VERGE_BANKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_streetscape_verge_banks(on: bool) {
    STREETSCAPE_VERGE_BANKS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_verge_banks() -> bool {
    STREETSCAPE_VERGE_BANKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-streetscape-paint-over` for every street world this process builds: (`--streetscape`)
/// paint lies over the paving it is painted on. A green bike crossing band through a junction
/// is coloured pavement, which the California MUTCD treats as a marking (Part 3, Section
/// 3H.06; standards row `green-colored-pavement-bike`), so it joins the marking layer instead
/// of being a second carriageway sheet a few millimetres off the asphalt; and every ground
/// marking clears the carriageway under it across its whole face (at the asphalt's own vertices
/// and edges inside it), not only at its corners. On by default; off restores the band as a
/// carriageway sheet 6 mm over the datum (under the drawn asphalt between its corners) and the
/// corner-only lift.
static STREETSCAPE_PAINT_OVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_streetscape_paint_over(on: bool) {
    STREETSCAPE_PAINT_OVER.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn streetscape_paint_over() -> bool {
    STREETSCAPE_PAINT_OVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--no-far-walk-yield` for every street world this process builds: the far and coarse
/// street levels (seen past about 220 m and 1.2 km) leave out a walk where the near level
/// yields it (to another roadway or pad) and narrow it where the near level narrows it (to a
/// busier walk alongside), so it does not lie over the other paving at distance. On by
/// default; off restores every walk drawn whole at its full width there.
static FAR_WALK_YIELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_far_walk_yield(on: bool) {
    FAR_WALK_YIELD.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn far_walk_yield() -> bool {
    FAR_WALK_YIELD.load(std::sync::atomic::Ordering::Relaxed)
}

/// The street datum's and the walk's lifts over the survey, game metres: with the
/// one ground (`one_ground`, eo-data `one_ground`), the datum on the open ground
/// (`open_ground_lift`) and the walk the standard kerb section over it (`section`:
/// the gutter's depth under the datum, the kerb face over the gutter, the kerb top's
/// fall to the walk); off, the ported `roadLift` and `footwayLiftM` as before.
fn street_lifts(one_ground: bool, legacy_road_lift: f64, legacy_footway_lift: f64, open_ground_lift: f64, section: [f64; 3]) -> (f64, f64) {
    let [gutter, face, fall] = section;
    if one_ground { (open_ground_lift, open_ground_lift - gutter + face + fall) } else { (legacy_road_lift, legacy_footway_lift) }
}

/// (`--one-ground`, eo-data `one_ground`) What the landmarks and the relief read of the
/// street's ground from the options table (`options` and `derived`): the fill the datum stood
/// on over the open ground before (`roadLift - openGroundLiftM`) and how far the one ground
/// holds the carpet under its datum (`gutterDepth` and `ground::UNDER_PAVING_M`,
/// `StreetWorld::terrain_cap`).
fn publish_one_ground(o: &Value, d: &Value) -> Result<()> {
    eo_data::one_ground::publish_street_fill(num(o, "roadLift")? - num(d, "openGroundLiftM")?);
    eo_data::one_ground::publish_carpet_hold(num(o, "gutterDepth")? + crate::ground::UNDER_PAVING_M);
    Ok(())
}

fn num(v: &Value, key: &str) -> Result<f64> {
    v.get(key).and_then(|x| x.as_f64()).ok_or_else(|| anyhow!("street-options.json: no number \"{key}\""))
}
fn flag(v: &Value, key: &str) -> Result<bool> {
    v.get(key).and_then(|x| x.as_bool()).ok_or_else(|| anyhow!("street-options.json: no boolean \"{key}\""))
}
fn set(v: &Value, key: &str) -> Result<HashSet<String>> {
    Ok(v.get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow!("street-options.json: no list \"{key}\""))?
        .iter()
        .filter_map(|s| s.as_str().map(str::to_string))
        .collect())
}

impl StreetOptions {
    /// (`--one-ground`) Publish the fill the street datum stood on over the open ground
    /// (eo-data `one_ground::publish_street_fill`) from the options table, before any
    /// landmark reads the street's lift: eo-app calls it before any world is built.
    pub fn publish_street_fill() -> Result<()> {
        let root: Value = serde_json::from_str(OPTIONS_JSON)?;
        let o = root.get("options").ok_or_else(|| anyhow!("street-options.json: no options"))?;
        let d = root.get("derived").ok_or_else(|| anyhow!("street-options.json: no derived"))?;
        publish_one_ground(o, d)
    }

    pub(crate) fn blend_sidewalk_edges(&self) -> bool {
        self.sidewalk_blend || (self.streetscape && self.surveyed_frontages)
    }

    pub fn load() -> Result<Self> {
        let mut options = Self::parse(OPTIONS_JSON)?;
        if !std::env::args_os().any(|arg| arg == "--no-surveyed-junction") {
            if let Some(path) = std::env::var_os("EO_SURVEYED_JUNCTION") {
                let survey = crate::mesh::surveyed_junction::Survey::read(Path::new(&path))?;
                options.surveyed_junction = Some(std::sync::Arc::new(survey));
            }
        }
        if let Ok(v) = std::env::var("EO_SIDEWALK_BLEND") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.sidewalk_blend = true,
                "0" | "false" | "off" | "no" => options.sidewalk_blend = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_DRIVEWAY_CUTS") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.driveway_cuts = true,
                "0" | "false" | "off" | "no" => options.driveway_cuts = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_REAL_PAVING") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.real_paving = true,
                "0" | "false" | "off" | "no" => options.real_paving = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_SWITCHBACK_STREETS") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.switchback_streets = true,
                "0" | "false" | "off" | "no" => options.switchback_streets = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_REAL_SWITCHBACKS") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.real_switchbacks = true,
                "0" | "false" | "off" | "no" => options.real_switchbacks = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_UNDERPASS_BRIDGE_FIX") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.underpass_bridge_fix = true,
                "0" | "false" | "off" | "no" => options.underpass_bridge_fix = false,
                _ => {}
            }
        }
        if let Ok(v) = std::env::var("EO_FILLMORE_GEARY_DETAIL") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => options.fillmore_geary_detail = true,
                "0" | "false" | "off" | "no" => options.fillmore_geary_detail = false,
                _ => {}
            }
        }
        // Honor explicit CLI kill switches `--streetscape`, `--sidewalk-blend`,
        // `--driveway-cuts`, `--real-paving`, `--switchback-streets`,
        // `--real-switchbacks`, and `--underpass-bridge-fix` (last flag wins).
        for arg in std::env::args_os() {
            if arg == "--streetscape" {
                options.streetscape = true;
            } else if arg == "--no-streetscape" {
                options.streetscape = false;
            } else if arg == "--sidewalk-blend" {
                options.sidewalk_blend = true;
            } else if arg == "--no-sidewalk-blend" {
                options.sidewalk_blend = false;
            } else if arg == "--surveyed-frontages" {
                options.surveyed_frontages = true;
            } else if arg == "--no-surveyed-frontages" {
                options.surveyed_frontages = false;
            } else if arg == "--bike-separators" {
                options.bike_separators = true;
            } else if arg == "--no-bike-separators" {
                options.bike_separators = false;
            } else if arg == "--driveway-cuts" {
                options.driveway_cuts = true;
            } else if arg == "--no-driveway-cuts" {
                options.driveway_cuts = false;
            } else if arg == "--real-paving" {
                options.real_paving = true;
            } else if arg == "--no-real-paving" {
                options.real_paving = false;
            } else if arg == "--switchback-streets" {
                options.switchback_streets = true;
            } else if arg == "--no-switchback-streets" {
                options.switchback_streets = false;
            } else if arg == "--real-switchbacks" {
                options.real_switchbacks = true;
            } else if arg == "--no-real-switchbacks" {
                options.real_switchbacks = false;
            } else if arg == "--ground-banks" {
                options.ground_banks = true;
            } else if arg == "--no-ground-banks" {
                options.ground_banks = false;
            } else if arg == "--underpass-bridge-fix" {
                options.underpass_bridge_fix = true;
            } else if arg == "--no-underpass-bridge-fix" {
                options.underpass_bridge_fix = false;
            } else if arg == "--fillmore-geary-detail" {
                options.fillmore_geary_detail = true;
            } else if arg == "--no-fillmore-geary-detail" {
                options.fillmore_geary_detail = false;
            }
        }
        Ok(options)
    }

    pub fn load_file(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&s)
    }

    pub fn parse(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)?;
        let o = root.get("options").ok_or_else(|| anyhow!("street-options.json: no options"))?;
        let d = root.get("derived").ok_or_else(|| anyhow!("street-options.json: no derived"))?;
        let l = root.get("lists").ok_or_else(|| anyhow!("street-options.json: no lists"))?;
        let w = root.get("centreLineWarrant").ok_or_else(|| anyhow!("street-options.json: no centreLineWarrant"))?;
        let lwl = d.get("lineWidthLocalM").and_then(|x| x.as_array()).ok_or_else(|| anyhow!("no lineWidthLocalM"))?;
        let ca = CaStandards::bundled()?;
        // (`--one-ground`, eo-data `one_ground`) the street datum on the open ground's own
        // lift, and the walk its kerb over the road by the kerb's construction (the
        // `footwayLift` rule `standards_check` holds the JSON's value to); off, as exported.
        let open_ground_lift = num(d, "openGroundLiftM")?;
        let legacy_road_lift = num(o, "roadLift")?;
        publish_one_ground(o, d)?;
        let section = [num(o, "gutterDepth")?, num(o, "curbFaceHeight")?, num(o, "curbTopFall")?];
        let (road_lift, footway_lift) = street_lifts(eo_data::one_ground::on(), legacy_road_lift, num(d, "footwayLiftM")?, open_ground_lift, section);
        let built = Self {
            driveway: crate::driveway::Dimensions::load(&ca)?,
            pavement_repairs: PAVEMENT_REPAIRS.load(std::sync::atomic::Ordering::Relaxed),
            surveyed_junction: None,
            road_lift,
            cross_slope: num(o, "crossSlope")?,
            gutter_width: num(o, "gutterWidth")?,
            gutter_depth: num(o, "gutterDepth")?,
            curb_face_height: num(o, "curbFaceHeight")?,
            curb_top_width: num(o, "curbTopWidth")?,
            curb_top_fall: num(o, "curbTopFall")?,
            sidewalk_cross_slope: num(o, "sidewalkCrossSlope")?,
            min_sidewalk_width: num(o, "minSidewalkWidth")?,
            vehicle_width_max: ca.metric("vehicle-width-max")?,
            verge_reach: num(o, "vergeReach")?,
            verge_grade_tan: num(o, "vergeGradeTan")?,
            verge_min_reach: num(o, "vergeMinReach")?,
            verge_max_drop: num(o, "vergeMaxDrop")?,
            verge_undercut: num(o, "vergeUndercut")?,
            ground_sink: num(o, "groundSink")?,
            frontage_reach: num(o, "frontageReach")?,
            frontage_step: num(o, "frontageStep")?,
            frontage_past_line: num(o, "frontagePastLine")?,
            max_step: num(o, "maxStep")?,
            node_snap: num(o, "nodeSnap")?,
            infer_nodes: flag(o, "inferNodes")?,
            corner_radius: num(o, "cornerRadius")?,
            corner_min_angle_deg: num(o, "cornerMinAngleDeg")?,
            corner_max_angle_deg: num(o, "cornerMaxAngleDeg")?,
            corner_arc_step_deg: num(o, "cornerArcStepDeg")?,
            ramp_width: num(o, "rampWidth")?,
            ramp_target_slope: num(o, "rampTargetSlope")?,
            ramp_run: num(o, "rampRun")?,
            ramp_flare_run: num(o, "rampFlareRun")?,
            ramp_lip_height: num(o, "rampLipHeight")?,
            ramp_lift: num(o, "rampLift")?,
            marking_lift: num(o, "markingLift")?,
            junction_paint_lift: num(o, "junctionPaintLift")?,
            edge_line_width: num(o, "edgeLineWidth")?,
            centre_line_width: num(o, "centreLineWidth")?,
            centre_line_gap: num(o, "centreLineGap")?,
            lane_line_width: num(o, "laneLineWidth")?,
            dash_mark: num(o, "dashMark")?,
            dash_gap: num(o, "dashGap")?,
            dash_mark_fast: num(o, "dashMarkFast")?,
            dash_gap_fast: num(o, "dashGapFast")?,
            twltl_dash_mark: num(o, "twltlDashMark")?,
            twltl_dash_gap: num(o, "twltlDashGap")?,
            min_marked_half_width: num(o, "minMarkedHalfWidth")?,
            parking_lanes: flag(o, "parkingLanes")?,
            parking_max_class_rank: num(o, "parkingMaxClassRank")?,
            parking_max_lane_width: num(o, "parkingMaxLaneWidth")?,
            parking_moving_lane_min: num(o, "parkingMovingLaneMin")?,
            parking_min_width: num(o, "parkingMinWidth")?,
            parking_max_width: num(o, "parkingMaxWidth")?,
            parking_line_width: num(o, "parkingLineWidth")?,
            parking_stall_pitch: num(o, "parkingStallPitch")?,
            edge_line_min_class_rank: num(o, "edgeLineMinClassRank")?,
            crosswalk_band_depth: num(o, "crosswalkBandDepth")?,
            crosswalk_edge_inset: num(o, "crosswalkEdgeInset")?,
            crosswalk_clearance: num(o, "crosswalkClearance")?,
            stop_bar_depth: num(o, "stopBarDepth")?,
            stop_bar_clearance: num(o, "stopBarClearance")?,
            stop_bar_edge_inset: num(o, "stopBarEdgeInset")?,
            marking_box_clearance: num(o, "markingBoxClearance")?,
            marking_solid_approach: num(o, "markingSolidApproach")?,
            crossing_stripe_pitch: num(o, "crossingStripePitch")?,
            crossing_stripe_width: num(o, "crossingStripeWidth")?,
            crossing_min_stripes: num(o, "crossingMinStripes")?,
            driving_side_sign: num(o, "drivingSideSign")?,
            pave_grade_separated: flag(o, "paveGradeSeparated")?,
            yield_clear_fraction: num(o, "yieldClearFraction")?,
            presentation_duplicate_cover: num(o, "presentationDuplicateCover")?,
            presentation_duplicate_half_slack: num(o, "presentationDuplicateHalfSlack")?,
            exclude_highways: set(l, "excludeHighways")?,
            unmarked_highways: set(l, "unmarkedHighways")?,
            centre_shall_lanes: num(w, "shallLanes")?,
            centre_traveled_way_min: num(w, "traveledWayMin")?,
            centre_may_traveled_way_min: num(w, "mayTraveledWayMin")?,
            footway_lift,
            open_ground_lift,
            frontage_lift: num(d, "frontageLiftM")?,
            sidewalk_clear_path_min: num(d, "sidewalkClearPathMinM")?,
            twltl_solid_to_broken: num(d, "twltlSolidToBrokenSeparationM")?,
            line_width_local: [
                lwl.first().and_then(|x| x.as_f64()).ok_or_else(|| anyhow!("lineWidthLocalM"))?,
                lwl.get(1).and_then(|x| x.as_f64()).ok_or_else(|| anyhow!("lineWidthLocalM"))?,
            ],
            walk_probe_m: num(d, "walkProbeM")?,
            bank_step_m: num(d, "bankStepM")?,
            bank_reach_m: num(d, "bankReachM")?,
            ramp_running_slope_max: num(d, "rampRunningSlopeMax")?,
            multi_lane_two_way: root
                .get("multiLaneTwoWay")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow!("street-options.json: no multiLaneTwoWay"))?
                .iter()
                .filter_map(|v| v.as_u64())
                .collect(),
            floor_probe_stations: num(d, "floorProbeStations")? as usize,
            front_grade_max_relief_m: num(d, "frontGradeMaxReliefM")?,
            front_clamp_m: num(d, "frontClampM")?,
            archetype_foundation_skirt_m: num(d, "archetypeFoundationSkirtM")?,
            foundation_embed_m: num(d, "foundationEmbedM")?,
            structures: None,
            landings: vec![],
            tapers: tapers(),
            bikeways: bikeways(),
            bike_lane_green: bike_lane_green(),
            survey_parking: survey_parking(),
            midblock: midblock(),
            lot_surface: lot_surface(),
            lot_oil: lot_oil(),
            kerb_stalls: kerb_stalls(),
            streetscape: streetscape(),
            auto_merge_gaps: auto_merge_gaps(),
            procedural_signs: procedural_signs(),
            streetscape_traffic_laws: streetscape_traffic_laws(),
            market_brick: market_brick(),
            sidewalk_blend: sidewalk_blend(),
            surveyed_frontages: surveyed_frontages(),
            bike_separators: bike_separators(),
            driveway_cuts: driveway_cuts(),
            real_paving: real_paving(),
            switchback_streets: switchback_streets(),
            real_switchbacks: real_switchbacks(),
            urban_curb_edges: urban_curb_edges(),
            underpass_bridge_fix: true,
            fillmore_geary_detail: true,
            ground_banks: false,
        };
        if gutter_pan() { built.with_gutter_pan() } else { Ok(built) }
    }

    /// `--gutter-pan`: the gutter pan from the standards table (`set_gutter_pan`).
    pub fn with_gutter_pan(mut self) -> Result<Self> {
        let rb = eo_data::standards::Rulebook::bundled("us-ca-sf")?;
        let width = rb.gutter_width()?;
        let depth = width * rb.gutter_cross_slope()?;
        // `footwayLiftM` is derived (roadLift - gutterDepth + curbFaceHeight + curbTopFall,
        // `standards_check`): the walk follows the deeper invert down; the road stays.
        self.footway_lift -= depth - self.gutter_depth;
        self.gutter_width = width;
        self.gutter_depth = depth;
        Ok(self)
    }

    /// The same options with the grade-separated roads' joins (`None` and an
    /// empty set both leave the street as it is without them).
    pub fn with_structures(mut self, joins: Option<std::sync::Arc<crate::joins::StructureJoins>>) -> Self {
        self.structures = joins.filter(|j| !j.is_empty());
        self
    }

    /// Cache tag for overlays that change the drawn street surface.
    /// The tag is empty when both overlays are absent.
    pub fn structures_tag(&self) -> String {
        let mut tag = match &self.structures {
            Some(j) => {
                use std::hash::{Hash, Hasher};
                let mut digest = std::collections::hash_map::DefaultHasher::new();
                for (at, rise) in &self.landings {
                    [at[0], at[1], rise.to, rise.grade].map(f64::to_bits).hash(&mut digest);
                }
                format!("street-structure-joins-v1:{:016x}:surface-v2:{:016x}", j.digest(), digest.finish())
            },
            None => String::new(),
        };
        if let Some(survey) = &self.surveyed_junction {
            tag.push_str(&format!(":surveyed-junction-v1:{:016x}", survey.digest));
        }
        // the switches that move kerbs or cut ramps (`--street-tapers`, `--survey-parking`,
        // `--midblock-crossings`): their own keys; none of them on, the key as before
        for (on, name) in [
            (self.tapers, "tapers-v1"),
            (self.survey_parking, "survey-parking-v1"),
            (self.midblock, "midblock-v1"),
            (self.lot_surface, "lot-surface-v1"),
            (self.lot_surface && self.lot_oil, "lot-oil-v1"),
            (self.kerb_stalls, "kerb-stalls-v1"),
            (self.streetscape, "streetscape-v1"),
            (self.streetscape && !self.auto_merge_gaps, "no-auto-merge-v1"),
            (self.streetscape && !self.procedural_signs, "no-procedural-signs-v1"),
            (self.streetscape && !self.streetscape_traffic_laws, "no-streetscape-traffic-laws-v1"),
            (self.sidewalk_blend, "sidewalk-blend-v1"),
            (self.surveyed_frontages, "surveyed-frontages-v1"),
            (self.bike_separators, "bike-separators-v1"),
            (self.driveway_cuts, "driveway-cuts-v1"),
            (self.real_paving, "real-paving-v1"),
            (self.switchback_streets, "switchback-streets-v1"),
            (self.real_switchbacks && !self.streetscape, "real-switchbacks-v1"),
            (self.urban_curb_edges, "urban-curb-edges-v1"),
            (!self.fillmore_geary_detail, "no-fillmore-geary-detail-v1"),
            (self.ground_banks, "ground-banks-v2"),
        ] {
            if on {
                tag.push_str(if tag.is_empty() { "street:" } else { ":" });
                tag.push_str(name);
            }
        }
        tag
    }

    /// `curbTopY` (street-surface-v2.js): kerb top above the gutter invert.
    pub fn curb_top_y(&self, datum: f64) -> f64 {
        datum - self.gutter_depth + self.curb_face_height
    }

    /// `crossSectionY`: carriageway height at lateral offset `u`.
    pub fn cross_section_y(&self, datum: f64, u: f64, half: f64) -> f64 {
        let a = u.abs().min(half);
        let crown = self.cross_slope * half;
        let gutter_start = (half - self.gutter_width).max(0.0);
        if a <= gutter_start {
            return datum + crown * (1.0 - a / half);
        }
        let lip = datum + crown * (1.0 - gutter_start / half);
        let invert = datum - self.gutter_depth;
        let t = (a - gutter_start) / (half - gutter_start).max(1e-6);
        lip + (invert - lip) * t
    }

    /// `sectionOffsets`: lateral stations of the carriageway, -half..+half.
    pub fn section_offsets(&self, half: f64) -> Vec<f64> {
        let g = (half - self.gutter_width).max(0.0);
        if g <= 0.05 { vec![-half, 0.0, half] } else { vec![-half, -g, 0.0, g, half] }
    }

    /// `footwayRiseAt`: finished footway above the kerb top `dist` back from the kerb line.
    pub fn footway_rise_at(&self, dist: f64) -> f64 {
        let d = dist.max(0.0);
        if d <= self.curb_top_width {
            return self.curb_top_fall * (d / self.curb_top_width.max(1e-6));
        }
        self.curb_top_fall + self.sidewalk_cross_slope * (d - self.curb_top_width)
    }

    /// `sidewalkSurfaceY`.
    pub fn sidewalk_surface_y(&self, datum: f64, u: f64, half: f64) -> f64 {
        let a = u.abs();
        let top = self.curb_top_y(datum);
        if a <= half { top } else { top + self.footway_rise_at(a - half) }
    }

    /// `gradedBankReach`.
    pub fn graded_bank_reach(&self, drop: f64) -> f64 {
        let full = self.verge_reach.max(0.0);
        if self.verge_grade_tan <= 1e-3 {
            return full;
        }
        let min = self.verge_min_reach.clamp(0.0, full);
        if drop <= 0.0 {
            return min;
        }
        (drop / self.verge_grade_tan).clamp(min, full)
    }
}

/// One option the JS reads through `caMetric`, re-derived here from the cited
/// table: (option, value in street-options.json, value from the table, how).
#[derive(Clone, Debug)]
pub struct StandardCheck {
    pub option: &'static str,
    pub js: f64,
    pub rust: f64,
    pub rule: &'static str,
}

/// Every caMetric-backed option, re-derived from the cited source with the
/// JS's own arithmetic. A "choice in range" (a value the JS states and checks
/// against a cited range with `caChoiceInRange`) is reported with `rust` = the
/// JS value when it lies inside the range, NaN when it does not.
pub fn standards_check(o: &StreetOptions, ca: &CaStandards) -> Result<Vec<StandardCheck>> {
    let mut out = vec![];
    let mut eq = |option, js: f64, rust: f64, rule| out.push(StandardCheck { option, js, rust, rule });
    let inside = |v: f64, lo: f64, hi: f64| if v >= lo - 1e-9 && v <= hi + 1e-9 { v } else { f64::NAN };
    let feet = 0.3048;
    let inch = feet / 12.0;
    // CA_CURB_FACE_HEIGHT_M: the SF 6 in curb read back to the whole inch.
    let curb = (ca.metric("curb-height-sf-standard")? / inch).round() * inch;
    eq("curbFaceHeight", o.curb_face_height, curb, "curb-height-sf-standard, to the whole inch");
    eq(
        "gutterWidth",
        o.gutter_width,
        inside(o.gutter_width, ca.metric_key("gutter-width-sf", "min")?, ca.metric_key("gutter-width-sf", "max")?),
        "choice inside gutter-width-sf",
    );
    eq("sidewalkCrossSlope", o.sidewalk_cross_slope, ca.metric_key("sidewalk-cross-slope-sf", "designMax")?, "sidewalk-cross-slope-sf designMax");
    eq("rampWidth", o.ramp_width, inside(o.ramp_width, ca.metric_key("curb-ramp-width", "sfMin")?, f64::INFINITY), "choice >= curb-ramp-width sfMin");
    eq(
        "rampTargetSlope",
        o.ramp_target_slope,
        inside(
            o.ramp_target_slope,
            ca.metric_key("curb-ramp-running-slope-sf", "designMin")?,
            ca.metric_key("curb-ramp-running-slope-sf", "designMax")?,
        ),
        "choice inside curb-ramp-running-slope-sf design range",
    );
    let rise = curb - o.ramp_lip_height - o.ramp_lift;
    eq("rampRun", o.ramp_run, rise / o.ramp_target_slope, "curb rise / rampTargetSlope");
    eq("rampFlareRun", o.ramp_flare_run, rise / ca.metric_key("curb-ramp-flare-slope", "sfDesignMax")?, "curb rise / curb-ramp-flare-slope sfDesignMax");
    let (lw0, lw1) = (ca.metric_key("line-width-local", "min")?, ca.metric_key("line-width-local", "max")?);
    eq("lineWidthLocal.min", o.line_width_local[0], lw0, "line-width-local min");
    eq("lineWidthLocal.max", o.line_width_local[1], lw1, "line-width-local max");
    eq("edgeLineWidth", o.edge_line_width, inside(o.edge_line_width, lw0, lw1), "choice inside line-width-local");
    eq("laneLineWidth", o.lane_line_width, inside(o.lane_line_width, lw0, lw1), "choice inside line-width-local");
    eq("centreLineWidth", o.centre_line_width, lw1, "line-width-local max (CENTRE_LINE_WIDTH_M)");
    eq("centreLineGap", o.centre_line_gap, ca.metric("double-yellow-spacing")? + lw1, "double-yellow-spacing + stroke");
    eq("dashMark", o.dash_mark, ca.metric_key("broken-line-pattern-le40mph", "line")?, "broken-line-pattern-le40mph line");
    eq("dashGap", o.dash_gap, ca.metric_key("broken-line-pattern-le40mph", "gap")?, "broken-line-pattern-le40mph gap");
    eq("dashMarkFast", o.dash_mark_fast, ca.metric_key("broken-line-pattern-ge45mph", "line")?, "broken-line-pattern-ge45mph line");
    eq("dashGapFast", o.dash_gap_fast, ca.metric_key("broken-line-pattern-ge45mph", "gap")?, "broken-line-pattern-ge45mph gap");
    eq("twltlDashMark", o.twltl_dash_mark, ca.metric_key("twltl-markings", "brokenLine")?, "twltl-markings brokenLine");
    eq("twltlDashGap", o.twltl_dash_gap, ca.metric_key("twltl-markings", "brokenGap")?, "twltl-markings brokenGap");
    eq("twltlSolidToBroken", o.twltl_solid_to_broken, ca.metric_key("twltl-markings", "solidToBrokenSeparation")?, "twltl-markings solidToBrokenSeparation");
    let lane = ca.metric_key("parking-space-marking-layout", "laneWidth")?;
    eq("parkingMinWidth", o.parking_min_width, lane - 0.005, "parking-space-marking-layout laneWidth - 5 mm");
    eq("parkingMaxWidth", o.parking_max_width, lane, "parking-space-marking-layout laneWidth");
    eq("parkingLineWidth", o.parking_line_width, lw0, "line-width-local min");
    eq("crosswalkBandDepth", o.crosswalk_band_depth, inside(o.crosswalk_band_depth, ca.metric_key("crosswalk-min-width", "general")?, f64::INFINITY), "choice >= crosswalk-min-width");
    let lim = (ca.metric_key("limit-line-width", "min")?, ca.metric_key("limit-line-width", "max")?);
    eq("stopBarDepth", o.stop_bar_depth, inside(o.stop_bar_depth, lim.0, lim.1), "choice inside limit-line-width");
    eq("stopBarClearance", o.stop_bar_clearance, ca.metric_key("limit-line-setback-from-crosswalk", "minFromCrosswalk")?, "limit-line-setback-from-crosswalk");
    let bar = ca.metric_range("crosswalk-continental-bars", "barWidth")?;
    let space = ca.metric_range("crosswalk-continental-bars", "spacing")?;
    eq("crossingStripeWidth", o.crossing_stripe_width, bar[1], "crosswalk-continental-bars barWidth max");
    eq("crossingStripePitch", o.crossing_stripe_pitch, bar[1] + inside(bar[1], space[0], space[1]), "bar + a space inside crosswalk-continental-bars spacing");
    eq("centreLineWarrant.shallLanes", o.centre_shall_lanes, ca.metric_key("centerline-warrant", "shallLanes")?, "centerline-warrant");
    eq("centreLineWarrant.traveledWayMin", o.centre_traveled_way_min, ca.metric_key("centerline-warrant", "traveledWayMin")?, "centerline-warrant");
    eq("centreLineWarrant.mayTraveledWayMin", o.centre_may_traveled_way_min, ca.metric_key("centerline-warrant", "mayTraveledWayMin")?, "centerline-warrant");
    eq("rampRunningSlopeMax", o.ramp_running_slope_max, ca.metric("ramp-running-slope-max")?, "ramp-running-slope-max");
    eq("sidewalkClearPathMin", o.sidewalk_clear_path_min, ca.metric_key("sidewalk-throughway-zone-sf", "alleyOrAdaMin")?, "sidewalk-throughway-zone-sf alleyOrAdaMin");
    // ground-datum.js footwayLiftM / openGroundLiftM from the construction.
    eq("footwayLift", o.footway_lift, o.road_lift - o.gutter_depth + o.curb_face_height + o.curb_top_fall, "footwayLiftM(roadLift, gutterDepth, curbFaceHeight, curbTopFall)");
    eq("groundSink", o.ground_sink, -o.open_ground_lift, "openGroundSinkM = -openGroundLiftM");
    Ok(out)
}

#[cfg(test)]
mod gutter_pan_tests {
    use super::*;

    /// `--gutter-pan`: the pan's width and drop are the standards table's
    /// (`gutter-pan-state-highway`), the kerb face stays SF's 6 in over the new
    /// invert, the road datum stays, and the derived walk level still obeys
    /// `footwayLiftM` (every row of `standards_check` that held off holds on).
    #[test]
    fn gutter_pan_reads_the_standards_and_keeps_the_kerb() {
        let off = StreetOptions::load().unwrap();
        let on = off.clone().with_gutter_pan().unwrap();
        let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").unwrap();
        let (w, s) = (rb.gutter_width().unwrap(), rb.gutter_cross_slope().unwrap());
        assert!((on.gutter_width - w).abs() < 1e-9 && (on.gutter_depth - w * s).abs() < 1e-9);
        assert!((w - 0.6096).abs() < 0.002 && (w * s - 0.0508).abs() < 0.001, "2 ft at 8.33 %: {w} m, {} m", w * s);
        assert_eq!(on.road_lift, off.road_lift);
        let datum = 10.0;
        let kerb = |o: &StreetOptions| o.curb_top_y(datum) - o.cross_section_y(datum, 100.0, 5.0);
        assert!((kerb(&on) - kerb(&off)).abs() < 1e-9 && (kerb(&on) - on.curb_face_height).abs() < 1e-9);
        assert!((on.footway_lift - (off.footway_lift - (on.gutter_depth - off.gutter_depth))).abs() < 1e-9);
        let ca = CaStandards::bundled().unwrap();
        let held = |o: &StreetOptions| -> Vec<&'static str> {
            standards_check(o, &ca).unwrap().into_iter().filter(|c| (c.js - c.rust).abs() < 1e-6).map(|c| c.option).collect()
        };
        let (h_off, h_on) = (held(&off), held(&on));
        assert!(h_off.iter().all(|o| h_on.contains(o)), "off {h_off:?} on {h_on:?}");
    }
}

#[cfg(test)]
mod one_ground_tests {
    use super::*;

    /// (`--one-ground`) The datum on the open ground and the walk the kerb section over it;
    /// off, the table's lifts unchanged. Read from the shipped table, so the walk stands the
    /// same height over the road either way (only the fill under the street goes).
    #[test]
    fn the_one_ground_puts_the_datum_on_the_open_ground_and_keeps_the_kerb_section() {
        let root: Value = serde_json::from_str(OPTIONS_JSON).unwrap();
        let (o, d) = (&root["options"], &root["derived"]);
        let (road, walk, open) = (num(o, "roadLift").unwrap(), num(d, "footwayLiftM").unwrap(), num(d, "openGroundLiftM").unwrap());
        let section = [num(o, "gutterDepth").unwrap(), num(o, "curbFaceHeight").unwrap(), num(o, "curbTopFall").unwrap()];
        assert_eq!(street_lifts(false, road, walk, open, section), (road, walk));
        let (r1, w1) = street_lifts(true, road, walk, open, section);
        assert_eq!(r1, open);
        assert!(((w1 - r1) - (walk - road)).abs() < 1e-9, "the kerb section over the datum: {} against {}", w1 - r1, walk - road);
    }
}
