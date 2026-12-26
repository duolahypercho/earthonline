//! Real-world architectural facades and rooftops (`R1–R7`) for the Fillmore St
//! Bridge & Geary Blvd corridor (Steiner St to Webster St, 340 m).
//!
//! Grounded directly in OpenStreetMap / SF City surveyed building footprints
//! (`public/data/sf/sf-city.json.gz`, `sf-footprints.json.gz`), 2023 USGS LiDAR
//! heights (`sf-building-record.json.gz`), public-domain USGS NAIP aerial
//! orthophotos (`R1–R7` rooftop layouts), and Wikimedia Commons CC-BY-SA street
//! & storefront reference photographs (visual reference only; zero Google imagery).
//!
//! Every surface uses shared 4K `kit-material-specs.json` materials routed
//! through `eo_render::cc0::kit_class()` and global `F_GLASS` Fresnel glazing:
//! - `R3` The Fillmore Auditorium (`sf-building-32964237`, 1805 Geary): buff-tan
//!   Roman brick (`brick-buff`), grand arched 2nd & 3rd-floor windows with round
//!   cast-stone medallions (`cast-stone-trim`), projecting dark-bronze Edwardian
//!   dentil cornice (`painted-steel`), deep burgundy-maroon continuous awnings
//!   (`awning-canvas`), bright white elastomeric flat roof (`membrane-roof`) +
//!   concert exhaust vents, and angled black/gold corner marquee (`THE FILLMORE`).
//! - `R1` AMC Kabuki 8 Cinema (`sf-building-118481248`, 1881 Post): warm cream/tan
//!   vertical ribbed precast concrete upper box (`concrete-precast`) with dark
//!   bronze mullions, forest-green ribbed ground-floor base (`painted-concrete`),
//!   storefront entrance glazing (`glass-storefront`), bold red `AMC` signage
//!   (`signal-red`), light-grey TPO flat roof (`membrane-roof`), twin rooftop HVAC
//!   banks, dark theater projection penthouse, and Post-side atrium skylight truss.
//! - `R2` Kinokuniya Mall / Japan Center West (`sf-building-148481438`) & Webster
//!   Street Pedestrian Skybridge (`sf-building-148481441`): mid-century Japanese-
//!   modernist cream concrete arcade bays, dark mullions, ground retail,
//!   `sectional-garage-door` + vertical `PARK` underground garage blade sign at
//!   NE Webster & Geary, dark-grey commercial gravel roof (`asphalt-roof`) +
//!   parallel linear skylight/louver monitors, and elevated covered corrugated-
//!   metal skybridge roof (`corrugated-metal`) spanning Webster St.
//! - `R4` Fillmore Center Apartments & Retail (`sf-building-256763517`, `256763525`):
//!   postmodern beige stucco perimeter block (`painted-stucco`), recessed ground
//!   storefronts & awnings, bright white U-shaped courtyard residential roofs
//!   (`membrane-roof`), recessed courtyard lightwell parapet, and dark elevator
//!   overruns.
//! - `R5` Webster Tower & Terrace (`sf-building-256763516`, 1489 Webster):
//!   red-brick residential podium (`brick-running-bond`), rising 11-storey
//!   octagonal residential tower, signature octagonal stepped terracotta-red
//!   hipped/mansard crown roof (`clay-barrel-tile` + `terracotta`), and central
//!   grey mechanical penthouse. (Courtyard brick plaza & `:grass` lawn belong to
//!   `eo-landmarks`.)
//! - `R6` NW Fillmore-Geary Retail Strip (`sf-building-ds8411`, `263227360`,
//!   `263227362`, 1800–1850 Geary): 1–2 story retail storefronts with teal corner
//!   trim, roll-up retail shutters (`sectional-garage-door`), stepped warm tan-
//!   gravel & white roofs, low stucco parapets, compact AC units, and the NW
//!   corner monochrome B&W Fillmore portrait mural panel (`A5`) facing Fillmore St.
//! - `R7` NW West & SW West Blocks (`sf-building-263227931`, `197355959` &
//!   flanking corridor parcels `ds3552`, `261268624`): 3–4 story stucco/bay-window
//!   residential-over-retail blocks with flat gravel/concrete roofs, interior
//!   lightwells, stair penthouses, and screened HVAC decks.
//!
//! Kill switch: shares `--no-fillmore-geary-detail` / `--fillmore-geary-detail`
//! (default ON). Off restores the previous generic kit planner output bit-for-bit.

use crate::elevation::{PartArgs, Plan, Storey, arc_points, lift_part};
use crate::frame::{Basis, Edge, Frame, P2};
use crate::js::{J, json, truthy};
use std::cell::Cell;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch disabling Fillmore-Geary building overrides.
pub const SWITCH: &str = "--no-fillmore-geary-detail";
/// Explicit enable switch matching `eo-landmarks::fillmore_geary_detail`.
pub const ENABLE_SWITCH: &str = "--fillmore-geary-detail";

/// Extra-map marker set on plans modified by this module so `drawn_materials`
/// preserves exact NAIP/photo-matched finishes and `clutter` stays clear.
pub const AUTHORED_EXTRA_KEY: &str = "fillmoreGearyAuthored";

// ---------------------------------------------------------------------------
// Surveyed SF City building IDs (`sf-city.json.gz` / `sf-footprints.json.gz`)
// ---------------------------------------------------------------------------

/// R3: The Fillmore Auditorium (1805 Geary Blvd, SW corner, 1912).
pub const THE_FILLMORE_ID: &str = "sf-building-32964237";
/// R1: AMC Kabuki 8 Cinema (1881 Post St, NE corner, 1967).
pub const AMC_KABUKI_ID: &str = "sf-building-118481248";
/// R2: Kinokuniya Mall / Japan Center West (NE East, 1967).
pub const KINOKUNIYA_MALL_ID: &str = "sf-building-148481438";
/// R2: Webster Street Pedestrian Skybridge (Japan Center bridge over Webster St).
pub const WEBSTER_SKYBRIDGE_ID: &str = "sf-building-148481441";
/// R4: Fillmore Center Apartments & Retail (1475 Fillmore St, SE corner).
pub const FILLMORE_CENTER_ID: &str = "sf-building-256763517";
/// R4 companion: SE Fillmore retail perimeter immediately south of Fillmore Center.
pub const FILLMORE_CENTER_SOUTH_ID: &str = "sf-building-256763525";
/// R5: Webster Tower & Terrace (1489 Webster St, SE East, 1990).
pub const WEBSTER_TOWER_ID: &str = "sf-building-256763516";
/// R6: NW Corner Geary-facing 1-story retail strip (1800–1850 Geary + B&W mural flank).
pub const NW_RETAIL_GEARY_ID: &str = "sf-building-ds8411";
/// R6: NW Fillmore 2-story retail strip immediately north of corner (1633 Fillmore).
pub const NW_RETAIL_1633_ID: &str = "sf-building-263227360";
/// R6: NW Fillmore 2-story retail strip (1637 Fillmore).
pub const NW_RETAIL_1637_ID: &str = "sf-building-263227362";
/// R7: NW West residential-over-retail bay-window block (1640 Steiner St).
pub const NW_WEST_BLOCK_ID: &str = "sf-building-263227931";
/// R7: SW West residential-over-retail block (1835–1875 Geary, west of The Fillmore).
pub const SW_WEST_BLOCK_ID: &str = "sf-building-197355959";
/// R7 flanking: SW far-west Geary/Steiner retail block.
pub const SW_FAR_WEST_ID: &str = "sf-building-ds3552";
/// R7 flanking: SW Fillmore retail/residential block south of The Fillmore (1525–1539 Fillmore).
pub const SW_FILLMORE_SOUTH_ID: &str = "sf-building-261268624";

/// All building record IDs owned by the Fillmore-Geary R1–R7 corridor module.
pub const ALL_CORRIDOR_IDS: [&str; 14] = [
    THE_FILLMORE_ID,
    AMC_KABUKI_ID,
    KINOKUNIYA_MALL_ID,
    WEBSTER_SKYBRIDGE_ID,
    FILLMORE_CENTER_ID,
    FILLMORE_CENTER_SOUTH_ID,
    WEBSTER_TOWER_ID,
    NW_RETAIL_GEARY_ID,
    NW_RETAIL_1633_ID,
    NW_RETAIL_1637_ID,
    NW_WEST_BLOCK_ID,
    SW_WEST_BLOCK_ID,
    SW_FAR_WEST_ID,
    SW_FILLMORE_SOUTH_ID,
];

// ---------------------------------------------------------------------------
// Kill switch (CLI + process atomic + thread-local test isolation)
// ---------------------------------------------------------------------------

// 0 = read CLI args, 1 = forced off, 2 = forced on.
static GLOBAL_OVERRIDE: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static THREAD_OVERRIDE: Cell<u8> = const { Cell::new(0) };
}

/// Process-wide override for CLI wiring / tests.
pub fn set_enabled(on: bool) {
    GLOBAL_OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Clear any process-wide override, returning to CLI-driven behavior.
pub fn clear_override() {
    GLOBAL_OVERRIDE.store(0, Ordering::Relaxed);
}

/// Run `f` with a thread-local Fillmore-Geary buildings override so parallel
/// unit tests never race on global switch state.
pub fn with_enabled_override<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = THREAD_OVERRIDE.with(|c| c.replace(if on { 2 } else { 1 }));
    let _guard = Restore(prev);
    f()
}

/// Whether Fillmore-Geary R1–R7 architectural building overrides are active.
/// Default ON; `--no-fillmore-geary-detail` or `EO_FILLMORE_GEARY_DETAIL=0` turns them off cleanly.
pub fn enabled() -> bool {
    let tl = THREAD_OVERRIDE.with(|c| c.get());
    if tl == 1 {
        return false;
    }
    if tl == 2 {
        return true;
    }
    match GLOBAL_OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| {
                let mut on = true;
                if let Ok(v) = std::env::var("EO_FILLMORE_GEARY_DETAIL") {
                    match v.trim().to_ascii_lowercase().as_str() {
                        "1" | "true" | "on" | "yes" => on = true,
                        "0" | "false" | "off" | "no" => on = false,
                        _ => {}
                    }
                }
                for a in std::env::args_os() {
                    if a == SWITCH {
                        on = false;
                    } else if a == ENABLE_SWITCH {
                        on = true;
                    }
                }
                on
            })
        }
    }
}

/// Tag for `eo_kit::rules_cache_tag()` (empty when disabled).
pub fn cache_tag() -> String {
    if enabled() { "fillmore-geary-buildings-v1".into() } else { String::new() }
}

/// True when `id` is a Fillmore-Geary corridor building whose facade/roof is
/// authored by this module when enabled.
pub fn is_corridor_building(id: &str) -> bool {
    ALL_CORRIDOR_IDS.contains(&id)
}

/// True when `plan` has authored Fillmore-Geary finishes that should be
/// preserved intact through `drawn_materials` (skipping random roof finishes
/// and aerial-cast re-tinting).
pub fn is_authored_plan(plan: &Plan) -> bool {
    truthy(plan.extra.get(AUTHORED_EXTRA_KEY))
}

/// True when generic procedural facade/roof clutter should step aside for
/// bespoke Fillmore-Geary signage, awnings, murals, and rooftops.
pub fn suppresses_clutter(plan: &Plan) -> bool {
    is_authored_plan(plan)
}

/// Keep key Fillmore-Geary marquee / signage / mural / crown silhouette parts
/// visible across LOD 1 and LOD 2 (matching `grant_sign` in `lod.rs`).
pub fn keep_at_lod(kind: &str, slot: &str) -> bool {
    slot.starts_with("fg-")
        && matches!(
            kind,
            "blade-sign" | "blade-bracket" | "signband" | "sign-text" | "mural-frame" | "mural-tone" | "roof-crown" | "roof-monitor" | "roller-door"
        )
}

// ---------------------------------------------------------------------------
// Street-grid directional vectors (+X = Geary East, +Z = Fillmore South)
// ---------------------------------------------------------------------------

// Derived from surveyed Fillmore Bridge endpoints (-1193.7,-721.3) -> (-1188.4,-687.5):
// South vector (+5.3, +33.8) normalized = (+0.15491, +0.98793); East = (+0.98793, -0.15491).
const GEARY_EAST: [f64; 2] = [0.98793, -0.15491];
const FILLMORE_SOUTH: [f64; 2] = [0.15491, 0.98793];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dir {
    North,
    South,
    East,
    West,
    Other,
}

fn edge_dir(e: &Edge) -> Dir {
    let dot_e = e.n.x * GEARY_EAST[0] + e.n.z * GEARY_EAST[1];
    let dot_s = e.n.x * FILLMORE_SOUTH[0] + e.n.z * FILLMORE_SOUTH[1];
    if dot_s < -0.82 {
        Dir::North
    } else if dot_s > 0.82 {
        Dir::South
    } else if dot_e > 0.82 {
        Dir::East
    } else if dot_e < -0.82 {
        Dir::West
    } else {
        Dir::Other
    }
}

/// Returns +1.0 if increasing `s` along `basis` moves left-to-right when
/// looking at the exterior face (opposite `basis.n`), else -1.0.
fn viewer_lr_sign(basis: &Basis) -> f64 {
    // viewer forward = (-n.x, 0, -n.z), up = (0, 1, 0) => right = forward x up = (n.z, 0, -n.x)
    let dot = basis.u[0] * basis.n[1] - basis.u[1] * basis.n[0];
    if dot >= 0.0 { 1.0 } else { -1.0 }
}

// ---------------------------------------------------------------------------
// Public entry point called from `pipeline::plan_building`
// ---------------------------------------------------------------------------

/// Apply Fillmore-Geary R1–R7 real-world architectural facades and rooftops.
/// Returns `true` if the building was handled.
pub(crate) fn apply(plan: &mut Plan, frame: &Frame) -> bool {
    if !enabled() || !is_corridor_building(&plan.id) {
        return false;
    }
    let ok = match plan.id.as_str() {
        THE_FILLMORE_ID => build_the_fillmore(plan, frame),
        AMC_KABUKI_ID => build_amc_kabuki(plan, frame),
        KINOKUNIYA_MALL_ID => build_kinokuniya_mall(plan, frame),
        WEBSTER_SKYBRIDGE_ID => build_webster_skybridge(plan, frame),
        FILLMORE_CENTER_ID => build_fillmore_center(plan, frame),
        FILLMORE_CENTER_SOUTH_ID => build_fillmore_center_south(plan, frame),
        WEBSTER_TOWER_ID => build_webster_tower(plan, frame),
        NW_RETAIL_GEARY_ID => build_nw_retail_geary(plan, frame),
        NW_RETAIL_1633_ID => build_nw_retail_upper(plan, frame, true),
        NW_RETAIL_1637_ID => build_nw_retail_upper(plan, frame, false),
        NW_WEST_BLOCK_ID => enhance_nw_west_block(plan, frame),
        SW_WEST_BLOCK_ID => build_sw_west_block(plan, frame),
        SW_FAR_WEST_ID => build_sw_far_west(plan, frame),
        SW_FILLMORE_SOUTH_ID => build_sw_fillmore_south(plan, frame),
        _ => false,
    };
    if ok {
        plan.extra.insert(AUTHORED_EXTRA_KEY.into(), json!(true));
    }
    ok
}

// ---------------------------------------------------------------------------
// Shared geometry & architectural part helpers
// ---------------------------------------------------------------------------

fn reset_shell_plan(plan: &mut Plan, height: f64, roof_allowance: f64, storeys: &[(f64, &str)]) {
    let base_y = plan.base_y;
    let id = plan.id.clone();
    let seed = plan.seed.clone();
    let seed_hash = plan.seed_hash;
    *plan = Plan { id, seed, seed_hash, base_y, height, ..Plan::empty() };
    plan.envelope.wall_top = height;
    plan.envelope.roof_top = height;
    plan.envelope.height = height;
    plan.envelope.roof_plant_allowance = roof_allowance.max(2.0);
    let mut y = 0.0;
    for (idx, &(h, use_)) in storeys.iter().enumerate() {
        plan.storeys.push(Storey { index: idx, height: h, y0: y, y1: y + h, use_: use_.into(), extra: J::Null });
        y += h;
    }
}

fn register_materials(plan: &mut Plan, pairs: &[(&str, &str)]) {
    for &(slot, mat) in pairs {
        plan.materials.insert(slot.into(), mat.into());
    }
}

fn add_wall_prism_and_roof_slab(plan: &mut Plan, frame: &Frame, wall_slot: &str, roof_slot: &str, y0: f64, wall_top: f64) {
    if let Some(idx) = plan.add_prism(PartArgs {
        kind: "wall".into(),
        slot: wall_slot.into(),
        points: frame.polygon.clone(),
        y0,
        y1: wall_top,
        side_faces: Some(true),
        ..Default::default()
    }) {
        // Avoid coplanar Z-fighting with the dedicated roof-slab membrane cap.
        plan.parts[idx].top_cap = false;
    }
    if let Some(idx) = plan.add_prism(PartArgs {
        kind: "roof-slab".into(),
        slot: roof_slot.into(),
        points: frame.polygon.clone(),
        y0: (wall_top - 0.06).max(y0),
        y1: wall_top,
        side_faces: Some(false),
        ..Default::default()
    }) {
        plan.parts[idx].top_cap = true;
        plan.parts[idx].bottom_cap = false;
    }
}

/// Add a perimeter parapet ring around all edges of `frame` (cleanly inset inward
/// so zero vertices poke past the footprint) plus overhanging metal/stone coping.
fn add_perimeter_parapet(plan: &mut Plan, frame: &Frame, wall_slot: &str, coping_slot: &str, roof_y: f64, height: f64, thickness: f64) {
    let y0 = roof_y - 0.02;
    let y1 = roof_y + height;
    for e in &frame.edges {
        if e.length < 0.8 {
            continue;
        }
        plan.add_box(
            &e.basis,
            PartArgs::new("parapet", wall_slot, 0.0, e.length, y0, y1, -thickness, 0.0)
                .edge(e.index)
                .meta(json!({"roof": true})),
        );
        plan.add_box(
            &e.basis,
            PartArgs::new("coping", coping_slot, -0.02, e.length + 0.02, y1 - 0.01, y1 + 0.09, -thickness - 0.04, 0.05)
                .edge(e.index)
                .meta(json!({"roof": true})),
        );
    }
}

fn rect_inside_frame(frame: &Frame, px0: f64, px1: f64, pz0: f64, pz1: f64, margin: f64) -> bool {
    let cx = 0.5 * (px0 + px1);
    let cz = 0.5 * (pz0 + pz1);
    for (px, pz) in [
        (px0, pz0),
        (px1, pz0),
        (px1, pz1),
        (px0, pz1),
        (cx, pz0),
        (cx, pz1),
        (px0, cz),
        (px1, cz),
        (cx, cz),
    ] {
        let w = frame.to_world(px, pz);
        if !(frame.signed_distance(w.x, w.z) < -margin) {
            return false;
        }
    }
    true
}

/// Compute the maximum inscribed circle (center in plan coords, radius) inside `frame`.
fn largest_inscribed_circle(frame: &Frame) -> (f64, f64, f64) {
    let b = &frame.plan_bounds;
    let mut best_x = 0.5 * (b.min_x + b.max_x);
    let mut best_z = 0.5 * (b.min_z + b.max_z);
    let mut best_r = -1e9_f64;
    let nx = 24usize;
    let nz = 24usize;
    for ix in 1..nx {
        let px = b.min_x + (b.max_x - b.min_x) * (ix as f64 / nx as f64);
        for iz in 1..nz {
            let pz = b.min_z + (b.max_z - b.min_z) * (iz as f64 / nz as f64);
            let w = frame.to_world(px, pz);
            let clearance = -frame.signed_distance(w.x, w.z);
            if clearance > best_r {
                best_r = clearance;
                best_x = px;
                best_z = pz;
            }
        }
    }
    // Fine local refinement around the coarse optimum.
    let mut step = ((b.max_x - b.min_x).max(b.max_z - b.min_z) / 24.0).max(0.5);
    for _ in 0..5 {
        let (cx, cz) = (best_x, best_z);
        for dx in [-1.0, 0.0, 1.0] {
            for dz in [-1.0, 0.0, 1.0] {
                let px = cx + dx * step;
                let pz = cz + dz * step;
                let w = frame.to_world(px, pz);
                let clearance = -frame.signed_distance(w.x, w.z);
                if clearance > best_r {
                    best_r = clearance;
                    best_x = px;
                    best_z = pz;
                }
            }
        }
        step *= 0.5;
    }
    (best_x, best_z, best_r.max(0.0))
}

fn add_roof_box(plan: &mut Plan, frame: &Frame, kind: &str, slot: &str, px0: f64, px1: f64, y0: f64, y1: f64, pz0: f64, pz1: f64) -> bool {
    if !rect_inside_frame(frame, px0, px1, pz0, pz1, 0.25) {
        return false;
    }
    plan.add_box(
        &frame.basis,
        PartArgs::new(kind, slot, px0, px1, y0, y1, pz0, pz1).meta(json!({"roof": true})),
    )
    .is_some()
}

/// Find a safe roof rectangle near fractional plan coordinates `(fx, fz)` with
/// half-extents `(hx, hz)`, sliding slightly inward toward the inscribed center if needed.
fn find_safe_roof_rect(frame: &Frame, fx: f64, fz: f64, hx: f64, hz: f64, margin: f64) -> Option<(f64, f64, f64, f64)> {
    let b = &frame.plan_bounds;
    let tx = b.min_x + (b.max_x - b.min_x) * fx;
    let tz = b.min_z + (b.max_z - b.min_z) * fz;
    let (icx, icz, _) = largest_inscribed_circle(frame);
    for step in 0..=8 {
        let t = step as f64 / 8.0;
        let cx = tx + (icx - tx) * t;
        let cz = tz + (icz - tz) * t;
        if rect_inside_frame(frame, cx - hx, cx + hx, cz - hz, cz + hz, margin) {
            return Some((cx - hx, cx + hx, cz - hz, cz + hz));
        }
    }
    None
}

/// Add a curbed HVAC mechanical unit + top fan shroud + optional perimeter louver screen.
fn add_hvac_unit(
    plan: &mut Plan,
    frame: &Frame,
    px0: f64,
    px1: f64,
    pz0: f64,
    pz1: f64,
    roof_y: f64,
    height: f64,
    body_slot: &str,
    trim_slot: &str,
    screen_slot: Option<&str>,
) {
    if !rect_inside_frame(frame, px0 - 0.15, px1 + 0.15, pz0 - 0.15, pz1 + 0.15, 0.30) {
        return;
    }
    let y1 = roof_y + height;
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-curb", trim_slot, px0 - 0.08, px1 + 0.08, roof_y - 0.02, roof_y + 0.16, pz0 - 0.08, pz1 + 0.08)
            .meta(json!({"roof": true})),
    );
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-plant", body_slot, px0, px1, roof_y + 0.14, y1, pz0, pz1).meta(json!({"roof": true})),
    );
    let w = px1 - px0;
    let d = pz1 - pz0;
    let fan = (w.min(d) * 0.48).clamp(0.45, 1.4);
    let n_fans = ((w / (fan * 1.45)).floor() as usize).clamp(1, 4);
    for k in 0..n_fans {
        let cx = px0 + w * (k as f64 + 0.5) / n_fans as f64;
        let cz = 0.5 * (pz0 + pz1);
        plan.add_box(
            &frame.basis,
            PartArgs::new("roof-plant-detail", trim_slot, cx - fan * 0.45, cx + fan * 0.45, y1 - 0.01, y1 + 0.18, cz - fan * 0.45, cz + fan * 0.45)
                .meta(json!({"roof": true})),
        );
    }
    if let Some(ss) = screen_slot {
        let pad = 0.28;
        let sh = height + 0.26;
        let st = 0.09;
        if rect_inside_frame(frame, px0 - pad, px1 + pad, pz0 - pad, pz1 + pad, 0.25) {
            for (ax0, ax1, az0, az1) in [
                (px0 - pad, px1 + pad, pz0 - pad, pz0 - pad + st),
                (px0 - pad, px1 + pad, pz1 + pad - st, pz1 + pad),
                (px0 - pad, px0 - pad + st, pz0 - pad, pz1 + pad),
                (px1 + pad - st, px1 + pad, pz0 - pad, pz1 + pad),
            ] {
                plan.add_box(
                    &frame.basis,
                    PartArgs::new("roof-screen", ss, ax0, ax1, roof_y - 0.02, roof_y + sh, az0, az1).meta(json!({"roof": true})),
                );
            }
        }
    }
}

/// Add a stair/elevator bulkhead penthouse with coping cap and metal roof access door.
fn add_penthouse(
    plan: &mut Plan,
    frame: &Frame,
    px0: f64,
    px1: f64,
    pz0: f64,
    pz1: f64,
    roof_y: f64,
    height: f64,
    wall_slot: &str,
    cap_slot: &str,
) {
    if !rect_inside_frame(frame, px0 - 0.12, px1 + 0.12, pz0 - 0.12, pz1 + 0.12, 0.30) {
        return;
    }
    let y1 = roof_y + height;
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-penthouse", wall_slot, px0, px1, roof_y - 0.02, y1, pz0, pz1).meta(json!({"roof": true})),
    );
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-curb", cap_slot, px0 - 0.10, px1 + 0.10, y1 - 0.02, y1 + 0.12, pz0 - 0.10, pz1 + 0.10)
            .meta(json!({"roof": true})),
    );
    let cx = 0.5 * (px0 + px1);
    let dw = 0.92_f64.min((px1 - px0) * 0.42);
    let dh = (height - 0.30).clamp(1.2, 2.08);
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-plant-detail", cap_slot, cx - dw * 0.5, cx + dw * 0.5, roof_y + 0.04, roof_y + dh, pz1 - 0.01, pz1 + 0.06)
            .meta(json!({"roof": true})),
    );
}

/// Add a curbed linear glazed skylight monitor with metal mullions.
fn add_skylight_monitor(
    plan: &mut Plan,
    frame: &Frame,
    px0: f64,
    px1: f64,
    pz0: f64,
    pz1: f64,
    roof_y: f64,
    curb_h: f64,
    ridge_h: f64,
    frame_slot: &str,
    glass_slot: &str,
) {
    if !rect_inside_frame(frame, px0, px1, pz0, pz1, 0.35) {
        return;
    }
    let w = px1 - px0;
    let d = pz1 - pz0;
    let curb_top = roof_y + curb_h;
    plan.add_box(
        &frame.basis,
        PartArgs::new("roof-monitor", frame_slot, px0, px1, roof_y - 0.02, curb_top, pz0, pz1).meta(json!({"roof": true})),
    );
    // Pitched ridge glazing along the longer axis using a clean profile sweep.
    if w >= d {
        let mid_z = 0.5 * (pz0 + pz1);
        let prof = vec![
            [pz0 + 0.04, curb_top - 0.01],
            [mid_z, curb_top + ridge_h],
            [pz1 - 0.04, curb_top - 0.01],
            [pz1 - 0.04, curb_top + 0.06],
            [mid_z, curb_top + ridge_h + 0.07],
            [pz0 + 0.04, curb_top + 0.06],
        ];
        plan.add_profile(
            &frame.basis,
            PartArgs::profile("roof-skylight", glass_slot, px0 + 0.06, px1 - 0.06, prof).meta(json!({"roof": true})),
        );
        // Transverse skylight truss ribs.
        let ribs = ((w / 2.6).round() as usize).clamp(2, 16);
        for i in 0..=ribs {
            let sx = px0 + w * (i as f64 / ribs as f64);
            let rib = vec![
                [pz0, curb_top],
                [mid_z, curb_top + ridge_h + 0.10],
                [pz1, curb_top],
                [pz1, curb_top - 0.06],
                [mid_z, curb_top + ridge_h - 0.02],
                [pz0, curb_top - 0.06],
            ];
            plan.add_profile(
                &frame.basis,
                PartArgs::profile("roof-monitor", frame_slot, sx - 0.045, sx + 0.045, rib).meta(json!({"roof": true})),
            );
        }
    } else {
        // Long along Z: glazed top cap + metal mullions.
        plan.add_box(
            &frame.basis,
            PartArgs::new("roof-skylight", glass_slot, px0 + 0.06, px1 - 0.06, curb_top - 0.01, curb_top + ridge_h, pz0 + 0.06, pz1 - 0.06)
                .meta(json!({"roof": true})),
        );
    }
}

/// Add a storefront bay with recessed `glass-storefront` glazing (`F_GLASS`),
/// mullions, transom bar, stall riser, and optional sloped canvas awning.
#[allow(clippy::too_many_arguments)]
fn add_storefront_bay(
    plan: &mut Plan,
    edge: &Edge,
    s0: f64,
    s1: f64,
    y_floor: f64,
    y_head: f64,
    glass_slot: &str,
    frame_slot: &str,
    riser_slot: &str,
    awning: Option<(&str, f64)>,
) {
    let span = s1 - s0;
    if span < 1.0 || y_head - y_floor < 2.2 {
        return;
    }
    let riser_h = 0.52;
    let transom_y = y_head - 0.58;
    // Stall riser below glass.
    plan.add_box(
        &edge.basis,
        PartArgs::new("stall-riser", riser_slot, s0, s1, y_floor + 0.04, y_floor + riser_h, 0.01, 0.09).edge(edge.index),
    );
    // Recessed storefront glass pane (proud of wall prism w=0 to avoid coplanar Z-fighting).
    plan.add_box(
        &edge.basis,
        PartArgs::new("storefront-glass", glass_slot, s0 + 0.06, s1 - 0.06, y_floor + riser_h, y_head - 0.06, 0.015, 0.045)
            .edge(edge.index),
    );
    // Perimeter frame + vertical mullions + transom bar.
    plan.add_box(&edge.basis, PartArgs::new("frame", frame_slot, s0, s1, y_head - 0.09, y_head + 0.02, 0.01, 0.13).edge(edge.index));
    plan.add_box(&edge.basis, PartArgs::new("frame", frame_slot, s0, s1, y_floor + riser_h - 0.04, y_floor + riser_h + 0.05, 0.01, 0.13).edge(edge.index));
    plan.add_box(&edge.basis, PartArgs::new("transom", frame_slot, s0, s1, transom_y - 0.035, transom_y + 0.035, 0.04, 0.11).edge(edge.index));
    let panes = ((span / 1.45).round() as usize).clamp(2, 6);
    for i in 0..=panes {
        let s = s0 + span * (i as f64 / panes as f64);
        let hw = if i == 0 || i == panes { 0.055 } else { 0.035 };
        plan.add_box(
            &edge.basis,
            PartArgs::new("mullion", frame_slot, s - hw, s + hw, y_floor + 0.04, y_head, 0.04, 0.12).edge(edge.index),
        );
    }
    if let Some((awning_slot, reach)) = awning {
        let reach = reach.min(1.22);
        let ay_top = y_head + 0.24;
        let ay_front = (y_head - 0.42).max(y_floor + 2.55);
        let val_bot = ay_front - 0.24;
        let profile = vec![
            [0.01, ay_top],
            [reach, ay_front],
            [reach, val_bot],
            [reach - 0.04, val_bot],
            [reach - 0.04, ay_front - 0.04],
            [0.01, ay_top - 0.07],
        ];
        if let Some(i) = plan.add_profile(&edge.basis, PartArgs::profile("awning", awning_slot, s0 - 0.05, s1 + 0.05, profile).edge(edge.index)) {
            plan.parts[i].fitting = true;
        }
        // Subtle metal awning support arms.
        for s in [s0 + 0.12, s1 - 0.12] {
            if let Some(i) = plan.add_box(
                &edge.basis,
                PartArgs::new("canopy-rod", frame_slot, s - 0.02, s + 0.02, ay_front - 0.03, ay_front + 0.02, 0.01, reach - 0.04)
                    .edge(edge.index)
                    .shadow(false),
            ) {
                plan.parts[i].fitting = true;
            }
        }
    }
}

/// Add a punched rectangular architectural window with glass, mullions, sill, and head.
#[allow(clippy::too_many_arguments)]
fn add_punched_window(
    plan: &mut Plan,
    edge: &Edge,
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    glass_slot: &str,
    frame_slot: &str,
    trim_slot: &str,
    panes: usize,
) {
    if s1 - s0 < 0.45 || y1 - y0 < 0.65 {
        return;
    }
    plan.add_box(&edge.basis, PartArgs::new("glass", glass_slot, s0, s1, y0, y1, 0.015, 0.042).edge(edge.index));
    // Sill & head lintel.
    plan.add_box(&edge.basis, PartArgs::new("sill", trim_slot, s0 - 0.08, s1 + 0.08, y0 - 0.11, y0, 0.0, 0.15).edge(edge.index));
    plan.add_box(&edge.basis, PartArgs::new("window-head", trim_slot, s0 - 0.07, s1 + 0.07, y1, y1 + 0.11, 0.0, 0.13).edge(edge.index));
    // Perimeter jambs + mullions.
    let n = panes.max(1);
    for i in 0..=n {
        let s = s0 + (s1 - s0) * (i as f64 / n as f64);
        let hw = if i == 0 || i == n { 0.045 } else { 0.028 };
        plan.add_box(&edge.basis, PartArgs::new("mullion", frame_slot, s - hw, s + hw, y0, y1, 0.04, 0.10).edge(edge.index));
    }
    // Mid-height meeting rail.
    let ym = y0 + (y1 - y0) * 0.52;
    plan.add_box(&edge.basis, PartArgs::new("transom", frame_slot, s0, s1, ym - 0.025, ym + 0.025, 0.04, 0.09).edge(edge.index));
}

/// Add a grand Edwardian semicircular arched window with cast-stone arch surround,
/// keystone, recessed glass, dark bronze mullions, and projecting stone sill.
#[allow(clippy::too_many_arguments)]
fn add_arched_window(
    plan: &mut Plan,
    edge: &Edge,
    cx: f64,
    width: f64,
    y0: f64,
    y1: f64,
    glass_slot: &str,
    frame_slot: &str,
    stone_slot: &str,
) {
    let r = 0.5 * width;
    let spring = (y1 - r).max(y0 + 0.4);
    let arch_poly = |rad: f64| -> Vec<[f64; 2]> {
        let mut pts = vec![[cx - rad, y0], [cx + rad, y0]];
        let arc = arc_points(cx, spring, rad, 0.0, PI, 14);
        pts.extend(arc);
        pts
    };
    let rim = 0.18;
    // Dressed cast-stone arch surround.
    plan.add_plate(
        &edge.basis,
        PartArgs {
            kind: "window-surround".into(),
            slot: stone_slot.into(),
            profile: arch_poly(r + rim),
            edge: Some(edge.index),
            w0: 0.0,
            w1: 0.11,
            ..Default::default()
        },
    );
    // Cast-stone keystone at crown of arch.
    plan.add_box(
        &edge.basis,
        PartArgs::new("window-head", stone_slot, cx - 0.14, cx + 0.14, y1 - 0.04, y1 + rim + 0.10, 0.0, 0.19).edge(edge.index),
    );
    // Glazed arched pane (`F_GLASS`).
    plan.add_plate(
        &edge.basis,
        PartArgs {
            kind: "glass".into(),
            slot: glass_slot.into(),
            profile: arch_poly(r),
            edge: Some(edge.index),
            w0: 0.11,
            w1: 0.135,
            ..Default::default()
        },
    );
    // Bronze vertical center mullion + spring-line transom bar.
    plan.add_box(
        &edge.basis,
        PartArgs::new("mullion", frame_slot, cx - 0.04, cx + 0.04, y0, y1 - 0.06, 0.135, 0.185).edge(edge.index),
    );
    plan.add_box(
        &edge.basis,
        PartArgs::new("transom", frame_slot, cx - r, cx + r, spring - 0.04, spring + 0.04, 0.135, 0.185).edge(edge.index),
    );
    // Projecting cast-stone sill & corbels.
    plan.add_box(
        &edge.basis,
        PartArgs::new("sill", stone_slot, cx - r - rim - 0.06, cx + r + rim + 0.06, y0 - 0.14, y0, 0.0, 0.22).edge(edge.index),
    );
}

/// Sculpted round cast-stone medallion disk (The Fillmore Auditorium spandrel piers).
fn add_stone_medallion(plan: &mut Plan, edge: &Edge, cx: f64, cy: f64, radius: f64, stone_slot: &str, accent_slot: &str) {
    let ring = |r: f64| -> Vec<[f64; 2]> {
        let mut pts = arc_points(cx, cy, r, 0.0, TAU, 20);
        pts.pop();
        pts
    };
    plan.add_plate(
        &edge.basis,
        PartArgs {
            kind: "window-surround".into(),
            slot: stone_slot.into(),
            profile: ring(radius),
            edge: Some(edge.index),
            w0: 0.0,
            w1: 0.10,
            ..Default::default()
        },
    );
    plan.add_plate(
        &edge.basis,
        PartArgs {
            kind: "window-surround".into(),
            slot: accent_slot.into(),
            profile: ring(radius * 0.68),
            edge: Some(edge.index),
            w0: 0.10,
            w1: 0.14,
            ..Default::default()
        },
    );
}

/// Add raised 3D architectural block lettering along a `Basis` face (reading
/// strictly left-to-right from outside the building).
#[allow(clippy::too_many_arguments)]
fn add_block_text(
    plan: &mut Plan,
    basis: &Basis,
    edge: Option<usize>,
    text: &str,
    center_s: f64,
    center_y: f64,
    letter_h: f64,
    pitch: f64,
    depth0: f64,
    depth1: f64,
    slot: &str,
    fitting: bool,
) {
    let lr = viewer_lr_sign(basis);
    let chars: Vec<u8> = text.bytes().collect();
    let n = chars.len();
    for (i, ch) in chars.into_iter().enumerate() {
        if ch == b' ' {
            continue;
        }
        let offset = (i as f64 - (n as f64 - 1.0) * 0.5) * pitch;
        add_block_letter(plan, basis, edge, ch, center_s + lr * offset, center_y, letter_h, lr, depth0, depth1, slot, fitting);
    }
}

/// Add a single raised 3D block letter on a 6x8 grid (following `grant_shops.rs`
/// clean non-self-intersecting plate outlines).
#[allow(clippy::too_many_arguments)]
fn add_block_letter(
    plan: &mut Plan,
    basis: &Basis,
    edge: Option<usize>,
    ch: u8,
    cx: f64,
    cy: f64,
    h: f64,
    lr: f64,
    w0: f64,
    w1: f64,
    slot: &str,
    fitting: bool,
) {
    // Clean convex 4-vertex stroke quads on a 6x8 grid (zero collinear earcut slivers).
    #[rustfmt::skip]
    let outlines: &[&[(u8, u8)]] = match ch {
        b'A' => &[
            &[(0,0),(1,0),(3,8),(2,8)],
            &[(5,0),(6,0),(4,8),(3,8)],
            &[(2,6),(4,6),(4,8),(2,8)],
            &[(1,2),(5,2),(5,4),(1,4)],
        ],
        b'C' => &[
            &[(0,1),(2,1),(2,7),(0,7)],
            &[(1,7),(6,7),(6,8),(1,8)],
            &[(1,0),(6,0),(6,1),(1,1)],
        ],
        b'E' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,7),(6,7),(6,8),(2,8)],
            &[(2,3),(5,3),(5,5),(2,5)],
            &[(2,0),(6,0),(6,1),(2,1)],
        ],
        b'F' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,7),(6,7),(6,8),(2,8)],
            &[(2,3),(5,3),(5,5),(2,5)],
        ],
        b'H' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(4,0),(6,0),(6,8),(4,8)],
            &[(2,3),(4,3),(4,5),(2,5)],
        ],
        b'I' => &[
            &[(2,1),(4,1),(4,7),(2,7)],
            &[(1,7),(5,7),(5,8),(1,8)],
            &[(1,0),(5,0),(5,1),(1,1)],
        ],
        b'K' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,4),(4,8),(6,8),(3,4)],
            &[(2,4),(3,4),(6,0),(4,0)],
        ],
        b'L' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,0),(6,0),(6,2),(2,2)],
        ],
        b'M' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(4,0),(6,0),(6,8),(4,8)],
            &[(2,8),(3,5),(3,3),(2,6)],
            &[(3,5),(4,8),(4,6),(3,3)],
        ],
        b'O' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(4,0),(6,0),(6,8),(4,8)],
            &[(2,0),(4,0),(4,2),(2,2)],
            &[(2,6),(4,6),(4,8),(2,8)],
        ],
        b'P' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,7),(5,7),(5,8),(2,8)],
            &[(4,4),(6,4),(6,7),(4,7)],
            &[(2,3),(5,3),(5,5),(2,5)],
        ],
        b'R' => &[
            &[(0,0),(2,0),(2,8),(0,8)],
            &[(2,7),(5,7),(5,8),(2,8)],
            &[(4,4),(6,4),(6,7),(4,7)],
            &[(2,3),(5,3),(5,5),(2,5)],
            &[(2,3),(4,3),(6,0),(4,0)],
        ],
        b'T' => &[
            &[(2,0),(4,0),(4,7),(2,7)],
            &[(0,7),(6,7),(6,8),(0,8)],
        ],
        _ => return,
    };
    for outline in outlines {
        let profile = outline
            .iter()
            .map(|&(u, v)| [cx + lr * (u as f64 - 3.0) * h / 8.0, cy + (v as f64 - 4.0) * h / 8.0])
            .collect();
        if let Some(i) = plan.add_plate(
            basis,
            PartArgs {
                kind: "sign-text".into(),
                slot: slot.into(),
                profile,
                edge,
                w0,
                w1,
                cast_shadow: Some(false),
                ..Default::default()
            },
        ) {
            plan.parts[i].fitting = fitting;
        }
    }
}

/// Lift every part in `plan` by `plan.base_y` (standard `old_st_mary.rs` convention).
fn lift_all_parts(plan: &mut Plan) {
    let base_y = plan.base_y;
    for p in &mut plan.parts {
        lift_part(p, base_y);
    }
}

// ---------------------------------------------------------------------------
// R3: The Fillmore Auditorium (`sf-building-32964237`, 1805 Geary Blvd, SW corner)
// ---------------------------------------------------------------------------

fn build_the_fillmore(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 15.0; // LiDAR medianM 15.15 m, OSM 15 m, 1912 Edwardian ballroom
    reset_shell_plan(plan, height, 3.2, &[(4.55, "retail"), (3.55, "ballroom"), (3.65, "ballroom"), (3.25, "attic")]);
    register_materials(
        plan,
        &[
            ("wall", "brick-buff"),
            ("parapet", "brick-buff"),
            ("roof", "membrane-roof"),
            ("trim", "cast-stone-trim"),
            ("stone", "limestone-ashlar"),
            ("fg-bronze", "painted-steel-light@5e4d3c"),
            ("fg-cornice", "painted-steel@685340"),
            ("fg-awning", "awning-canvas@842e36"),
            ("fg-marquee-body", "painted-steel"),
            ("fg-marquee-gold", "painted-steel-light@d8ae52"),
            ("fg-marquee-face", "painted-white@e4d5b2"),
            ("fg-marquee-glow", "lamp-lens"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-clear"),
            ("plant", "painted-steel-mid"),
            ("plant-metal", "anodized-aluminium"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    let mut north_edge: Option<&Edge> = None;
    let mut east_edge: Option<&Edge> = None;

    for e in &frame.edges {
        let dir = edge_dir(e);
        if dir == Dir::North && e.length > 15.0 {
            north_edge = Some(e);
        } else if dir == Dir::East && e.length > 20.0 {
            east_edge = Some(e);
        }
        let street_face = matches!(dir, Dir::North | Dir::East) && e.length > 10.0;
        if street_face {
            // Dressed cast-stone water-table plinth + Edwardian belt course above ground floor.
            plan.add_box(&e.basis, PartArgs::new("base", "trim", 0.0, e.length, 0.0, 0.50, 0.0, 0.08).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("belt-course", "trim", -0.05, e.length + 0.05, 4.46, 4.82, 0.0, 0.18).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("belt-course", "fg-bronze", -0.05, e.length + 0.05, 13.45, 13.72, 0.0, 0.14).edge(e.index));

            // Ground-floor storefronts + deep burgundy-maroon continuous awnings.
            let bay_count = if dir == Dir::North { 5usize } else { 7usize };
            let end_pier = 1.05;
            let pitch = (e.length - 2.0 * end_pier) / bay_count as f64;
            for i in 0..bay_count {
                let b0 = end_pier + i as f64 * pitch;
                let b1 = b0 + pitch;
                let bay_s0 = b0 + 0.34;
                let bay_s1 = b1 - 0.34;
                // Continuous burgundy awning across each storefront bay (skip tight corner where marquee sits).
                add_storefront_bay(
                    plan,
                    e,
                    bay_s0,
                    bay_s1,
                    0.0,
                    3.95,
                    "glass-shop",
                    "fg-bronze",
                    "trim",
                    Some(("fg-awning", 1.15)),
                );
                // Grand 2nd-floor & 3rd-floor arched Edwardian ballroom windows.
                let cx = 0.5 * (b0 + b1);
                let arch_w = (pitch * 0.56).clamp(1.85, 2.65);
                add_arched_window(plan, e, cx, arch_w, 5.45, 8.65, "glass-upper", "fg-bronze", "trim");
                add_arched_window(plan, e, cx, arch_w, 9.65, 12.95, "glass-upper", "fg-bronze", "trim");
                // Round cast-stone medallions on the brick piers between arched windows.
                if i + 1 < bay_count {
                    let pier_x = b1;
                    add_stone_medallion(plan, e, pier_x, 7.65, 0.44, "trim", "stone");
                    add_stone_medallion(plan, e, pier_x, 11.85, 0.44, "trim", "stone");
                }
            }
            // Projecting dark-bronze Edwardian dentil cornice along roofline.
            let proj = e.allowance.min(0.68);
            let cornice_prof = vec![
                [0.0, 13.72],
                [0.14, 13.72],
                [0.24, 14.08],
                [proj * 0.72, 14.34],
                [proj, 14.62],
                [proj, height],
                [0.0, height],
            ];
            plan.add_profile(&e.basis, PartArgs::profile("cornice", "fg-cornice", -0.06, e.length + 0.06, cornice_prof).edge(e.index));
            // Sculpted Edwardian dentils under the projecting cornice lip.
            let dentils = ((e.length / 0.36).round() as usize).clamp(16, 110);
            for k in 0..dentils {
                let s = (k as f64 + 0.5) * e.length / dentils as f64;
                plan.add_box(
                    &e.basis,
                    PartArgs::new("dentil", "fg-bronze", s - 0.07, s + 0.07, 14.04, 14.34, 0.16, 0.36).edge(e.index),
                );
            }
        } else if e.length > 8.0 {
            // West and South secondary walls: rhythmic recessed buff-brick windows.
            let bays = ((e.length / 4.4).round() as usize).clamp(3, 9);
            let span = (e.length - 1.6) / bays as f64;
            for storey_y in [5.5, 9.6] {
                for i in 0..bays {
                    let cx = 0.8 + (i as f64 + 0.5) * span;
                    add_punched_window(plan, e, cx - 0.75, cx + 0.75, storey_y, storey_y + 2.35, "glass-upper", "fg-bronze", "trim", 2);
                }
            }
        }
    }

    // Angled black & gold corner marquee ("THE FILLMORE") at the NE corner (Fillmore & Geary).
    if let (Some(ne), Some(ee)) = (north_edge, east_edge) {
        // Find shared corner vertex between North (Geary) and East (Fillmore) edges.
        let corner = if (ne.start.x - ee.end.x).hypot(ne.start.z - ee.end.z) < 0.5 {
            ne.start
        } else {
            ne.end
        };
        // Outward 45-degree bisector pointing NE into the Fillmore & Geary intersection.
        let bx = ne.n.x + ee.n.x;
        let bz = ne.n.z + ee.n.z;
        let bl = bx.hypot(bz).max(1e-6);
        let nx = bx / bl;
        let nz = bz / bl;
        // Inset marquee back tightly into the corner wall so side cheeks seal cleanly
        // and outer angled tips stay strictly inside FITTING_PROJECTION_ALLOWANCE (1.8 m).
        let inset = 0.72;
        let mb = Basis { origin: [corner.x - nx * inset, corner.z - nz * inset], u: [nz, -nx], n: [nx, nz] };
        let mw = 1.56; // 3.12 m wide chamfered corner marquee face
        let m_y0 = 3.85;
        let m_y1 = 5.35;
        let m_d = 1.48; // front face stands 0.76 m proud of corner; max axis reach = (0.76 + 1.56)*0.707 = 1.64 m <= 1.80 m
        for (kind, slot, s0, s1, y0, y1, w0, w1) in [
            ("blade-sign", "fg-marquee-body", -mw, mw, m_y0, m_y1, 0.0, m_d),
            ("blade-sign", "fg-marquee-gold", -mw - 0.06, mw + 0.06, m_y1, m_y1 + 0.12, 0.0, m_d + 0.06),
            ("blade-sign", "fg-marquee-gold", -mw - 0.06, mw + 0.06, m_y0 - 0.11, m_y0, 0.0, m_d + 0.06),
            ("blade-sign", "fg-marquee-face", -mw + 0.16, mw - 0.16, m_y0 + 0.16, m_y1 - 0.16, m_d, m_d + 0.028),
            ("blade-sign", "fg-marquee-glow", -mw + 0.10, mw - 0.10, m_y0 - 0.05, m_y0, 0.35, m_d - 0.06),
            // Arched vintage top crest over marquee.
            ("blade-sign", "fg-marquee-body", -0.98, 0.98, m_y1 + 0.12, m_y1 + 0.78, m_d - 0.22, m_d + 0.02),
            ("blade-sign", "fg-marquee-gold", -1.04, 1.04, m_y1 + 0.76, m_y1 + 0.88, m_d - 0.24, m_d + 0.05),
        ] {
            if let Some(i) = plan.add_box(&mb, PartArgs::new(kind, slot, s0, s1, y0, y1, w0, w1)) {
                plan.parts[i].fitting = true;
            }
        }
        // Raised 3D lettering: "THE" on top crest, "FILLMORE" across main marquee face.
        add_block_text(plan, &mb, None, "THE", 0.0, m_y1 + 0.44, 0.34, 0.30, m_d + 0.02, m_d + 0.055, "fg-marquee-gold", true);
        add_block_text(plan, &mb, None, "FILLMORE", 0.0, 0.5 * (m_y0 + m_y1), 0.38, 0.33, m_d + 0.028, m_d + 0.062, "fg-marquee-body", true);
    }

    // R3 Rooftop: bright white elastomeric ballroom flat roof + dark-bronze parapet + concert exhaust vents.
    add_perimeter_parapet(plan, frame, "parapet", "fg-bronze", height, 0.68, 0.34);
    for &(fx, fz, hx, hz, h) in &[
        (0.32, 0.36, 1.85, 1.45, 1.25),
        (0.68, 0.36, 1.85, 1.45, 1.25),
        (0.35, 0.68, 1.20, 1.05, 0.95),
        (0.65, 0.68, 1.20, 1.05, 0.95),
    ] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, hx, hz, 0.8) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, h, "plant", "plant-metal", None);
        }
    }
    // Concert-hall rotary/box exhaust hoods + acoustic duct run.
    for &(fx, fz) in &[(0.50, 0.24), (0.50, 0.52), (0.24, 0.52), (0.76, 0.52)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 0.52, 0.52, 0.8) {
            add_roof_box(plan, frame, "roof-vent", "plant-metal", x0, x1, height - 0.02, height + 0.65, z0, z1);
            add_roof_box(plan, frame, "roof-plant-detail", "plant", x0 - 0.14, x1 + 0.14, height + 0.63, height + 0.82, z0 - 0.14, z1 + 0.14);
        }
    }
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.50, 0.82, 2.2, 1.6, 0.9) {
        add_penthouse(plan, frame, x0, x1, z0, z1, height, 2.25, "wall", "fg-bronze");
    }

    lift_all_parts(plan);
    true
}

// ---------------------------------------------------------------------------
// R1: AMC Kabuki 8 Cinema (`sf-building-118481248`, 1881 Post St, NE corner)
// ---------------------------------------------------------------------------

fn build_amc_kabuki(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 18.5; // LiDAR medianM 18.94 m, maxM 26.26 m (projection penthouse)
    reset_shell_plan(plan, height, 7.2, &[(4.9, "retail"), (4.5, "cinema"), (4.5, "cinema"), (4.6, "cinema")]);
    register_materials(
        plan,
        &[
            ("wall", "concrete-precast@ede4d3"),
            ("parapet", "concrete-precast@ede4d3"),
            ("fg-precast-rib", "concrete-precast@e1d6c1"),
            ("fg-green-base", "painted-concrete@36694c"),
            ("fg-green-rib", "painted-concrete@2a553c"),
            ("fg-bronze", "anodized-aluminium"),
            ("fg-amc-red", "signal-red"),
            ("fg-amc-white", "painted-white@ece9e2"),
            ("fg-penthouse", "concrete-precast@787a7c"),
            ("fg-screen", "perforated-metal"),
            ("roof", "membrane-roof@d8d7d2"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-dark"),
            ("glass-sky", "glass-sky"),
            ("plant", "painted-steel-light"),
            ("plant-dark", "painted-steel"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    let base_h = 4.90;
    let mut amc_south_placed = false;
    let mut amc_west_placed = false;

    for e in &frame.edges {
        let dir = edge_dir(e);
        if e.length < 3.5 {
            continue;
        }
        let is_fillmore_or_geary = matches!(dir, Dir::West | Dir::South);
        let is_post = dir == Dir::North;

        if is_fillmore_or_geary {
            // Iconic FOREST-GREEN ribbed ground-floor base wall (`painted-concrete`).
            plan.add_box(
                &e.basis,
                PartArgs::new("base", "fg-green-base", 0.0, e.length, 0.0, base_h, 0.01, 0.09).edge(e.index),
            );
            // Dark bronze fascia band separating forest-green base from warm cream upper box.
            plan.add_box(
                &e.basis,
                PartArgs::new("fascia", "fg-bronze", -0.04, e.length + 0.04, base_h, base_h + 0.48, 0.0, 0.22).edge(e.index),
            );

            // Ground-floor cinema lobby storefront glazing on corner/arcade segments + ribbed green panels elsewhere.
            let lobby_span = if dir == Dir::West && e.length > 35.0 {
                // Fillmore face: south end near Fillmore & Geary corner has lobby glazing; rest is iconic green ribbed base.
                Some((e.length - 15.0, e.length - 1.2))
            } else if dir == Dir::South && e.length > 14.0 {
                // Geary face: recessed plaza entrance arcade + box-office glazing.
                Some((1.5, (e.length - 2.0).min(15.5)))
            } else {
                None
            };

            // Vertical forest-green ribs across the ground base outside glazed lobby bays.
            let rib_count = ((e.length / 0.72).round() as usize).clamp(4, 72);
            for k in 0..rib_count {
                let s = (k as f64 + 0.5) * e.length / rib_count as f64;
                if let Some((ls0, ls1)) = lobby_span {
                    if s > ls0 - 0.2 && s < ls1 + 0.2 {
                        continue;
                    }
                }
                plan.add_box(
                    &e.basis,
                    PartArgs::new("pier", "fg-green-rib", s - 0.08, s + 0.08, 0.12, base_h - 0.06, 0.09, 0.17).edge(e.index),
                );
            }

            if let Some((ls0, ls1)) = lobby_span {
                add_storefront_bay(plan, e, ls0, ls1, 0.0, 4.15, "glass-shop", "fg-bronze", "fg-green-rib", None);
                // Projecting dark bronze theater entry canopy over storefront glazing.
                if let Some(i) = plan.add_box(
                    &e.basis,
                    PartArgs::new("canopy", "fg-bronze", ls0 - 0.35, ls1 + 0.35, 4.25, 4.65, 0.0, 1.32).edge(e.index),
                ) {
                    plan.parts[i].fitting = true;
                }
            }

            // Bold red `AMC` signage plaque high on SW corner facades (Geary South + Fillmore West).
            if dir == Dir::South && !amc_south_placed && e.length >= 14.0 {
                amc_south_placed = true;
                let cx = 5.8_f64.min(e.length * 0.5);
                add_amc_sign_plaque(plan, e, cx, 14.6);
            } else if dir == Dir::West && !amc_west_placed && e.length >= 30.0 {
                amc_west_placed = true;
                // Near south (Geary) end of Fillmore wall (`e0` runs N->S).
                let cx = (e.length - 7.5).max(4.5);
                add_amc_sign_plaque(plan, e, cx, 14.6);
            }
        }

        // Warm cream/tan vertical ribbed precast concrete upper box + dark bronze mullions.
        let upper_y0 = if is_fillmore_or_geary { base_h + 0.48 } else { 0.0 };
        let fin_pitch = 2.35;
        let fins = ((e.length / fin_pitch).round() as usize).clamp(2, 28);
        let step = e.length / fins as f64;
        for i in 0..=fins {
            let s = i as f64 * step;
            plan.add_box(
                &e.basis,
                PartArgs::new("pilaster", "fg-precast-rib", (s - 0.14).max(0.0), (s + 0.14).min(e.length), upper_y0, height, 0.01, 0.19)
                    .edge(e.index),
            );
            if i < fins {
                // Dark bronze reveal strip between precast panels.
                let mid = s + 0.5 * step;
                plan.add_box(
                    &e.basis,
                    PartArgs::new("mullion", "fg-bronze", mid - 0.04, mid + 0.04, upper_y0 + 0.25, height - 0.35, 0.01, 0.07)
                        .edge(e.index),
                );
            }
        }
        // Horizontal architectural precast shadow bands on the upper theater box.
        for band_y in [9.4, 13.8, height - 0.42] {
            plan.add_box(&e.basis, PartArgs::new("belt-course", "fg-bronze", 0.0, e.length, band_y, band_y + 0.16, 0.01, 0.12).edge(e.index));
        }

        // Upper-foyer curtain-wall glazing on Post St atrium (North) & Fillmore corner foyer.
        if is_post && e.length > 15.0 {
            add_storefront_bay(plan, e, 1.8, e.length - 1.8, 0.0, 4.4, "glass-shop", "fg-bronze", "fg-precast-rib", None);
            for fy in [5.5, 10.2] {
                plan.add_box(&e.basis, PartArgs::new("glass", "glass-upper", 2.2, e.length - 2.2, fy, fy + 3.4, 0.02, 0.06).edge(e.index));
            }
        }
    }

    // R1 Rooftop: light-grey TPO flat roof, twin HVAC mechanical banks, dark theater
    // projection penthouse, and Post-side Kabuki atrium skylight truss.
    add_perimeter_parapet(plan, frame, "parapet", "fg-bronze", height, 0.95, 0.38);

    // Twin rectangular rooftop HVAC mechanical banks (matching USGS NAIP R1).
    for &(fx, fz) in &[(0.34, 0.56), (0.64, 0.56)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 5.2, 2.8, 1.4) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.95, "plant", "fg-bronze", Some("fg-screen"));
        }
    }
    // Dark theater projection penthouse rising ~4.8 m above main roof (matching LiDAR maxM ~24-26 m).
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.48, 0.36, 6.4, 4.2, 1.8) {
        add_penthouse(plan, frame, x0, x1, z0, z1, height, 4.75, "fg-penthouse", "plant-dark");
    }
    // Post-side Kabuki atrium skylight truss (pitched glass-sky over exposed steel truss).
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.45, 0.78, 7.5, 2.6, 1.4) {
        add_skylight_monitor(plan, frame, x0, x1, z0, z1, height, 0.65, 1.45, "plant-dark", "glass-sky");
    }

    lift_all_parts(plan);
    true
}

fn add_amc_sign_plaque(plan: &mut Plan, edge: &Edge, cx: f64, cy: f64) {
    let hw = 2.15;
    let hh = 1.45;
    // Dark backing mount + bold signal-red cinema plaque + raised white AMC letters.
    plan.add_box(
        &edge.basis,
        PartArgs::new("signband", "fg-bronze", cx - hw - 0.12, cx + hw + 0.12, cy - hh - 0.12, cy + hh + 0.12, 0.08, 0.24)
            .edge(edge.index),
    );
    plan.add_box(
        &edge.basis,
        PartArgs::new("signband", "fg-amc-red", cx - hw, cx + hw, cy - hh, cy + hh, 0.22, 0.34).edge(edge.index),
    );
    add_block_text(plan, &edge.basis, Some(edge.index), "AMC", cx, cy, 1.45, 1.28, 0.34, 0.42, "fg-amc-white", false);
}

// ---------------------------------------------------------------------------
// R2: Kinokuniya Mall / Japan Center West (`sf-building-148481438`)
// ---------------------------------------------------------------------------

fn build_kinokuniya_mall(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 10.0; // LiDAR medianM 10.15 m, OSM 10 m, 1967 Japanese-modernist mall
    reset_shell_plan(plan, height, 3.6, &[(4.5, "retail"), (5.5, "commercial")]);
    register_materials(
        plan,
        &[
            ("wall", "concrete-precast@eee6d8"),
            ("parapet", "concrete-precast@eee6d8"),
            ("fg-column", "concrete-precast@e4dbc9"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-garage-door", "sectional-garage-door@bcc2c8"),
            ("fg-garage-rib", "anodized-aluminium"),
            ("fg-garage-shadow", "painted-concrete@40444a"),
            ("fg-garage-bumper", "painted-steel-light@c99a2e"),
            ("fg-park-body", "painted-steel-light@243c59"),
            ("fg-park-trim", "anodized-aluminium"),
            ("fg-park-face", "painted-steel-light@244973"),
            ("fg-park-halo", "painted-white@eeeae0"),
            ("fg-park-text", "lamp-lens"),
            ("fg-louver", "perforated-metal"),
            ("roof", "asphalt-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("glass-sky", "glass-sky"),
            ("plant", "painted-steel-mid"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    let mut park_sign_placed = false;

    for e in &frame.edges {
        let dir = edge_dir(e);
        if e.length < 4.5 {
            continue;
        }
        let is_street = matches!(dir, Dir::South | Dir::East | Dir::North);
        if !is_street {
            continue;
        }
        // Horizontal Japanese-modernist floor spandrel beams.
        plan.add_box(&e.basis, PartArgs::new("fascia", "fg-column", -0.05, e.length + 0.05, 4.35, 5.05, 0.0, 0.34).edge(e.index));
        plan.add_box(&e.basis, PartArgs::new("cornice", "fg-column", -0.05, e.length + 0.05, height - 0.85, height, 0.0, 0.42).edge(e.index));

        // Underground garage portal near NE Webster & Geary (East end of South Geary face).
        let garage_range = if dir == Dir::South && e.length > 40.0 {
            let end_is_east = e.end.x > e.start.x;
            if end_is_east {
                Some((e.length - 12.5, e.length - 4.5, e.length - 2.6))
            } else {
                Some((4.5, 12.5, 2.6))
            }
        } else {
            None
        };

        let bays = ((e.length / 4.6).round() as usize).clamp(2, 16);
        let pitch = e.length / bays as f64;
        for i in 0..=bays {
            let s = i as f64 * pitch;
            // Deep modernist rectangular concrete arcade piers.
            plan.add_box(
                &e.basis,
                PartArgs::new("pier", "fg-column", (s - 0.22).max(0.0), (s + 0.22).min(e.length), 0.0, height, 0.01, 0.36).edge(e.index),
            );
            if i == bays {
                break;
            }
            let b0 = s + 0.24;
            let b1 = s + pitch - 0.24;
            let mid = 0.5 * (b0 + b1);
            let in_garage = garage_range.is_some_and(|(g0, g1, _)| mid >= g0 && mid <= g1);
            if !in_garage {
                // Ground retail bay (`glass-storefront`).
                add_storefront_bay(plan, e, b0, b1, 0.0, 4.28, "glass-shop", "fg-mullion", "fg-column", None);
            }
            // Upper Japanese-modernist concrete arcade window ribbon w/ dark mullions.
            add_punched_window(plan, e, b0 + 0.12, b1 - 0.12, 5.55, 8.75, "glass-upper", "fg-mullion", "fg-column", 3);
        }

        // Japan Center underground garage entrance (articulated dual ribbed/paneled sectional doors
        // + `PARK` entrance header + mid-century vertical steel `PARK` blade sign).
        if let Some((g0, g1, sign_s)) = garage_range {
            let g_mid = 0.5 * (g0 + g1);
            // Outer anodized portal jambs & structural lintel header housing.
            plan.add_box(&e.basis, PartArgs::new("frame", "fg-mullion", g0 - 0.16, g0 + 0.04, 0.02, 4.35, 0.02, 0.24).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("frame", "fg-mullion", g1 - 0.04, g1 + 0.16, 0.02, 4.35, 0.02, 0.24).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("window-head", "fg-mullion", g0 - 0.18, g1 + 0.18, 4.18, 4.40, 0.02, 0.28).edge(e.index));
            // Center entry/exit divider pier with safety-yellow concrete bumper guard.
            plan.add_box(&e.basis, PartArgs::new("pier", "fg-column", g_mid - 0.24, g_mid + 0.24, 0.02, 4.20, 0.02, 0.28).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("base", "fg-garage-bumper", g_mid - 0.26, g_mid + 0.26, 0.06, 1.05, 0.24, 0.32).edge(e.index));

            // Dual articulated garage bays (entry & exit): recessed concrete throat below + multi-panel
            // ribbed overhead `sectional-garage-door` shutter with crisp horizontal anodized slat rails.
            for (bay0, bay1) in [(g0 + 0.05, g_mid - 0.25), (g_mid + 0.25, g1 - 0.05)] {
                // Realistic shadowed concrete drive-in throat (never pitch-black steel slab).
                plan.add_box(&e.basis, PartArgs::new("recess", "fg-garage-shadow", bay0, bay1, 0.02, 2.38, 0.015, 0.055).edge(e.index));
                // Articulated overhead sectional shutter panels descending to standard 2.38 m clearance.
                plan.add_box(&e.basis, PartArgs::new("roller-door", "fg-garage-door", bay0, bay1, 2.38, 4.18, 0.045, 0.115).edge(e.index));
                // Horizontal raised metallic panel stiles & slat grooves creating unmistakable ribbed relief.
                let slat_count = 5usize;
                let slat_h = (4.16 - 2.40) / slat_count as f64;
                for k in 0..=slat_count {
                    let sy = 2.40 + k as f64 * slat_h;
                    plan.add_box(
                        &e.basis,
                        PartArgs::new("roller-door", "fg-garage-rib", bay0 + 0.02, bay1 - 0.02, sy - 0.022, sy + 0.022, 0.112, 0.145).edge(e.index),
                    );
                }
                // Vertical end-stile channels & bottom aluminum weather-seal astragal bar.
                for sx in [bay0 + 0.02, bay1 - 0.08] {
                    plan.add_box(&e.basis, PartArgs::new("roller-door", "fg-garage-rib", sx, sx + 0.06, 2.38, 4.18, 0.112, 0.140).edge(e.index));
                }
                // Subtle mid-bay horizontal louver/vision-panel shadow accent for tactile garage-door realism.
                plan.add_box(
                    &e.basis,
                    PartArgs::new("roller-door", "fg-park-body", bay0 + 0.28, bay1 - 0.28, 2.84, 3.06, 0.112, 0.128).edge(e.index),
                );
            }

            // Crisp Geary-facing mid-century `PARK` entrance header signband centered above the garage portal
            // (deep navy backing + brushed aluminum bezel + bright off-white/warm-lit `PARK` block letters).
            let hb0 = g_mid - 2.05;
            let hb1 = g_mid + 2.05;
            let hy0 = 4.44;
            let hy1 = 5.02;
            plan.add_box(&e.basis, PartArgs::new("signband", "fg-park-trim", hb0 - 0.06, hb1 + 0.06, hy0 - 0.05, hy1 + 0.05, 0.34, 0.42).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("signband", "fg-park-face", hb0, hb1, hy0, hy1, 0.42, 0.46).edge(e.index));
            add_block_text(plan, &e.basis, Some(e.index), "PARK", g_mid, 0.5 * (hy0 + hy1), 0.38, 0.56, 0.46, 0.495, "fg-park-halo", false);
            add_block_text(plan, &e.basis, Some(e.index), "PARK", g_mid, 0.5 * (hy0 + hy1), 0.38, 0.56, 0.495, 0.515, "fg-park-text", false);

            if !park_sign_placed {
                park_sign_placed = true;
                add_vertical_park_blade(plan, e, sign_s, 4.65, 9.55);
            }
        }
    }

    // R2 Rooftop: dark-grey commercial gravel roof (`asphalt-roof`) + parallel linear
    // skylight / louver mechanical monitors + rooftop HVAC banks.
    add_perimeter_parapet(plan, frame, "parapet", "fg-mullion", height, 0.78, 0.34);
    for &fz in &[0.26, 0.50, 0.74] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.50, fz, 18.0, 1.85, 2.0) {
            add_skylight_monitor(plan, frame, x0, x1, z0, z1, height, 0.65, 0.85, "fg-louver", "glass-sky");
        }
    }
    for &(fx, fz) in &[(0.24, 0.38), (0.76, 0.62)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 3.2, 2.2, 1.5) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.55, "plant", "fg-mullion", Some("fg-louver"));
        }
    }

    lift_all_parts(plan);
    true
}

/// Mid-century double-sided vertical steel `PARK` blade sign beside the Japan Center
/// underground garage portal: brushed anodized-aluminum perimeter frame & spine, deep
/// navy/slate enamel backing panels, and high-contrast bright off-white / warm-lit
/// `P A R K` raised channel letters readable in daylight and illuminated at night.
fn add_vertical_park_blade(plan: &mut Plan, edge: &Edge, at_s: f64, y0: f64, y1: f64) {
    let w_inner = 0.28;
    let w_outer = 1.48;
    let half_t = 0.14;
    // Brushed metallic steel wall-mount brackets.
    for y in [y0 + 0.42, 0.5 * (y0 + y1), y1 - 0.42] {
        if let Some(i) = plan.add_box(
            &edge.basis,
            PartArgs::new("blade-bracket", "fg-park-trim", at_s - 0.045, at_s + 0.045, y - 0.055, y + 0.055, 0.0, w_inner + 0.02)
                .edge(edge.index),
        ) {
            plan.parts[i].fitting = true;
        }
    }
    // Deep navy-slate structural steel sign cabinet core.
    if let Some(i) = plan.add_box(
        &edge.basis,
        PartArgs::new("blade-sign", "fg-park-body", at_s - half_t, at_s + half_t, y0, y1, w_inner, w_outer).edge(edge.index),
    ) {
        plan.parts[i].fitting = true;
    }
    // Brushed metallic perimeter bezel rails (top/bottom caps + front/rear edge spines so the blade
    // reads as crisp mid-century aluminum hardware even from near-edge-on views along Geary).
    let rail = 0.065;
    for (ry0, ry1) in [(y0 - 0.02, y0 + rail), (y1 - rail, y1 + 0.02)] {
        if let Some(i) = plan.add_box(
            &edge.basis,
            PartArgs::new("blade-sign", "fg-park-trim", at_s - half_t - 0.015, at_s + half_t + 0.015, ry0, ry1, w_inner - 0.01, w_outer + 0.02)
                .edge(edge.index),
        ) {
            plan.parts[i].fitting = true;
        }
    }
    for (rw0, rw1) in [(w_inner - 0.01, w_inner + rail), (w_outer - rail, w_outer + 0.02)] {
        if let Some(i) = plan.add_box(
            &edge.basis,
            PartArgs::new("blade-sign", "fg-park-trim", at_s - half_t - 0.015, at_s + half_t + 0.015, y0, y1, rw0, rw1)
                .edge(edge.index),
        ) {
            plan.parts[i].fitting = true;
        }
    }
    // Luminous vertical nose accent strip along the outer South-facing spine so edge-on views along
    // Geary read a clean illuminated mid-century blade marquee rather than a dark bar.
    if let Some(i) = plan.add_box(
        &edge.basis,
        PartArgs::new("blade-sign", "fg-park-halo", at_s - 0.075, at_s + 0.075, y0 + 0.16, y1 - 0.16, w_outer + 0.015, w_outer + 0.032)
            .edge(edge.index),
    ) {
        plan.parts[i].fitting = true;
    }
    if let Some(i) = plan.add_box(
        &edge.basis,
        PartArgs::new("blade-sign", "fg-park-text", at_s - 0.055, at_s + 0.055, y0 + 0.22, y1 - 0.22, w_outer + 0.032, w_outer + 0.044)
            .edge(edge.index),
    ) {
        plan.parts[i].fitting = true;
    }

    let centre_w = 0.5 * (w_inner + w_outer);
    let half_w = 0.5 * (w_outer - w_inner) - 0.09;
    let word = b"PARK";
    let pitch = (y1 - y0 - 0.44) / word.len() as f64;
    for side in [-1.0_f64, 1.0_f64] {
        let (ox, oz) = edge.basis.at(at_s + side * half_t, centre_w);
        // Side face normal points along +/- edge.u (facing East & West along Geary/Webster).
        let n = [side * edge.basis.u[0], side * edge.basis.u[1]];
        let u = [n[1], -n[0]];
        let face = Basis { origin: [ox, oz], u, n };
        // Deep mid-century navy enamel backing panel.
        if let Some(i) = plan.add_box(
            &face,
            PartArgs::new("blade-sign", "fg-park-face", -half_w, half_w, y0 + 0.11, y1 - 0.11, 0.0, 0.025).edge(edge.index),
        ) {
            plan.parts[i].fitting = true;
        }
        // Subtle metallic horizontal divider rules framing each stacked letter.
        for idx in 1..word.len() {
            let dy = y1 - 0.22 - pitch * idx as f64;
            if let Some(i) = plan.add_box(
                &face,
                PartArgs::new("blade-sign", "fg-park-trim", -half_w + 0.06, half_w - 0.06, dy - 0.015, dy + 0.015, 0.024, 0.036)
                    .edge(edge.index),
            ) {
                plan.parts[i].fitting = true;
            }
        }
        let lr = viewer_lr_sign(&face);
        for (idx, &ch) in word.iter().enumerate() {
            let cy = y1 - 0.22 - pitch * (idx as f64 + 0.5);
            // High-contrast raised off-white channel letter return + warm-lit translucent front face
            // (crisp daylight legibility + warm luminous glow at night).
            add_block_letter(plan, &face, Some(edge.index), ch, 0.0, cy, pitch * 0.78, lr, 0.025, 0.052, "fg-park-halo", true);
            add_block_letter(plan, &face, Some(edge.index), ch, 0.0, cy, pitch * 0.78, lr, 0.052, 0.068, "fg-park-text", true);
        }
    }
}

// ---------------------------------------------------------------------------
// R2: Webster Street Pedestrian Skybridge (`sf-building-148481441`)
// ---------------------------------------------------------------------------

fn build_webster_skybridge(plan: &mut Plan, frame: &Frame) -> bool {
    let deck_y = 5.20; // > 5.1 m clear headroom over Webster Street traffic
    let eave_y = 9.60;
    let ridge_y = 11.40;
    reset_shell_plan(plan, eave_y, 2.4, &[(5.2, "portal"), (4.4, "skybridge")]);
    register_materials(
        plan,
        &[
            ("wall", "concrete-precast@eee6d8"),
            ("fg-pier", "concrete-precast@ded6c5"),
            ("fg-mullion", "anodized-aluminium"),
            ("roof", "corrugated-metal"),
            ("fg-ridge", "standing-seam-metal"),
            ("glass-shop", "glass-storefront"),
        ],
    );

    // Find the long South/North spanning edge (35.6 m across Webster St) and East/West ends (15.3 m).
    let Some(span_edge) = frame.edges.iter().filter(|e| matches!(edge_dir(e), Dir::South | Dir::North)).max_by(|a, b| a.length.total_cmp(&b.length)) else {
        return false;
    };
    let depth = frame
        .edges
        .iter()
        .filter(|e| matches!(edge_dir(e), Dir::East | Dir::West))
        .map(|e| e.length)
        .fold(0.0_f64, f64::max)
        .clamp(8.0, 20.0);
    let len = span_edge.length;
    let b = span_edge.basis;

    // Grounded concrete end piers at West & East ends (leaving Webster St roadway wide open underneath!).
    let pier_l = 4.2_f64.min(len * 0.16);
    plan.add_box(&b, PartArgs::new("pier", "fg-pier", 0.0, pier_l, 0.0, deck_y, -depth, 0.0));
    plan.add_box(&b, PartArgs::new("pier", "fg-pier", len - pier_l, len, 0.0, deck_y, -depth, 0.0));

    // Elevated enclosed skybridge gallery deck & upper spandrel spanning Webster St.
    plan.add_box(&b, PartArgs::new("wall", "wall", 0.0, len, deck_y, deck_y + 1.05, -depth, 0.0));
    plan.add_box(&b, PartArgs::new("wall", "wall", 0.0, len, eave_y - 0.85, eave_y, -depth, 0.0));
    // Core interior backdrop behind gallery glass so skybridge reads solid from any angle.
    plan.add_box(&b, PartArgs::new("wall", "wall", 0.2, len - 0.2, deck_y + 1.05, eave_y - 0.85, -depth + 0.35, -0.35));

    // Continuous dark-mullion observation gallery glazing along both South & North elevations.
    for (w0, w1, m0, m1) in [(-0.08, -0.02, -0.02, 0.08), (-depth + 0.02, -depth + 0.08, -depth - 0.08, -depth + 0.02)] {
        plan.add_box(&b, PartArgs::new("glass", "glass-shop", 0.8, len - 0.8, deck_y + 1.05, eave_y - 0.85, w0, w1));
        let bays = ((len / 2.2).round() as usize).clamp(6, 20);
        for i in 0..=bays {
            let s = 0.8 + (len - 1.6) * (i as f64 / bays as f64);
            let hw = if i % 2 == 0 { 0.09 } else { 0.04 };
            plan.add_box(&b, PartArgs::new("mullion", "fg-mullion", s - hw, s + hw, deck_y + 0.95, eave_y - 0.75, m0, m1));
        }
    }

    // Covered corrugated-metal pitched gable roof (`corrugated-metal`) spanning Webster St.
    let mid_w = -0.5 * depth;
    let roof_prof = vec![
        [0.24, eave_y - 0.06],
        [mid_w, ridge_y],
        [-depth - 0.24, eave_y - 0.06],
        [-depth - 0.24, eave_y + 0.14],
        [mid_w, ridge_y + 0.20],
        [0.24, eave_y + 0.14],
    ];
    plan.add_profile(&b, PartArgs::profile("roof-gable", "roof", -0.10, len + 0.10, roof_prof).meta(json!({"roof": true})));
    // Standing-seam metal ridge cap + gable end infill triangles.
    plan.add_box(
        &b,
        PartArgs::new("roof-curb", "fg-ridge", -0.12, len + 0.12, ridge_y + 0.14, ridge_y + 0.30, mid_w - 0.20, mid_w + 0.20)
            .meta(json!({"roof": true})),
    );
    let gable_end = vec![[0.0, eave_y], [mid_w, ridge_y], [-depth, eave_y]];
    plan.add_profile(&b, PartArgs::profile("gable", "wall", 0.0, 0.35, gable_end.clone()).meta(json!({"roof": true})));
    plan.add_profile(&b, PartArgs::profile("gable", "wall", len - 0.35, len, gable_end).meta(json!({"roof": true})));

    lift_all_parts(plan);
    true
}

// ---------------------------------------------------------------------------
// R4: Fillmore Center Apartments & Retail (`sf-building-256763517`, `256763525`)
// ---------------------------------------------------------------------------

fn build_fillmore_center(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 18.0; // OSM 18 m, 5 storeys postmodern beige stucco U-courtyard block
    reset_shell_plan(plan, height, 3.8, &[(4.4, "retail"), (3.4, "res"), (3.4, "res"), (3.4, "res"), (3.4, "res")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@dbd0be"),
            ("parapet", "painted-stucco@dbd0be"),
            ("trim", "cast-stone-trim@d0c4b0"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning", "awning-canvas@3f5463"),
            ("fg-overrun", "painted-steel-mid@494d52"),
            ("fg-coping", "painted-steel"),
            ("roof", "membrane-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("plant", "painted-steel-light"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    for e in &frame.edges {
        if e.length < 2.8 {
            continue;
        }
        let dir = edge_dir(e);
        // Street-facing North (Geary U-wings) & West (Fillmore) get recessed ground storefronts + awnings.
        let street_ground = matches!(dir, Dir::North | Dir::West) && e.length > 8.0;
        if street_ground {
            plan.add_box(&e.basis, PartArgs::new("belt-course", "trim", -0.04, e.length + 0.04, 4.35, 4.68, 0.0, 0.16).edge(e.index));
            let bays = ((e.length / 4.2).round() as usize).clamp(2, 6);
            let pitch = (e.length - 1.0) / bays as f64;
            for i in 0..bays {
                let s0 = 0.5 + i as f64 * pitch + 0.22;
                let s1 = 0.5 + (i + 1) as f64 * pitch - 0.22;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.85, "glass-shop", "fg-mullion", "trim", Some(("fg-awning", 1.05)));
            }
        }
        // Postmodern horizontal reveal bands & paired residential windows on upper 4 storeys (incl. inner U-courtyard!).
        plan.add_box(&e.basis, PartArgs::new("cornice", "trim", -0.04, e.length + 0.04, height - 0.34, height, 0.0, 0.24).edge(e.index));
        let wbays = ((e.length / 3.4).round() as usize).clamp(1, 8);
        let wpitch = (e.length - 0.8) / wbays as f64;
        for st in 0..4 {
            let y0 = 5.25 + st as f64 * 3.15;
            for i in 0..wbays {
                let cx = 0.4 + (i as f64 + 0.5) * wpitch;
                let hw = (wpitch * 0.34).clamp(0.45, 0.92);
                add_punched_window(plan, e, cx - hw, cx + hw, y0, y0 + 1.85, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }

    // R4 Rooftop: twin bright-white U-shaped courtyard residential roofs (`membrane-roof`)
    // with low parapet framing the inner courtyard lightwell + dark elevator overruns.
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.86, 0.34);
    // Place dark elevator overruns cleanly on both U-wings (West & East wings of the U footprint).
    for &(fx, fz) in &[(0.22, 0.48), (0.78, 0.48)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 1.85, 2.25, 0.85) {
            add_penthouse(plan, frame, x0, x1, z0, z1, height, 2.75, "fg-overrun", "fg-coping");
        }
    }
    for &(fx, fz) in &[(0.24, 0.78), (0.76, 0.78)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 1.45, 1.15, 0.75) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.15, "plant", "fg-coping", None);
        }
    }

    lift_all_parts(plan);
    true
}

fn build_fillmore_center_south(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 7.0;
    reset_shell_plan(plan, height, 2.5, &[(4.0, "retail"), (3.0, "res")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@dbd0be"),
            ("parapet", "painted-stucco@dbd0be"),
            ("trim", "cast-stone-trim@d0c4b0"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning", "awning-canvas@3f5463"),
            ("fg-coping", "painted-steel"),
            ("roof", "membrane-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("plant", "painted-steel-light"),
        ],
    );
    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);
    for e in &frame.edges {
        if edge_dir(e) == Dir::West && e.length > 10.0 {
            let bays = ((e.length / 4.2).round() as usize).clamp(2, 5);
            let pitch = (e.length - 0.8) / bays as f64;
            for i in 0..bays {
                let s0 = 0.4 + i as f64 * pitch + 0.18;
                let s1 = 0.4 + (i + 1) as f64 * pitch - 0.18;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.6, "glass-shop", "fg-mullion", "trim", Some(("fg-awning", 0.95)));
                let cx = 0.5 * (s0 + s1);
                add_punched_window(plan, e, cx - 0.95, cx + 0.95, 4.45, 6.25, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.72, 0.30);
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.50, 0.50, 1.8, 1.3, 0.9) {
        add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.05, "plant", "fg-coping", None);
    }
    lift_all_parts(plan);
    true
}

// ---------------------------------------------------------------------------
// R5: Webster Tower & Terrace (`sf-building-256763516`, 1489 Webster St, SE East)
// ---------------------------------------------------------------------------

fn build_webster_tower(plan: &mut Plan, frame: &Frame) -> bool {
    // LiDAR: medianM = 16.12 m (red-brick residential podium), maxM = 44.47 m (octagonal crown + penthouse).
    let podium_h = 15.2;
    let tower_top = 36.6;
    let crown_mid = 39.8;
    let crown_top = 42.1;
    let pent_top = 44.4;
    reset_shell_plan(
        plan,
        podium_h,
        pent_top - podium_h + 0.6,
        &[(4.0, "lobby"), (2.8, "res"), (2.8, "res"), (2.8, "res"), (2.8, "res")],
    );
    register_materials(
        plan,
        &[
            ("wall", "brick-running-bond"),
            ("parapet", "brick-running-bond"),
            ("trim", "cast-stone-trim"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-terracotta-tile", "clay-barrel-tile"),
            ("fg-terracotta-band", "terracotta"),
            ("fg-penthouse", "concrete-precast@82868a"),
            ("fg-penthouse-cap", "painted-steel-mid"),
            ("fg-louver", "perforated-metal"),
            ("roof", "asphalt-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
        ],
    );

    // 1. Red-brick residential podium covering the surveyed footprint.
    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, podium_h);
    add_perimeter_parapet(plan, frame, "parapet", "trim", podium_h, 0.85, 0.36);

    for e in &frame.edges {
        if e.length < 4.5 {
            continue;
        }
        let dir = edge_dir(e);
        // Stone water table & podium belt course.
        plan.add_box(&e.basis, PartArgs::new("base", "trim", 0.0, e.length, 0.0, 0.55, 0.0, 0.09).edge(e.index));
        plan.add_box(&e.basis, PartArgs::new("belt-course", "trim", 0.0, e.length, 3.90, 4.22, 0.0, 0.14).edge(e.index));

        if dir == Dir::North && e.length > 15.0 {
            // Recessed Geary/Webster lobby & retail glazing along podium front.
            let bays = ((e.length / 5.0).round() as usize).clamp(2, 8);
            let pitch = (e.length - 1.2) / bays as f64;
            for i in 0..bays {
                let s0 = 0.6 + i as f64 * pitch + 0.28;
                let s1 = 0.6 + (i + 1) as f64 * pitch - 0.28;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.65, "glass-shop", "fg-mullion", "trim", None);
            }
        }
        // Residential podium windows on storeys 1..4.
        let wbays = ((e.length / 4.2).round() as usize).clamp(1, 16);
        let wpitch = (e.length - 1.0) / wbays as f64;
        for st in 0..3 {
            let y0 = 4.90 + st as f64 * 3.15;
            for i in 0..wbays {
                let cx = 0.5 + (i as f64 + 0.5) * wpitch;
                let hw = (wpitch * 0.30).clamp(0.55, 1.05);
                add_punched_window(plan, e, cx - hw, cx + hw, y0, y0 + 1.85, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }

    // 2. Octagonal 11-storey residential tower shaft rising from the largest inscribed circle.
    let (icx, icz, max_r) = largest_inscribed_circle(frame);
    let r_tower = (max_r * 0.64).clamp(7.5, 13.8);
    let oct_points = |rad: f64| -> Vec<P2> {
        let step = TAU / 8.0;
        (0..8)
            .map(|i| {
                let a = (i as f64 + 0.5) * step;
                frame.to_world(icx + rad * a.cos(), icz + rad * a.sin())
            })
            .collect()
    };

    // Main octagonal brick shaft.
    let shaft_pts = oct_points(r_tower);
    if let Some(i) = plan.add_prism(PartArgs {
        kind: "roof-penthouse".into(),
        slot: "wall".into(),
        points: shaft_pts.clone(),
        y0: podium_h - 0.10,
        y1: tower_top,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    }) {
        plan.parts[i].top_cap = false;
    }

    // Articulated octagonal residential storeys (floor bands + glass windows on all 8 faces).
    let tower_storeys = 7usize;
    let st_h = (tower_top - podium_h - 0.6) / tower_storeys as f64;
    for st in 0..tower_storeys {
        let sy = podium_h + 0.3 + st as f64 * st_h;
        // Cast-stone floor stringcourse band.
        plan.add_prism(PartArgs {
            kind: "belt-course".into(),
            slot: "trim".into(),
            points: oct_points(r_tower + 0.16),
            y0: sy,
            y1: sy + 0.24,
            meta: Some(json!({"roof": true})),
            ..Default::default()
        });
        // Glazed residential windows on each of the 8 octagonal faces.
        for fi in 0..8 {
            let p0 = shaft_pts[fi];
            let p1 = shaft_pts[(fi + 1) % 8];
            let dx = p1.x - p0.x;
            let dz = p1.z - p0.z;
            let flen = dx.hypot(dz);
            if flen < 2.0 {
                continue;
            }
            let u = [dx / flen, dz / flen];
            // Outward normal away from tower center.
            let cw = frame.to_world(icx, icz);
            let mx = 0.5 * (p0.x + p1.x) - cw.x;
            let mz = 0.5 * (p0.z + p1.z) - cw.z;
            let mut n = [-u[1], u[0]];
            if mx * n[0] + mz * n[1] < 0.0 {
                n = [-n[0], -n[1]];
            }
            let fb = Basis { origin: [p0.x, p0.z], u, n };
            let win_y0 = sy + 0.72;
            let win_y1 = sy + st_h - 0.48;
            for b in 0..2 {
                let s0 = flen * (0.14 + b as f64 * 0.40);
                let s1 = s0 + flen * 0.32;
                plan.add_box(
                    &fb,
                    PartArgs::new("glass", "glass-upper", s0, s1, win_y0, win_y1, 0.015, 0.05).meta(json!({"roof": true})),
                );
                plan.add_box(
                    &fb,
                    PartArgs::new("mullion", "fg-mullion", 0.5 * (s0 + s1) - 0.035, 0.5 * (s0 + s1) + 0.035, win_y0, win_y1, 0.04, 0.09)
                        .meta(json!({"roof": true})),
                );
                plan.add_box(
                    &fb,
                    PartArgs::new("sill", "trim", s0 - 0.06, s1 + 0.06, win_y0 - 0.10, win_y0, 0.0, 0.14).meta(json!({"roof": true})),
                );
            }
        }
    }

    // 3. Signature octagonal stepped terracotta-red hipped/mansard crown roof (`clay-barrel-tile` + `terracotta`).
    // Stepped terracotta cornice collar at top of shaft.
    plan.add_prism(PartArgs {
        kind: "roof-crown".into(),
        slot: "fg-terracotta-band".into(),
        points: oct_points(r_tower * 1.05),
        y0: tower_top - 0.05,
        y1: tower_top + 0.65,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    });
    // Tier 1: Lower steep octagonal terracotta mansard frustum.
    let r1_bot = r_tower * 1.04;
    let r1_top = r_tower * 0.72;
    let rise1 = crown_mid - (tower_top + 0.60);
    let ny1 = (r1_bot - r1_top) / rise1.hypot(r1_bot - r1_top);
    plan.add_prism(PartArgs {
        kind: "roof-crown".into(),
        slot: "fg-terracotta-tile".into(),
        points: oct_points(r1_bot),
        y0: tower_top + 0.60,
        y1: crown_mid,
        meta: Some(json!({"roof": true, "shade": "smooth", "taper": r1_top / r1_bot, "ny0": ny1})),
        ..Default::default()
    });
    // Intermediate stepped terracotta collar ring.
    plan.add_prism(PartArgs {
        kind: "roof-crown".into(),
        slot: "fg-terracotta-band".into(),
        points: oct_points(r1_top * 1.03),
        y0: crown_mid - 0.04,
        y1: crown_mid + 0.42,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    });
    // Tier 2: Upper shallow octagonal terracotta hipped crown.
    let r2_bot = r1_top * 1.01;
    let r2_top = r_tower * 0.38;
    let rise2 = crown_top - (crown_mid + 0.38);
    let ny2 = (r2_bot - r2_top) / rise2.hypot(r2_bot - r2_top);
    plan.add_prism(PartArgs {
        kind: "roof-crown".into(),
        slot: "fg-terracotta-tile".into(),
        points: oct_points(r2_bot),
        y0: crown_mid + 0.38,
        y1: crown_top,
        meta: Some(json!({"roof": true, "shade": "smooth", "taper": r2_top / r2_bot, "ny0": ny2})),
        ..Default::default()
    });

    // 4. Central grey mechanical penthouse rising out of the octagonal terracotta crown.
    let r_pent = r_tower * 0.34;
    plan.add_prism(PartArgs {
        kind: "roof-penthouse".into(),
        slot: "fg-penthouse".into(),
        points: oct_points(r_pent),
        y0: crown_top - 0.15,
        y1: pent_top - 0.14,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    });
    plan.add_prism(PartArgs {
        kind: "roof-curb".into(),
        slot: "fg-penthouse-cap".into(),
        points: oct_points(r_pent * 1.05),
        y0: pent_top - 0.16,
        y1: pent_top,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    });
    // Louvered exhaust band wrapping upper mechanical penthouse.
    plan.add_prism(PartArgs {
        kind: "roof-screen".into(),
        slot: "fg-louver".into(),
        points: oct_points(r_pent * 1.02),
        y0: crown_top + 0.55,
        y1: pent_top - 0.45,
        meta: Some(json!({"roof": true})),
        ..Default::default()
    });

    lift_all_parts(plan);
    true
}

// ---------------------------------------------------------------------------
// R6: NW Fillmore-Geary Retail Strip (`ds8411`, `263227360`, `263227362`, 1800–1850 Geary)
// ---------------------------------------------------------------------------

fn build_nw_retail_geary(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 4.6; // LiDAR medianM 4.43 m, 1-story NW corner retail strip facing Geary & Fillmore
    reset_shell_plan(plan, height, 2.2, &[(4.6, "retail")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@ded3bf"),
            ("parapet", "painted-stucco@ded3bf"),
            ("fg-teal", "painted-steel-light@367d7a"),
            ("fg-teal-stucco", "painted-stucco@478380"),
            ("fg-shutter", "sectional-garage-door@9ea5ab"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning-a", "awning-canvas@396868"),
            ("fg-awning-b", "awning-canvas@723532"),
            // Monochrome calibrated B&W portrait mural palette (Photo 11 / A5)
            ("fg-mural-frame", "painted-steel"),
            ("fg-mural-light", "painted-white@e1dfd9"),
            ("fg-mural-mid", "painted-concrete@9da0a3"),
            ("fg-mural-shadow", "painted-concrete@5c6065"),
            ("fg-mural-ink", "painted-steel-light@3b4046"),
            ("roof", "membrane-roof@c9bba2"), // warm tan-gravel flat roof
            ("glass-shop", "glass-storefront"),
            ("plant", "painted-steel-light"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    for e in &frame.edges {
        let dir = edge_dir(e);
        if dir == Dir::South && e.length > 20.0 {
            // Geary Blvd 1800–1850 retail strip: teal corner trim, storefronts, roll-up retail shutters!
            plan.add_box(&e.basis, PartArgs::new("fascia", "fg-teal", -0.04, e.length + 0.04, 3.68, 4.18, 0.0, 0.16).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("cornice", "fg-teal-stucco", -0.04, e.length + 0.04, 4.18, height, 0.0, 0.12).edge(e.index));
            // Bold teal corner pier at Fillmore & Geary corner (East end of South wall).
            let east_at_start = e.start.x > e.end.x;
            let (c0, c1) = if east_at_start { (0.0, 1.05) } else { (e.length - 1.05, e.length) };
            plan.add_box(&e.basis, PartArgs::new("pier", "fg-teal", c0, c1, 0.0, height, 0.01, 0.16).edge(e.index));

            let bays = ((e.length / 5.4).round() as usize).clamp(4, 12);
            let pitch = (e.length - 1.6) / bays as f64;
            for i in 0..bays {
                let s0 = 0.8 + i as f64 * pitch + 0.22;
                let s1 = 0.8 + (i + 1) as f64 * pitch - 0.22;
                if i % 3 == 1 {
                    // Roll-up retail security shutter bay (hood + side guides + corrugated shutter curtain).
                    plan.add_box(&e.basis, PartArgs::new("roller-door", "fg-shutter", s0, s1, 0.06, 3.18, 0.02, 0.09).edge(e.index));
                    plan.add_box(&e.basis, PartArgs::new("window-head", "fg-teal", s0 - 0.06, s1 + 0.06, 3.18, 3.62, 0.02, 0.28).edge(e.index));
                    for gx in [s0 - 0.05, s1 + 0.01] {
                        plan.add_box(&e.basis, PartArgs::new("frame", "fg-mullion", gx, gx + 0.04, 0.04, 3.20, 0.02, 0.14).edge(e.index));
                    }
                } else {
                    let aw = if i % 2 == 0 { "fg-awning-a" } else { "fg-awning-b" };
                    add_storefront_bay(plan, e, s0, s1, 0.0, 3.55, "glass-shop", "fg-mullion", "fg-teal-stucco", Some((aw, 0.95)));
                }
            }
        } else if dir == Dir::East && e.length > 4.0 {
            // Fillmore-facing East flank at NW Bridge Corner: iconic B&W Fillmore Portrait Mural (`A5`, Photo 11)!
            // Teal corner pilaster + cornice tying around from Geary.
            plan.add_box(&e.basis, PartArgs::new("fascia", "fg-teal", -0.04, e.length + 0.04, 4.18, height, 0.0, 0.14).edge(e.index));
            add_fillmore_bw_portrait_mural(plan, e, 0.45, e.length - 0.45, 0.35, 4.08);
        }
    }

    // R6 Stepped warm tan-gravel roof + low stucco parapet on exposed S/E/W edges (skipping North
    // party-wall edge abutting 2-story `263227360` so parapet coping never pokes through its wall)
    // + compact commercial AC units & exhaust hoods.
    let par_y0 = height - 0.02;
    let par_y1 = height + 0.62;
    for e in &frame.edges {
        if e.length < 0.8 || edge_dir(e) == Dir::North {
            continue;
        }
        plan.add_box(
            &e.basis,
            PartArgs::new("parapet", "parapet", 0.0, e.length, par_y0, par_y1, -0.28, 0.0)
                .edge(e.index)
                .meta(json!({"roof": true})),
        );
        plan.add_box(
            &e.basis,
            PartArgs::new("coping", "fg-teal", -0.02, e.length + 0.02, par_y1 - 0.01, par_y1 + 0.09, -0.32, 0.05)
                .edge(e.index)
                .meta(json!({"roof": true})),
        );
    }
    for &fx in &[0.22, 0.48, 0.76] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, 0.50, 1.05, 0.75, 0.65) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 0.85, "plant", "fg-mullion", None);
        }
    }
    for &fx in &[0.35, 0.62] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, 0.52, 0.42, 0.42, 0.65) {
            add_roof_box(plan, frame, "roof-vent", "plant", x0, x1, height - 0.02, height + 0.58, z0, z1);
        }
    }

    lift_all_parts(plan);
    true
}

/// Architectural framed monochrome B&W Fillmore Jazz Heritage mural panel (`A5`, Photo 11)
/// mounted on the Fillmore-facing NW corner flank using calibrated greyscale 4K kit materials
/// with strictly non-coplanar depth layers (zero Z-fighting, zero stretched UVs):
/// - Charcoal steel frame + matte alabaster stucco canvas & chiaroscuro tonal triptych blocks
/// - Archival top typography header bar (`FILLMORE`) in crisp off-white block lettering
/// - Stylized monochrome tenor saxophone silhouette (neck, body, U-bow, flared bell highlight)
/// - Crisp 5-line horizontal musical staff with architectural notes & beamed flags
/// - Concentric geometric sound-wave arc segments & rhythmic lower halftone bars
fn add_fillmore_bw_portrait_mural(plan: &mut Plan, edge: &Edge, s0: f64, s1: f64, y0: f64, y1: f64) {
    let w = s1 - s0;
    let h = y1 - y0;
    if w < 2.4 || h < 2.0 {
        return;
    }
    let proj_meta = json!({"projection": 0.22});
    let add_mural_box = |plan: &mut Plan, kind: &str, slot: &str, x0: f64, x1: f64, by0: f64, by1: f64, w0: f64, w1: f64| {
        if (x1 - x0) > 0.015 && (by1 - by0) > 0.015 {
            plan.add_box(
                &edge.basis,
                PartArgs::new(kind, slot, x0, x1, by0, by1, w0, w1)
                    .edge(edge.index)
                    .shadow(false)
                    .meta(proj_meta.clone()),
            );
        }
    };
    let add_mural_plate = |plan: &mut Plan, slot: &str, profile: Vec<[f64; 2]>, w0: f64, w1: f64| {
        plan.add_plate(
            &edge.basis,
            PartArgs {
                kind: "mural-tone".into(),
                slot: slot.into(),
                profile,
                edge: Some(edge.index),
                w0,
                w1,
                cast_shadow: Some(false),
                meta: Some(proj_meta.clone()),
                ..Default::default()
            },
        );
    };

    // Layer 0 (`0.012..0.056`): Outer charcoal steel architectural border frame.
    add_mural_box(plan, "mural-frame", "fg-mural-frame", s0, s1, y0, y1, 0.012, 0.056);

    // Layer 1 (`0.056..0.070`): Matte alabaster stucco mural canvas.
    let m = 0.14;
    let (a0, a1, b0, b1) = (s0 + m, s1 - m, y0 + m, y1 - m);
    add_mural_box(plan, "mural-tone", "fg-mural-light", a0, a1, b0, b1, 0.056, 0.070);

    let cw = a1 - a0;
    let ch = b1 - b0;
    let lr = viewer_lr_sign(&edge.basis);
    // Map normalized visual left-to-right `u ∈ [0, 1]` and bottom-to-top `v ∈ [0, 1]` into canvas `(s, y)`.
    let su = |u: f64| -> f64 {
        if lr >= 0.0 { a0 + u * cw } else { a1 - u * cw }
    };
    let sy = |v: f64| -> f64 { b0 + v * ch };
    let rect_uv = |plan: &mut Plan, slot: &str, u0: f64, u1: f64, v0: f64, v1: f64, w0: f64, w1: f64| {
        let xa = su(u0);
        let xb = su(u1);
        add_mural_box(plan, "mural-tone", slot, xa.min(xb), xa.max(xb), sy(v0), sy(v1), w0, w1);
    };

    // Layer 2 (`0.070..0.080`): Balanced archival B&W chiaroscuro background composition:
    // dark charcoal archival header strip + left slate column + mid-grey center acoustic field.
    rect_uv(plan, "fg-mural-ink", 0.0, 1.0, 0.80, 1.0, 0.070, 0.080);
    rect_uv(plan, "fg-mural-shadow", 0.0, 0.36, 0.14, 0.80, 0.070, 0.080);
    rect_uv(plan, "fg-mural-mid", 0.36, 0.68, 0.14, 0.80, 0.070, 0.080);
    rect_uv(plan, "fg-mural-ink", 0.0, 1.0, 0.0, 0.14, 0.070, 0.080);

    // Layer 3 (`0.080..0.090`): Crisp thin white architectural divider rules framing header & plinth.
    rect_uv(plan, "fg-mural-light", 0.02, 0.98, 0.785, 0.805, 0.080, 0.090);
    rect_uv(plan, "fg-mural-light", 0.02, 0.98, 0.135, 0.152, 0.080, 0.090);

    // Archival top typography strip (`FILLMORE` raised crisp monochrome block letters centered in header).
    let header_h = (ch * 0.12).clamp(0.24, 0.42);
    let header_pitch = (cw * 0.088).clamp(header_h * 0.78, 0.56);
    add_block_text(
        plan,
        &edge.basis,
        Some(edge.index),
        "FILLMORE",
        0.5 * (a0 + a1),
        sy(0.90),
        header_h,
        header_pitch,
        0.080,
        0.096,
        "fg-mural-light",
        false,
    );

    // Layer 3 (`0.080..0.092`): Stylized monochrome tenor saxophone / brass horn silhouette on left-center bay
    // (clean convex polygonal segments: mouthpiece neck, angled body tube, curved lower U-bow, flared bell).
    let quad_uv = |pts: [(f64, f64); 4]| -> Vec<[f64; 2]> { pts.iter().map(|&(u, v)| [su(u), sy(v)]).collect() };
    // Neck + mouthpiece angled toward top-left.
    add_mural_plate(plan, "fg-mural-light", quad_uv([(0.09, 0.72), (0.17, 0.75), (0.21, 0.69), (0.14, 0.67)]), 0.080, 0.092);
    // Main diagonal saxophone body column.
    add_mural_plate(plan, "fg-mural-light", quad_uv([(0.14, 0.68), (0.21, 0.69), (0.29, 0.27), (0.21, 0.25)]), 0.080, 0.092);
    // Sweeping lower U-bow turning up toward the bell.
    add_mural_plate(plan, "fg-mural-light", quad_uv([(0.21, 0.25), (0.29, 0.27), (0.37, 0.30), (0.31, 0.20)]), 0.080, 0.092);
    // Ascending flared brass bell cone.
    add_mural_plate(plan, "fg-mural-light", quad_uv([(0.30, 0.24), (0.37, 0.29), (0.47, 0.53), (0.33, 0.48)]), 0.080, 0.092);
    // Layer 4 (`0.092..0.102`): Crisp dark interior bell aperture & metallic keywork tone accents.
    add_mural_plate(plan, "fg-mural-ink", quad_uv([(0.35, 0.47), (0.45, 0.51), (0.42, 0.44), (0.35, 0.42)]), 0.092, 0.102);
    for k in 0..4 {
        let f = k as f64 / 3.0;
        let ku = 0.19 + 0.06 * f;
        let kv = 0.60 - 0.24 * f;
        rect_uv(plan, "fg-mural-ink", ku - 0.014, ku + 0.014, kv - 0.018, kv + 0.018, 0.092, 0.102);
    }

    // Layer 3 (`0.080..0.090`): Expanding concentric geometric sound-wave arc segments radiating from horn bell.
    for &(rad_u, rad_v, slot) in &[(0.09, 0.12, "fg-mural-light"), (0.15, 0.19, "fg-mural-ink"), (0.21, 0.26, "fg-mural-shadow")] {
        let steps = 5usize;
        let a_start = -0.35_f64;
        let a_end = 0.95_f64;
        for s in 0..steps {
            let t0 = a_start + (a_end - a_start) * (s as f64 / steps as f64);
            let t1 = a_start + (a_end - a_start) * ((s + 1) as f64 / steps as f64);
            let thick = 0.011;
            let (cu, cv) = (0.43, 0.50);
            let poly = quad_uv([
                (cu + (rad_u - thick) * t0.cos(), cv + (rad_v - thick) * t0.sin()),
                (cu + (rad_u + thick) * t0.cos(), cv + (rad_v + thick) * t0.sin()),
                (cu + (rad_u + thick) * t1.cos(), cv + (rad_v + thick) * t1.sin()),
                (cu + (rad_u - thick) * t1.cos(), cv + (rad_v - thick) * t1.sin()),
            ]);
            add_mural_plate(plan, slot, poly, 0.080, 0.090);
        }
    }

    // Layer 3 (`0.080..0.090`): Crisp 5-line horizontal musical staff spanning right acoustic bay.
    for line in 0..5 {
        let lv = 0.30 + line as f64 * 0.055;
        rect_uv(plan, "fg-mural-ink", 0.50, 0.96, lv - 0.007, lv + 0.007, 0.080, 0.090);
    }
    // Layer 4 (`0.090..0.102`): Architectural musical notes (heads, stems & diagonal beamed eighth-note pair).
    let notes: [(f64, f64); 4] = [(0.58, 0.355), (0.68, 0.41), (0.79, 0.465), (0.89, 0.355)];
    for &(nu, nv) in &notes {
        rect_uv(plan, "fg-mural-ink", nu - 0.022, nu + 0.022, nv - 0.024, nv + 0.024, 0.090, 0.102);
        rect_uv(plan, "fg-mural-ink", nu + 0.012, nu + 0.024, nv, nv + 0.20, 0.090, 0.102);
    }
    // Connecting eighth-note beams across the two note pairs.
    add_mural_plate(plan, "fg-mural-ink", quad_uv([(0.592, 0.54), (0.704, 0.595), (0.704, 0.625), (0.592, 0.57)]), 0.090, 0.102);
    add_mural_plate(plan, "fg-mural-ink", quad_uv([(0.802, 0.65), (0.914, 0.545), (0.914, 0.575), (0.802, 0.68)]), 0.090, 0.102);

    // Layer 3 (`0.080..0.090`): Rhythmic archival halftone cadence bars inside the dark lower plinth.
    for k in 0..10 {
        let ku0 = 0.05 + k as f64 * 0.092;
        let bar_h = if k % 3 == 0 { 0.075 } else if k % 2 == 0 { 0.052 } else { 0.036 };
        rect_uv(plan, "fg-mural-light", ku0, ku0 + 0.055, 0.03, 0.03 + bar_h, 0.080, 0.090);
    }
}

fn build_nw_retail_upper(plan: &mut Plan, frame: &Frame, is_south_1633: bool) -> bool {
    let height = 7.0; // LiDAR medianM 7.19 m / 6.53 m, 2-story NW Fillmore retail
    reset_shell_plan(plan, height, 2.4, &[(3.8, "retail"), (3.2, "office")]);
    register_materials(
        plan,
        &[
            ("wall", if is_south_1633 { "painted-stucco@dcd3c2" } else { "painted-stucco@d4c8b4" }),
            ("parapet", "painted-stucco@dcd3c2"),
            ("fg-teal", "painted-steel-light@367d7a"),
            ("fg-shutter", "sectional-garage-door@a0a6ac"),
            ("fg-mullion", "anodized-aluminium"),
            ("trim", "cast-stone-trim"),
            ("roof", if is_south_1633 { "membrane-roof" } else { "membrane-roof@c5b69c" }),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("plant", "painted-steel-light"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    for e in &frame.edges {
        let dir = edge_dir(e);
        if dir == Dir::East && e.length > 4.0 {
            // Fillmore Street front: teal fascia trim, storefront glazing + roll-up shutter, 2nd-floor windows.
            plan.add_box(&e.basis, PartArgs::new("fascia", "fg-teal", -0.04, e.length + 0.04, 3.65, 4.10, 0.0, 0.15).edge(e.index));
            plan.add_box(&e.basis, PartArgs::new("cornice", "fg-teal", -0.04, e.length + 0.04, height - 0.32, height, 0.0, 0.20).edge(e.index));
            let mid = 0.5 * e.length;
            add_storefront_bay(plan, e, 0.45, mid - 0.15, 0.0, 3.55, "glass-shop", "fg-mullion", "trim", None);
            if is_south_1633 {
                plan.add_box(&e.basis, PartArgs::new("roller-door", "fg-shutter", mid + 0.15, e.length - 0.45, 0.06, 3.25, 0.02, 0.09).edge(e.index));
            } else {
                add_storefront_bay(plan, e, mid + 0.15, e.length - 0.45, 0.0, 3.55, "glass-shop", "fg-mullion", "trim", None);
            }
            add_punched_window(plan, e, 0.85, mid - 0.35, 4.55, 6.20, "glass-upper", "fg-mullion", "trim", 2);
            add_punched_window(plan, e, mid + 0.35, e.length - 0.85, 4.55, 6.20, "glass-upper", "fg-mullion", "trim", 2);
        } else if dir == Dir::South && is_south_1633 && e.length > 20.0 {
            // Upper south frieze rising cleanly above 1-story `ds8411` (`y = 5.25..7.0 m`):
            // explicit `projection: 0.22` overrides `PARTY_PROJECTION_ALLOWANCE` on this upper
            // exposed clerestory plane so `Clamp::apply` never flattens sills, mullions, or glass
            // coplanar with the wall prism (eliminating diagonal Z-fighting streaks in `04d`).
            let pmeta = json!({"projection": 0.22});
            plan.add_box(
                &e.basis,
                PartArgs::new("cornice", "fg-teal", -0.02, e.length + 0.02, height - 0.30, height, 0.01, 0.18)
                    .edge(e.index)
                    .meta(pmeta.clone()),
            );
            plan.add_box(
                &e.basis,
                PartArgs::new("belt-course", "trim", -0.02, e.length + 0.02, 5.20, 5.36, 0.01, 0.12)
                    .edge(e.index)
                    .meta(pmeta.clone()),
            );
            let bays = ((e.length / 5.5).round() as usize).clamp(4, 12);
            let pitch = (e.length - 2.0) / bays as f64;
            for i in 0..bays {
                let cx = 1.0 + (i as f64 + 0.5) * pitch;
                let (ws0, ws1, wy0, wy1) = (cx - 0.95, cx + 0.95, 5.48, 6.52);
                plan.add_box(&e.basis, PartArgs::new("glass", "glass-upper", ws0, ws1, wy0, wy1, 0.025, 0.055).edge(e.index).meta(pmeta.clone()));
                plan.add_box(&e.basis, PartArgs::new("sill", "trim", ws0 - 0.08, ws1 + 0.08, wy0 - 0.10, wy0, 0.01, 0.15).edge(e.index).meta(pmeta.clone()));
                plan.add_box(&e.basis, PartArgs::new("window-head", "trim", ws0 - 0.07, ws1 + 0.07, wy1, wy1 + 0.10, 0.01, 0.14).edge(e.index).meta(pmeta.clone()));
                for k in 0..=2 {
                    let s = ws0 + (ws1 - ws0) * (k as f64 / 2.0);
                    let hw = if k == 0 || k == 2 { 0.045 } else { 0.028 };
                    plan.add_box(&e.basis, PartArgs::new("mullion", "fg-mullion", s - hw, s + hw, wy0, wy1, 0.055, 0.105).edge(e.index).meta(pmeta.clone()));
                }
                let ym = wy0 + (wy1 - wy0) * 0.52;
                plan.add_box(&e.basis, PartArgs::new("transom", "fg-mullion", ws0, ws1, ym - 0.024, ym + 0.024, 0.055, 0.095).edge(e.index).meta(pmeta.clone()));
            }
        }
    }

    add_perimeter_parapet(plan, frame, "parapet", "fg-teal", height, 0.65, 0.28);
    for &fx in &[0.25, 0.58, 0.82] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, 0.50, 1.0, 0.72, 0.65) {
            add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 0.90, "plant", "fg-mullion", None);
        }
    }

    lift_all_parts(plan);
    true
}

// ---------------------------------------------------------------------------
// R7: NW West & SW West Blocks (`263227931`, `197355959` & flanking corridor parcels)
// ---------------------------------------------------------------------------

/// `sf-building-263227931` (1640 Steiner St, 27-vertex scalloped bay-window apartment block):
/// keep its real scalloped bay-window geometry while calibrating stucco, ground retail
/// storefronts, grey gravel flat roof, lightwell parapets, stair penthouse & screened HVAC deck.
fn enhance_nw_west_block(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 11.0; // LiDAR medianM 11.02 m, 4 storeys
    reset_shell_plan(plan, height, 3.4, &[(3.2, "retail"), (2.6, "res"), (2.6, "res"), (2.6, "res")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@ded3c0"),
            ("parapet", "painted-stucco@ded3c0"),
            ("trim", "cast-stone-trim"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning", "awning-canvas@495b54"),
            ("fg-screen", "perforated-metal"),
            ("fg-coping", "painted-steel"),
            ("roof", "asphalt-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("glass-sky", "glass-sky"),
            ("plant", "painted-steel-light"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    for e in &frame.edges {
        if e.length < 2.2 {
            continue;
        }
        let dir = edge_dir(e);
        if dir == Dir::South && e.length > 5.0 {
            // Geary-facing bay-window residential over neighborhood retail storefronts.
            add_storefront_bay(plan, e, 0.45, e.length - 0.45, 0.0, 3.0, "glass-shop", "fg-mullion", "trim", Some(("fg-awning", 0.90)));
        }
        if matches!(dir, Dir::South | Dir::West | Dir::East | Dir::North) && e.length > 2.4 {
            let wbays = ((e.length / 3.4).round() as usize).clamp(1, 5);
            let wpitch = (e.length - 0.5) / wbays as f64;
            for st in 0..3 {
                let y0 = 3.65 + st as f64 * 2.45;
                for i in 0..wbays {
                    let cx = 0.25 + (i as f64 + 0.5) * wpitch;
                    let hw = (wpitch * 0.34).clamp(0.45, 0.95);
                    add_punched_window(plan, e, cx - hw, cx + hw, y0, y0 + 1.55, "glass-upper", "fg-mullion", "trim", 2);
                }
            }
        }
    }

    // R7 Rooftop: grey built-up gravel roof, parapet coping, lightwell skylight, stair penthouse, screened HVAC deck.
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.78, 0.30);
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.30, 0.50, 1.85, 1.45, 0.75) {
        add_penthouse(plan, frame, x0, x1, z0, z1, height, 2.35, "wall", "fg-coping");
    }
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.68, 0.50, 2.2, 1.25, 0.75) {
        add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.15, "plant", "fg-coping", Some("fg-screen"));
    }
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.50, 0.45, 1.35, 1.0, 0.70) {
        add_skylight_monitor(plan, frame, x0, x1, z0, z1, height, 0.42, 0.35, "fg-coping", "glass-sky");
    }

    lift_all_parts(plan);
    true
}

/// `sf-building-197355959` (SW West block, 1835–1875 Geary, immediately west of The Fillmore):
/// 3–4 story stucco/precast residential-over-retail block with weathered concrete/gravel flat roof,
/// interior lightwell skylight, twin stair penthouses, and louvered screened HVAC deck.
fn build_sw_west_block(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 11.2; // LiDAR medianM 11.12 m, OSM 11 m
    reset_shell_plan(plan, height, 3.6, &[(3.8, "retail"), (2.5, "res"), (2.5, "res"), (2.4, "res")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@d7cbb7"),
            ("parapet", "painted-stucco@d7cbb7"),
            ("fg-podium", "concrete-precast@c9c1b3"),
            ("trim", "cast-stone-trim"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning", "awning-canvas@5c3c3e"),
            ("fg-screen", "perforated-metal"),
            ("fg-coping", "painted-steel"),
            ("roof", "deck-concrete"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("glass-sky", "glass-sky"),
            ("plant", "painted-steel-light"),
        ],
    );

    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);

    for e in &frame.edges {
        if e.length < 6.0 {
            continue;
        }
        let dir = edge_dir(e);
        if dir == Dir::North {
            // Geary Blvd ground retail storefronts with precast podium piers & awnings.
            plan.add_box(&e.basis, PartArgs::new("belt-course", "fg-podium", -0.04, e.length + 0.04, 3.70, 4.05, 0.0, 0.18).edge(e.index));
            let bays = ((e.length / 4.8).round() as usize).clamp(4, 10);
            let pitch = (e.length - 1.2) / bays as f64;
            for i in 0..bays {
                let s0 = 0.6 + i as f64 * pitch + 0.24;
                let s1 = 0.6 + (i + 1) as f64 * pitch - 0.24;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.45, "glass-shop", "fg-mullion", "fg-podium", Some(("fg-awning", 1.00)));
            }
        }
        // Upper residential floors with recessed windows & cornice band.
        plan.add_box(&e.basis, PartArgs::new("cornice", "fg-podium", -0.04, e.length + 0.04, height - 0.30, height, 0.0, 0.22).edge(e.index));
        let wbays = ((e.length / 4.0).round() as usize).clamp(2, 11);
        let wpitch = (e.length - 1.2) / wbays as f64;
        for st in 0..2 {
            let y0 = 4.65 + st as f64 * 3.05;
            for i in 0..wbays {
                let cx = 0.6 + (i as f64 + 0.5) * wpitch;
                let hw = (wpitch * 0.34).clamp(0.65, 1.15);
                add_punched_window(plan, e, cx - hw, cx + hw, y0, y0 + 1.85, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }

    // R7 Rooftop: concrete roof deck, central interior lightwell parapet/skylight, twin stair penthouses, screened HVAC deck.
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.85, 0.34);
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.50, 0.50, 4.2, 3.2, 1.8) {
        add_skylight_monitor(plan, frame, x0, x1, z0, z1, height, 0.72, 0.65, "fg-coping", "glass-sky");
    }
    for &(fx, fz) in &[(0.24, 0.34), (0.76, 0.66)] {
        if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, fx, fz, 2.1, 2.4, 1.2) {
            add_penthouse(plan, frame, x0, x1, z0, z1, height, 2.55, "wall", "fg-coping");
        }
    }
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.26, 0.70, 3.6, 2.2, 1.2) {
        add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.35, "plant", "fg-coping", Some("fg-screen"));
    }

    lift_all_parts(plan);
    true
}

fn build_sw_far_west(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 6.2; // LiDAR medianM 6.18 m
    reset_shell_plan(plan, height, 2.6, &[(3.4, "retail"), (2.8, "commercial")]);
    register_materials(
        plan,
        &[
            ("wall", "painted-stucco@d8cebc"),
            ("parapet", "painted-stucco@d8cebc"),
            ("trim", "cast-stone-trim"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-screen", "perforated-metal"),
            ("fg-coping", "painted-steel"),
            ("roof", "asphalt-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("plant", "painted-steel-light"),
        ],
    );
    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);
    for e in &frame.edges {
        if e.length < 8.0 {
            continue;
        }
        let dir = edge_dir(e);
        if matches!(dir, Dir::North | Dir::West) {
            let bays = ((e.length / 4.8).round() as usize).clamp(2, 8);
            let pitch = (e.length - 0.8) / bays as f64;
            for i in 0..bays {
                let s0 = 0.4 + i as f64 * pitch + 0.22;
                let s1 = 0.4 + (i + 1) as f64 * pitch - 0.22;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.15, "glass-shop", "fg-mullion", "trim", None);
                let cx = 0.5 * (s0 + s1);
                add_punched_window(plan, e, cx - 0.85, cx + 0.85, 3.85, 5.45, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.68, 0.30);
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.52, 0.52, 2.4, 1.8, 1.0) {
        add_hvac_unit(plan, frame, x0, x1, z0, z1, height, 1.10, "plant", "fg-coping", Some("fg-screen"));
    }
    lift_all_parts(plan);
    true
}

fn build_sw_fillmore_south(plan: &mut Plan, frame: &Frame) -> bool {
    let height = 9.0; // LiDAR medianM 8.61 m, 1525–1539 Fillmore
    reset_shell_plan(plan, height, 2.8, &[(3.8, "retail"), (2.6, "res"), (2.6, "res")]);
    register_materials(
        plan,
        &[
            ("wall", "brick-common-bond"),
            ("parapet", "brick-common-bond"),
            ("trim", "cast-stone-trim"),
            ("fg-mullion", "anodized-aluminium"),
            ("fg-awning", "awning-canvas@6e2f30"),
            ("fg-coping", "painted-steel"),
            ("roof", "asphalt-roof"),
            ("glass-shop", "glass-storefront"),
            ("glass-upper", "glass-shell"),
            ("plant", "painted-steel-light"),
        ],
    );
    add_wall_prism_and_roof_slab(plan, frame, "wall", "roof", 0.0, height);
    for e in &frame.edges {
        if edge_dir(e) == Dir::East && e.length > 8.0 {
            let bays = ((e.length / 4.2).round() as usize).clamp(2, 4);
            let pitch = (e.length - 0.8) / bays as f64;
            for i in 0..bays {
                let s0 = 0.4 + i as f64 * pitch + 0.18;
                let s1 = 0.4 + (i + 1) as f64 * pitch - 0.18;
                add_storefront_bay(plan, e, s0, s1, 0.0, 3.55, "glass-shop", "fg-mullion", "trim", Some(("fg-awning", 0.95)));
                let cx = 0.5 * (s0 + s1);
                add_punched_window(plan, e, cx - 0.80, cx + 0.80, 4.35, 6.05, "glass-upper", "fg-mullion", "trim", 2);
                add_punched_window(plan, e, cx - 0.80, cx + 0.80, 6.65, 8.30, "glass-upper", "fg-mullion", "trim", 2);
            }
        }
    }
    add_perimeter_parapet(plan, frame, "parapet", "fg-coping", height, 0.72, 0.30);
    if let Some((x0, x1, z0, z1)) = find_safe_roof_rect(frame, 0.45, 0.50, 1.7, 1.5, 0.8) {
        add_penthouse(plan, frame, x0, x1, z0, z1, height, 2.20, "wall", "fg-coping");
    }
    lift_all_parts(plan);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameOptions, footprint_frame};
    use crate::mesh::{Clamp, Sink, emit_part};
    use crate::pipeline::{base_material_name, build_rung_with, drawn_materials, plan_building};

    fn rect_frame(lx0: f64, lx1: f64, lz0: f64, lz1: f64) -> Frame {
        let to_world = |lx: f64, lz: f64| -> P2 {
            let x = -1191.05 + GEARY_EAST[0] * lx + FILLMORE_SOUTH[0] * lz;
            let z = -704.40 + GEARY_EAST[1] * lx + FILLMORE_SOUTH[1] * lz;
            P2::new(x, z)
        };
        let pts = [to_world(lx0, lz0), to_world(lx1, lz0), to_world(lx1, lz1), to_world(lx0, lz1)];
        footprint_frame(&pts, 0, &FrameOptions { allowance: Some(0.90), ..Default::default() }).unwrap()
    }

    fn verify_plan_geometry_and_materials(plan: &Plan, frame: &Frame) {
        let kinds = crate::kit_material_kinds();
        assert!(!kinds.is_empty(), "kit-material-specs.json must load");
        assert!(is_authored_plan(plan), "{} must carry authored marker", plan.id);
        let mut clamp = Clamp::new(plan, frame);
        let mut mesh = Sink::default();
        for part in &plan.parts {
            let mat = plan.material(&part.slot).unwrap_or_else(|| panic!("{}: missing material for slot {}", plan.id, part.slot));
            let base = base_material_name(mat);
            assert!(kinds.contains_key(base), "{}: unknown kit material base '{base}' (from '{mat}')", plan.id);
            emit_part(&mut mesh, part, &mut clamp);
        }
        assert!(mesh.triangles() > 0, "{}: emitted zero triangles", plan.id);
        assert_eq!(clamp.clamped, 0, "{}: {} vertices clamped", plan.id, clamp.clamped);
        for p in &mesh.positions {
            assert!(p.iter().all(|v| v.is_finite()), "{}: non-finite position {p:?}", plan.id);
            assert!(p[1] >= plan.base_y - 0.12, "{}: vertex below base_y: {}", plan.id, p[1]);
        }
        for n in &mesh.normals {
            let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            assert!(n.iter().all(|v| v.is_finite()) && (l2 - 1.0).abs() < 1e-2, "{}: non-unit normal {n:?}", plan.id);
        }
    }

    #[test]
    fn fillmore_geary_synthetic_r1_to_r7_builders_emit_clean_meshes() {
        with_enabled_override(true, || {
            let cases: [(&str, (f64, f64, f64, f64), &str, &str); 9] = [
                (THE_FILLMORE_ID, (-38.0, -10.0, 25.0, 66.0), "brick-buff", "membrane-roof"),
                (AMC_KABUKI_ID, (12.0, 73.0, -79.0, -25.0), "concrete-precast", "membrane-roof"),
                (KINOKUNIYA_MALL_ID, (68.0, 136.0, -76.0, -25.0), "concrete-precast", "asphalt-roof"),
                (WEBSTER_SKYBRIDGE_ID, (136.0, 171.0, -64.0, -49.0), "concrete-precast", "corrugated-metal"),
                (FILLMORE_CENTER_ID, (10.0, 38.0, 25.5, 49.0), "painted-stucco", "membrane-roof"),
                (WEBSTER_TOWER_ID, (41.0, 104.0, 25.5, 87.0), "brick-running-bond", "asphalt-roof"),
                (NW_RETAIL_GEARY_ID, (-68.0, -11.0, -32.7, -25.2), "painted-stucco", "membrane-roof"),
                (NW_WEST_BLOCK_ID, (-134.0, -80.0, -41.5, -26.5), "painted-stucco", "asphalt-roof"),
                (SW_WEST_BLOCK_ID, (-81.0, -40.0, 28.5, 66.0), "painted-stucco", "deck-concrete"),
            ];
            for (id, (x0, x1, z0, z1), want_wall, want_roof) in cases {
                let frame = rect_frame(x0, x1, z0, z1);
                let mut plan = Plan { id: id.into(), base_y: 39.0, height: 12.0, ..Plan::empty() };
                assert!(apply(&mut plan, &frame), "{id} not handled");
                assert_eq!(base_material_name(plan.material("wall").unwrap()), want_wall, "{id} wall");
                assert_eq!(base_material_name(plan.material("roof").unwrap()), want_roof, "{id} roof");
                verify_plan_geometry_and_materials(&plan, &frame);
            }
        });
    }

    #[test]
    fn fillmore_geary_kill_switch_disables_all_overrides_cleanly() {
        let frame = rect_frame(-38.0, -10.0, 25.0, 66.0);
        with_enabled_override(false, || {
            assert!(!enabled());
            assert!(cache_tag().is_empty());
            let mut plan = Plan { id: THE_FILLMORE_ID.into(), base_y: 39.0, ..Plan::empty() };
            assert!(!apply(&mut plan, &frame));
            assert!(plan.parts.is_empty());
            assert!(!is_authored_plan(&plan));
        });
        with_enabled_override(true, || {
            assert!(enabled());
            assert_eq!(cache_tag(), "fillmore-geary-buildings-v1");
        });
    }

    #[test]
    fn fillmore_geary_city_buildings_r1_to_r7_survive_city_planner_and_mesh_cook() {
        // each rung is built twice and compared: no other test may turn the bevel between the two
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_, city) = crate::city::KitCity::load(&crate::repo_root().unwrap()).expect("load SF city");
        let kinds = crate::kit_material_kinds();
        let expected_keys: [(&str, &str, &str, &str); 11] = [
            // (key, expected wall base, expected roof base, signature part kind)
            ("32964237", "brick-buff", "membrane-roof", "awning"),          // R3 The Fillmore
            ("118481248", "concrete-precast", "membrane-roof", "roof-skylight"), // R1 AMC Kabuki
            ("148481438", "concrete-precast", "asphalt-roof", "roller-door"),    // R2 Kinokuniya
            ("148481441", "concrete-precast", "corrugated-metal", "roof-gable"), // R2 Webster Skybridge
            ("256763517", "painted-stucco", "membrane-roof", "roof-penthouse"),  // R4 Fillmore Center
            ("256763516", "brick-running-bond", "asphalt-roof", "roof-crown"),   // R5 Webster Tower
            ("ds8411", "painted-stucco", "membrane-roof", "mural-frame"),        // R6 NW Retail + Mural
            ("263227360", "painted-stucco", "membrane-roof", "roller-door"),     // R6 1633 Fillmore
            ("263227362", "painted-stucco", "membrane-roof", "storefront-glass"),// R6 1637 Fillmore
            ("263227931", "painted-stucco", "asphalt-roof", "roof-screen"),      // R7 NW West
            ("197355959", "painted-stucco", "deck-concrete", "roof-skylight"),   // R7 SW West
        ];

        with_enabled_override(true, || {
            for (key, want_wall, want_roof, want_part) in expected_keys {
                let (idx, rec) = city
                    .records
                    .iter()
                    .enumerate()
                    .find(|(_, r)| r.key == key)
                    .unwrap_or_else(|| panic!("Fillmore-Geary building key {key} missing from sf-city/sf-footprints"));
                assert!(!city.excluded.contains(&idx), "{key} unexpectedly excluded");

                // Gate G13 invariance check: planning at base_y = 0 vs 39.2 must shift roof by exact delta.
                let b0 = plan_building(rec, &city.world, idx as u32, 0.0).unwrap();
                let b1 = plan_building(rec, &city.world, idx as u32, 39.2).unwrap();
                let delta = (b1.plan.base_y + b1.plan.envelope.roof_top) - (b0.plan.base_y + b0.plan.envelope.roof_top);
                assert!((delta - 39.2).abs() < 1e-6, "{key}: roof delta {delta} != 39.2");

                let drawn = drawn_materials(&b1, 0);
                assert_eq!(base_material_name(&drawn.materials["wall"]), want_wall, "{key} drawn wall");
                assert_eq!(base_material_name(&drawn.materials["roof"]), want_roof, "{key} drawn roof");
                assert!(
                    b1.plan.parts.iter().any(|p| p.kind == want_part),
                    "{key} missing expected signature part '{want_part}'"
                );
                // Every building must expose F_GLASS kit glazing (`glass-storefront` or `glass-shell`/`glass-sky`).
                let has_glass = drawn.materials.values().any(|m| kinds.get(base_material_name(m)).map(|k| k == "glass").unwrap_or(false));
                assert!(has_glass, "{key} missing kit glass material for F_GLASS Fresnel");

                // Specific architectural checks on signature landmarks:
                if key == "32964237" {
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "dentil"), "The Fillmore missing Edwardian dentil cornice");
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "sign-text"), "The Fillmore missing THE FILLMORE marquee lettering");
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "window-surround"), "The Fillmore missing arched surrounds / medallions");
                }
                if key == "118481248" {
                    assert_eq!(base_material_name(&drawn.materials["fg-green-base"]), "painted-concrete");
                    assert_eq!(base_material_name(&drawn.materials["fg-amc-red"]), "signal-red");
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "sign-text"), "AMC Kabuki missing AMC lettering");
                }
                if key == "148481438" {
                    assert_eq!(base_material_name(&drawn.materials["fg-garage-door"]), "sectional-garage-door");
                    assert_eq!(base_material_name(&drawn.materials["fg-park-trim"]), "anodized-aluminium");
                    assert_eq!(base_material_name(&drawn.materials["fg-park-text"]), "lamp-lens");
                    assert_ne!(
                        base_material_name(&drawn.materials["fg-garage-shadow"]),
                        "painted-steel",
                        "Kinokuniya garage bay must not use a flat pitch-black painted-steel slab"
                    );
                    assert!(
                        b1.plan.parts.iter().filter(|p| p.kind == "roller-door").count() >= 12,
                        "Kinokuniya garage entrance must have articulated ribbed/paneled sectional door slats"
                    );
                    assert!(
                        b1.plan.parts.iter().any(|p| p.kind == "signband" && p.slot == "fg-park-face"),
                        "Kinokuniya Mall missing PARK entrance header signband"
                    );
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "sign-text"), "Kinokuniya Mall missing PARK vertical blade lettering");
                }
                if key == "256763516" {
                    assert_eq!(base_material_name(&drawn.materials["fg-terracotta-tile"]), "clay-barrel-tile");
                    assert_eq!(base_material_name(&drawn.materials["fg-terracotta-band"]), "terracotta");
                    let max_y = b1.plan.parts.iter().map(|p| p.y1).fold(0.0_f64, f64::max);
                    assert!(max_y > 39.2 + 43.0, "Webster Tower crown+penthouse must reach ~44 m, got {:.1}", max_y - 39.2);
                }
                if key == "ds8411" {
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "mural-frame"), "NW corner strip missing B&W jazz mural frame");
                    assert!(
                        b1.plan.parts.iter().filter(|p| p.kind == "mural-tone").count() >= 25,
                        "NW corner jazz heritage mural must emit layered architectural motif (sax, staff, arcs, plinth)"
                    );
                    assert!(
                        b1.plan.parts.iter().any(|p| p.kind == "sign-text" && p.slot == "fg-mural-light"),
                        "NW corner jazz mural missing archival FILLMORE header lettering"
                    );
                    assert!(b1.plan.parts.iter().any(|p| p.kind == "roller-door"), "NW corner strip missing roll-up retail shutters");
                }
                if key == "263227360" {
                    // South clerestory windows above ds8411 must carry explicit projection clearance so
                    // party-wall allowance never flattens glass/mullions coplanar with the wall prism.
                    let south_glass: Vec<_> = b1
                        .plan
                        .parts
                        .iter()
                        .filter(|p| p.kind == "glass" && p.y0 > 39.2 + 5.3)
                        .collect();
                    assert!(!south_glass.is_empty(), "263227360 missing upper south clerestory windows");
                    for g in south_glass {
                        assert!(g.w0 >= 0.02 && g.w1 > g.w0 + 0.02, "263227360 clerestory glass must stay proud of wall");
                        assert!(
                            g.meta.get("projection").and_then(|v| v.as_f64()).unwrap_or(0.0) >= 0.18,
                            "263227360 clerestory glass must carry explicit projection meta"
                        );
                    }
                }

                // Cook rungs 0, 1, 2 with facade clutter enabled: zero clamped vertices, valid materials, non-degenerate triangles & unit normals.
                for rung in [0, 1, 2] {
                    let mesh = build_rung_with(&b1, rung, 2);
                    let mesh_again = build_rung_with(&b1, rung, 2);
                    assert_eq!(mesh.triangles(), mesh_again.triangles(), "{key} rung {rung} non-deterministic tri count");
                    assert!(mesh.triangles() > 0, "{key} rung {rung} emitted 0 tris");
                    assert_eq!(mesh.clamped_vertices, 0, "{key} rung {rung} clamped {} vertices", mesh.clamped_vertices);
                    for (mat_name, _, group) in &mesh.groups {
                        let base = base_material_name(mat_name);
                        assert!(kinds.contains_key(base), "{key} rung {rung}: unknown kit material '{base}'");
                        assert!(group.positions.iter().flatten().all(|v| v.is_finite()), "{key} {mat_name}");
                        assert!(
                            group.normals.iter().all(|n| n.iter().all(|v| v.is_finite()) && (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-2),
                            "{key} {mat_name} non-unit normal"
                        );
                        for tri in group.indices.chunks_exact(3) {
                            let (a, b, c) = (group.positions[tri[0] as usize], group.positions[tri[1] as usize], group.positions[tri[2] as usize]);
                            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                            let cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
                            let area2 = cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2];
                            assert!(area2 > 1e-10, "{key} rung {rung} {mat_name}: degenerate triangle area2={area2}");
                        }
                    }
                    // Verify Webster Street Bridge leaves a >= 5.0 m clear portal over Webster Street in the middle span.
                    if key == "148481441" && rung == 0 {
                        let center = b1.frame.center;
                        for (_, _, group) in &mesh.groups {
                            for p in &group.positions {
                                let dist_mid = (p[0] - center.x).hypot(p[2] - center.z);
                                if dist_mid < 8.0 {
                                    assert!(p[1] >= 39.2 + 5.15, "Webster skybridge vertex at y={:.2} blocks Webster St roadway", p[1] - 39.2);
                                }
                            }
                        }
                    }
                }
                // Verify LOD 3 silhouette preserves Webster Tower's octagonal terracotta crown.
                if key == "256763516" {
                    let lod3 = crate::lod::reduce_plan_to_lod(&b1.plan, &b1.frame, 3);
                    assert!(lod3.iter().any(|p| p.kind == "roof-crown"), "Webster Tower LOD 3 must retain octagonal roof-crown");
                }
            }
        });

        // Verify kill switch restores generic planning cleanly (zero authored markers).
        with_enabled_override(false, || {
            let (idx, rec) = city.records.iter().enumerate().find(|(_, r)| r.key == "32964237").unwrap();
            let off_plan = plan_building(rec, &city.world, idx as u32, 39.2).unwrap();
            assert!(!is_authored_plan(&off_plan.plan), "kill switch off must not author Fillmore-Geary override");
        });

        // Verify all 3 additional flanking corridor parcels (256763525, ds3552, 261268624) also cook cleanly.
        with_enabled_override(true, || {
            for key in ["256763525", "ds3552", "261268624"] {
                let (idx, rec) = city.records.iter().enumerate().find(|(_, r)| r.key == key).unwrap_or_else(|| panic!("missing {key}"));
                let built = plan_building(rec, &city.world, idx as u32, 39.2).unwrap();
                assert!(is_authored_plan(&built.plan), "{key} not authored");
                let mesh = build_rung_with(&built, 0, 2);
                assert!(mesh.triangles() > 0 && mesh.clamped_vertices == 0, "{key}: tris={} clamped={}", mesh.triangles(), mesh.clamped_vertices);
            }
        });
    }

    #[test]
    fn fillmore_geary_materials_use_calibrated_albedos_and_glass_and_metal_tags() {
        let (_, city) = crate::city::KitCity::load(&crate::repo_root().unwrap()).expect("load SF city");
        let kinds = crate::kit_material_kinds();
        with_enabled_override(true, || {
            for id in ALL_CORRIDOR_IDS {
                let key = id.strip_prefix("sf-building-").unwrap();
                let (idx, rec) = city.records.iter().enumerate().find(|(_, r)| r.key == key).unwrap_or_else(|| panic!("missing {key}"));
                let built = plan_building(rec, &city.world, idx as u32, 39.2).unwrap();
                let drawn = drawn_materials(&built, 0);
                let mut has_glass = false;
                let mut has_metal = false;
                for (slot, mat) in &drawn.materials {
                    let base = base_material_name(mat);
                    assert!(kinds.contains_key(base), "{id} slot {slot}: unknown kit base '{base}'");
                    if kinds.get(base).map(|k| k == "glass").unwrap_or(false) {
                        has_glass = true;
                    }
                    if matches!(
                        base,
                        "anodized-aluminium" | "painted-steel" | "painted-steel-light" | "painted-steel-mid" | "corrugated-metal" | "standing-seam-metal" | "perforated-metal"
                    ) {
                        has_metal = true;
                    }
                    // Verify any explicit @rrggbb tint stays within natural calibrated linear reflectance [0.025, 0.86].
                    if let Some(hex) = crate::pipeline::material_tint(mat) {
                        let c = [((hex >> 16) & 255) as f32 / 255.0, ((hex >> 8) & 255) as f32 / 255.0, (hex & 255) as f32 / 255.0]
                            .map(|v| v.powf(2.2));
                        let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                        assert!(
                            (0.025..=0.86).contains(&luma),
                            "{id} slot {slot} mat {mat}: linear luma {luma:.4} outside calibrated physical range"
                        );
                    }
                }
                assert!(has_glass, "{id} must include kit glass for F_GLASS Fresnel");
                assert!(has_metal, "{id} must include kit metal/painted-metal");
            }
        });
    }
}
