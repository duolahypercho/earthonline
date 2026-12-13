//! Embarcadero & Ferry Building waterfront street props (`embarcadero-props-v1.provenance.json`):
//!
//! * **Pin ③ (Plaza / Promenade Weed Exclusion):** excludes the paved Ferry Building forecourt,
//!   central pavilion plaza, Ribbon of Light, and Embarcadero bayside promenade from wild
//!   `ground_plants` (`verge_tufts`, `cracks`, `kerb_strip`, `ivy`), leaving natural hillsides,
//!   parks, and street verges (e.g. Market St) untouched.
//! * **Pin ④ (South Arcade Outdoor Café Patios — `ferryCafePatio-v1.glb`):** modular 4.20 m
//!   outdoor dining bays (warm golden market umbrellas, bistro tables/chairs, dark cast-iron
//!   railing & planters) tiled seamlessly along the Ferry Building south-wing arcade frontage,
//!   leaving the central entrance pavilion clear for pedestrians.
//! * **Pin ⑤ (Historic SF Teal Double-Globe Embarcadero Streetlamps — `lampEmbarcadero-v1.glb`):**
//!   5.45 m weathered teal cast-iron twin-globe streetlamps along the Ferry Building Embarcadero
//!   bayside promenade (twin arms straddling the curb perpendicular to the promenade, with twin
//!   `lamp_glass` luminaire sockets).
//! * **Pin ⑥ (Curb-Side London Plane Street Trees + Circular Cast-Iron Tree Grates —
//!   `embarcaderoTreeGrate-v1.glb`):** authentic San Francisco London plane street trees
//!   (`Platanus x acerifolia`, Arbor `Taxon::LondonPlane` / `street-canopy`) spaced cleanly along
//!   the Embarcadero bayside furnishing line staggered between the teal lamps, each seated inside
//!   a flush 1.80 m circular cast-iron tree grate (suppressing rectangular soil basins).
//!
//! Placement follows `props_v2::active()` by default (active in `eo-app` unless `--no-street-props-v2`,
//! off in baseline fingerprint tests like `off_fingerprint.rs`).

use crate::data::StreetProp;
use crate::furniture::{Furniture, LampLight};
use crate::{Live, Model, Prop, PropsWorld, TilePlacement, project, station_at};
use anyhow::{Context, Result, anyhow};
use eo_street::plan::{Entry, segment_kerb_ramps};
use serde_json::Value;
use std::f64::consts::FRAC_PI_2;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Provenance manifest beside the three Embarcadero hero GLBs (SHA-256 verified on load).
pub const PROVENANCE: &str = "public/assets/street-props/embarcadero-props-v1.provenance.json";

/// Surveyed Ferry Building western corners (`native/eo-landmarks/data/ferry-building.json`,
/// OSM way 558731934, 1:1 surveyed metres before `eo_data::groundscale::scale()`).
const FERRY_NW_SURVEYED: [f64; 2] = [2206.4, -2006.2];
const FERRY_SW_SURVEYED: [f64; 2] = [2325.5, -1844.6];

/// Modular 1-bay Ferry Building south-arcade café patio pitch (m, matches `ferryCafePatio-v1.glb`
/// `X: [-2.10, +2.10]`).
pub const CAFE_BAY_PITCH_M: f64 = 4.20;

/// Distance west of the Ferry Building south-wing arcade face (`v = 0`) for café patio centers (m):
/// back (`+Z`) at `v = 1.25 m`, front railing (`-Z`) at `v = 3.78 m`, well inside the dead-level
/// `v <= 5.0 m` wing apron and clear of the Ribbon of Light (`v = 12.0..14.6 m`).
pub const CAFE_CENTER_V_M: f64 = 2.60;

/// South-wing arcade café bay centers (`u` along Ferry Building NW -> SW axis, surveyed m):
/// 10 seamless 4.20 m bays spanning `u = 149.3..191.3 m`, clear of the central pavilion
/// (`u = 78.0..121.2 m`) and the SW building corner (`200.75 m`).
pub const CAFE_BAY_U_SURVEYED: [f64; 10] = [
    151.4, 155.6, 159.8, 164.0, 168.2, 172.4, 176.6, 180.8, 185.0, 189.2,
];

/// Curb-side London plane street tree stations (`u` along Ferry Building NW -> SW axis, surveyed m):
/// regular 13–13.5 m pitch along south wing (`135.5..189.0`, aligning cleanly with the south-arcade
/// café row `151.4..189.2` and clearing the south slip-merge at `u = 203.1`) and north wing
/// (`10.0..62.0`), leaving the central entrance plaza crosswalk (`70..128`) unobstructed and letting
/// the foreground hero teal double-globe lamp (`194.5`) and Ferry Building clock tower read cleanly.
pub const PROMENADE_TREE_U_SURVEYED: [f64; 10] = [
    189.0, 175.5, 162.0, 148.5, 135.5, 62.0, 49.0, 36.0, 23.0, 10.0,
];

/// Historic SF teal double-globe Embarcadero streetlamp stations (`u`, surveyed m), staggered
/// cleanly mid-way between London plane trees (`>= 5.0 m` trunk separation) and flanking the
/// central entrance pavilion plaza cleanly (`110.2` gives full sky headroom for both globes and
/// finial from the Embarcadero wet-drizzle framing south of the pavilion).
pub const PROMENADE_LAMP_U_SURVEYED: [f64; 8] = [
    194.5, 168.5, 142.5, 110.2, 89.0, 55.5, 29.5, 15.2,
];

/// Outer radius of `embarcaderoTreeGrate-v1.glb` (1.80 m diameter -> 0.90 m radius).
pub const TREE_GRATE_RADIUS_M: f64 = 0.90;

/// Outer half-depth of `lampEmbarcadero-v1.glb` octagonal plinth (0.48 m -> 0.24 m).
pub const LAMP_BASE_RADIUS_M: f64 = 0.24;

/// Luminaire globe height above ground on `lampEmbarcadero-v1.glb` (`lights: [±0.68, 4.97, 0.0]`).
pub const LAMP_LIGHT_HEIGHT_M: f64 = 4.97;

#[derive(Clone, Debug)]
pub struct EmbarcaderoAssets {
    pub lamp: StreetProp,
    pub cafe_patio: StreetProp,
    pub tree_grate: StreetProp,
}

fn load_entry(repo: &Path, key: &str) -> Result<StreetProp> {
    let path = repo.join(PROVENANCE);
    let text = std::fs::read_to_string(&path).with_context(|| format!("{}", path.display()))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{}", path.display()))?;
    let a = v["assets"][key].as_object().ok_or_else(|| anyhow!("{PROVENANCE}: no assets.{key}"))?;
    let s = |k: &str| {
        a.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| anyhow!("{PROVENANCE}: {key} has no {k}"))
    };
    Ok(StreetProp {
        path: s("path")?,
        sha256: s("sha256")?,
        bytes: a.get("bytes").and_then(Value::as_u64).ok_or_else(|| anyhow!("{PROVENANCE}: {key} has no bytes"))?,
        triangles: a.get("triangles").and_then(Value::as_u64),
        dimensions_m: a.get("dimensionsM").and_then(Value::as_array).map(|d| d.iter().filter_map(Value::as_f64).collect()),
    })
}

/// Read `embarcadero-props-v1.provenance.json` (the GLBs themselves are SHA-256 verified by `eo-render`).
pub fn load(repo: &Path) -> Result<EmbarcaderoAssets> {
    Ok(EmbarcaderoAssets {
        lamp: load_entry(repo, "lampEmbarcadero")?,
        cafe_patio: load_entry(repo, "ferryCafePatio")?,
        tree_grate: load_entry(repo, "embarcaderoTreeGrate")?,
    })
}

/// Kill switch disabling Embarcadero corridor detail overrides (mirrors `eo_landmarks::embarcadero_detail::SWITCH`).
pub const DETAIL_SWITCH: &str = "--no-embarcadero-detail";

/// 0 = follow `props_v2::active()`, 1 = force off, 2 = force on (for deterministic tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// 0 = read CLI (`--no-embarcadero-detail`), 1 = forced off, 2 = forced on.
static DETAIL_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static ASSETS: OnceLock<Option<EmbarcaderoAssets>> = OnceLock::new();

/// Override Embarcadero corridor detail prop enhancements (`None` reads CLI `--no-embarcadero-detail`).
pub fn set_detail_enabled(on: Option<bool>) {
    DETAIL_OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether Embarcadero corridor detail prop enhancements are active (`--no-embarcadero-detail` disables).
pub fn detail_enabled() -> bool {
    if !enabled() {
        return false;
    }
    match DETAIL_OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| !std::env::args().any(|a| a == DETAIL_SWITCH))
        }
    }
}

/// Whether `(x, z)` lies inside one of the 4 surveyed Embarcadero F-Market boarding platforms
/// (Ferry Terminal & Washington) whose curved corrugated canopies are drawn by `eo-landmarks::embarcadero_detail`.
pub fn in_fmarket_platform_footprint(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    let (u, v) = ferry_uv(x, z);
    let u_s = u / s;
    let v_s = v / s;
    let in_u = (44.0..=158.0).contains(&u_s) || (-174.0..=-48.0).contains(&u_s);
    in_u && (31.0..=53.0).contains(&v_s)
}

/// Whether `(x, z)` lies on the Embarcadero bayside or center-median corridor (`u in [-580, 520]`,
/// `v in [-10, 56]`) where generic cobra/historic streetlamps upgrade to teal `LampEmbarcadero`.
pub fn in_embarcadero_lamp_corridor(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    let (u, v) = ferry_uv(x, z);
    let u_s = u / s;
    let v_s = v / s;
    (-580.0..=520.0).contains(&u_s) && (-10.0..=56.0).contains(&v_s)
}

/// Override whether Embarcadero hero props placement is enabled (`None` follows `--street-props-v2`).
pub fn set_enabled(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether Embarcadero hero props placement is enabled.
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => crate::props_v2::active().is_some(),
    }
}

/// Loaded provenance manifest when readable (independent of placement switch, so `eo-render`
/// can cook the 3 GLBs into the library and budget tests verify them).
pub fn try_load(repo: &Path) -> Option<EmbarcaderoAssets> {
    load(repo).ok()
}

/// Cached provenance manifest for the discovered repo root (None if not yet present on disk).
pub fn cached() -> Option<&'static EmbarcaderoAssets> {
    ASSETS
        .get_or_init(|| {
            let paths = eo_data::DataPaths::discover().ok()?;
            load(&paths.repo_root).ok()
        })
        .as_ref()
}

/// Surveyed Ferry Building local frame `(origin_nw, u_se, n_west, length_m)` on the drawn plan.
/// - `u` runs from NW (`0`) to SW (`length_m ≈ 200.75 * groundscale`).
/// - `n` (`v` axis) points west out of the arcade facade toward The Embarcadero (`(-0.8050, +0.5933)`).
pub fn ferry_frame() -> ([f64; 2], [f64; 2], [f64; 2], f64) {
    let s = eo_data::groundscale::scale();
    let nw = [FERRY_NW_SURVEYED[0] * s, FERRY_NW_SURVEYED[1] * s];
    let sw = [FERRY_SW_SURVEYED[0] * s, FERRY_SW_SURVEYED[1] * s];
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let n = [-u[1], u[0]];
    (nw, u, n, len)
}

/// Project world `(x, z)` into Ferry Building local coordinates `(u, v)` (drawn metres).
pub fn ferry_uv(x: f64, z: f64) -> (f64, f64) {
    let (nw, u, n, _) = ferry_frame();
    let (dx, dz) = (x - nw[0], z - nw[1]);
    (dx * u[0] + dz * u[1], dx * n[0] + dz * n[1])
}

/// Convert Ferry Building local `(u, v)` (drawn metres) back to world `[x, z]`.
pub fn ferry_xz(u_m: f64, v_m: f64) -> [f64; 2] {
    let (nw, u, n, _) = ferry_frame();
    [nw[0] + u[0] * u_m + n[0] * v_m, nw[1] + u[1] * u_m + n[1] * v_m]
}

/// Yaw aligning local `+X` along `u_nw` (parallel to Ferry Building facade, SW -> NW) and
/// local `-Z` outward along `n_west` toward The Embarcadero promenade.
pub fn ferry_facade_yaw() -> f64 {
    let (_, _, n, _) = ferry_frame();
    (-n[0]).atan2(-n[1])
}

/// Pin ③: whether `(x, z)` lies inside the paved Ferry Building plaza, central entrance forecourt,
/// Ribbon of Light, or bayside Embarcadero promenade apron where wild coastal scrub bushes and
/// sidewalk/verge weeds must never sprout.
///
/// Covers `u in [-40, L + 35]` m and `v in [-55, 23.5]` m (scaled by groundscale): extends from
/// the bayward Ferry Plaza edge across the building, forecourt, Ribbon of Light, and bayside
/// Embarcadero sidewalk to the curb back (`v ~ 22.5 m`), stopping well short of The Embarcadero
/// palm median (`v > 31 m`) and leaving all parks, hillsides, and street verges (e.g. Market St)
/// untouched.
pub fn in_ferry_plaza_exclusion(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    let (_, _, _, len) = ferry_frame();
    let (u, v) = ferry_uv(x, z);
    let core = u >= -40.0 * s && u <= len + 35.0 * s && v >= -55.0 * s && v <= 23.5 * s;
    // When Embarcadero corridor detail is enabled, also keep wild scrub weeds off the paved
    // Herb Caen Way bayside promenade north (Pier 1/3/5/7) and south (Agriculture Bldg -> Pier 14).
    let herb_caen_promenade = detail_enabled()
        && u >= -380.0 * s
        && u <= 470.0 * s
        && v >= -18.0 * s
        && v <= 17.5 * s;
    core || herb_caen_promenade
}

/// Whether street entry `e` is a bayside segment of `The Embarcadero` near the Ferry Building.
fn is_embarcadero_ferry_entry(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if seg.street_name != "The Embarcadero" {
        return false;
    }
    let s = eo_data::groundscale::scale();
    let (_, _, _, len) = ferry_frame();
    e.points.iter().any(|p| {
        let (u, v) = ferry_uv(p[0], p[1]);
        u >= -150.0 * s && u <= len + 150.0 * s && v >= 5.0 * s && v <= 42.0 * s
    })
}

/// Which side (`+1.0` or `-1.0`) of an Embarcadero entry faces east toward the Ferry Building.
fn bayside_sign(e: &Entry) -> f64 {
    let f = station_at(e, 0.5 * e.length, false);
    let (_, v_pos) = ferry_uv(f.x + f.nx * 5.0, f.z + f.nz * 5.0);
    let (_, v_neg) = ferry_uv(f.x - f.nx * 5.0, f.z - f.nz * 5.0);
    if v_pos < v_neg { 1.0 } else { -1.0 }
}

/// London plane (`Platanus`) street-tree variant and realistic pollarded Embarcadero street-tree
/// scale (`~7.65 m` tall, `~3.70 m` airy crown), tagged with Arbor `Taxon::LondonPlane` when
/// `--arbor` is enabled so every neighboring promenade tree draws a unique branch silhouette
/// without overwhelming the 5.45 m teal double-globe lamps or the Ferry Building clock tower.
fn london_plane_variant_and_scale(arbor_on: bool, idx: usize) -> (u16, [f32; 3]) {
    let species_list = crate::eztree::street_tree_species().ok();
    let base_idx = species_list
        .and_then(|list| list.iter().position(|s| s == "street-canopy"))
        .unwrap_or(0);
    let (h_scale, c_scale) = match crate::eztree::ez_species("street-canopy") {
        Ok(sp) => {
            // Subtle natural per-tree height/crown variation matching pollarded Embarcadero Platanus.
            let jitter = ((idx as f64 * 0.618_033_988_7).fract() - 0.5) * 0.08;
            let target_h = 7.65 * (1.0 + jitter);
            let target_crown = 3.70 * (1.0 - jitter * 0.5);
            let hs = if sp.height_m > 0.1 { (target_h / sp.height_m).clamp(0.65, 1.20) } else { 0.80 };
            let cw = 2.0 * sp.max_half_crown_m;
            let cs = if cw > 0.5 { (target_crown / cw).clamp(0.60, 1.15) } else { 0.72 };
            (hs as f32, cs as f32)
        }
        Err(_) => (0.80, 0.72),
    };
    let variant = if arbor_on {
        let arbor_var = (idx * 3 + 1) % crate::arbor::VARIANTS;
        crate::arbor::tag_variant(base_idx as u16, crate::arbor::Taxon::LondonPlane, arbor_var)
    } else {
        base_idx as u16
    };
    (variant, [c_scale, h_scale, c_scale])
}

/// Apply Pin ⑤ (teal double-globe Embarcadero streetlamps) and Pin ⑥ (curb-side London plane
/// street trees + circular cast-iron grates) on bayside Embarcadero entries along the Ferry
/// Building corridor. Called from `Furniture::finish` when `embarcadero_props::enabled()`.
pub(crate) fn apply_entry_promenade(
    f: &Furniture,
    w: &PropsWorld,
    ei: usize,
    props: &mut Vec<Prop>,
    lights: &mut Vec<LampLight>,
) {
    if !enabled() {
        return;
    }
    let e = &w.street.plan.entries[ei];
    let s = eo_data::groundscale::scale();
    let (_, _, _, len) = ferry_frame();
    let (core_u0, core_u1) = (-8.0 * s, len + 8.0 * s);
    let in_core_bayside = |x: f64, z: f64| -> bool {
        let (u, v) = ferry_uv(x, z);
        u >= core_u0 && u <= core_u1 && v < 25.5 * s
    };

    // Corridor-wide Embarcadero detail enhancements (`--no-embarcadero-detail` turns off cleanly):
    // - Suppress generic small bus-shelter boxes inside the 4 surveyed F-Market platforms owned by
    //   `eo-landmarks::embarcadero_detail`'s curved corrugated "FERRY TERMINAL" canopies.
    // - Upgrade generic black cobra/historic poles on the Embarcadero bayside & median corridor
    //   (outside the core Ferry Building frontage) to historic SF teal double-globe `LampEmbarcadero`.
    if detail_enabled() && w.segment_of(e).street_name == "The Embarcadero" {
        let mut kept_detail = Vec::with_capacity(props.len());
        for mut p in props.drain(..) {
            if matches!(p.model, Model::TransitShelter) && in_fmarket_platform_footprint(p.pos[0], p.pos[2]) {
                continue;
            }
            if matches!(p.model, Model::LampHistoric | Model::LampBanner | Model::LampCobra)
                && !in_core_bayside(p.pos[0], p.pos[2])
                && in_embarcadero_lamp_corridor(p.pos[0], p.pos[2])
            {
                p.model = Model::LampEmbarcadero;
                p.yaw += FRAC_PI_2;
                p.scale = [1.0, 1.0, 1.0];
                p.variant = 0;
                if let Some(l) = lights.iter_mut().find(|l| l.base.map(f64::to_bits) == p.pos.map(f64::to_bits)) {
                    *l = f.luminaire([p.pos[0], p.pos[1] + LAMP_LIGHT_HEIGHT_M, p.pos[2]], p.pos, LAMP_LIGHT_HEIGHT_M, Model::LampHistoric);
                }
            }
            kept_detail.push(p);
        }
        *props = kept_detail;
    }

    if !is_embarcadero_ferry_entry(w, e) {
        return;
    }
    let side = bayside_sign(e);
    let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
    if !(walk >= w.street.o.min_sidewalk_width) {
        return;
    }
    let is_bayside_pos = |x: f64, z: f64| -> bool {
        let (_, v) = ferry_uv(x, z);
        v < 25.5 * s
    };

    // 1. Upgrade bayside Embarcadero lamps outside the core frontage in-place to `LampEmbarcadero`
    //    (continuous teal double-globe rhythm along the waterfront), and clear default oversized
    //    `LampHistoric` poles inside the core frontage so our staggered layout owns it cleanly.
    let mut dropped_lamp_bases: Vec<[u64; 3]> = vec![];
    let mut kept = Vec::with_capacity(props.len());
    for mut p in props.drain(..) {
        if matches!(p.model, Model::LampHistoric | Model::LampBanner | Model::LampCobra)
            && is_bayside_pos(p.pos[0], p.pos[2])
        {
            if in_core_bayside(p.pos[0], p.pos[2]) {
                dropped_lamp_bases.push(p.pos.map(f64::to_bits));
                continue;
            }
            p.model = Model::LampEmbarcadero;
            p.yaw += FRAC_PI_2;
            p.scale = [1.0, 1.0, 1.0];
            p.variant = 0;
            if let Some(l) = lights.iter_mut().find(|l| l.base.map(f64::to_bits) == p.pos.map(f64::to_bits)) {
                *l = f.luminaire([p.pos[0], p.pos[1] + LAMP_LIGHT_HEIGHT_M, p.pos[2]], p.pos, LAMP_LIGHT_HEIGHT_M, Model::LampHistoric);
            }
        }
        kept.push(p);
    }
    *props = kept;
    if !dropped_lamp_bases.is_empty() {
        lights.retain(|l| !dropped_lamp_bases.contains(&l.base.map(f64::to_bits)));
    }

    // Check if this entry overlaps the core Ferry Building waterfront promenade (`u in [-8, L+4]`).
    let u_pts: Vec<f64> = e.points.iter().map(|p| ferry_uv(p[0], p[1]).0).collect();
    let e_u_min = u_pts.iter().copied().fold(f64::INFINITY, f64::min);
    let e_u_max = u_pts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if e_u_max < core_u0 || e_u_min > core_u1 {
        return;
    }

    let ramps = segment_kerb_ramps(e, &w.street.o);
    let wins = &ramps[if side > 0.0 { 0 } else { 1 }];
    let ramp_clear = f.js.options.kerb_ramp_clear_m;
    let ramp_blocked = |st: f64| -> bool {
        wins.iter().any(|win| {
            let lo = (if win.flare_lo.is_finite() { win.flare_lo.min(win.lo) } else { win.lo }) - ramp_clear;
            let hi = (if win.flare_hi.is_finite() { win.flare_hi.max(win.hi) } else { win.hi }) + ramp_clear;
            st > lo && st < hi
        })
    };

    // California / SF standards-based curb offsets:
    // - Circular tree grate (r=0.90 m) hugs the curb stone closely (outer rim clear of curb face
    //   & >= 0.25 m clear of the green bike lane, trunk center well past `kerb_vertical_offset`).
    // - Teal streetlamp base (r=0.24 m) clears `curb_top_width + kerb_vertical_offset` (18 in) and
    //   sits slightly east (inward) of the curb-side tree line so twin globes & shafts stand clear
    //   of foreground tree trunks along the promenade furnishing line.
    let curb = w.street.o.curb_top_width;
    let inner = e.half + curb;
    let lamp_lat = (inner + w.std.kerb_vertical_offset + LAMP_BASE_RADIUS_M + 0.40)
        .min(e.half + walk - LAMP_BASE_RADIUS_M - 0.15)
        .max(inner + w.std.kerb_vertical_offset + LAMP_BASE_RADIUS_M);
    let tree_lat = (e.half + TREE_GRATE_RADIUS_M + 0.35 * curb)
        .min(e.half + walk - TREE_GRATE_RADIUS_M - 0.10)
        .max(e.half + TREE_GRATE_RADIUS_M + 0.02);

    // Helper: project a surveyed `u` coordinate onto entry `e`, returning `(station, frame)`
    // only when `e` is the interior owner of that `u` (deduplicates across adjacent segments).
    let project_u = |u_surveyed: f64| -> Option<f64> {
        let u_m = u_surveyed * s;
        if u_m < e_u_min - 0.05 || u_m > e_u_max + 0.05 {
            return None;
        }
        // Use the entry's midpoint `v` so the projection lands directly on the centerline.
        let mid = station_at(e, 0.5 * e.length, false);
        let (_, v_mid) = ferry_uv(mid.x, mid.z);
        let p = ferry_xz(u_m, v_mid);
        let (st, _, _) = project(e, p[0], p[1])?;
        if st >= 0.4 && st <= e.length - 0.4 { Some(st) } else { None }
    };

    let mut placed_lamps: Vec<[f64; 2]> = vec![];
    let mut placed_grates: Vec<[f64; 2]> = vec![];

    // 2. Place historic SF teal double-globe Embarcadero streetlamps (Pin ⑤).
    for &u_lamp in &PROMENADE_LAMP_U_SURVEYED {
        let Some(st0) = project_u(u_lamp) else { continue };
        for nudge in [0.0, 1.5, -1.5, 3.0, -3.0] {
            let st = st0 + nudge;
            if st < 0.5 || st > e.length - 0.5 || ramp_blocked(st) {
                continue;
            }
            let fr = station_at(e, st, false);
            let (nx, nz) = (fr.nx * fr.miter, fr.nz * fr.miter);
            let (x, z) = (fr.x + nx * side * lamp_lat, fr.z + nz * side * lamp_lat);
            if w.roadway.hit(x, z, LAMP_BASE_RADIUS_M + 0.05).is_some() || w.street.buildings.contains(x, z) {
                continue;
            }
            let y = w.ground(x, z);
            // `facing` points local +Z into the sidewalk and -Z toward the carriageway; adding
            // `+FRAC_PI_2` orients the twin `±X` scroll arms perpendicular across the curb
            // (one globe toward the bike lane/roadway, one toward the promenade) matching 2761.jpg.
            let facing = (side * nx).atan2(side * nz);
            let yaw = facing + FRAC_PI_2;
            let pos = [x, y, z];
            props.push(Prop {
                model: Model::LampEmbarcadero,
                pos,
                yaw,
                scale: [1.0, 1.0, 1.0],
                variant: 0,
                live: Live::None,
            });
            lights.push(f.luminaire([x, y + LAMP_LIGHT_HEIGHT_M, z], pos, LAMP_LIGHT_HEIGHT_M, Model::LampHistoric));
            placed_lamps.push([x, z]);
            break;
        }
    }

    // 3. Place curb-side London plane street trees + circular cast-iron tree grates (Pin ⑥).
    for (idx, &u_tree) in PROMENADE_TREE_U_SURVEYED.iter().enumerate() {
        let Some(st0) = project_u(u_tree) else { continue };
        for nudge in [0.0, 1.5, -1.5, 3.0, -3.0] {
            let st = st0 + nudge;
            if st < 0.8 || st > e.length - 0.8 || ramp_blocked(st) {
                continue;
            }
            let fr = station_at(e, st, false);
            let (nx, nz) = (fr.nx * fr.miter, fr.nz * fr.miter);
            let (x, z) = (fr.x + nx * side * tree_lat, fr.z + nz * side * tree_lat);
            if placed_lamps.iter().any(|l| (l[0] - x).hypot(l[1] - z) < 3.0) {
                continue;
            }
            if placed_grates.iter().any(|g| (g[0] - x).hypot(g[1] - z) < 6.0) {
                continue;
            }
            if w.roadway.hit(x, z, TREE_GRATE_RADIUS_M - 0.05).is_some() || w.street.buildings.contains(x, z) {
                continue;
            }
            let y = w.ground(x, z);
            let facing = (side * nx).atan2(side * nz);
            // Seat the circular cast-iron grate 4 mm above center sidewalk grade: its +25 mm rim
            // clears mild sidewalk cross-slopes without concrete z-fighting while its -20 mm outer
            // skirt stays watertight below grade on the downhill edge.
            props.push(Prop {
                model: Model::EmbarcaderoTreeGrate,
                pos: [x, y + 0.004, z],
                yaw: facing,
                scale: [1.0, 1.0, 1.0],
                variant: 0,
                live: Live::None,
            });
            let (variant, scale) = london_plane_variant_and_scale(f.arbor, idx);
            let spin = ((idx as f64 * 1.618_033_988_7).fract() - 0.5) * std::f64::consts::TAU;
            props.push(Prop {
                model: Model::Tree,
                pos: [x, y, z],
                yaw: facing + spin,
                scale,
                variant,
                live: Live::None,
            });
            placed_grates.push([x, z]);
            break;
        }
    }

    // 4. Clear random curbside clutter that would clip into our circular grates or teal lamps.
    if !placed_grates.is_empty() || !placed_lamps.is_empty() {
        props.retain(|p| {
            if matches!(p.model, Model::LampEmbarcadero | Model::EmbarcaderoTreeGrate | Model::Tree) {
                return true;
            }
            let near_grate = placed_grates.iter().any(|g| (g[0] - p.pos[0]).hypot(g[1] - p.pos[2]) < 1.55);
            let near_lamp = placed_lamps.iter().any(|l| (l[0] - p.pos[0]).hypot(l[1] - p.pos[2]) < 0.95);
            !(near_grate || near_lamp)
        });
    }
}

/// Non-vegetation everyday life furniture stations along the Ferry Building western promenade
/// (`(u_surveyed, v_surveyed, yaw_offset_rad, model)`), strictly clear of the Ribbon of Light
/// (`v = 12.15..14.30`), open sandstone arch walkways, north-wing benches, south-wing café patios
/// (`u = 149.3..191.3, v = 1.25..3.78`), crosswalk guide rails, wayfinding pylons, teal lamps,
/// and curbside tree grates.
#[derive(Clone, Copy, Debug)]
pub struct PromenadeFurnitureStation {
    pub u_surveyed: f64,
    pub v_surveyed: f64,
    pub yaw_offset_rad: f64,
    pub half_u_m: f64,
    pub half_v_m: f64,
    pub model: Model,
}

pub const PROMENADE_FURNITURE_STATIONS: [PromenadeFurnitureStation; 20] = [
    // Litter bins (`Model::WasteBin`, 0.59 x 0.58 m) beside north-wing benches, flanking the central
    // plaza furnishing line, beside the south café patio approach, and along the outer promenade.
    PromenadeFurnitureStation { u_surveyed: 14.2, v_surveyed: 3.2, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    PromenadeFurnitureStation { u_surveyed: 42.5, v_surveyed: 3.2, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    PromenadeFurnitureStation { u_surveyed: 75.6, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    PromenadeFurnitureStation { u_surveyed: 123.6, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    PromenadeFurnitureStation { u_surveyed: 146.5, v_surveyed: 2.8, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    PromenadeFurnitureStation { u_surveyed: 170.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.34, half_v_m: 0.34, model: Model::WasteBin },
    // Surveyed commuter & marketplace bike racks (`Model::BikeRack`, 1.90 x 0.74 m) aligned cleanly
    // along the outer promenade furnishing strip west of the Ribbon of Light.
    PromenadeFurnitureStation { u_surveyed: 13.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.98, half_v_m: 0.40, model: Model::BikeRack },
    PromenadeFurnitureStation { u_surveyed: 39.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.98, half_v_m: 0.40, model: Model::BikeRack },
    PromenadeFurnitureStation { u_surveyed: 44.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.98, half_v_m: 0.40, model: Model::BikeRack },
    PromenadeFurnitureStation { u_surveyed: 150.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.98, half_v_m: 0.40, model: Model::BikeRack },
    PromenadeFurnitureStation { u_surveyed: 155.5, v_surveyed: 15.25, yaw_offset_rad: 0.0, half_u_m: 0.98, half_v_m: 0.40, model: Model::BikeRack },
    // Café & marketplace A-frame menu boards (`Model::SandwichBoard`, 0.50 x 0.61 m) adding organic
    // micro-variety beside select south-wing dining bays & north-wing marketplace arches.
    PromenadeFurnitureStation { u_surveyed: 66.4, v_surveyed: 2.2, yaw_offset_rad: -0.16, half_u_m: 0.32, half_v_m: 0.36, model: Model::SandwichBoard },
    PromenadeFurnitureStation { u_surveyed: 149.8, v_surveyed: 4.35, yaw_offset_rad: 0.18, half_u_m: 0.32, half_v_m: 0.36, model: Model::SandwichBoard },
    PromenadeFurnitureStation { u_surveyed: 162.0, v_surveyed: 4.35, yaw_offset_rad: -0.14, half_u_m: 0.32, half_v_m: 0.36, model: Model::SandwichBoard },
    PromenadeFurnitureStation { u_surveyed: 178.6, v_surveyed: 4.35, yaw_offset_rad: 0.22, half_u_m: 0.32, half_v_m: 0.36, model: Model::SandwichBoard },
    // Classic San Francisco promenade & Harry Bridges Plaza newspaper box banks (`Model::NewsBox`, 0.58 x 0.44 m).
    PromenadeFurnitureStation { u_surveyed: 78.2, v_surveyed: 15.25, yaw_offset_rad: std::f64::consts::PI, half_u_m: 0.32, half_v_m: 0.26, model: Model::NewsBox },
    PromenadeFurnitureStation { u_surveyed: 79.0, v_surveyed: 15.25, yaw_offset_rad: std::f64::consts::PI, half_u_m: 0.32, half_v_m: 0.26, model: Model::NewsBox },
    PromenadeFurnitureStation { u_surveyed: 119.5, v_surveyed: 55.2, yaw_offset_rad: 0.0, half_u_m: 0.32, half_v_m: 0.26, model: Model::NewsBox },
    PromenadeFurnitureStation { u_surveyed: 120.25, v_surveyed: 55.2, yaw_offset_rad: 0.0, half_u_m: 0.32, half_v_m: 0.26, model: Model::NewsBox },
    PromenadeFurnitureStation { u_surveyed: 121.0, v_surveyed: 55.2, yaw_offset_rad: 0.0, half_u_m: 0.32, half_v_m: 0.26, model: Model::NewsBox },
];

/// Pin ④: place modular Ferry Building south-wing arcade outdoor café patios (`Model::FerryCafePatio`)
/// and grounded non-vegetation everyday promenade furniture (`WasteBin`, `BikeRack`, `SandwichBoard`,
/// `NewsBox`) for 128 m tile `key`, deterministic per tile with zero cross-ribbon duplication.
pub(crate) fn plan_tile_cafes(w: &PropsWorld, key: (i32, i32), out: &mut TilePlacement) {
    if !enabled() {
        return;
    }
    let s = eo_data::groundscale::scale();
    let yaw = ferry_facade_yaw();
    let v = CAFE_CENTER_V_M * s;
    for &u_surveyed in &CAFE_BAY_U_SURVEYED {
        let [x, z] = ferry_xz(u_surveyed * s, v);
        if eo_street::tile_key(x, z) != key {
            continue;
        }
        if w.street.buildings.contains(x, z) {
            continue;
        }
        // Seat 100% flush on the Ferry Building wing apron (`ferry_building.rs` holds `v <= 5.0`
        // dead level at exact `level_at = sw.ground(x, z) + sw.o.footway_lift`).
        let y = w.street.ground(x, z) + w.street.o.footway_lift;
        out.props.push(Prop {
            model: Model::FerryCafePatio,
            pos: [x, y, z],
            yaw,
            scale: [1.0, 1.0, 1.0],
            variant: 0,
            live: Live::None,
        });
    }
    for (idx, st) in PROMENADE_FURNITURE_STATIONS.iter().enumerate() {
        let [x, z] = ferry_xz(st.u_surveyed * s, st.v_surveyed * s);
        if eo_street::tile_key(x, z) != key {
            continue;
        }
        let rad = st.half_u_m.max(st.half_v_m) * s;
        if w.street.buildings.contains(x, z) || w.roadway.hit(x, z, rad).is_some() {
            continue;
        }
        // Seat flush on the drawn street sidewalk where present, else on the Ferry Building forecourt apron.
        let y = w.street.paved_at(x, z).unwrap_or_else(|| w.street.ground(x, z) + w.street.o.footway_lift);
        let variant = match st.model {
            Model::NewsBox | Model::SandwichBoard => (idx % 3) as u16,
            _ => 0,
        };
        out.props.push(Prop {
            model: st.model,
            pos: [x, y, z],
            yaw: yaw + st.yaw_offset_rad,
            scale: [1.0, 1.0, 1.0],
            variant,
            live: Live::None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embarcadero_detail_prop_zones_and_kill_switch() {
        let s = eo_data::groundscale::scale();
        // Ferry Building northbound F-Market platform (way 196670577: u=60..83, v=34.8..37.8)
        let nb = ferry_xz(72.0 * s, 36.2 * s);
        assert!(in_fmarket_platform_footprint(nb[0], nb[1]));
        assert!(in_embarcadero_lamp_corridor(nb[0], nb[1]));
        // Ferry Building bayside arcade must NOT match F-Market platform suppression
        let arcade = ferry_xz(100.0 * s, 3.0 * s);
        assert!(!in_fmarket_platform_footprint(arcade[0], arcade[1]));
        // Market Street well inland (`v = 160 m`) must NOT match Embarcadero lamp corridor
        let market = ferry_xz(100.0 * s, 160.0 * s);
        assert!(!in_embarcadero_lamp_corridor(market[0], market[1]));

        // Kill switch disables detail overrides even when base props_v2 is enabled
        set_enabled(Some(true));
        set_detail_enabled(Some(false));
        assert!(!detail_enabled());
        set_detail_enabled(Some(true));
        assert!(detail_enabled());
        set_detail_enabled(None);
        set_enabled(None);
    }
}
