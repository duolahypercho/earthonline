//! Market Street corridor street-furniture and tree-grate fidelity
//! (`--no-market-street-detail` disables all Market Street prop upgrades,
//! cleanly restoring previous output).
//!
//! Follows `eo_landmarks::market_street_detail::enabled()` AND
//! `props_v2::active().is_some()` by default (active in `eo-app` unless
//! `--no-market-street-detail` or `--no-street-props-v2`, inactive in
//! JS-oracle / `off_fingerprint` tests).
//!
//! What it guarantees along Market Street (The Embarcadero -> Octavia Blvd):
//! 1. **Path of Gold Historic Triple-Globe Lampposts (`Model::LampHistoric`):**
//!    upgrades every generic cobra/banner streetlamp on Market Street to the
//!    historic Path of Gold cast-iron triple-globe standard with calibrated
//!    night luminaires (`lamp_head["column"].height_m`), even without
//!    `--streetscape`.
//! 2. **Flush Cast-Iron Tree Grates (`Model::EmbarcaderoTreeGrate`):**
//!    enabled via `basins::entry_basins` on every Market Street sidewalk tree
//!    basin sized from `CaStandards` `street-tree-basin-sf`.
//! 3. **Furnishing-Zone Bike Racks & Corner Bollards (`CaStandards`):**
//!    adds cleanly aligned inverted-U brushed-steel bike racks (`Model::BikeRack`)
//!    and dark cast-iron corner bollards (`Model::Bollard`, variant 0) along
//!    wide Market Street sidewalks (`sidewalk-throughway-zone-sf` preserved,
//!    strictly clear of curb ramps, roadways, buildings, trees, prior props,
//!    and `sf-subway.json` BART/Muni stairwell openings).

use crate::furniture::{Furniture, LampLight};
use crate::{Live, Model, Prop, PropsWorld, station_at};
use eo_street::plan::{Entry, segment_kerb_ramps};
use serde::Deserialize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Surveyed Market Street endpoints (1:1 metres, scaled via `groundscale::plan`).
const MARKET_START_SURVEYED: [f64; 2] = [2206.4, -1865.1];
const MARKET_END_SURVEYED: [f64; 2] = [-345.3, 678.3];

/// Clearance radius around Embarcadero/Market St BART & Muni stairwell openings (m).
const SUBWAY_CLEARANCE_M: f64 = 9.5;

// 0 = follow `market_street_detail::enabled() && props_v2::active().is_some()`, 1 = force off, 2 = force on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
pub(crate) static OVERRIDE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Explicitly override Market Street props activation (for deterministic unit tests).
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

/// Whether Market Street corridor prop upgrades are active.
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => eo_landmarks::market_street_detail::enabled() && crate::props_v2::active().is_some(),
    }
}

/// Whether street entry `e` lies along Market Street between The Embarcadero and Octavia Blvd.
pub fn is_market_corridor_entry(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if seg.street_name != "Market Street" {
        return false;
    }
    let a = eo_data::groundscale::plan(MARKET_START_SURVEYED);
    let b = eo_data::groundscale::plan(MARKET_END_SURVEYED);
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    if l2 <= 1.0 {
        return false;
    }
    let mid = station_at(e, 0.5 * e.length, false);
    let t = ((mid.x - a[0]) * dx + (mid.z - a[1]) * dz) / l2;
    (-0.02..=1.02).contains(&t)
}

/// Whether `(x, z)` lies inside the Financial District / downtown Market Street
/// hardscape corridor (Embarcadero to 3rd St, including Embarcadero Center, Hyatt
/// Regency, One Market, and Federal Reserve granite forecourts) where wild coastal
/// verge weeds and crack grass must not sprout when `--market-corridor-look` is active.
pub fn in_market_hardscape_exclusion(x: f64, z: f64) -> bool {
    if !eo_landmarks::features::market_corridor_look() || !enabled() {
        return false;
    }
    let s = eo_data::groundscale::scale();
    let a = eo_data::groundscale::plan(MARKET_START_SURVEYED);
    let b = eo_data::groundscale::plan(MARKET_END_SURVEYED);
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz).max(1.0);
    let (ux, uz) = (dx / len, dz / len);
    let (nx, nz) = (uz, -ux);
    let (rx, rz) = (x - a[0], z - a[1]);
    let along = rx * ux + rz * uz;
    let perp = rx * nx + rz * nz;
    along >= -45.0 * s && along <= 1150.0 * s && perp.abs() <= 72.0 * s
}

fn subway_openings() -> &'static [[f64; 2]] {
    static PTS: OnceLock<Vec<[f64; 2]>> = OnceLock::new();
    PTS.get_or_init(|| {
        let Ok(txt) = eo_landmarks::subway::plan_json() else { return vec![] };
        #[derive(Deserialize)]
        struct Plan {
            #[serde(default)]
            stations: Vec<eo_landmarks::subway::Station>,
        }
        let Ok(plan) = serde_json::from_str::<Plan>(txt) else { return vec![] };
        plan.stations
            .iter()
            .flat_map(|s| s.entrances.iter().map(|e| eo_data::groundscale::plan([e.x, e.z])))
            .collect()
    })
}

fn near_subway(x: f64, z: f64) -> bool {
    let r2 = SUBWAY_CLEARANCE_M * SUBWAY_CLEARANCE_M;
    subway_openings().iter().any(|p| {
        let (dx, dz) = (p[0] - x, p[1] - z);
        dx * dx + dz * dz < r2
    })
}

/// Apply Market Street corridor street-furniture fidelity on ribbon `ei`:
/// - Upgrades every cobra/banner pole on Market Street to Path of Gold `Model::LampHistoric`.
/// - Ensures inverted-U brushed-steel `Model::BikeRack` pairs and dark cast-iron corner
///   `Model::Bollard` accents in wide Market Street furnishing zones per `CaStandards`.
pub(crate) fn apply_entry_corridor(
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
    if !is_market_corridor_entry(w, e) {
        return;
    }

    // 1. Upgrade any generic cobra/banner streetlamps on Market Street to Path of Gold `Model::LampHistoric`.
    let h_col = f.js.consts.lamp_head["column"].height_m;
    for p in props.iter_mut() {
        if matches!(p.model, Model::LampCobra | Model::LampBanner) {
            p.model = Model::LampHistoric;
            p.scale = [1.0, 1.0, 1.0];
            if let Some(l) = lights.iter_mut().find(|l| l.base == p.pos) {
                *l = f.luminaire([p.pos[0], p.pos[1] + h_col, p.pos[2]], p.pos, h_col, Model::LampHistoric);
            }
        }
    }

    // 2. Furnish wide Market Street blocks with inverted-U SFMTA bike racks & dark cast-iron corner bollards
    //    using California street-standards clearances (`kerb_vertical_offset`, `throughway_min`, `detectable_warning_depth`).
    let s0 = e.s0();
    let s1 = e.s1();
    if s1 - s0 < 14.0 {
        return;
    }
    let ramps = segment_kerb_ramps(e, &w.street.o);
    let ramp_clear = f.js.options.kerb_ramp_clear_m;
    let ramp_r = (w.std.detectable_warning_depth * 0.5).max(0.30);
    let edge_back = w.std.kerb_vertical_offset.max(w.street.o.curb_top_width + 0.30);

    for (si, &side) in [1.0_f64, -1.0_f64].iter().enumerate() {
        let walk = e.walks[si];
        // Require room for edge offset + fixture + full unobstructed `throughway_min` (1.829 m).
        if walk < edge_back + w.std.throughway_min + 0.90 {
            continue;
        }
        let wins = &ramps[si];
        let ramp_blocked = |st: f64| -> bool {
            wins.iter().any(|win| {
                let lo = (if win.flare_lo.is_finite() { win.flare_lo.min(win.lo) } else { win.lo }) - ramp_clear;
                let hi = (if win.flare_hi.is_finite() { win.flare_hi.max(win.hi) } else { win.hi }) + ramp_clear;
                st > lo && st < hi
            })
        };

        let rack_lat = e.half + edge_back + 0.38;
        let bollard_lat = e.half + edge_back + 0.08;

        // Place an inverted-U brushed-steel bike rack pair near mid-block when none stands nearby.
        let mid_s = 0.5 * (s0 + s1);
        for &offset in &[-1.1_f64, 1.1_f64] {
            let st = mid_s + offset;
            if st < s0 + 4.0 || st > s1 - 4.0 || ramp_blocked(st) {
                continue;
            }
            let fr = station_at(e, st, false);
            let x = fr.x + fr.nx * side * rack_lat;
            let z = fr.z + fr.nz * side * rack_lat;
            if near_subway(x, z)
                || w.roadway.hit(x, z, 0.45).is_some()
                || w.roadway.ramp_hit(x, z, ramp_r)
                || w.street.buildings.contains(x, z)
                || props.iter().any(|p| (p.pos[0] - x).hypot(p.pos[2] - z) < 1.6)
            {
                continue;
            }
            let y = w.ground(x, z);
            let yaw = fr.tx.atan2(fr.tz);
            props.push(Prop {
                model: Model::BikeRack,
                pos: [x, y, z],
                yaw,
                scale: [1.0, 1.0, 1.0],
                variant: 0,
                live: Live::None,
            });
        }

        // Place dark cast-iron corner protection bollards flanking each Market Street block end.
        let setback = w.street.o.ramp_width.max(w.std.throughway_min) + 0.9;
        let bollard_gap = w.std.throughway_min.max(1.22);
        for &end_s in &[s0 + setback, s0 + setback + bollard_gap, s1 - setback, s1 - setback - bollard_gap] {
            if end_s <= s0 + 1.0 || end_s >= s1 - 1.0 || ramp_blocked(end_s) {
                continue;
            }
            let fr = station_at(e, end_s, false);
            let x = fr.x + fr.nx * side * bollard_lat;
            let z = fr.z + fr.nz * side * bollard_lat;
            if near_subway(x, z)
                || w.roadway.hit(x, z, 0.30).is_some()
                || w.roadway.ramp_hit(x, z, ramp_r)
                || w.street.buildings.contains(x, z)
                || props.iter().any(|p| (p.pos[0] - x).hypot(p.pos[2] - z) < 0.95)
            {
                continue;
            }
            let y = w.ground(x, z);
            props.push(Prop {
                model: Model::Bollard,
                pos: [x, y, z],
                yaw: fr.tx.atan2(fr.tz),
                scale: [1.0, 1.0, 1.0],
                variant: 0,
                live: Live::None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn market_street_props_respects_kill_switch_and_upgrades_lamps() {
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let w = crate::load_world(&paths).expect("props world");
        let f = Furniture::new(&w).expect("furniture");

        // Locate a Market Street entry between Embarcadero and Van Ness.
        let (ei, _) = w
            .street
            .plan
            .entries
            .iter()
            .enumerate()
            .find(|(_, e)| is_market_corridor_entry(&w, e) && e.s1() - e.s0() >= 25.0)
            .expect("Market Street entry");

        let _guard = OVERRIDE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Kill switch OFF: no upgrades applied.
        set_enabled(Some(false));
        let mut props_off = vec![Prop {
            model: Model::LampCobra,
            pos: [0.0, 0.0, 0.0],
            yaw: 0.0,
            scale: [1.0; 3],
            variant: 0,
            live: Live::None,
        }];
        let mut lights_off = vec![];
        apply_entry_corridor(&f, &w, ei, &mut props_off, &mut lights_off);
        assert_eq!(props_off[0].model, Model::LampCobra);

        // Kill switch ON: generic cobra upgraded to Path of Gold `LampHistoric`.
        set_enabled(Some(true));
        let mut props_on = props_off.clone();
        let mut lights_on = vec![];
        apply_entry_corridor(&f, &w, ei, &mut props_on, &mut lights_on);
        set_enabled(None);
        assert_eq!(props_on[0].model, Model::LampHistoric, "Market St must upgrade cobra lamps to Path of Gold LampHistoric");
    }

    #[test]
    fn market_hardscape_exclusion_respects_kill_switch() {
        let prev_mcl = eo_landmarks::features::market_corridor_look();
        set_enabled(Some(true));
        // Embarcadero Center / Hyatt Regency forecourt beside Market & Spear.
        let forecourt = eo_data::groundscale::plan([2055.0, -1755.0]);
        // Golden Gate Park far from Market Street.
        let park = eo_data::groundscale::plan([-5200.0, 900.0]);

        eo_landmarks::features::set_market_corridor_look(false);
        assert!(!in_market_hardscape_exclusion(forecourt[0], forecourt[1]));

        eo_landmarks::features::set_market_corridor_look(true);
        assert!(in_market_hardscape_exclusion(forecourt[0], forecourt[1]));
        assert!(!in_market_hardscape_exclusion(park[0], park[1]));

        eo_landmarks::features::set_market_corridor_look(prev_mcl);
        set_enabled(None);
    }
}
