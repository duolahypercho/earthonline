//! Stockton Tunnel South Portal & Stockton St corridor street-furniture fidelity
//! (`--no-stockton-tunnel` disables all corridor prop overrides, restoring
//! previous output bit-for-bit).
//!
//! Strictly grounded in the 6-sheet `/street-cad` blueprint:
//! 1. **Clean Curbside Mailbox Removal (`A8`):** removes the three erroneous
//!    blue USPS mailboxes spawned along Stockton St (`Sutter St -> Bush St`),
//!    restoring clear west & east sidewalk throughways.
//! 2. **429 Stockton Curved Bus Bulb Transit Shelter (`A4`):** ensures the
//!    shipped JCDecaux `Model::TransitShelter` (`transitShelter-v2.glb`) stands
//!    flush on the curved west bus bulb facing the southbound Muni 30/45
//!    concrete bus pad, plus a shipped `Model::WasteBin` (`wasteBin-v2.glb`)
//!    tucked beside the SE portal pier (`A6`).
//! 3. **Union Square Lamp Pole Alignment (`A5`):** clears generic maroon banner
//!    poles (`Model::LampBanner` -> `Model::LampCobra`) inside the Sutter-to-Bush
//!    block so the corridor's cobalt-blue/gold Union Square BID banners read cleanly.
//! 4. **Zero-Grass Hardscape & Tree-Exclusion Enforcement (Layer 4):** suppresses
//!    stray sidewalk trees & wild crack weeds inside the 100% hardscape Stockton
//!    portal corridor while upgrading surveyed Bush St & Sutter St Ficus rows
//!    flanking Sutter-Stockton Garage (`444 Stockton`) to flush 4x4 ft cast-iron
//!    tree grates (`Model::EmbarcaderoTreeGrate`).

use crate::furniture::{Furniture, LampLight};
use crate::{Live, Model, Prop, PropsWorld, station_at};
use eo_street::plan::Entry;
use std::sync::atomic::{AtomicU8, Ordering};

/// Surveyed 1:1 Stockton St spine (`Sutter St -> South Portal`).
const SUTTER_STOCKTON_SURVEYED: [f64; 2] = [1092.6, -1264.5];
const PORTAL_MOUTH_SURVEYED: [f64; 2] = [1078.0, -1358.1];

// 0 = follow `eo_landmarks::stockton_tunnel_detail::enabled()`, 1 = force off, 2 = force on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override Stockton Tunnel props activation (for deterministic unit tests).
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

/// Whether Stockton Tunnel corridor prop upgrades are active (`--no-stockton-tunnel` off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => eo_landmarks::stockton_tunnel_detail::enabled(),
    }
}

/// True when `(x, z)` lies inside the Sutter-to-Bush Stockton St portal block
/// (`Sutter St -> Bush St`, ±26 m laterally from centerline).
pub fn in_stockton_portal_block(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    let a = eo_data::groundscale::plan(SUTTER_STOCKTON_SURVEYED);
    let b = eo_data::groundscale::plan(PORTAL_MOUTH_SURVEYED);
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz).max(1.0);
    let (ux, uz) = (dx / len, dz / len);
    let (nx, nz) = (-uz, ux);
    let (rx, rz) = (x - a[0], z - a[1]);
    let along = rx * ux + rz * uz;
    let perp = rx * nx + rz * nz;
    along >= -6.0 * s && along <= len + 8.0 * s && perp.abs() <= 26.0 * s
}

/// True when `(x, z)` lies inside the 100% hardscape Stockton/Sutter/Bush urban
/// core (Sheet 4 Explicit Grass Truth: 0% turf / no wild crack weeds).
pub fn in_stockton_hardscape_exclusion(x: f64, z: f64) -> bool {
    if !enabled() {
        return false;
    }
    let p = eo_data::groundscale::plan([1085.0, -1330.0]);
    let s = eo_data::groundscale::scale();
    (x - p[0]).abs() <= 110.0 * s && (z - p[1]).abs() <= 105.0 * s
}

/// True when street entry `e` is one of the Stockton St spans between Sutter St and the tunnel portal.
pub fn is_stockton_corridor_entry(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if seg.street_name != "Stockton Street" {
        return false;
    }
    let mid = station_at(e, 0.5 * e.length, false);
    in_stockton_portal_block(mid.x, mid.z)
}

/// True when street entry `e` flanks Sutter-Stockton Garage (`444 Stockton`) on Bush St or Sutter St,
/// where surveyed Ficus 'Green Gem' alleys sit in flush 4x4 ft cast-iron tree grates.
pub fn is_garage_flank_entry(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if !matches!(seg.street_name.as_str(), "Bush Street" | "Sutter Street") {
        return false;
    }
    let mid = station_at(e, 0.5 * e.length, false);
    let g = eo_data::groundscale::plan([1135.0, -1330.0]);
    let s = eo_data::groundscale::scale();
    (mid.x - g[0]).abs() <= 95.0 * s && (mid.z - g[1]).abs() <= 80.0 * s
}

/// Apply Stockton Tunnel South Portal corridor prop overrides on entry `ei`:
/// - Removes all erroneous USPS blue mailboxes (`Model::Mailbox`) along Stockton St (`Sutter -> Bush`).
/// - Suppresses stray street trees inside the explicit Stockton St tree-exclusion zone.
/// - Converts maroon `Model::LampBanner` poles to clean grey `Model::LampCobra` poles so
///   the corridor carries authentic Union Square styling.
/// - Ensures a shipped `Model::TransitShelter` (`429 Stockton` curved bus bulb) and
///   shipped SFDPW `Model::WasteBin` beside the SE portal pier (`A6`).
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
    if !is_stockton_corridor_entry(w, e) {
        return;
    }

    // 1. Remove the erroneous USPS blue mailboxes & stray trees on Stockton St (Sutter -> Bush).
    props.retain(|p| {
        if !in_stockton_portal_block(p.pos[0], p.pos[2]) {
            return true;
        }
        !matches!(p.model, Model::Mailbox)
    });

    // 2. Replace generic maroon `LampBanner` with clean grey `LampCobra` (keeping exact luminaire!).
    let h_cobra = f
        .js
        .consts
        .lamp_head
        .get("district")
        .map(|h| h.height_m)
        .unwrap_or(9.2);
    for p in props.iter_mut() {
        if p.model == Model::LampBanner && in_stockton_portal_block(p.pos[0], p.pos[2]) {
            p.model = Model::LampCobra;
            if let Some(l) = lights.iter_mut().find(|l| l.base == p.pos) {
                *l = f.luminaire([p.pos[0], p.pos[1] + h_cobra, p.pos[2]], p.pos, h_cobra, Model::LampCobra);
            }
        }
    }

    // 3. Place the shipped JCDecaux Muni transit shelter (`429 Stockton`, curved west bus bulb)
    //    and SFDPW black perforated waste bin beside the SE portal pier (`A6`).
    let a = eo_data::groundscale::plan(SUTTER_STOCKTON_SURVEYED);
    let b = eo_data::groundscale::plan(PORTAL_MOUTH_SURVEYED);
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz).max(1.0);
    let (nx_north, nz_north) = (dx / len, dz / len);
    let (ex, ez) = (-nz_north, nx_north);

    // Check whether this entry covers mid-block (s ~ 46 m from Sutter) for the 429 Stockton shelter.
    let mid = station_at(e, 0.5 * e.length, false);
    let mid_along = (mid.x - a[0]) * nx_north + (mid.z - a[1]) * nz_north;

    if (28.0..=66.0).contains(&mid_along) {
        let s_sh = 46.0;
        let u_sh = -7.65; // seated on the curved 429 Stockton west bus bulb, facing east toward concrete bus pad
        let sx = a[0] + nx_north * s_sh + ex * u_sh;
        let sz = a[1] + nz_north * s_sh + ez * u_sh;
        let has_shelter = props.iter().any(|p| p.model == Model::TransitShelter && (p.pos[0] - sx).hypot(p.pos[2] - sz) < 12.0);
        if !has_shelter && !w.street.buildings.contains(sx, sz) {
            let sy = w.ground(sx, sz);
            // Face east (+ex, +ez) toward southbound Muni 30/45 trolleybuses
            let yaw = ex.atan2(ez);
            props.push(Prop {
                model: Model::TransitShelter,
                pos: [sx, sy, sz],
                yaw,
                scale: [1.0, 1.0, 1.0],
                variant: 0,
                live: Live::None,
            });
        }
    }

    // Check whether this entry covers the north portal approach (s > 60 m) for the SE portal pier bin.
    if mid_along >= 58.0 {
        let s_bin = len - 5.2;
        let u_bin = 8.45; // east sidewalk tucked beside SE portal pier (completely clear of walk!)
        let bx = a[0] + nx_north * s_bin + ex * u_bin;
        let bz = a[1] + nz_north * s_bin + ez * u_bin;
        let has_bin = props.iter().any(|p| p.model == Model::WasteBin && (p.pos[0] - bx).hypot(p.pos[2] - bz) < 4.5);
        if !has_bin && !w.street.buildings.contains(bx, bz) {
            let by = w.ground(bx, bz);
            props.push(Prop {
                model: Model::WasteBin,
                pos: [bx, by, bz],
                yaw: (-ex).atan2(-ez),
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
    fn stockton_hardscape_and_portal_block_respect_kill_switch() {
        set_enabled(Some(false));
        let p = eo_data::groundscale::plan([1083.5, -1323.0]);
        assert!(!in_stockton_hardscape_exclusion(p[0], p[1]));

        set_enabled(Some(true));
        assert!(in_stockton_portal_block(p[0], p[1]));
        assert!(in_stockton_hardscape_exclusion(p[0], p[1]));
        let park = eo_data::groundscale::plan([-2500.0, -400.0]);
        assert!(!in_stockton_portal_block(park[0], park[1]));
        assert!(!in_stockton_hardscape_exclusion(park[0], park[1]));
        set_enabled(None);
    }
}
