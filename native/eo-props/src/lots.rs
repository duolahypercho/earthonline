//! (`--lot-cars`, with eo-street `--lot-surface`; parking plan stage P7)
//! Parked cars in the open-air car parks' stalls (eo-street `lots::LotSet`).
//!
//! Each regular stall of a lot holds a car with the kerbs' default occupancy
//! (`1 - parkedEmptyStallRate`, the JS rules' share of empty stalls), drawn
//! from its own seeded stream (`StreetRandom` on the world seed, the lot and
//! the stall), so a stall is always full or always empty. The body comes
//! from the catalogue's local-street mix (`parkingWeight`, the band past every
//! ranked class) among the bodies that fit the stall (its width less the
//! kerb rules' `targetGap`, and its length); the paint from the body's paint
//! set, never the same tone as the car in the previous stall. The car stands
//! in the middle of the stall, nose in, on the lot's paving
//! (`StreetWorld::surface_at`). Accessible spaces stay empty.
//!
//! Each car is a `ParkedCar` with its own stall id (`parking::stall_id` on
//! `lot:<osm id>`), entry `LOT_ENTRY`, side 0 and station 0, so it is drawn,
//! grounded and left for `--npc-life` like the kerbs' cars.

use crate::{ParkedCar, PropsWorld, StreetRandom, parking, pick_weighted};
use eo_street::lots::StallKind;
use std::sync::atomic::{AtomicBool, Ordering};

/// A lot car's `ParkedCar::entry`: it stands on no street ribbon.
pub const LOT_ENTRY: u32 = u32::MAX;

static LOT_CARS: AtomicBool = AtomicBool::new(false);

/// `--lot-cars` for every props world this process builds.
pub fn set_lot_cars(on: bool) {
    LOT_CARS.store(on, Ordering::Relaxed);
}

pub fn lot_cars() -> bool {
    LOT_CARS.load(Ordering::Relaxed)
}

/// The stall id of stall `i` of lot `osm`.
pub fn lot_stall_id(osm: &str, i: usize) -> u64 {
    parking::stall_id(&format!("lot:{osm}"), 0, i as u32)
}

/// The kerbs' default occupancy (`1 - parkedEmptyStallRate`), or None without the rule.
pub fn occupancy(w: &PropsWorld) -> Option<f64> {
    w.js.consts["parkedEmptyStallRate"].as_f64().map(|e| 1.0 - e)
}

/// Clear dimensions in metres and the direction into an angled stall.
pub struct StallFrame {
    pub length: f64,
    pub width: f64,
    pub heading: f64,
}

/// Use the same frame for a resident vehicle and a visitor.
pub fn stall_frame(st: &eo_street::lots::Stall) -> Option<StallFrame> {
    let [fl, fr, br, bl] = st.corners;
    let front = [(fl[0] + fr[0]) / 2.0, (fl[1] + fr[1]) / 2.0];
    let back = [(bl[0] + br[0]) / 2.0, (bl[1] + br[1]) / 2.0];
    let axis = [back[0] - front[0], back[1] - front[1]];
    let length = axis[0].hypot(axis[1]);
    if length < 1e-6 {
        return None;
    }
    let fwd = [axis[0] / length, axis[1] / length];
    // the stall's clear width across its axis
    let edge = [fr[0] - fl[0], fr[1] - fl[1]];
    let width = (edge[0] * fwd[1] - edge[1] * fwd[0]).abs();
    Some(StallFrame { length, width, heading: fwd[0].atan2(fwd[1]) })
}

/// The car parked in stall `i` of the car park named `place` (a lot's OSM id, a
/// garage deck's key), standing at `y` (None: on the paving there,
/// `StreetWorld::surface_at`), or None when the stall's draw leaves it empty or
/// no body fits. `last_paint` is the previous stall's paint (no two neighbours alike).
pub fn park(w: &PropsWorld, place: &str, i: usize, st: &eo_street::lots::Stall, y: Option<f64>, last_paint: &mut Option<u32>) -> Option<ParkedCar> {
    let occupancy = occupancy(w)?;
    let band = parking::class_band(i32::MAX);
    let weight = |id: &str| w.js.parking_weight.get(id).map(|wt| wt[band]).unwrap_or(0.0);
    let gap = w.js.num("kerb", "targetGap");
    let mut rand = StreetRandom::new(&format!("{}|lot|{}|{}", w.seed, place, i));
    if rand.next() >= occupancy {
        *last_paint = None;
        return None;
    }
    let StallFrame { length, width, heading } = stall_frame(st)?;
    let fits: Vec<&crate::data::VehicleSpec> = w.js.vehicle_specs.iter().filter(|s| weight(&s.id) > 0.0 && s.width + gap <= width && s.length <= length).collect();
    let spec = pick_weighted(&fits, rand.next(), |s| weight(&s.id)).copied()?;
    let set = w.js.paint_sets.get(&spec.paint_set).or_else(|| w.js.paint_sets.get("civilian"))?;
    let mut paint = pick_weighted(set, rand.next(), |p| p.weight).map(|p| p.hex)?;
    let last_bucket = last_paint.map(parking::tone_bucket);
    for _ in 0..3 {
        if Some(paint) != *last_paint && Some(parking::tone_bucket(paint)) != last_bucket {
            break;
        }
        if let Some(p) = pick_weighted(set, rand.next(), |p| p.weight) {
            paint = p.hex;
        }
    }
    *last_paint = Some(paint);
    let (x, z) = (st.centre[0], st.centre[1]);
    Some(ParkedCar {
        stall_id: lot_stall_id(place, i),
        spec: spec.id.clone(),
        pos: [x, y.unwrap_or_else(|| w.street.surface_at(x, z, None)), z],
        yaw: heading,
        paint,
        entry: LOT_ENTRY,
        side: 0,
        station: 0.0,
    })
}

/// The parked cars whose stall's middle lies in street tile `key` (none unless `--lot-cars` and the lots are drawn).
pub fn plan_tile(w: &PropsWorld, key: (i32, i32)) -> Vec<ParkedCar> {
    if !lot_cars() {
        return vec![];
    }
    resident_cars(w, key)
}

/// Cars a connected peer can draw here, independent of the host's rendering switches.
pub fn resident_cars(w: &PropsWorld, key: (i32, i32)) -> Vec<ParkedCar> {
    let mut out = vec![];
    let Some(set) = &w.street.lots else { return out };
    for lot in set.in_tile(key) {
        let mut last_paint: Option<u32> = None;
        for (i, st) in lot.layout.stalls.iter().enumerate() {
            if st.kind != StallKind::Regular || eo_street::tile_key(st.centre[0], st.centre[1]) != key {
                continue;
            }
            out.extend(park(w, &lot.osm, i, st, None, &mut last_paint));
        }
    }
    out
}
