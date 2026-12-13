//! (`--one-ground`, opt-in; without it, or with `--no-one-ground`, the ground is as
//! before) One answer to "how high is the ground here" for the streets, the
//! terrain under and beside them, the buildings' seats and the collision
//! (Docs/EARTH-ENGINE-PLAN.md TE1, contract 12).
//!
//! Before it, the street cook stood each run on the survey plus `roadLift`
//! (0.45 m, carried over from the browser version's renderer with no source),
//! while the open ground stood on the same survey plus `openGroundLiftM`
//! (0.11 m). Every street stood on a 0.34 m fill over the ground round it,
//! so on level land the back of every walk stood 0.49 m over the open ground
//! and a bank closed the step: a plinth round every block. The ground carpet
//! was dug to the street's own level a whole 8 m cell past its walk, and the
//! street ground (eo-street `ground`) eased down to that dug carpet round
//! every building: a moat between the walk and the house.
//!
//! With it on, every reader takes its ground from one rule:
//!
//! * the street datum is the open ground's own level: the survey plus the one
//!   ground lift ([`street_lift`]). The bare-earth survey under a street is its
//!   paving (USGS 3DEP lidar classes road surfaces as ground, ASPRS class 2),
//!   so a street stands on the survey, not on a fill over it; the walk stands
//!   its kerb over the road by the kerb's construction (eo-street `options`);
//! * the ground carpet is held under the paving by the run's own fall to its
//!   gutter (eo-street `StreetWorld::terrain_cap`), not by the fill;
//! * round a building, the street ground eases down to the street's own floor
//!   (the datum the building is seated from), never to the dug carpet;
//! * a building's seat, a prop and the collision read the drawn ground
//!   (eo-street `StreetWorld::ground_at`): the paving where there is paving,
//!   else the street ground where it is drawn, else the 8 m carpet.
//!
//! The landmarks whose decks meet the street (the piers, the stations'
//! stairwells, the bridges' approaches) are lowered with it ([`on_street`]).
//!
//! The one lift that remains, `openGroundLiftM`, moves the whole land over the
//! survey and is not sourced either; it is kept so the shore and the water
//! are unchanged (an owner decision to remove it).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

/// 0: not told (off); 1 off; 2 on.
static ON: AtomicU8 = AtomicU8::new(0);
/// The fill the street stood on over the open ground before (`roadLift -
/// openGroundLiftM`, game metres) as `f64` bits; `UNPUBLISHED`: not yet told.
static FILL_BITS: AtomicU64 = AtomicU64::new(UNPUBLISHED);
/// How far the street holds the ground carpet under its datum with the one ground (the
/// gutter's depth and the margin under the paving, game metres) as `f64` bits.
static HOLD_BITS: AtomicU64 = AtomicU64::new(UNPUBLISHED);
const UNPUBLISHED: u64 = u64::MAX;
static WARNED: AtomicBool = AtomicBool::new(false);

/// eo-app, before any street world, landmark set or collision ground is built:
/// whether the one ground is on (`--one-ground` / `--no-one-ground`).
pub fn set(on: bool) {
    ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether the one ground is on (off unless `--one-ground`).
pub fn on() -> bool {
    ON.load(Ordering::Relaxed) == 2
}

/// The street datum's height over the bare-earth survey, game metres: with the
/// one ground, the open ground's own lift (`open_ground_lift`); off, the
/// ported road lift (`legacy_road_lift`) as before.
pub fn street_lift(legacy_road_lift: f64, open_ground_lift: f64) -> f64 {
    if on() { open_ground_lift } else { legacy_road_lift }
}

/// eo-street, whenever it reads its options table (and eo-app before any world is built):
/// the fill the street datum stood on over the open ground before the one ground
/// (`roadLift - openGroundLiftM`), for the landmarks that met the street at its old datum
/// ([`on_street`]).
pub fn publish_street_fill(fill: f64) {
    FILL_BITS.store(fill.to_bits(), Ordering::Relaxed);
}

/// The published fill (`publish_street_fill`), None before it is told.
pub fn street_fill() -> Option<f64> {
    let bits = FILL_BITS.load(Ordering::Relaxed);
    (bits != UNPUBLISHED).then(|| f64::from_bits(bits))
}

/// A height over the survey that met the street datum before the one ground (a
/// landmark's `roadLift`: a pier's deck, a station's stairwell, a bridge's
/// abutment): with the one ground, lowered by the fill the street no longer
/// stands on, so it meets the street where it now stands; off, as given. Unpublished
/// with the one ground on (no street options read yet), as given, with a warning.
pub fn on_street(legacy_lift: f64) -> f64 {
    if !on() {
        return legacy_lift;
    }
    match street_fill() {
        Some(fill) => legacy_lift - fill,
        None => {
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("one ground: a landmark read the street's lift before the street options were read; it stands at the old datum");
            }
            legacy_lift
        }
    }
}

/// eo-street, with the fill (`publish_street_fill`): how far the one ground holds the 8 m
/// carpet under the street's datum (the gutter's invert and the margin under the paving,
/// eo-street `StreetWorld::terrain_cap`), game metres.
pub fn publish_carpet_hold(hold: f64) {
    HOLD_BITS.store(hold.to_bits(), Ordering::Relaxed);
}

/// How far the street holds the carpet under the open ground's own level with the one ground
/// on (its datum is the open ground's: `publish_carpet_hold`), game metres; 0 with it off (the
/// street's hold was the fill's, at the open ground's level) or before it is published. The
/// 2 m relief (eo-render `terrain_detail`) does not read this hold as a press: on level ground
/// the carpet beside a street is the open ground, as before the one ground.
pub fn carpet_hold() -> f64 {
    let bits = HOLD_BITS.load(Ordering::Relaxed);
    if on() && bits != UNPUBLISHED { f64::from_bits(bits) } else { 0.0 }
}

/// How far the one ground lowers what met the street at its old datum, game metres
/// (`on_street(h) == h - street_drop()`): the published fill with the one ground on, else 0.
/// A baked asset laid out at the old datum (the subway station's art) is checked against
/// its layout there and moved down by this.
pub fn street_drop() -> f64 {
    let lift = 0.0;
    lift - on_street(lift)
}

/// The caches' tag for the one ground: empty when off, so every key is as before.
pub fn cache_tag() -> &'static str {
    if on() { ":one-ground-v1" } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_street_lift_is_the_open_grounds_with_the_one_ground_and_the_old_one_without() {
        let before = ON.load(Ordering::Relaxed);
        set(false);
        assert_eq!(street_lift(0.45, 0.11), 0.45);
        assert_eq!(cache_tag(), "");
        assert_eq!(on_street(0.45), 0.45);
        assert_eq!(street_drop(), 0.0);
        publish_carpet_hold(0.06);
        assert_eq!(carpet_hold(), 0.0);
        set(true);
        assert_eq!(carpet_hold(), 0.06);
        assert_eq!(street_lift(0.45, 0.11), 0.11);
        assert!(!cache_tag().is_empty());
        publish_street_fill(0.34);
        assert!((on_street(0.45) - 0.11).abs() < 1e-12);
        assert!((street_drop() - 0.34).abs() < 1e-12);
        ON.store(before, Ordering::Relaxed);
    }
}
