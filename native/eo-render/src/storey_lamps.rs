//! `--lamps-stay-on-their-storey` (lab toggle `lamps_stay_on_their_storey`): a station lamp
//! lights nothing below the floor of the storey it hangs in. Lamps cast no shadow, so
//! without it a concourse lamp lights the platform under the concourse floor.
//!
//! The loader writes the height below which the lamp gives nothing into the lamp's `open`
//! word (an interior practical is always open, so the word is free); the gather puts it
//! into the frame light's `pad` less `PAD_BASE` (sky_lights.wgsl), where every reader of a
//! storey lamp compares it with its point's height, and the clusters leave the lamp out of
//! every cell that lies wholly below. A stair shaft's upright tube is never cut.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--lamps-stay-on-their-storey", "--no-lamps-stay-on-their-storey"];
/// Below a storey's floor by this much is another storey (walking surfaces lie up to
/// 0.11 m under the volume's floor height).
pub const UNDER_FLOOR_M: f32 = 0.2;
/// A lamp hangs at least this far over the floor of its own storey.
pub const OVER_FLOOR_M: f32 = 0.5;
/// What `pad` holds: the cut height less this (every other use of `pad` is above -500).
pub const PAD_BASE: f32 = 1000.0;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch names it: loaders write the cut heights.
pub fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Whether it is in force this frame.
pub(crate) fn active() -> bool {
    launched() && crate::lab::toggle_u32("lamps_stay_on_their_storey", 1) != 0
}

/// The height below which a lamp at height `y` gives nothing, for storeys with these floors:
/// `UNDER_FLOOR_M` under the highest floor at least `OVER_FLOOR_M` below the lamp. 0 (no
/// cut) where there is none, or where the lamp is not underground with it.
pub fn cut_height(y: f32, floors: impl Iterator<Item = f32>) -> f32 {
    let own = floors.filter(|f| *f <= y - OVER_FLOOR_M).fold(f32::MIN, f32::max);
    let cut = own - UNDER_FLOOR_M;
    if own > f32::MIN && cut < 0.0 { cut } else { 0.0 }
}

/// The height a lamp at `y` hangs at. One less than `OVER_FLOOR_M` above a storey's floor is no
/// lamp of that storey (it stands in its floor or track trough: a ceiling fitting of the storey
/// below, drawn through the slab) and goes just under that floor, so its light stays below: left
/// there it lit the trough's walls and ledges from beneath, through the slab.
pub fn under_floor(y: f32, floors: impl Iterator<Item = f32>) -> f32 {
    floors.filter(|&f| y > f - UNDER_FLOOR_M && y < f + OVER_FLOOR_M).fold(y, |at, f| at.min(f - UNDER_FLOOR_M - 0.05))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The Embarcadero's three volumes' floors, its lamps' heights and its lowest walking
    // surfaces (station model): concourse, Muni trackbed, BART trackbed.
    const FLOORS: [f32; 3] = [-3.414, -9.76, -15.146];

    /// The BART platform's ceiling lamps at -9.52 stood 0.24 m over the Muni track floor.
    #[test]
    fn lamps_stay_on_their_storey_a_ceiling_lamp_drawn_through_the_slab_goes_under_it() {
        let at = |y| under_floor(y, FLOORS.into_iter());
        assert!((at(-9.519) - -10.01).abs() < 1e-3, "{}", at(-9.519));
        // lamps of their own storeys stay, and so does one well under a floor
        for y in [1.191, -1.064, -4.236, -10.3] {
            assert_eq!(at(y), y);
        }
        // moved, it belongs to the storey below and stops under its floor
        assert!((cut_height(at(-9.519), FLOORS.into_iter()) - (-15.146 - UNDER_FLOOR_M)).abs() < 1e-3);
    }

    #[test]
    fn lamps_stay_on_their_storey_is_off_until_named() {
        assert!(!requested([""].into_iter()));
        assert!(requested(["--lamps-stay-on-their-storey"].into_iter()));
        assert!(!requested(["--lamps-stay-on-their-storey", "--no-lamps-stay-on-their-storey"].into_iter()));
    }

    #[test]
    fn lamps_stay_on_their_storey_cut_under_their_own_floor() {
        let cut = |y| cut_height(y, FLOORS.into_iter());
        for y in [-1.064, 1.191] {
            assert!((cut(y) - -3.614).abs() < 1e-3, "concourse lamp at {y}");
            // the concourse floor is lit, the Muni ceiling under it is not
            assert!(-3.50 >= cut(y) && -4.25 < cut(y));
        }
        // a Muni ceiling lamp lights its trackbed and not the BART platform
        assert!(-9.75 >= cut(-4.236) && -14.0 < cut(-4.236));
        // a BART ceiling lamp stands above the Muni trackbed's height and is still BART's
        assert!((cut(-9.519) - -15.346).abs() < 1e-3);
        assert!(-15.25 >= cut(-9.519));
        // nothing below: no cut; a lamp above ground over no underground floor: no cut
        assert_eq!(cut(-20.0), 0.0);
        assert_eq!(cut_height(4.0, [1.0].into_iter()), 0.0);
    }

    #[test]
    fn lamps_stay_on_their_storey_readers_all_test_the_height() {
        let cut = format!("li.pad < -{:.1}", PAD_BASE * 0.5);
        for (name, src) in [
            ("sky_light", include_str!("sky_light.wgsl")),
            ("agents_draw", include_str!("agents_draw.wgsl")),
            ("agents_contact", include_str!("agents_contact.wgsl")),
            ("people_hero_common", include_str!("people_hero_common.wgsl")),
            ("lit_fog", include_str!("lit_fog.wgsl")),
        ] {
            assert!(src.contains(&cut), "{name}");
        }
        let gather = include_str!("sky_lights.wgsl");
        assert!(gather.contains("l.pad = p.open - 1000.0;") && gather.contains("l.pad < -500.0"));
    }
}
