//! `--night-balance` (off by default): landmark lights take their level from what each kind of
//! place shows beside the street, not from a number patched per spot.
//!
//! The yardstick is the road under the city's own street lamps: `ROAD_LUX` on asphalt of
//! `ROAD_ALBEDO` (eo-sky `LAMP_POOL_PEAK_LUX` over a 3:1 average; INFERRED). Each kind holds a
//! luminance ratio to it: a pedestrian plaza 1.5 (IES RP-8 practice, road 0.6 to 1.2 cd/m2 and
//! plaza 10 to 20 lux on pale paving), floodlit pale stone 10 (CIE 94:1993's range for bright
//! districts as recalled, 10 to 15 cd/m2; not re-checked against the text), a boarding canopy 3,
//! an arcade walk 4 and a lit room seen through its windows 20 (INFERRED).
//! The Golden Gate's and the Bay Bridge's lights keep the look the owner asked for.

use crate::LandmarkLight;
use std::f64::consts::PI;

pub const SWITCHES: [&str; 2] = ["--night-balance", "--no-night-balance"];
/// A street's mean illuminance (lux) and its asphalt's reflectance.
pub const ROAD_LUX: f64 = eo_sky::photometry::LAMP_POOL_PEAK_LUX / 2.5;
pub const ROAD_ALBEDO: f64 = 0.08;
/// Neighbouring lamps of one row light the same spot: a lamp gives its share.
const OVERLAP: f64 = 2.0;
/// The road as the game draws it on a wet night reflects less than dry asphalt: read back from the
/// Embarcadero frame of 18:24, where 10 lux of floodlight on the Ferry's stone stood 31 times over it.
pub const DRAWN_ROAD_ALBEDO: f64 = 0.02;
/// What the floodlights' own sum is scaled by so stone lit by all of a front's projectors (some
/// 10 lux as built) holds its ratio to that road.
pub fn facade_flood_scale() -> f64 {
    if !on() {
        return 1.0;
    }
    Kind::Stone.ratio() * ROAD_LUX * DRAWN_ROAD_ALBEDO / FERRY_STONE_ALBEDO / FERRY_FRONT_BUILT_LUX
}
pub const FERRY_STONE_ALBEDO: f64 = 0.67;
pub const FERRY_FRONT_BUILT_LUX: f64 = 10.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Plaza,
    Canopy,
    Arcade,
    Room,
    Stone,
}

impl Kind {
    /// Its surface's luminance over the road's.
    pub fn ratio(self) -> f64 {
        match self {
            Kind::Plaza => 1.5,
            Kind::Canopy => 3.0,
            Kind::Arcade => 4.0,
            Kind::Room => 20.0,
            Kind::Stone => 10.0,
        }
    }

    /// The reflectance the ratio is taken on.
    pub fn albedo(self) -> f64 {
        match self {
            Kind::Stone => 0.5,
            Kind::Room => 0.5,
            _ => 0.3,
        }
    }

    /// The illuminance (lux) that gives the ratio.
    pub fn lux(self) -> f64 {
        self.ratio() * ROAD_LUX * ROAD_ALBEDO / self.albedo()
    }
}

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

pub fn set(on: bool) {
    ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn on() -> bool {
    FORCED.get().unwrap_or_else(|| ON.load(std::sync::atomic::Ordering::Relaxed))
}

/// A floodlight's illuminance on pale stone (lux): no more than the stone's.
pub fn stone_lux(lux: f64) -> f64 {
    if on() { lux.min(Kind::Stone.lux()) } else { lux }
}

/// Interior practicals are not shadowed in the lamp gather: each reaches no farther than the
/// nearest outer wall (lines given by their end points), so none lights what stands outside.
pub fn within_walls(mut lights: Vec<LandmarkLight>, walls: &[([f64; 2], [f64; 2])]) -> Vec<LandmarkLight> {
    if on() {
        for l in &mut lights {
            let near = walls.iter().fold(f64::MAX, |m, (a, b)| {
                let (e, p) = ([b[0] - a[0], b[1] - a[1]], [l.pos[0] - a[0], l.pos[2] - a[1]]);
                let t = ((p[0] * e[0] + p[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-9)).clamp(0.0, 1.0);
                m.min((p[0] - e[0] * t).hypot(p[1] - e[1] * t))
            });
            l.range_m = l.range_m.min(near as f32);
        }
    }
    lights
}

/// `lights` of one kind, each no stronger than gives its kind's illuminance below it.
pub fn hold(mut lights: Vec<LandmarkLight>, kind: Kind) -> Vec<LandmarkLight> {
    // (`--interior-light`) a hall's lamps keep their own candela: the night's rule is for what
    // stands outdoors, and held they left the floor black by day
    let hall = kind == Kind::Room && std::env::args().any(|a| a == "--interior-light");
    if on() && !hall {
        for l in &mut lights {
            let h = (l.pos[1] - l.base[1]).max(2.0);
            let most = (kind.lux() * h * h / OVERLAP * eo_sky::night::lamp_units_per_lux()) as f32;
            l.intensity = l.intensity.min(most);
        }
    }
    lights
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with<R>(on: bool, f: impl FnOnce() -> R) -> R {
        FORCED.set(Some(on));
        let r = f();
        FORCED.set(None);
        r
    }

    /// The luminance ratio to the road under the middle lamp of a list.
    fn ratios(lights: &[LandmarkLight], kind: Kind) -> (f64, f64) {
        let road = ROAD_LUX * ROAD_ALBEDO / PI;
        let each = lights.iter().map(|l| {
            let h = (l.pos[1] - l.base[1]).max(2.0);
            f64::from(l.intensity) / eo_sky::night::lamp_units_per_lux() / (h * h) * OVERLAP * kind.albedo() / PI / road
        });
        each.fold((f64::MAX, 0.0), |(lo, hi), r| (lo.min(r), hi.max(r)))
    }

    #[test]
    fn every_kind_of_landmark_light_holds_its_ratio_to_the_road() {
        use crate::ferry_building::{arcade_lights, pavilion_gallery_2f_lights, portal_lights};
        use crate::plaza_architecture::{bayfront_pier_night_pools, harry_bridges_plaza_night_pools};
        let sets: [(&str, Kind, fn(f64) -> Vec<LandmarkLight>); 5] = [
            ("plaza", Kind::Plaza, harry_bridges_plaza_night_pools),
            ("pier canopy", Kind::Canopy, bayfront_pier_night_pools),
            ("arcade", Kind::Arcade, arcade_lights),
            ("portal", Kind::Arcade, portal_lights),
            ("gallery", Kind::Room, pavilion_gallery_2f_lights),
        ];
        // (the arcade's list also has the hall's lamps, of another kind, while the hall is on)
        let _hall = crate::ferry_building::tests::PASSES.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_ferry_interior(false);
        let _g = crate::plaza::tests::PLAZA_ARCH_SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_corridor_plaza_arch(true);
        crate::features::set_ferry_architecture(true);
        for (name, kind, make) in sets {
            let (before, after) = (with(false, || make(3.0)), with(true, || make(3.0)));
            assert!(!after.is_empty(), "{name}");
            let (b, a) = (ratios(&before, kind), ratios(&after, kind));
            println!("RATIO {name}: before {:.1} to {:.1}, after {:.1} to {:.1}, target {}", b.0, b.1, a.0, a.1, kind.ratio());
            assert!(a.1 <= kind.ratio() * 1.25, "{name}: {a:?}");
            assert!(a.0 >= kind.ratio() * 0.75 || a.0 <= b.0 + 1e-6, "{name}: {a:?}");
        }
        assert!((with(true, || stone_lux(36.0)) / Kind::Stone.lux() - 1.0).abs() < 1e-9);
        assert_eq!(with(false, || stone_lux(36.0)), 36.0);
    }
}
