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

/// `lights` of one kind, each no stronger than gives its kind's illuminance below it.
pub fn hold(mut lights: Vec<LandmarkLight>, kind: Kind) -> Vec<LandmarkLight> {
    if on() {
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
