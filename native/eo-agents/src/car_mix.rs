//! (`--car-street-mix`) The cars on a street as a mix: the civilian colours by
//! their counted on-street shares (`car_paint`: white, black, grey and silver
//! about 80 %) for moving and parked cars alike, and each car's paint under the
//! dust and road film it has gathered since its last wash, with the fade of its
//! years (`automotive::wear`, from `data/car-age.json`). Colour only: the
//! paint's gloss is as before. Every draw comes from the car's id, so a car
//! keeps its look and every client agrees. Off (the default) nothing changes.

use crate::automotive::wear::{CarState, PaintClass, RainCalendar, Wear, WearData};
use crate::catalog::{AgentsJs, Paint, pick_by};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

pub fn set_street_mix(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn street_mix() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Dry dust and road film as they look on paint, sRGB.
const DUST_RGB: [f64; 3] = [139.0, 130.0, 117.0];
/// How far a long unwashed car's paint goes toward `DUST_RGB`, and an old
/// car's toward a chalky light grey. Model choices, judged by eye.
const DUST_MOST: f64 = 0.26;
const FADE_MOST: f64 = 0.14;
const CHALK_RGB: [f64; 3] = [170.0, 170.0, 166.0];

struct Data {
    wear: WearData,
    rain: RainCalendar,
    civilian: Vec<Paint>,
    weights: Vec<f64>,
    js: AgentsJs,
}

fn data() -> &'static Data {
    static DATA: OnceLock<Data> = OnceLock::new();
    DATA.get_or_init(|| {
        let wear = WearData::compiled().expect("car-age.json");
        // one day for every client: the registration snapshot's.
        let day = ((wear.snapshot_year - 1970.0) * 365.25) as i64;
        let rain = RainCalendar::new(day, &wear);
        let js = AgentsJs::load().expect("agents-js.json");
        let civilian = js.paint_sets.get("civilian").expect("civilian paint set").clone();
        let weights = crate::car_paint::share_weights(&civilian).expect("car paint shares");
        Data { wear, rain, civilian, weights, js }
    })
}

/// A civilian car's paint by the on-street shares.
pub fn civilian_paint(seed_int: u32, id: u32) -> &'static Paint {
    let d = data();
    let draw = eo_sim::rng::keyed_random(&format!("{seed_int}:{id}"), "vehicle-paint");
    pick_by(&d.civilian, &d.weights, draw)
}

/// How much dust (0..=`DUST_MOST`) and fade (0..=`FADE_MOST`) car `id` carries.
pub fn weathering(id: u32, fleet: bool) -> (f64, f64) {
    let d = data();
    let car = if fleet { CarState::fleet_from_id(id, &d.wear) } else { CarState::from_id(id, &d.wear) };
    let w = Wear::of(&car.inputs(d.rain.today, &d.rain, 0.0, PaintClass::Other), &d.wear);
    let film = f64::from(w.film) / d.wear.film_cover.max(1e-6);
    // the film shows late (squared: a week's film is hardly seen), the dust on
    // the flat tops only after a long time unwashed.
    let dirt = (0.7 * film * film + f64::from(w.dust_top)).clamp(0.0, 1.0);
    (DUST_MOST * dirt, FADE_MOST * f64::from(w.trim_fade).clamp(0.0, 1.0))
}

/// `rgb` (0xrrggbb) under car `id`'s weathering.
pub fn weathered(rgb: u32, id: u32, fleet: bool) -> u32 {
    let (dirt, fade) = weathering(id, fleet);
    let mut out = 0;
    for (k, shift) in [16u32, 8, 0].into_iter().enumerate() {
        let c = f64::from((rgb >> shift) & 255);
        let c = c + (CHALK_RGB[k] - c) * fade;
        let c = c + (DUST_RGB[k] - c) * dirt;
        out |= (c.round().clamp(0.0, 255.0) as u32) << shift;
    }
    out
}

fn rgb_of(p: &Paint) -> u32 {
    u32::from_str_radix(p.hex.trim_start_matches('#'), 16).unwrap_or(0xffffff)
}

/// A parked car's paint (0xrrggbb): a civilian body's colour drawn again by the
/// shares from its stall's id (a street's authored colour, not in the palette,
/// is kept), then weathered. A livery body (a bus, a taxi, a patrol car) keeps
/// its own.
pub fn parked(spec: &str, stall_id: u64, rgb: u32) -> u32 {
    let d = data();
    let set = d.js.specs.get(spec).map_or("civilian", |s| s.paint_set.as_str());
    let id = (stall_id ^ (stall_id >> 32)) as u32;
    match set {
        "civilian" => {
            let drawn = if d.civilian.iter().any(|p| rgb_of(p) == rgb) { rgb_of(civilian_paint(PARKED_SEED, id)) } else { rgb };
            weathered(drawn, id, false)
        }
        "commercial" => weathered(rgb, id, true),
        _ => rgb,
    }
}

const PARKED_SEED: u32 = 0x5041_524b; // "PARK"

#[cfg(test)]
mod tests {
    use super::*;

    /// Over many cars each colour family comes at its counted share, and the
    /// cars differ in how dirty they are: many near clean, some plainly dusty.
    #[test]
    fn car_street_mix_has_the_counted_colours_and_uneven_dirt() {
        const N: u32 = 40_000;
        let shares = crate::car_paint::family_shares(crate::car_paint::records()).unwrap();
        let mut seen = vec![0u32; crate::car_paint::FAMILIES.len()];
        for id in 0..N {
            let p = civilian_paint(1, id);
            let f = crate::car_paint::FAMILIES.iter().position(|(_, n)| n.contains(&p.name.as_str())).unwrap();
            seen[f] += 1;
        }
        for (f, (family, share)) in shares.iter().enumerate() {
            let got = 100.0 * f64::from(seen[f]) / f64::from(N);
            assert!((got - share).abs() < 1.0, "{family}: {got:.1} % of cars, counted {share} %");
        }
        let grey: u32 = seen[..4].iter().sum();
        assert!(f64::from(grey) / f64::from(N) > 0.78);
        let dirt: Vec<f64> = (0..4000).map(|id| weathering(id, false).0 / DUST_MOST).collect();
        let clean = dirt.iter().filter(|d| **d < 0.25).count() as f64 / 4000.0;
        let dirty = dirt.iter().filter(|d| **d > 0.6).count() as f64 / 4000.0;
        eprintln!("car street mix: white, black, grey and silver {:.1} %, near clean {:.0} %, plainly dusty {:.0} %", 100.0 * f64::from(grey) / f64::from(N), 100.0 * clean, 100.0 * dirty);
        assert!(clean > 0.1 && dirty > 0.1, "clean {clean:.2}, dirty {dirty:.2}");
    }

    /// A parked car's paint is the same every time, a livery stays, an authored colour is only dirtied.
    #[test]
    fn car_street_mix_parked_is_stable_and_keeps_liveries() {
        assert_eq!(parked("taxi", 77, 0xf2c230), 0xf2c230);
        assert_eq!(parked("sedan", 77, 0xe6e7e3), parked("sedan", 77, 0xe6e7e3));
        assert_eq!(parked("sedan", 78, 0x123456), weathered(0x123456, 78, false));
    }
}
