//! The lift cars' finishes (eo-landmarks lift_car.rs; `--no-lift-interior`: the plain car, and this compiled out,
//! `// sf:LIFT_CAR`). The city shader draws a lift part's finish (landmarks.rs `LIFT_CARRIER`) in its car's own
//! frame: the host hands this module each car's pose every frame (`set_cars`: its floor's middle and its heading,
//! eo-app lifts.rs), the look uniform carries them (`look.lift_cars`), and lift_car.wgsl finds the car a fragment
//! belongs to, so the steel's grain, the floor's studs and the car's light ride with the car (the landmark lifts'
//! cars travel aslant and turn at their stops). Inside the car the car's own downlights light it (each a Lambertian
//! disc, eo-landmarks `direct_lux`, and the bounce between its walls, `inter_reflected_lux`), not the sun or sky.

use std::sync::RwLock;

/// The cars the uniform holds (one a lift; more lifts than this draw their cars plain).
pub const SLOTS: usize = 16;

/// An empty slot's x (no fragment lies there).
const NONE_X: f32 = 1.0e9;

static CARS: RwLock<[[f32; 4]; SLOTS]> = RwLock::new([[NONE_X, 0.0, 0.0, 0.0]; SLOTS]);
static DOORS: RwLock<[f32; SLOTS]> = RwLock::new([1.0; SLOTS]);

/// The cars this frame, in the world's lift order: each shown car's floor middle, its heading (the player's yaw
/// convention, out of the doors `(sin, cos)`), and how far its doors are open (`0.0` shut .. `1.0` open);
/// None: out of sight.
pub fn set_cars_open(cars: &[Option<([f64; 3], f64, f64)>]) {
    let mut out = [[NONE_X, 0.0, 0.0, 0.0]; SLOTS];
    let mut doors = [0.0f32; SLOTS];
    for ((slot, d), c) in out.iter_mut().zip(doors.iter_mut()).zip(cars) {
        if let Some((p, yaw, open)) = c {
            *slot = [p[0] as f32, p[1] as f32, p[2] as f32, *yaw as f32];
            *d = (*open).clamp(0.0, 1.0) as f32;
        }
    }
    *CARS.write().unwrap_or_else(|e| e.into_inner()) = out;
    *DOORS.write().unwrap_or_else(|e| e.into_inner()) = doors;
}

/// The cars this frame, in the world's lift order: each shown car's floor middle and its heading (the player's yaw
/// convention, out of the doors `(sin, cos)`); None: out of sight. Assumes doors open (`1.0`) for threshold blending.
pub fn set_cars(cars: &[Option<([f64; 3], f64)>]) {
    let open: Vec<_> = cars.iter().map(|c| c.map(|(p, yaw)| (p, yaw, 1.0))).collect();
    set_cars_open(&open);
}

/// The look uniform's rows (`look.lift_cars`).
pub fn uniform() -> [[f32; 4]; SLOTS] {
    *CARS.read().unwrap_or_else(|e| e.into_inner())
}

/// Inside a car the camera adapts to the car's own light, as a tunnel bore's to its lamps (structures.rs
/// `bore_key`): the car's floor light exposed as the clear noon exposes its sunlit ground, this share of the way,
/// over the first `CAR_ADAPT_M` outside the open doorway. INFERRED, calibrated in the play look on `cf1c3826`
/// against photographs of lit transit lift cars: aged dark rubber floor median luma ~65-75, brushed stainless walls
/// ~150-170, powder-coated ceiling ~100-120.
pub const CAR_EXPOSURE_UNDER: f64 = 0.175;
pub const CAR_ADAPT_M: f64 = 0.6;

/// (`--subway-art`) The station's camera zone (sky.rs `StationZone`, set with it). The station's art is lit by its
/// Cycles bake, in Blender's units, not the rig's lux, and its camera keeps its own exposure: a car standing in the
/// zone takes the station's scale, its camera the station's exposure `CAR_OVER_STATION_EV` under and its lamps
/// scaled to match (`light_scales`), so it looks inside as anywhere else and from the lobby stands that much over
/// the station's light.
static ZONE: RwLock<Option<crate::sky::StationZone>> = RwLock::new(None);

/// How much brighter a lit car is than the station round it, stops (INFERRED: an LED car's floor about 300 lx,
/// ASME A17.1's 100 lx the least, against a platform's 100 to 200 lx).
pub const CAR_OVER_STATION_EV: f64 = 1.0;

/// The station's zone for the cars in it (sky.rs `set_station`).
pub fn set_station_zone(zone: Option<crate::sky::StationZone>) {
    *ZONE.write().unwrap_or_else(|e| e.into_inner()) = zone;
}

/// A car's floor light (its middle's direct light and the bounce), lux.
fn floor_lux() -> f64 {
    eo_landmarks::lift_car::direct_lux([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]) + eo_landmarks::lift_car::inter_reflected_lux()
}

/// The exposure inside a car standing out of every station: the car's floor light keyed as the clear noon's ground.
fn car_key(lamp_units_per_lux: f64) -> f64 {
    CAR_EXPOSURE_UNDER / crate::structures::BORE_EXPOSURE_UNDER * crate::structures::bore_key() / (floor_lux() * lamp_units_per_lux).max(1e-12)
}

/// The exposure inside the car standing at `c` (its floor's middle): in a station's zone the station's, a stop under;
/// else its own key.
fn car_exposure(c: [f32; 4], lamp_units_per_lux: f64) -> f64 {
    let zone = *ZONE.read().unwrap_or_else(|e| e.into_inner());
    match zone {
        Some(z) if z.weight(glam::Vec3::new(c[0], c[1] + 1.6, c[2])) > 0.5 => z.exposure * (-CAR_OVER_STATION_EV).exp2(),
        _ => car_key(lamp_units_per_lux),
    }
}

/// Each slot's light scale (`look.lift_light`): 1 out of every station, the car's key over its exposure in one.
pub fn light_scales() -> [[f32; 4]; SLOTS / 4] {
    let k = eo_sky::night::lamp_units_per_lux();
    let mut out = [[1.0; 4]; SLOTS / 4];
    for (i, c) in uniform().iter().enumerate() {
        if c[0] < NONE_X {
            out[i / 4][i % 4] = (car_key(k) / car_exposure(*c, k)) as f32;
        }
    }
    out
}

/// How far an eye has adapted to a car: `1.0` anywhere strictly inside the car (`z <= front`, even standing right
/// behind the doors), ramping smoothly `1.0 -> 0.0` over `CAR_ADAPT_M` outside the open doorway (`z in front ..
/// front + CAR_ADAPT_M`, gated by door openness and doorway width so passing closed shaft doors or waiting at the
/// lobby stop stays at `0.0`), and the car.
pub fn eye_weight(eye: glam::Vec3) -> (f64, Option<[f32; 4]>) {
    use eo_landmarks::access::{CAR_DEPTH_M, CAR_DOOR_H_M, CAR_DOOR_M, CAR_HEIGHT_M, CAR_WIDTH_M};
    let front = CAR_DEPTH_M * 0.5 - eo_landmarks::lift_car::FRONT_IN_M;
    let cars = uniform();
    let doors = *DOORS.read().unwrap_or_else(|e| e.into_inner());
    let mut best: (f64, Option<[f32; 4]>) = (0.0, None);
    for (c, open) in cars.into_iter().zip(doors) {
        if c[0] >= NONE_X {
            continue;
        }
        let (fx, fz) = (f64::from(c[3]).sin(), f64::from(c[3]).cos());
        let rel = [f64::from(eye.x - c[0]), f64::from(eye.y - c[1]), f64::from(eye.z - c[2])];
        let (x, y, z) = (rel[0] * -fz + rel[2] * fx, rel[1], rel[0] * fx + rel[2] * fz);
        let w = if x.abs() < CAR_WIDTH_M * 0.5 && y > 0.0 && y < CAR_HEIGHT_M && z > -CAR_DEPTH_M * 0.5 && z <= front {
            1.0
        } else if open > 0.0 && z > front && z < front + CAR_ADAPT_M && x.abs() < CAR_DOOR_M * 0.5 + 0.12 && y > 0.0 && y < CAR_DOOR_H_M + 0.15 {
            let t = ((front + CAR_ADAPT_M - z) / CAR_ADAPT_M).clamp(0.0, 1.0);
            let wz = t * t * (3.0 - 2.0 * t);
            let wx = 1.0 - eo_look::math::smoothstep(CAR_DOOR_M * 0.5, CAR_DOOR_M * 0.5 + 0.12, x.abs());
            wz * wx * f64::from(open).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if w > best.0 {
            best = (w, Some(c));
        }
    }
    best
}

/// Whether the eye is inside a finished lift car or standing directly in front of its open doorway (within `1.4 m`
/// outside the doorway threshold), used to suppress foreground doorframe DoF bokeh halos during boarding/alighting.
pub fn near_doorway_weight(eye: glam::Vec3) -> f64 {
    use eo_landmarks::access::{CAR_DEPTH_M, CAR_DOOR_H_M, CAR_DOOR_M, CAR_HEIGHT_M, CAR_WIDTH_M};
    let front = CAR_DEPTH_M * 0.5 - eo_landmarks::lift_car::FRONT_IN_M;
    let cars = uniform();
    let doors = *DOORS.read().unwrap_or_else(|e| e.into_inner());
    let mut best = 0.0f64;
    for (c, open) in cars.into_iter().zip(doors) {
        if c[0] >= NONE_X {
            continue;
        }
        let (fx, fz) = (f64::from(c[3]).sin(), f64::from(c[3]).cos());
        let rel = [f64::from(eye.x - c[0]), f64::from(eye.y - c[1]), f64::from(eye.z - c[2])];
        let (x, y, z) = (rel[0] * -fz + rel[2] * fx, rel[1], rel[0] * fx + rel[2] * fz);
        let w = if x.abs() < CAR_WIDTH_M * 0.5 && y > 0.0 && y < CAR_HEIGHT_M && z > -CAR_DEPTH_M * 0.5 && z <= front {
            1.0
        } else if open > 0.02 && z > front && z < front + 1.45 && x.abs() < CAR_DOOR_M * 0.5 + 0.35 && y > 0.0 && y < CAR_DOOR_H_M + 0.25 {
            let t = ((front + 1.45 - z) / 1.45).clamp(0.0, 1.0);
            t * f64::from(open).clamp(0.0, 1.0)
        } else {
            0.0
        };
        best = best.max(w);
    }
    best
}

/// The exposure target for an eye at `eye`: `ordinary` (the meter's, the station's) blended in log to its car's.
pub fn exposure_target(eye: glam::Vec3, ordinary: f64, lamp_units_per_lux: f64) -> f64 {
    let (w, car) = eye_weight(eye);
    let Some(c) = car.filter(|_| w > 0.0 && ordinary > 0.0) else { return ordinary };
    ordinary * (car_exposure(c, lamp_units_per_lux) / ordinary).powf(w)
}

fn f(v: f64) -> String {
    format!("{v:.6}")
}

/// The finishes' WGSL inside `// sf:LIFT_CAR` markers: the car's measures and light as constants, then lift_car.wgsl.
pub fn wgsl() -> String {
    use eo_landmarks::access::{CAR_DEPTH_M, CAR_DOOR_M, CAR_HEIGHT_M, CAR_WIDTH_M};
    use eo_landmarks::lift_car as lc;
    let mut s = String::from("\n// sf:LIFT_CAR+\n// generated by lift_car.rs: the lift cars' measures and light (eo-landmarks lift_car.rs)\n");
    s += &format!("const LIFT_SLOTS: u32 = {SLOTS}u;\n");
    s += &format!("const LIFT_CARRIER: u32 = {}u;\nconst LIFT_FINISH_BASE: f32 = {};\n", crate::landmarks::LIFT_CARRIER, f(f64::from(crate::landmarks::LIFT_FINISH_BASE)));
    s += &format!("const LIFT_HW: f32 = {};\nconst LIFT_HD: f32 = {};\nconst LIFT_H: f32 = {};\nconst LIFT_FRONT: f32 = {};\n", f(CAR_WIDTH_M * 0.5), f(CAR_DEPTH_M * 0.5), f(CAR_HEIGHT_M), f(CAR_DEPTH_M * 0.5 - lc::FRONT_IN_M));
    s += &format!("const LIFT_DOOR_W: f32 = {};\nconst LIFT_DOOR_H: f32 = {};\nconst LIFT_DOOR_TAG_SPAN: f32 = {};\n", f(CAR_DOOR_M * 0.5), f(eo_landmarks::access::CAR_DOOR_H_M), f(lc::DOOR_TAG_SPAN));
    s += &format!("const LIFT_BASE_H: f32 = {};\nconst LIFT_HANDRAIL_Y: f32 = {};\n", f(lc::BASE_H_M), f(lc::HANDRAIL_Y_M));
    let l = lc::LAMPS;
    s += &format!(
        "const LIFT_LAMP_0: vec2<f32> = vec2<f32>({}, {});\nconst LIFT_LAMP_1: vec2<f32> = vec2<f32>({}, {});\nconst LIFT_LAMP_2: vec2<f32> = vec2<f32>({}, {});\nconst LIFT_LAMP_3: vec2<f32> = vec2<f32>({}, {});\n",
        f(l[0][0]),
        f(l[0][1]),
        f(l[1][0]),
        f(l[1][1]),
        f(l[2][0]),
        f(l[2][1]),
        f(l[3][0]),
        f(l[3][1])
    );
    s += &format!("const LIFT_LAMP_Y: f32 = {};\nconst LIFT_LAMP_R: f32 = {};\nconst LIFT_LAMP_CD: f32 = {};\nconst LIFT_LAMP_NITS: f32 = {};\n", f(CAR_HEIGHT_M - lc::LAMP_DROP_M), f(lc::LAMP_R_M), f(lc::lamp_candela()), f(lc::lamp_luminance()));
    // the floor's mean light: its middle's direct light and the bounce
    let floor_lux = lc::direct_lux([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]) + lc::inter_reflected_lux();
    s += &format!("const LIFT_FLOOR_LUX: f32 = {};\nconst LIFT_WALL_LUX: f32 = {};\nconst LIFT_STEEL_RHO: f32 = {};\n", f(floor_lux), f(lc::wall_mean_lux()), f(lc::STEEL_REFLECTANCE));
    s += &format!("const LIFT_BOUNCE_LUX: f32 = {};\nconst LIFT_STEEL_F0: f32 = {};\nconst LIFT_RUBBER: f32 = {};\n", f(lc::inter_reflected_lux()), f(lc::STEEL_F0), f(lc::RUBBER_ALBEDO));
    s += include_str!("lift_car.wgsl");
    s += "\n// sf:end\n";
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lift_finish_rides_the_carrier_kind_with_its_word_and_the_park_kinds_keep_theirs() {
        use crate::landmarks::{LIFT_CARRIER, LIFT_FINISH_BASE, SURFACE_HIGH_SHIFT, SURFACE_SHIFT};
        let kind = |flags: u32| ((flags >> SURFACE_SHIFT) & 7) | ((flags >> SURFACE_HIGH_SHIFT) & 8);
        use eo_landmarks::lift_car as lc;
        for (i, f) in [lc::STEEL, lc::FLOOR, lc::LAMP, lc::PLAIN].iter().enumerate() {
            let g = crate::landmarks::material(&lc::material(f), [0.0, 0.0], false);
            assert_eq!(kind(g.flags), LIFT_CARRIER, "{f}");
            assert_eq!(g.thin_absorption, LIFT_FINISH_BASE - i as f32, "{f}");
        }
        // the far item and every other surface keep a word the lift test passes over (above the base's half)
        for s in [None, Some("painted-steel"), Some("inland-water"), Some("park-trail"), Some("garden-soil")] {
            let m = eo_landmarks::data::Material { surface: s.map(String::from), ..lc::material(lc::PLAIN) };
            assert!(crate::landmarks::material(&m, [0.0, 0.0], false).thin_absorption > LIFT_FINISH_BASE + 0.5, "{s:?}");
        }
    }

    #[test]
    fn a_shown_car_fills_its_slot_and_the_rest_lie_far_off() {
        set_cars(&[None, Some(([50_001.0, 2.0, 50_003.0], 0.5))]);
        let u = uniform();
        assert_eq!(u[1], [50_001.0, 2.0, 50_003.0, 0.5]);
        assert!(u[0][0] >= NONE_X && u[2][0] >= NONE_X);
        // an eye in the car's middle has adapted to it, one in front of its doors or over its roof has not (the car
        // far off, clear of any other test's camera: the table is process-wide)
        let o = 50_000.0f32;
        set_cars_open(&[Some(([o as f64, 0.0, o as f64], 0.0, 1.0))]);
        assert_eq!(eye_weight(glam::Vec3::new(o, 1.6, o)).0, 1.0);
        // right behind the doors inside the car stays fully adapted (no partial-adaptation darkening)
        assert_eq!(eye_weight(glam::Vec3::new(o, 1.6, o + 0.62)).0, 1.0);
        // open doorway threshold ramps smoothly over CAR_ADAPT_M
        let mid = eye_weight(glam::Vec3::new(o, 1.6, o + 0.728 + 0.3)).0;
        assert!((mid - 0.5).abs() < 0.05, "mid threshold {mid}");
        assert_eq!(eye_weight(glam::Vec3::new(o, 1.6, o + 1.5)).0, 0.0);
        assert_eq!(eye_weight(glam::Vec3::new(o, 3.0, o)).0, 0.0);
        // closed doors never bleed car exposure outside the shaft
        set_cars_open(&[Some(([o as f64, 0.0, o as f64], 0.0, 0.0))]);
        assert_eq!(eye_weight(glam::Vec3::new(o, 1.6, o + 0.62)).0, 1.0);
        assert_eq!(eye_weight(glam::Vec3::new(o, 1.6, o + 0.728 + 0.3)).0, 0.0);
        // out of every station its lamps keep their own scale
        assert_eq!(light_scales()[0][0], 1.0);
        assert!(exposure_target(glam::Vec3::new(o, 1.6, o), 1e-4, 0.01) != 1e-4);
        assert_eq!(exposure_target(glam::Vec3::new(o + 5.0, 1.6, o), 1e-4, 0.01), 1e-4);
        set_cars(&[]);
        assert!(uniform().iter().all(|r| r[0] >= NONE_X));
    }
}
