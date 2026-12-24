//! (`--pane-weather`, off by default; `--no-pane-weather`) What the weather puts on window glass, on
//! every building pane of every region, seen from the street and from the room (pane_weather.wgsl).
//!
//! **Rain** sits on the outer face as drops, grows, runs down and leaves trails. How much reaches a pane
//! is wind-driven rain on a wall (ISO 15927-3:2009) from the weather's own rate and wind: the wall's
//! direction, its height, the sky it sees up the rain's path (the ambient volume), the head of its
//! reveal, and for the traced panes near the eye whatever stands over them. After the rain the glass
//! dries from the top down, its bottom edge last.
//!
//! **Condensation** stands on the inner face wherever that is colder than the room air's dew point: the
//! steady-state surface temperature of ISO 13788 from the outdoor air ([`outdoor_air`]), the glazing's
//! resistance and the room's own temperature and moisture. It starts in the bottom corners.
//!
//! With the switch off no line of this is in any shader.

use std::f64::consts::SQRT_2;

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--pane-weather", "--no-pane-weather"];

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `--pane-weather`, or a live A/B job's `pane_weather` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    SCOPED.get().unwrap_or_else(|| crate::lab::toggle_bool("pane_weather", on))
}

/// `body` with the switch set on this thread only (tests).
pub fn with<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let was = SCOPED.replace(Some(on));
    let out = body();
    SCOPED.set(was);
    out
}

// ---- rain on a wall ----

/// ISO 15927-3: rain on a vertical face in a free wind is 2/9 v r^(8/9), l/(m2 h), v in m/s, r in mm/h.
const ISO: f64 = 2.0 / 9.0;
const RATE_POW: f64 = 8.0 / 9.0;
/// Its wall factor: the share of that which lands on a building's face rather than going round it.
/// estimate: the standard's table was not at hand; 0.4 is mid-range for a face without eaves.
const WALL: f64 = 0.4;
/// EN 1991-1-4's roughness factor kr ln(z / z0) of the wind at height z, for suburbs and low towns
/// (category III: z0 0.3 m, held under 5 m; kr = 0.19 (z0 / 0.05)^0.07).
const Z0_M: f64 = 0.3;
const Z_MIN_M: f64 = 5.0;
const KR: f64 = 0.215_389;
/// estimate: gusts and eddies carry a little rain to a wall the wind does not face, this share of its speed.
const LEE: f64 = 0.08;
/// estimate: the least a wall behind others gets of an open one's, as ISO 15927-3's obstruction factor falls to 0.2.
const HIDDEN: f64 = 0.2;
/// How far off the wall the sky is read, m: past the wall's own cells of the ambient volume (2 m).
const OUT_M: f64 = 1.2;
/// The wind a street is still wet from, m/s: KSFO's mean in rain, 2019 to 2024.
const SHOWER_WIND: f64 = 5.8;
/// ... and its rain, mm/h, by how full the puddles stand: a drizzle's to a steady rain's (eo-sky presets).
const THEN_RATE: [f64; 2] = [0.5, 6.0];
/// estimate: how deep a frame alone holds the glass under its head, m.
const FRAME_M: f64 = 0.06;
/// The rain's path is traced for panes this near, m, and this far up it.
const RAY_M: f64 = 25.0;
const COVER_M: f64 = 6.0;

/// Rain on a wall, l/(m2 h): the rate mm/h, the wind the air moves with and the wall's outward normal
/// (x, z), the height over the ground, m. The shader's `pw_wall_rain` with `pw_rain`'s wind.
pub fn wall_rain(rate: f64, wind: [f64; 2], n: [f64; 2], h: f64) -> f64 {
    let into = (-(wind[0] * n[0] + wind[1] * n[1])).max(LEE * wind[0].hypot(wind[1]));
    ISO * WALL * into * rate.powf(RATE_POW) * KR * (h.max(Z_MIN_M) / Z0_M).ln()
}

// ---- drops ----

/// The rate a wall must get for its glass to fill, l/(m2 h) (1 - 1/e of the way). estimate: the drops
/// a pane holds (0.08 mm of water, `film_mm`) against what dries and runs off in some twenty minutes.
const FULL: f64 = 0.3;
/// The sines of a leaning drop's contact angles on glass that is not clean: about 60 degrees below and
/// 30 above. estimate, inside the advancing and receding range ElSherbini and Jacobi (2006, J. Colloid
/// Interface Sci. 299:841) measured on such surfaces.
const SIN_BELOW: f64 = 0.866;
const SIN_ABOVE: f64 = 0.5;
/// The sitting drops in two sizes: cell, least and largest radius, m, and the share of cells with one.
/// estimate: the largest is 5.4 mm across, about where a drop on such glass begins to run (the same paper's rule).
const BEAD_A: [f64; 4] = [0.0075, 0.0009, 0.0027, 0.8];
const BEAD_B: [f64; 4] = [0.004, 0.0005, 0.0016, 0.85];
/// estimate: seconds from a drop's start to its running off, in steady rain.
const LIFE_S: [f64; 2] = [40.0, 140.0];
/// estimate: running drops: one to a column this wide, m; the seconds one takes down a pane (5 to 20 cm/s,
/// sticking and slipping); its radius; the beads its trail leaves, m, and how long the trail stays wet.
const RUN_M: f64 = 0.045;
const RUN_S: [f64; 2] = [9.0, 21.0];
const RUN_R: f64 = 0.0028;
const TRAIL_M: f64 = 0.009;
const TRAIL_R: f64 = 0.0011;
const TRAIL_S: f64 = 6.0;
/// The share of columns with a running drop per l/(m2 h) on the glass: each carries off what the drops
/// in its way held (5.6 mm wide, 1.5 m long, 0.08 mm deep, half of it left behind as the trail).
const RUN_SHARE: f64 = 0.8;
/// estimate: what a soaking leaves of the glass's dust film.
const WASHED: f64 = 0.35;
/// Water, and its reflectance head on.
const IOR: f64 = 1.333;
const WATER_F0: f64 = 0.02;
/// The mirror of drops too small to draw, over their own area: a cap's mean Fresnel reflectance toward
/// the sky side. estimate.
const FINE_SHINE: f64 = 0.05;

/// The mean of `f(r)` over a layer's drops (`r = r0 + (r1 - r0) u^2`, as the shader draws them).
fn mean_over([_, r0, r1, _]: [f64; 4], f: impl Fn(f64) -> f64) -> f64 {
    const N: usize = 512;
    (0..N).map(|i| ((i as f64 + 0.5) / N as f64).powi(2)).map(|x| f(r0 + (r1 - r0) * x)).sum::<f64>() / N as f64
}

/// The share of the glass a full layer covers (`pw_beads`: over the last eighth of the share its drops fade in).
fn covered(bead: [f64; 4]) -> f64 {
    (bead[3] - 1.0 / 12.0) * mean_over(bead, |r| std::f64::consts::PI * r * r) / (bead[0] * bead[0])
}

/// The water a full layer holds, mm: caps of 45 degrees.
pub fn film_mm() -> f64 {
    let (s, c) = std::f64::consts::FRAC_PI_4.sin_cos();
    let cap = std::f64::consts::PI * (2.0 - 3.0 * c + c.powi(3)) / (3.0 * s.powi(3));
    1000.0 * [BEAD_A, BEAD_B].iter().map(|b| b[3] * mean_over(*b, |r| cap * r.powi(3)) / (b[0] * b[0])).sum::<f64>()
}

/// How far drops of contact angle `asin(sin)` spread the light that passes, rad rms: a cap's slope over
/// its disc through a thin prism of water.
fn spread(sin: f64) -> f64 {
    (IOR - 1.0) * sin / SQRT_2
}

// ---- condensation ----

/// ISO 13788: the outer surface's thermal resistance, m2K/W; the inner's on glazing; and the inner's
/// where the air is still, its worst case for condensation in a corner.
const R_OUT: f64 = 0.04;
const R_IN: [f64; 2] = [0.13, 0.25];
/// estimate: more of it toward the foot of a pane, where the cold air that sinks down the glass collects.
const R_LOW: f64 = 0.03;
/// The glazing's own resistance: 4 mm of glass (1 W/mK, U 5.7), an uncoated double pane (U 2.7), and an
/// office's low-e double pane with argon (U 1.7).
const R_GLASS: [f64; 3] = [0.004, 0.2, 0.418];
/// estimate: a sealed unit's at its spacer, which carries heat past the gap.
const R_SPACER: f64 = 0.1;
/// How far in from the edge that and the still air reach, m (NFRC counts 63.5 mm as edge of glass).
const EDGE_M: f64 = 0.0635;
/// Water vapour's gas constant, hPa m3/(g K).
const VAPOUR: f64 = 0.004615;
/// A home: 21.8 deg C, and moisture over the outdoor air's of 1.3 g/m3, sd 0.96: the means of 678
/// Swedish dwellings in the heating season (Psomas et al. 2021, Building and Environment 198:107885).
const IN_HOME: [f64; 3] = [21.8, 1.3, 0.96];
/// A kitchen or bathroom in use, g/m3, inside the 10.65 that survey saw. estimate.
const IN_DAMP: [f64; 2] = [3.0, 8.0];
/// estimate: the share of a home's windows with such a room behind them in use now (two or three hours of
/// the day), and of its small ones (under 0.6 m2), most of which are bathrooms'.
const DAMP_SHARE: [f64; 2] = [0.03, 0.15];
const SMALL_M2: f64 = 0.6;
/// A room people eat or drink in, or a launderette: 23 deg C at 46 to 71 % humidity (eight restaurants'
/// dining rooms: 20 to 26 deg C, six of them 46 to 59 %, the others 62 and 71 %; Appl. Occup. Environ. Hyg.
/// 2002, doi 10.1080/10473220290095989, read in its abstract only).
const IN_FOOD: [f64; 3] = [23.0, 0.46, 0.71];
/// estimate: the share of shops that are one, where a shop's trade is not known.
const FOOD_SHARE: f64 = 0.35;
/// estimate: other shops and offices (deg C, g/m3, no held humidity).
const IN_SHOP: [f64; 3] = [21.0, 1.3, 0.0];
const IN_OFFICE: [f64; 3] = [22.5, 0.6, 0.0];
/// Condensate on plain glass (Simsek et al. 2021, JQSRT 261:107493): drops of about half a millimetre at a
/// contact angle of 25.8 degrees cover up to 59 % of it and scatter the light forward, not back.
const FOG_COVER: f64 = 0.59;
const FOG_ANGLE_DEG: f64 = 25.8;
/// estimate: the little they do send back, over their own area.
const FOG_ALBEDO: f64 = 0.06;
/// estimate: how far under the dew point the glass must be for the full cover, K.
const FOG_K: f64 = 1.5;

/// The furthest the scene behind a pane is taken to stand, m.
const REACH_M: f64 = 40.0;
/// estimate: what the walls that hide the sky send to a pane, over the sky's own radiance.
const WALL_LIGHT: f64 = 0.2;

/// The dew point of air at vapour pressure `e`, hPa, deg C (Magnus; eo-sky's saturation curve turned round).
pub fn dew_c(e: f64) -> f64 {
    let g = (e / 6.1094).ln();
    243.04 * g / (17.625 - g)
}

/// The inner face's temperature, deg C (ISO 13788): `r_in` the inner surface's resistance, `r_glass` the glazing's.
pub fn face_c(indoor: f64, outdoor: f64, r_in: f64, r_glass: f64) -> f64 {
    indoor - (indoor - outdoor) * r_in / (r_in + r_glass + R_OUT)
}

/// How far the inner face stands under the room's dew point, K (above 0: it fogs). `room`: deg C, g/m3
/// over the outdoor air's, and the relative humidity it is held at (0: none). The shader's `pw_margin`.
pub fn margin_k([out_c, out_hpa]: [f64; 2], [in_c, supply, rh]: [f64; 3], r_glass: f64, r_in: f64) -> f64 {
    let e = out_hpa * (in_c + 273.15) / (out_c + 273.15) + supply * VAPOUR * (in_c + 273.15);
    let held = rh * 6.1094 * (17.625 * in_c / (in_c + 243.04)).exp();
    dew_c(e.max(held)) - face_c(in_c, out_c, r_in, r_glass)
}

/// The outdoor air for the shader (`look.lx[27].zw`): deg C and hPa, or zeros where not even the
/// dampest room's coldest corner would fog, so that no pane works it out.
pub fn outdoor_air(w: &eo_sky::weather::WeatherState) -> [f32; 2] {
    let air = eo_sky::weather::outdoor_air(w);
    let dampest = [[IN_HOME[0], IN_DAMP[1], 0.0], [IN_FOOD[0], 0.0, IN_FOOD[2]]];
    if dampest.iter().all(|room| margin_k(air, *room, R_GLASS[0], R_IN[1]) < 0.0) {
        return [0.0; 2];
    }
    air.map(|v| v as f32)
}

// ---- the shader ----

/// The line of pane_weather.wgsl that a traced pane's shader has its ray in place of.
const COVER_NONE: &str = "    return 0.0; // PW_COVER_RAY";

/// pane_weather.wgsl with its constants, in the switch's own block (look.rs `sf_select`).
pub fn wgsl() -> String {
    if !on() {
        return String::new();
    }
    let v = |c: &[f64]| c.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", ");
    let mut s = String::from("\n// sf:PANE_WEATHER+\n// generated by pane_weather.rs\n");
    for (name, x) in [
        ("ISO", ISO),
        ("RATE_POW", RATE_POW),
        ("WALL", WALL),
        ("Z0", Z0_M),
        ("Z_MIN", Z_MIN_M),
        ("KR", KR),
        ("LEE", LEE),
        ("HIDDEN", HIDDEN),
        ("OUT_M", OUT_M),
        ("SHOWER_WIND", SHOWER_WIND),
        ("FRAME_M", FRAME_M),
        ("RAY_M", RAY_M),
        ("COVER_M", COVER_M),
        ("FULL", FULL),
        ("SIN_BELOW", SIN_BELOW),
        ("SIN_ABOVE", SIN_ABOVE),
        ("RUN_M", RUN_M),
        ("RUN_R", RUN_R),
        ("RUN_SHARE", RUN_SHARE),
        ("TRAIL_M", TRAIL_M),
        ("TRAIL_R", TRAIL_R),
        ("TRAIL_S", TRAIL_S),
        ("WASHED", WASHED),
        ("IOR", IOR),
        ("WATER_F0", WATER_F0),
        ("FINE_SHINE", FINE_SHINE),
        ("R_OUT", R_OUT),
        ("R_LOW", R_LOW),
        ("R_SPACER", R_SPACER),
        ("EDGE_M", EDGE_M),
        ("VAPOUR", VAPOUR),
        ("SMALL_M2", SMALL_M2),
        ("FOOD_SHARE", FOOD_SHARE),
        ("FOG_COVER", FOG_COVER),
        ("FOG_ALBEDO", FOG_ALBEDO),
        ("FOG_K", FOG_K),
        ("REACH_M", REACH_M),
        ("WALL_LIGHT", WALL_LIGHT),
    ] {
        s.push_str(&format!("const PW_{name}: f32 = {x:?};\n"));
    }
    let cover = [covered(BEAD_A), covered(BEAD_B)];
    let spreads = [spread(FOG_ANGLE_DEG.to_radians().sin()), spread(0.5 * (SIN_BELOW + SIN_ABOVE))];
    for (name, c) in [
        ("THEN_RATE", &THEN_RATE[..]),
        ("BEAD_A", &BEAD_A[..]),
        ("BEAD_B", &BEAD_B[..]),
        ("LIFE_S", &LIFE_S[..]),
        ("RUN_S", &RUN_S[..]),
        ("COVER", &cover[..]),
        ("SPREAD", &spreads[..]),
        ("R_IN", &R_IN[..]),
        ("R_GLASS", &R_GLASS[..]),
        ("IN_HOME", &IN_HOME[..]),
        ("IN_DAMP", &IN_DAMP[..]),
        ("DAMP_SHARE", &DAMP_SHARE[..]),
        ("IN_FOOD", &IN_FOOD[..]),
        ("IN_SHOP", &IN_SHOP[..]),
        ("IN_OFFICE", &IN_OFFICE[..]),
    ] {
        s.push_str(&format!("const PW_{name}: vec{n}<f32> = vec{n}<f32>({});\n", v(c), n = c.len()));
    }
    s + crate::shader_src::live_wgsl!("pane_weather.wgsl") + "\n// sf:end\n"
}

/// `src`, a see-through pane's shader with the traced scene bound, with the ray that finds what
/// stands over the glass (rt_scene.wgsl `rt_blocked`). Without the switch it is `src`.
pub fn with_cover_ray(src: String) -> String {
    if !src.contains(COVER_NONE) {
        return src;
    }
    src.replacen(COVER_NONE, "    return select(0.0, 1.0, rt_blocked(p, from_sky, 0.12, PW_COVER_M));", 1)
}

#[cfg(test)]
#[path = "pane_weather_tests.rs"]
mod tests;
