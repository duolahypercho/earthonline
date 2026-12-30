//! `--cloud-form`: cumulus of unequal lobes, soft where thin, over the night sky.
//!
//! Three faults of the sculpted march. Its detail was three octaves of nearly one size (tiles of
//! 320, 200 and 80 m) at nearly one strength, on at full to 10 km and more: an even popcorn grain.
//! Its rim ended within a few metres of the body. And by night a cloud past the city's glow drew
//! as a flat fill darker than the sky (cloud 32 against sky 40 to 43 on the film's ferry frame).
//! With the switch the same three reads take tiles of 1024, 400 and 128 m at falling strength and
//! fade by the pixel's size sooner; vapour hangs farther outside a thin body; and by night the
//! cloud is the sky's level plus its own shading and the city's glow, its thin parts fading.
//! The weather's 2.56 km field now sets how broad and tall each cloud is, the base is flat at
//! the condensation level, the lower half tears into curl and the upper boils, the sun's taps
//! reach 32, 105 and 300 m and a deep base is darker.
//! By night the city lights a cloud from below by the street lamps under it (`lamp_grid`,
//! 500 m cells, built when the lamps are set), not by a circle round downtown.
//! No density read is added.
//!
//! The volume's text is patched only with the switch on or in the lab. Lab toggle `cloud_form`
//! (percent, on from 50).

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--cloud-form", "--no-cloud-form"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]))
}

pub(crate) fn compiled() -> bool {
    launched() || crate::lab::enabled()
}

/// The frame's `atmo_g.w` bit (8192): the switch or the lab's toggle.
pub(crate) fn bit() -> f32 {
    if crate::lab::toggle_u32("cloud_form", if launched() { 100 } else { 0 }) >= 50 { 8192.0 } else { 0.0 }
}

/// The lamp grid's side in cells, and a cell's (m): 16 km round the lamps' middle.
pub const GRID: usize = 32;
pub const CELL_M: f64 = 500.0;
/// The share of a street lamp's flux that goes up: the ground sends back about 0.15 of what
/// falls on it, and some 0.03 leaves the head upward. INFERRED.
const UP_SHARE: f64 = 0.18;
/// Windows, signs and floodlights beside the street lamps, in street lamps. INFERRED.
const OTHER_LIGHTS: f64 = 2.0;
/// A cloud's reflectance of the light from below.
const CLOUD_ALBEDO: f64 = 0.7;

/// The night cloud base's luminance over each cell (cd/m2), from the street lamps' places and
/// candela: the header [x of cell 0, z of cell 0, cell m, side], then the cells row by row in z.
/// A lamp's flux is taken as pi x its candela; a cell's light reaches the cloud over its
/// neighbours too (a 1 2 1 spread).
pub fn lamp_grid(lamps: impl Iterator<Item = ([f64; 3], f64)> + Clone) -> Vec<f32> {
    let (mut sx, mut sz, mut n) = (0.0, 0.0, 0usize);
    for (p, _) in lamps.clone() {
        (sx, sz, n) = (sx + p[0], sz + p[2], n + 1);
    }
    let half = GRID as f64 * CELL_M / 2.0;
    let origin = if n > 0 { [sx / n as f64 - half, sz / n as f64 - half] } else { [0.0; 2] };
    let mut flux = vec![0.0f64; GRID * GRID];
    for (p, candela) in lamps {
        let (i, j) = (((p[0] - origin[0]) / CELL_M).floor(), ((p[2] - origin[1]) / CELL_M).floor());
        if i >= 0.0 && j >= 0.0 && (i as usize) < GRID && (j as usize) < GRID {
            flux[j as usize * GRID + i as usize] += std::f64::consts::PI * candela.max(0.0);
        }
    }
    let at = |i: isize, j: isize| if i < 0 || j < 0 || i >= GRID as isize || j >= GRID as isize { 0.0 } else { flux[j as usize * GRID + i as usize] };
    let mut out = vec![origin[0] as f32, origin[1] as f32, CELL_M as f32, GRID as f32];
    for j in 0..GRID as isize {
        for i in 0..GRID as isize {
            let mut sum = 0.0;
            for (dj, wj) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
                for (di, wi) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
                    sum += wi * wj * at(i + di, j + dj);
                }
            }
            let lux = sum * UP_SHARE * (1.0 + OTHER_LIGHTS) / (CELL_M * CELL_M);
            out.push((CLOUD_ALBEDO * lux / std::f64::consts::PI) as f32);
        }
    }
    out
}

/// The grid's buffer size (bytes).
pub(crate) const GRID_BYTES: u64 = ((4 + GRID * GRID) * 4) as u64;

/// sky_clouds.wgsl's lines and what stands in their place.
const CLOUDS: [(&str, &str); 25] = [
    ("let lod1 = clamp(log2(max(fp_full, 1.0) / 9.5), 0.0, 2.5);\n    let u1 = VC_ROT1 * (dq0 / 320.0)",
     "let cf = cf_on();\n    let lod1 = clamp(log2(max(fp_full, 1.0) / select(9.5, 30.4, cf)), 0.0, 2.5);\n    let u1 = VC_ROT1 * (dq0 / select(320.0, 1024.0, cf))"),
    ("var disp = oct1 * 0.56;\n    var cav_acc = (src1 - 0.50) * 0.68;",
     "var disp = oct1 * select(0.56, 0.72, cf);\n    var cav_acc = (src1 - 0.50) * select(0.68, 0.88, cf);"),
    ("let fine_fade = (1.0 - smoothstep(22000.0, 42000.0, t)) * (1.0 - smoothstep(18.0, 72.0, fp_full));",
     "let fine_fade = (1.0 - smoothstep(22000.0, 42000.0, t)) * (1.0 - smoothstep(select(18.0, 9.0, cf), select(72.0, 30.0, cf), fp_full));"),
    ("let lod2 = clamp(log2(max(fp_full, 1.0) / 4.2), 0.0, 2.5);\n            let u2 = VC_ROT2 * (dq2 / VC_FINE_TILE)",
     "let lod2 = clamp(log2(max(fp_full, 1.0) / select(4.2, 8.4, cf)), 0.0, 2.5);\n            let u2 = VC_ROT2 * (dq2 / select(VC_FINE_TILE, 400.0, cf))"),
    ("disp = disp + oct2 * mix(0.42, 0.56, max(iso_puff, 0.35 * billow_h)) * fine_fade;\n            cav_acc = cav_acc + (src2 - 0.50) * 0.50 * fine_fade;",
     "disp = disp + oct2 * mix(0.42, 0.56, max(iso_puff, 0.35 * billow_h)) * fine_fade * select(1.0, 0.6, cf);\n            cav_acc = cav_acc + (src2 - 0.50) * select(0.50, 0.28, cf) * fine_fade;"),
    ("let micro_fade = (1.0 - smoothstep(8500.0, 16000.0, t)) * (1.0 - smoothstep(3.5, 18.0, fp_full));",
     "let micro_fade = (1.0 - smoothstep(8500.0, 16000.0, t)) * (1.0 - smoothstep(select(3.5, 2.0, cf), select(18.0, 8.0, cf), fp_full));"),
    ("let lod3 = clamp(log2(max(fp_full, 1.0) / 2.2), 0.15, 2.4);\n                    let u3 = VC_ROT3 * (dq3 / VC_MICRO_TILE)",
     "let lod3 = clamp(log2(max(fp_full, 1.0) / select(2.2, 3.5, cf)), 0.15, 2.4);\n                    let u3 = VC_ROT3 * (dq3 / select(VC_MICRO_TILE, 128.0, cf))"),
    ("disp = disp + oct3 * mix(0.28, 0.38, iso_puff) * micro_fade;\n                    cav_acc = cav_acc + (m3_src - 0.50) * mix(0.28, 0.18, under_w) * micro_fade;",
     "disp = disp + oct3 * mix(0.28, 0.38, iso_puff) * micro_fade * select(1.0, 0.45, cf);\n                    cav_acc = cav_acc + (m3_src - 0.50) * mix(0.28, 0.18, under_w) * micro_fade * select(1.0, 0.4, cf);"),
    ("    if (d <= -0.016) {\n        return 0.0;\n    }\n    let far_w",
     "    let cf = cf_on();\n    // how far outside the body vapour still hangs: more where the cloud is thin\n    let thin = 1.0 - smoothstep(0.14, 0.55, dp);\n    let lo = select(-0.016, -mix(0.05, 0.11, thin), cf);\n    if (d <= lo) {\n        return 0.0;\n    }\n    let far_w"),
    ("let k_halo = smoothstep(-0.016, ramp_hi * 1.38, d);",
     "let k_halo = smoothstep(lo, ramp_hi * select(1.38, mix(2.6, 3.6, thin), cf), d);"),
    ("let ceil_frac = clamp(0.52 * wm.y + 0.24 * tur_plume + 0.14 * breadth + 0.08 * sub_lobe, 0.0, 1.0);",
     "let ceil_frac = clamp(select(0.52, 0.30, cf_on()) * wm.y + select(0.24, 0.52, cf_on()) * tur_plume + 0.14 * breadth + 0.08 * sub_lobe, 0.0, 1.0);"),
    ("let cov_w = smoothstep(0.125, 0.80, wm.x);",
     "let cov_w = clamp(smoothstep(0.125, 0.80, wm.x) * select(1.0, mix(0.45, 1.45, tur_plume), cf_on()), 0.0, 1.0);"),
    ("let floor_sdf = (hc - 0.015 + base_wave) * 1.28;",
     "let floor_sdf = (hc - 0.015 + base_wave * select(1.0, 0.35, cf_on())) * select(1.28, 2.6, cf_on());"),
    ("let billow_h = smoothstep(0.05, 0.26, hc) * (1.0 - 0.48 * iso_puff);",
     "let billow_h = smoothstep(select(0.05, 0.14, cf_on()), select(0.26, 0.62, cf_on()), hc) * (1.0 - 0.48 * iso_puff);"),
    ("let pt = p + l * CS_LIGHT_TAP_D[ti];",
     "let pt = p + l * CS_LIGHT_TAP_D[ti] * select(1.0, 2.3, cf_on());"),
    ("let tau_near = (8.0 * k0 + 24.0 * k1 + 48.0 * k2) * sig;\n    let tau_local = tau_near + (125.0 * k3) * sig;",
     "let tau_near = select(8.0 * k0 + 24.0 * k1 + 48.0 * k2, 18.0 * k0 + 55.0 * k1 + 110.0 * k2, cf_on()) * sig;\n    let tau_local = tau_near + (select(125.0, 230.0, cf_on()) * k3) * sig;"),
    ("cs_rad_uv(p + l * 235.0)",
     "cs_rad_uv(p + l * select(235.0, 520.0, cf_on()))"),
    ("let p3 = p + l * 460.0;",
     "let p3 = p + l * select(460.0, 700.0, cf_on());"),
    ("let slope_gain = max(0.32, 1.0 + 1.18 * sun_slope * front_w);",
     "let slope_gain = max(0.32, 1.0 + select(1.18, 0.6, cf_on()) * sun_slope * front_w);"),
    ("let base_core = mix(1.0, mix(0.86, 0.84, low_sun),",
     "let base_core = mix(1.0, select(mix(0.86, 0.84, low_sun), 0.62, cf_on()),"),
    ("var rho = k * adiabatic * moisture;",
     "var rho = k * adiabatic * moisture * select(1.0, k, cf_on());"),
    ("let q = vec3<f32>(wxz.x, p.y * mix(0.56, 0.78, st), wxz.y) + vec3<f32>(cv.x, 0.0, cv.y) * mix(40.0, 18.0, hc_clamp);",
     "let q = vec3<f32>(wxz.x, p.y * select(mix(0.56, 0.78, st), 1.0, cf_on()), wxz.y) + vec3<f32>(cv.x, 0.0, cv.y) * mix(40.0, 18.0, hc_clamp) * select(1.0, 3.0, cf_on());"),
    ("let dq0 = vec3<f32>(wxz.x, p.y, wxz.y) + vec3<f32>(cv_h.x, 0.38 * (cv.x - cv.y), cv_h.y) * mix(46.0, 24.0, hc);",
     "let dq0 = vec3<f32>(wxz.x, p.y, wxz.y) + vec3<f32>(cv_h.x, 0.38 * (cv.x - cv.y), cv_h.y) * mix(46.0, 24.0, hc) * select(1.0, 3.0, cf_on());"),
    ("let cav_direct = mix(1.0, 0.34 + 0.88 * cavity, cu_w);",
     "let cav_direct = mix(1.0, select(0.34 + 0.88 * cavity, 0.68 + 0.46 * cavity, cf_on()), cu_w);"),
    ("    return (direct_sun + amb) * relief_headroom;",
     "    let bounce = e_sun * (CS_SUN_GAIN * 0.15 * 0.5 / 3.14159265 * max(l.y, 0.0) * (1.0 - smoothstep(0.0, 0.45, hc)) * (0.5 + cavity) * (1.0 - strat * 0.6) * select(0.0, 1.0, cf_on()));\n    return (direct_sun + amb + bounce) * relief_headroom;"),
];
/// The clear sky under `--night-sky`: its own dome and the lamps' skyglow (night_sky.wgsl).
const CLEAR_DOME: &str = "    let dome = vol_air_cine_sky(dir) * (1.0 - 0.94 * dn);";
const CLEAR_DOME_NS: &str = "    let dome = mix(vol_air_cine_sky(dir), ns_natural(dir) + ns_moonlit(dir), ns_weight()) * (1.0 - 0.94 * dn * (1.0 - ns_weight()));";
const CLEAR_GLOW: &str = "        glow = sky_city_glow(dir, eye, skyu.amb_top.w) * select(0.4, mix(1.0, 0.02, dn), SF_PHOTOREAL);";
const CLEAR_GLOW_NS: &str = "        glow = ns_city(dir, eye, 1e9);";
/// The line `night_sky_volume` leaves in sky_volume.wgsl under `--night-sky`.
const NS_IN: &str = "ns_city(dir, eye, min(dist, 1e9))";
const FUNCTIONS: &str = "\n// (`--cloud-form`, cloud_form.rs; `atmo_g.w` bit 8192)\nfn cf_on() -> bool {\n    return (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 8192u) != 0u;\n}\n";
/// The line that opens the clouds in sky_volume.wgsl: the light and cover before them are kept.
const CLOUDS_AT: &str = "    // (C) clouds: the low deck, marched through its shell over the curved ground with the";
const KEEP: &str = "    let cf_l0 = L;\n    let cf_t0 = T;\n    var cf_tm = 0.0;\n";
/// The march's mean depth of the cloud along the ray, kept for the night rule.
const DEPTH_AT: &str = "let t_m = select(t0, tw / max(twt, 1e-6), twt > 1e-6);";
const LAMPS_WGSL: &str = "\n// (`--cloud-form`) the night cloud base's luminance (cd/m2) over each 500 m cell, from the\n// city's street lamps (cloud_form.rs `lamp_grid`)\n@group(0) @binding(29) var<storage, read> cf_lamps: array<f32>;\n\n// The lamps' share of the cloud base's luminance over `xz` (cd/m2, all lamps lit).\nfn cf_near(xz: vec2<f32>) -> f32 {\n    let n = i32(cf_lamps[3]);\n    if (n < 2) {\n        return 0.0;\n    }\n    let g = (xz - vec2<f32>(cf_lamps[0], cf_lamps[1])) / cf_lamps[2] - vec2<f32>(0.5);\n    let i = vec2<i32>(floor(g));\n    let f = fract(g);\n    var v = 0.0;\n    for (var k = 0; k < 4; k = k + 1) {\n        let q = i + vec2<i32>(k & 1, k >> 1);\n        if (all(q >= vec2<i32>(0)) && all(q < vec2<i32>(n))) {\n            let w = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, (k >> 1) == 1);\n            v = v + w * cf_lamps[4 + q.y * n + q.x];\n        }\n    }\n    // (`lights_out`) the lamps are real sources\n    return v * (1.0 - look.sources.x);\n}\n\n// The city's light on a cloud over `xz`, in the frame's units, with the lamps as they are lit.\nfn cf_city(xz: vec2<f32>) -> vec3<f32> {\n    return vec3<f32>(1.25, 0.95, 0.65) * (cf_near(xz) * skyu.bloom_w2.z * skyu.night.x);\n}\n\n// The clear sky along `dir` as drawn: the dome (under `--photoreal` darkened\n// as below), the city's skyglow and the night's grade. No cloud.\nfn vol_night_clear(dir: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {\n    let dn = select(0.0, smoothstep(0.45, 0.85, skyu.night.z) * (1.0 - clamp(skyu.atmo3.x * 2.0, 0.0, 1.0)) * (1.0 - smoothstep(-0.20, -0.12, skyu.atmo.y)), SF_PHOTOREAL);\n    let dome = vol_air_cine_sky(dir) * (1.0 - 0.94 * dn);\n    return sky_night_clear(dome, dir.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w) + vol_night_glow(dir, eye);\n}\n\n// The city's skyglow along `dir` as drawn at night.\nfn vol_night_glow(dir: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {\n    let dn = select(0.0, smoothstep(0.45, 0.85, skyu.night.z) * (1.0 - clamp(skyu.atmo3.x * 2.0, 0.0, 1.0)) * (1.0 - smoothstep(-0.20, -0.12, skyu.atmo.y)), SF_PHOTOREAL);\n    var glow = vec3<f32>(0.0);\n    if (skyu.amb_top.w > 0.0) {\n        glow = sky_city_glow(dir, eye, skyu.amb_top.w) * select(0.4, mix(1.0, 0.02, dn), SF_PHOTOREAL);\n    }\n    return sky_night_clear(glow, dir.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);\n}\n";
/// The first thing after the clouds in sky_volume.wgsl.
/// The reach of the city's glow on a night cloud.
const CITY: &str = "let city_w = skyu.amb_top.w * (1.0 - smoothstep(2600.0, 8200.0, r_city));";
const CITY_FAR: &str = "let city_w = select(skyu.amb_top.w * (1.0 - smoothstep(2600.0, 8200.0, r_city)), min(dot(cf_city(pc.xz), vec3<f32>(0.2126, 0.7152, 0.0722)) / 0.037, 1.0), cf_on());";
const AFTER_CLOUDS: &str = "    // the city's skyglow, in front of the decks (it is scattered in the";
const NIGHT: &str = "    // (`--cloud-form`) from just after sunset to dawn a cloud is lit from its own shape: the sky\n    // from above, the last light from the west, the city from below, each dimmed by the cloud on\n    // that side; its thin rim fading out. A cloud against the sky has its light and cover in `L`\n    // and `T` (only one in front of the land is held in `cl_rad`, `cl_a`): the rule takes either\n    if (cf_on()) {\n        let cf_w = 1.0 - smoothstep(-0.07, -0.01, skyu.atmo.y);\n        let held = cl_a > 0.001;\n        var c_a = cl_a;\n        var c_rad = cl_rad;\n        if (!held) {\n            c_a = clamp(1.0 - T / max(cf_t0, 1e-4), 0.0, 1.0);\n            c_rad = max(L - cf_l0, vec3<f32>(0.0)) / max(cf_t0, 1e-4);\n        }\n        if (cf_w > 0.0 && c_a > 0.001 && (held || cf_t0 > 1e-3)) {\n            let lw = vec3<f32>(0.2126, 0.7152, 0.0722);\n            var far = cf_tm;\n            if (!(far > 0.0)) {\n                far = clamp((skyu.cloud0.x + 150.0 - eye.y) / max(dir.y, 0.02), 0.0, 40000.0);\n            }\n            let at = eye + dir * far;\n            let fp = max(vol_footprint(far), 90.0);\n            let sig = skyu.cloud1.x * skyu.cloud0.w * CS_DENSITY;\n            let sh = normalize(skyu.atmo.xz + vec2<f32>(1e-5, 0.0));\n            let west = normalize(vec3<f32>(sh.x, 0.25, sh.y));\n            let tau_up = sig * (cs_coarse_density(at + vec3<f32>(0.0, 110.0, 0.0), fp, 1.2) * 180.0 + cs_coarse_density(at + vec3<f32>(0.0, 330.0, 0.0), fp, 1.8) * 300.0);\n            let tau_dn = sig * (cs_coarse_density(at - vec3<f32>(0.0, 100.0, 0.0), fp, 1.2) * 170.0 + cs_coarse_density(at - vec3<f32>(0.0, 280.0, 0.0), fp, 1.8) * 240.0);\n            let tau_w = sig * (cs_coarse_density(at + west * 120.0, fp, 1.2) * 200.0 + cs_coarse_density(at + west * 400.0, fp, 1.8) * 340.0);\n            // (two octaves each: light scattered many times reaches farther than the beam)\n            let see_up = 0.7 * exp(-tau_up) + 0.3 * exp(-0.15 * tau_up);\n            let see_dn = 0.7 * exp(-tau_dn) + 0.3 * exp(-0.15 * tau_dn);\n            let see_w = 0.7 * exp(-tau_w) + 0.3 * exp(-0.15 * tau_w);\n            // how much city lies under this part of the cloud (0 none, 1 dense streets), lamps lit\n            let city = clamp(cf_near(at.xz) / 0.4, 0.0, 1.0) * skyu.night.x;\n            let sky = vol_night_clear(dir, eye);\n            let facing = 0.5 + 0.5 * dot(normalize(dir.xz + vec2<f32>(1e-5, 0.0)), sh);\n            // the cloud as a share of the clear sky beside it, never more: darker than or as dark\n            // as the sky away from the city, at most about one and a half times it on a base over\n            // the city, muted (the west's own horizon light, many times the sky, drew white veins)\n            let y = max(dot(sky, lw), 1e-9);\n            let lit_city = clamp(city * see_dn, 0.0, 1.0);\n            let q = at + vec3<f32>(skyu.cloud2.x, 0.0, skyu.cloud2.y);\n            let slow = textureSampleLevel(vol_noise, vol_rep, q / 3400.0, 2.0).b;\n            let gain = (0.72 + 0.14 * see_up + 0.1 * see_w * facing + 0.5 * lit_city) * (0.94 + 0.12 * slow);\n            let warm = vec3<f32>(1.12, 0.98, 0.84);\n            let hue = mix(mix(vec3<f32>(y), sky, 0.5) / y, warm / dot(warm, lw), lit_city * 0.9);\n            // (the skyglow added in front of the cloud afterwards is part of what is seen)\n            let lit = max(hue * (gain * y) - vol_night_glow(dir, eye) * 0.5, vec3<f32>(0.0));\n            // a soft edge that thins to nothing, with no noise of its own\n            let torn = c_a * smoothstep(0.0, 0.5, c_a) * 0.92;\n            let out_a = mix(c_a, torn, cf_w);\n            let out_rad = mix(c_rad * (out_a / c_a), lit * out_a, cf_w);\n            if (held) {\n                cl_rad = out_rad;\n                cl_a = out_a;\n            } else {\n                L = cf_l0 + cf_t0 * out_rad;\n                T = cf_t0 * (1.0 - out_a);\n            }\n        }\n    }\n";

/// sky_resolve.wgsl's cloud repaints, left out: they filled dusk and night clouds with one flat
/// blurred tone, darker than the sky round them.
const RESOLVE: [(&str, &str); 5] = [
    ("out_rgb = mix(out_rgb, sky_night_glow(out_rgb) * share, deep_n);",
     "out_rgb = mix(out_rgb, sky_night_glow(out_rgb) * share, deep_n * select(1.0, smoothstep(0.5, 0.95, vol_in.a), cf_on() && is_sky));"),
    ("if (raw_cov_n > 0.001) {",
     "if (raw_cov_n > 0.001 && !cf_on()) {"),
    ("if (raw_cov > 0.001) {",
     "if (raw_cov > 0.001 && !cf_on()) {"),
    ("let w = skyu.natural.w * (1.0 - smoothstep(0.03, 0.10, look.sun.y)) * smoothstep(0.02, 0.80, cover);",
     "let w = skyu.natural.w * (1.0 - smoothstep(0.03, 0.10, look.sun.y)) * smoothstep(0.02, 0.80, cover) * select(1.0, 0.0, cf_on());"),
    ("out_rgb = mix(out_rgb, ind_rgb, blend_n * dark_veil);",
     "out_rgb = mix(out_rgb, ind_rgb, blend_n * dark_veil * select(1.0, smoothstep(0.5, 0.95, vol_in.a), cf_on() && is_sky));"),
];
/// sky_recon.wgsl: beside thin things, and how fast a view settles.
const RECON: [(&str, &str); 5] = [
    ("    var spatial = acc / max(wsum, 1e-6);",
     "    if (cf_on() && nbox < 0.5) {\n        var best = select(1.0, 0.25 * dist + 5.0, geo);\n        for (var k = 0; k < 16; k = k + 1) {\n            let q = clamp(b + vec2<i32>(k % 4 - 1, k / 4 - 1), vec2<i32>(0), vd - 1);\n            let z = textureLoad(rc_volz, q, 0).r;\n            var err = 1e30;\n            if (geo && z >= 0.0) {\n                err = abs(z - dist);\n            } else if (!geo && z < 0.0) {\n                err = 0.0;\n            }\n            if (err < best) {\n                best = err;\n                acc = textureLoad(rc_vol, q, 0);\n                wsum = 1.0;\n            }\n        }\n    }\n    var spatial = acc / max(wsum, 1e-6);"),
    ("var a = select(stale_a, max(mix(fresh_move, 0.08, still), 1.0 / (n + 1.0)), fresh);",
     "var a = select(stale_a, max(mix(fresh_move, select(0.08, 0.03, cf_on()), still), 1.0 / (n + 1.0)), fresh);"),
    ("let move_blend = mix(mix(0.24, 0.42, edge), mix(0.06, 0.18, edge), still);",
     "let move_blend = mix(mix(select(0.24, 0.45, cf_on()), select(0.42, 0.6, cf_on()), edge), mix(0.06, 0.18, edge), still);"),
    ("let m = mix(m_lo, 0.5, still) * (hi - lo) + mix(m_rel, 0.06, still) * abs(hi);",
     "let m = mix(m_lo, select(0.5, 4.0, cf_on()), still) * (hi - lo) + mix(m_rel, select(0.06, 0.4, cf_on()), still) * abs(hi);"),
    ("if (vc_on && nbox > 1.5 && (1.0 - spatial.a) > 0.02) {",
     "if (vc_on && !cf_on() && nbox > 1.5 && (1.0 - spatial.a) > 0.02) {"),
];
/// The dusk light `--dusk-clouds` put on top of the march: the march answers alone.
const DUSK_CALL: &str = "if (dk_w > 0.0 && cl_a";
const DUSK_OFF: &str = "if (dk_w > 0.0 && !cf_on() && cl_a";

fn swap(text: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = text.replace("\r\n", "\n");
    for (old, new) in pairs {
        debug_assert!(out.matches(old).count() == 1, "a cloud-form anchor is gone: {old}");
        out = out.replacen(old, new, 1);
    }
    out.push_str(FUNCTIONS);
    out
}

/// The resolve's text (`on`), or as it is. Its anchors stand in the compiled source.
pub(crate) fn resolve(text: String, on: bool) -> String {
    if !on {
        return text;
    }
    // (a build without the aerial blocks holds none of these lines)
    let pairs: Vec<(&str, &str)> = RESOLVE.iter().copied().filter(|(old, _)| text.contains(old)).collect();
    swap(&text, &pairs)
}

/// The reconstruction's text (`on`), or as it is.
pub(crate) fn recon(text: String, on: bool) -> String {
    if !on {
        return text;
    }
    swap(&text, &RECON)
}

/// sky_clouds.wgsl with the lobes and the rim (`on`), or as it is.
pub(crate) fn clouds(text: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(text);
    }
    let mut out = text.replace("\r\n", "\n");
    for (old, new) in CLOUDS {
        debug_assert!(out.matches(old).count() == 1, "sky_clouds.wgsl lost a cloud-form anchor: {old}");
        out = out.replacen(old, new, 1);
    }
    out.push_str(FUNCTIONS);
    Cow::Owned(out)
}

/// sky_volume.wgsl with the night cloud (`on`), or as it is.
pub(crate) fn volume(text: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(text);
    }
    debug_assert!(text.contains(AFTER_CLOUDS), "sky_volume.wgsl lost the cloud-form anchor");
    debug_assert!(text.contains(CLOUDS_AT), "sky_volume.wgsl lost the cloud-form opening");
    let mut out = text.replace(DUSK_CALL, DUSK_OFF).replace(CITY, CITY_FAR).replacen(AFTER_CLOUDS, &format!("{NIGHT}{AFTER_CLOUDS}"), 1).replacen(CLOUDS_AT, &format!("{KEEP}{CLOUDS_AT}"), 1);
    debug_assert!(out.contains(DEPTH_AT), "sky_volume.wgsl lost the cloud depth");
    out = out.replace(DEPTH_AT, &format!("{DEPTH_AT} cf_tm = t_m;"));
    let night_sky = out.contains(NS_IN);
    let tail = if night_sky { LAMPS_WGSL.replacen(CLEAR_DOME, CLEAR_DOME_NS, 1).replacen(CLEAR_GLOW, CLEAR_GLOW_NS, 1) } else { LAMPS_WGSL.to_string() };
    out.push_str(&tail);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn cloud_form_off_is_as_it_was_and_every_anchor_stands_once() {
        let raw = crate::wgsl!("sky_clouds.wgsl").replace("\r\n", "\n");
        assert_eq!(clouds(&raw, false), raw.as_str());
        for (old, _) in CLOUDS {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
    }

    #[test]
    fn cloud_form_resolve_and_reconstruction_validate() {
        let raw = crate::wgsl!("sky_resolve.wgsl").replace("\r\n", "\n");
        for (old, _) in RESOLVE {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
        let raw = crate::wgsl!("sky_recon.wgsl").replace("\r\n", "\n");
        for (old, _) in RECON {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
        for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(features, || {
                crate::lab::with_lab(|| {
                    let common = crate::look::look_common_source();
                    for src in [crate::sky::resolve_source(&common), crate::sky::recon_source(&common)] {
                        assert!(src.contains("fn cf_on()"));
                        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    }
                });
            });
        }
    }

    #[test]
    fn cloud_form_lamp_grid_lights_the_cloud_over_the_streets() {
        // 400 lamps of 8,000 cd in one square kilometre, a city block's spacing
        let lamps = (0..400).map(|i| ([f64::from(i % 20) * 50.0, 8.0, f64::from(i / 20) * 50.0], 8000.0));
        let g = lamp_grid(lamps);
        assert_eq!(g.len(), 4 + GRID * GRID);
        let at = |x: f64, z: f64| {
            let (i, j) = (((x - f64::from(g[0])) / CELL_M).floor() as usize, ((z - f64::from(g[1])) / CELL_M).floor() as usize);
            g[4 + j * GRID + i]
        };
        // a lit city's cloud base reads a few tenths of a cd/m2 to about one; far out it is dark
        assert!((0.3..1.5).contains(&at(500.0, 500.0)), "{}", at(500.0, 500.0));
        assert_eq!(at(5000.0, 5000.0), 0.0);
        assert_eq!(lamp_grid(std::iter::empty()).len(), 4 + GRID * GRID);
    }

    /// A cloud against the sky is never held in `cl_rad` (that is only for one in front of the
    /// land, `dist < 1e8`): the rule must take its light from `L` and `T` and write them back.
    #[test]
    fn cloud_form_night_rule_reaches_the_clouds_against_the_sky() {
        let vol = crate::wgsl!("sky_volume.wgsl").replace("\r\n", "\n");
        assert!(vol.contains("let cl_defer = ") && vol.contains("&& dist < 1e8"), "the march's deferral changed");
        let out = volume(&vol, true);
        let (keep, clouds, rule) = (out.find(KEEP).expect("kept"), out.find(CLOUDS_AT).expect("clouds"), out.find("L = cf_l0 + cf_t0 * out_rad;").expect("written back"));
        assert!(keep < clouds && clouds < rule);
        assert!(out.contains("T = cf_t0 * (1.0 - out_a);"));
    }

    /// The night grade is the clear sky's: the resolve (which sees clouds, glows and stars in the
    /// same pixel) does not take it, the dome and the volume's own sky do, and the clear sky under
    /// `--night-sky` is read from that switch's sources.
    #[test]
    fn the_night_grade_is_taken_where_the_clear_sky_is_made() {
        let resolve = crate::wgsl!("sky_resolve.wgsl");
        assert!(resolve.contains("skyu.natural.w * (1.0 - night), skyu.atmo.y, 0.0, 0.0)"));
        assert!(crate::wgsl!("look_sky.wgsl").contains("rgb = sky_night_clear(rgb, d.y,"));
        let vol = crate::wgsl!("sky_volume.wgsl");
        assert!(vol.contains("T * w_eff * sky_night_clear(a,") && vol.contains("L = before_glow + sky_night_clear(L - before_glow,"));
        assert!(LAMPS_WGSL.contains(CLEAR_DOME) && LAMPS_WGSL.contains(CLEAR_GLOW));
    }

    /// The night rule's limits at every cover and with the sun 4 to 18 degrees down: what is seen
    /// of a cloud (its cover of its own colour over the clear sky behind) stays under 1.8 times the
    /// clear sky, is darker than or as dark as the sky away from the city, and its colour is never
    /// stronger than the sky's own. No rim noise, and nothing taken from the bright western horizon.
    #[test]
    fn a_night_cloud_stays_dim_and_muted_at_every_cover_and_dusk() {
        assert!(NIGHT.contains("let gain = (0.72 + 0.14 * see_up + 0.1 * see_w * facing + 0.5 * lit_city) * (0.94 + 0.12 * slow);"));
        assert!(NIGHT.contains("mix(vec3<f32>(y), sky, 0.5) / y") && !NIGHT.contains("low *") && !NIGHT.contains("n1 +"));
        let step = |a: f64, b: f64, x: f64| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let sky = [0.55f64, 0.75, 1.6];
        let lum = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let chroma = |c: [f64; 3]| (c.iter().fold(0.0f64, |m, v| m.max(*v)) - c.iter().fold(9e9f64, |m, v| m.min(*v))) / c.iter().fold(0.0f64, |m, v| m.max(*v));
        for deg in [4.0f64, 7.0, 12.0, 18.0] {
            // the rule has the whole cloud from 4 degrees down
            assert!(1.0 - step(-0.07, -0.01, -deg.to_radians().sin()) > 0.99);
        }
        for i in 0..=20 {
            let c_a = f64::from(i) / 20.0;
            let a = c_a * step(0.0, 0.5, c_a) * 0.92;
            for bits in 0..16 {
                let (up, west, city, slow) = (f64::from(bits & 1), f64::from((bits >> 1) & 1), f64::from((bits >> 2) & 1), f64::from((bits >> 3) & 1));
                let gain = (0.72 + 0.14 * up + 0.1 * west + 0.5 * city) * (0.94 + 0.12 * slow);
                let y = lum(sky);
                let warm = [1.12, 0.98, 0.84];
                let seen: [f64; 3] = std::array::from_fn(|k| {
                    let grey = (y + (sky[k] - y) * 0.5) / y;
                    let hue = grey + (warm[k] / lum(warm) - grey) * city * 0.9;
                    a * hue * gain * y + (1.0 - a) * sky[k]
                });
                let ratio = lum(seen) / y;
                assert!(ratio <= 1.8, "{c_a} {bits}: {ratio}");
                assert!(city > 0.0 || ratio <= 1.06, "away from the city: {c_a} {bits}: {ratio}");
                assert!(chroma(seen) <= chroma(sky) + 1e-9, "{c_a} {bits}");
            }
        }
    }

    /// The lamp sprite (sky_fx.wgsl `sprite_fs`) at a far and a near lamp: its glow is nothing at
    /// its quad's edge, and as it was out to 0.6 of the way.
    #[test]
    fn a_lamp_glow_is_zero_at_its_quad_edge() {
        let fx = crate::wgsl!("sky_fx.wgsl");
        assert!(fx.contains("let edge = max(core, halo);") && fx.contains("let inside = 1.0 - smoothstep(0.6 * edge, edge, r);"));
        let step = |a: f64, b: f64, x: f64| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        for (core, halo) in [(0.16, 0.72), (0.16, 0.16), (2.0, 9.0)] {
            let edge = f64::max(core, halo);
            let inside = |r: f64| 1.0 - step(0.6 * edge, edge, r);
            assert_eq!(inside(edge), 0.0);
            assert_eq!(inside(1.42 * edge), 0.0);
            assert_eq!(inside(0.6 * edge), 1.0);
        }
    }

    /// (NOGLOW.md) with every source out the sky gives the frame exactly nothing: its uniform
    /// carries no light, its sources in the shaders are multiplied by zero, and under
    /// `--true-sources` no floor or fill is left. A floor is never multiplied: with the switch off
    /// `lights_out` must still show it.
    #[test]
    fn with_every_source_out_the_sky_gives_exactly_nothing() {
        let out = "(1.0 - look.sources.x)";
        for (name, text, sites) in [
            ("look_common", crate::wgsl!("look_common.wgsl"), 4), // (the night glow, and the dome worked out per ray)
            ("sky_volume", crate::wgsl!("sky_volume.wgsl"), 1),
            ("sky_resolve", crate::wgsl!("sky_resolve.wgsl"), 1),
            ("look_sky", crate::wgsl!("look_sky.wgsl"), 1),
            ("night_sky", crate::wgsl!("night_sky.wgsl"), 2),
            ("sky_fx", crate::wgsl!("sky_fx.wgsl"), 4),
            ("water", crate::wgsl!("water.wgsl"), 1), // (the far lamps the sea reflects)
        ] {
            assert_eq!(text.matches(out).count(), sites, "{name}");
        }
        assert!(LAMPS_WGSL.contains(out));
        for (file, floor, times) in [
            (crate::wgsl!("sky_volume.wgsl"), "select(0.035, 0.0, TRUE_SOURCES)", 2),
            (crate::wgsl!("sky_volume.wgsl"), "select(0.28, 0.0, TRUE_SOURCES)", 1),
            (crate::wgsl!("sky_resolve.wgsl"), "select(0.0011, 0.0, TRUE_SOURCES)", 1),
            (crate::wgsl!("sky_resolve.wgsl"), "select(0.0012, 0.0, TRUE_SOURCES)", 1),
            (crate::wgsl!("sky_resolve.wgsl"), "select(0.034, 0.0, TRUE_SOURCES)", 1),
            (crate::wgsl!("look_sky.wgsl"), "select(0.0010, 0.0, TRUE_SOURCES)", 1),
        ] {
            assert_eq!(file.matches(floor).count(), times, "{floor}");
        }
    }

    #[test]
    fn cloud_form_volume_validates() {
        for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(features, || {
                crate::lab::with_lab(|| {
                    let vol = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker").0;
                    let src = crate::sky::volume_source(&crate::look::look_common_source(), vol);
                    assert!(src.contains("fn cf_on()") && src.contains("cf_w") && src.contains(DUSK_OFF));
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                });
            });
        }
    }
}
