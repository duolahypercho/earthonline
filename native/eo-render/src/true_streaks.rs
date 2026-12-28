//! `--true-wet-streaks` (off by default; the lab's `true_streaks` toggle): the lamps' streaks on a wet road as
//! the road reflects them (sky_light.wgsl `sky_cine_streaks`, every lamp and
//! every road). Without it a streak has three hand-set terms: a lobe seven
//! times longer than wide, the standing water's strength (1.6), up to 3.5
//! times more for a saturated colour (a car's red), and the surface's
//! wetness as its weight, so a damp road (wetness 0.75) mirrors nearly as a
//! wet one. With it:
//! - the lamp's own candela, no gain for its colour or the water;
//! - one slope spread both ways (a road's texture has no direction: a
//!   streak is long because it is seen at a grazing angle);
//! - the mirroring share is the water over the asphalt's texture:
//!   film / [`ROAD_TEXTURE_MM`], and puddles whole. The film is the
//!   weather's own (wetness = 1 - exp(-film / 0.08 mm), eo-sky weather.rs).
//! - the road's own gloss (what the traced reflection and the puddle mirror
//!   draw) by the same share: film roughness in patches over that share of
//!   the road, its dry roughness elsewhere.
//!   INFERRED: 0.6 mm, the low end of dense asphalt's mean texture depth,
//!   and [`ALPHA`], the geometric mean of the two it replaces.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--true-wet-streaks", "--no-true-wet-streaks"];
/// sky_light.wgsl `SKY_TRUE_STREAK_ALPHA`.
pub const ALPHA: f32 = 0.05;
/// sky_light.wgsl `SKY_ROAD_TEXTURE_MM`.
pub const ROAD_TEXTURE_MM: f32 = 0.6;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked = *ON.get_or_init(|| crate::facade::last_switch(&std::env::args().collect::<Vec<_>>(), SWITCHES[0], SWITCHES[1]));
    crate::lab::toggle_u32("true_streaks", asked as u32) != 0
}

/// The share of a road of wetness `w` that mirrors, puddles aside
/// (sky_light.wgsl `sky_film_cover`).
pub fn film_cover(w: f32) -> f32 {
    (-0.08 * (1.0 - w.clamp(0.0, 0.995)).ln() / ROAD_TEXTURE_MM).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The film's anisotropic GGX times n.l (sky_light.wgsl `sky_cine_film`)
    /// for a lamp `h` m up and `d` m along the road from an eye `e` m up, at
    /// the road `x` m from under the eye.
    fn film(x: f32, d: f32, e: f32, h: f32, at: f32, ab: f32) -> f32 {
        let unit = |a: f32, b: f32| (a / a.hypot(b), b / a.hypot(b));
        let (vt, vn) = unit(-x, e);
        let (lt, ln) = unit(d - x, h);
        let (ht, hn) = unit(vt + lt, vn + ln);
        let q = (ht / at).powi(2) + hn * hn;
        let dist = 1.0 / (std::f32::consts::PI * at * ab * q * q);
        let gv = ln * (at * vt).hypot(vn);
        let gl = vn * (at * lt).hypot(ln);
        let fresnel = 0.02 + 0.98 * (1.0 - (vt * ht + vn * hn).max(0.0)).powi(5);
        fresnel * dist * 0.5 / (gv + gl).max(1e-6) * ln
    }

    /// (peak cd/m2, metres of road over 0.2 cd/m2) of a lamp's streak.
    fn streak(cd: f32, weight: f32, along: f32, across: f32) -> (f32, f32) {
        let (e, h, d) = (1.65, 0.8, 15.0);
        let (mut peak, mut long) = (0.0f32, 0.0f32);
        let step = 0.02;
        for i in 1..((d / step) as usize) {
            let x = i as f32 * step;
            let d2 = (d - x).powi(2) + h * h;
            let wide = 0.5 * 0.03f32.sqrt() / (2.0 * d2.sqrt());
            let l = cd / d2 * film(x, d, e, h, along + wide, across + wide) * weight;
            peak = peak.max(l);
            if l > 0.2 {
                long += step;
            }
        }
        (peak, long)
    }

    #[test]
    fn a_stop_lamps_streak_is_short_and_faint_on_a_damp_road() {
        let (stop, tail) = (crate::sky_reflect::STOP_LAMP_CD as f32, crate::sky_reflect::TAIL_LAMP_CD as f32);
        assert!((60.0..=260.0).contains(&stop) && (4.0..=18.0).contains(&tail));
        // the weather's damp street (film 0.11 mm) and heavy rain's (0.34 mm)
        let w = |film: f32| 1.0 - (-film / 0.08f32).exp();
        assert!((film_cover(w(0.11)) - 0.183).abs() < 0.002 && film_cover(w(0.34)) > 0.5);
        // without: wetness as the weight, 1.6 for the water, 3.5 for the red
        let before = streak(stop, w(0.11) * 1.6 * 3.5, 0.14, 0.02);
        let after = streak(stop, film_cover(w(0.11)), ALPHA, ALPHA);
        let after_tail = streak(tail, film_cover(w(0.11)), ALPHA, ALPHA);
        eprintln!("stop lamp {stop} cd, damp: {:.1} cd/m2, {:.1} m -> {:.2} cd/m2, {:.1} m; tail {after_tail:?}", before.0, before.1, after.0, after.1);
        assert!(after.0 < before.0 / 10.0 && after.1 < 0.75 * before.1, "{before:?} {after:?}");
    }

    /// sky_light.wgsl `st_noise`'s kind: value noise on a unit grid.
    fn noise(x: f32, y: f32) -> f32 {
        let h = |i: i32, j: i32| {
            let mut v = (i as u32).wrapping_mul(0x9E37_79B9) ^ (j as u32).wrapping_mul(0x85EB_CA6B);
            v ^= v >> 15;
            v = v.wrapping_mul(0x2C1B_3C6D);
            (v ^ (v >> 13)) as f32 / u32::MAX as f32
        };
        let (i, j) = (x.floor() as i32, y.floor() as i32);
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let (u, v) = (s(x - x.floor()), s(y - y.floor()));
        let a = h(i, j) + (h(i + 1, j) - h(i, j)) * u;
        let b = h(i, j + 1) + (h(i + 1, j + 1) - h(i, j + 1)) * u;
        a + (b - a) * v
    }

    /// sky_light.wgsl `SKY_MIRROR_AT`: the patches cover about the share asked.
    #[test]
    fn the_mirroring_patches_cover_the_films_share_of_the_road() {
        for share in [0.18f32, 0.32, 0.57] {
            let at = 0.76 - 0.53 * share;
            let n = 400;
            let mut covered = 0.0;
            for i in 0..n {
                for j in 0..n {
                    let (x, z) = (i as f32 * 0.31, j as f32 * 0.31);
                    let t = noise(x * 0.45 + 3.1, z * 0.45 + 7.7) * 0.65 + noise(x * 2.3, z * 2.3) * 0.35;
                    let k = ((t - at + 0.05) / 0.1).clamp(0.0, 1.0);
                    covered += k * k * (3.0 - 2.0 * k);
                }
            }
            let got = covered / (n * n) as f32;
            eprintln!("share {share}: patches cover {got:.2}");
            assert!((got - share).abs() < 0.08, "{share}: {got}");
        }
    }

    #[test]
    fn the_shader_has_the_rules_numbers_and_validates() {
        let src = crate::look::city_shader_source();
        assert!(src.contains(&format!("const SKY_TRUE_STREAK_ALPHA: f32 = {ALPHA};")) && src.contains(&format!("const SKY_ROAD_TEXTURE_MM: f32 = {ROAD_TEXTURE_MM};")));
        assert!(src.contains("let true_streaks = skyu.more2.x < -1.5;"));
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap();
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap();
    }
}
