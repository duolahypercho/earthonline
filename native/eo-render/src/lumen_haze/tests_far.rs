//! The haze past the lit fog's far (far.wgsl), and the day sky with the haze on: far.wgsl and the
//! parts of lit_fog.wgsl it answers to, mirrored on the processor. `--nocapture` prints the tables.
use super::*;
use eo_sky::lit_fog::{KOSCHMIEDER, hg, street_haze_ext_per_km};
use eo_sky::photo::{IMPROVE_RAYLEIGH_PER_KM, aerosol_ext_per_km};
use eo_sky::weather::{CLEAR, DRIZZLE, FOG, MARINE, OVERCAST, Profile};

const DEAD: f64 = 20.0;
const H: f64 = 600.0;

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `rs_lhz_path`.
fn path(y0: f64, y1: f64, len: f64) -> f64 {
    let column = |y: f64| y.min(DEAD) + H * (1.0 - (-(y - DEAD).max(0.0) / H).exp());
    let dy = y1 - y0;
    len * if dy.abs() < 1.0 { (-(0.5 * (y0 + y1) - DEAD).max(0.0) / H).exp() } else { (column(y1) - column(y0)) / dy }
}

/// What the far part keeps (`rs_lhz_far`'s k) for a ground extinction (1/m), a level or climbing
/// way, the froxels' end at 300 m, what the volume let through and what the clear air alone takes.
fn keep_past(sigma: f64, eye_y: f64, ray_y: f64, dist: f64, kept: f64, clear_tau: f64) -> f64 {
    let t0 = 300.0;
    let t1 = dist.max(t0);
    let street = sigma * path(eye_y + ray_y * t0, eye_y + ray_y * t1, t1 - t0);
    let taken = (-kept.max(1e-6).ln() - clear_tau).max(0.0);
    (-(street - taken).max(0.0) * smooth(0.002, 0.01, 1.0 - kept)).exp()
}

#[test]
fn the_mirror_is_the_shader() {
    let s = include_str!("far.wgsl");
    for line in [
        "return min(y, RS_AIR_HAZE_DEAD_M) + h * (1. - exp(-max(y - RS_AIR_HAZE_DEAD_M, 0.) / h));",
        "let level = abs(dy) < 1.;",
        "let taken = max(-log(max(vol.a, 1e-6)) - clear_air, 0.);",
        // no sun's height in the extinction, only in which of the two volumes lights it
        "let street = sigma * rs_lhz_path(skyu.eye.y + ray.y * t0, skyu.eye.y + ray.y * t1, t1 - t0);",
        "let day = smoothstep(-.07, 0., skyu.atmo.y);",
        "let src = mix(vol, raw, day);",
        "let k = exp(-max(street - taken, 0.) * smoothstep(.002, .01, hid));",
        "return vec4f(mix(meet, lit, k), keep * k);",
    ] {
        assert!(s.contains(line), "{line}");
    }
    let resolve_wgsl = include_str!("../sky_resolve.wgsl");
    assert!(resolve_wgsl.contains("const RS_AIR_HAZE_DEAD_M: f32 = 20.0;") && resolve_wgsl.contains("const RS_AIR_HAZE_H_M: f32 = 600.0;"));
}

#[test]
fn the_switch_adds_the_far_part() {
    let off = crate::sky::resolve_source("");
    assert!(!off.contains("lhz") && !crate::lit_fog::shader_source().contains("lhz"));
    with_launched(true, || {
        let r = crate::sky::resolve_source("");
        assert!(r.contains("vol = rs_aaa_vol(lhz_raw, uv, dist, ray, d, sea_t);"));
        assert!(r.contains("let lhz_past = rs_lhz_far(lit, lhz_air.rgb, lhz_keep, vol, lhz_raw, dist, ray);"));
        assert!(r.contains("fn rs_lhz_far("));
        let f = crate::lit_fog::shader_source();
        assert!(f.contains("lf_state[4] = bitcast<u32>(lhz_haze(vec3f(0.)) * lhz.parts.y);"));
    });
}

#[test]
fn the_closed_form_is_the_integral() {
    for (y0, y1, len) in [(2.0, 2.0, 2000.0), (2.0, 280.0, 2400.0), (2.0, 1500.0, 3000.0), (900.0, 5.0, 4000.0), (19.5, 20.3, 5000.0), (10.0, 35.0, 700.0)] {
        let n = 200_000;
        let want: f64 = (0..n).map(|i| (-(y0 + (y1 - y0) * (i as f64 + 0.5) / n as f64 - DEAD).max(0.0) / H).exp()).sum::<f64>() * len / n as f64;
        assert!((path(y0, y1, len) / want - 1.0).abs() < 2e-3, "{y0} {y1} {len}: {} {want}", path(y0, y1, len));
    }
}

/// A level way from 2 m over a street downtown: what the sky's volume lets through (sky_volume.wgsl
/// `vol_aerial`'s clear air and weather veil, the marine march where the bank is thinnest over the
/// city, the basin fog of `vol_exp_height_fog`), 1/m and metres.
struct Air {
    name: &'static str,
    clear: f64,
    street: f64,
    w: Profile,
    veil: bool,
    bank: f64,
}

impl Air {
    fn all() -> [Air; 5] {
        [("clear", CLEAR, 0.0, 0.0), ("overcast", OVERCAST, 0.0, 0.0), ("marine", MARINE, 0.0, 0.14), ("drizzle", DRIZZLE, 0.5, 0.62), ("fog", FOG, 0.0, 0.62)].map(|(name, w, rain, lee)| Air {
            name,
            clear: (aerosol_ext_per_km(w.haze) + IMPROVE_RAYLEIGH_PER_KM) * 1e-3,
            street: street_haze_ext_per_km(w.lamp_haze, rain) * 1e-3,
            veil: name != "marine" && w.vis_far < 0.97 * CLEAR.vis_far,
            // 0.875: the mean of the march's two noise factors
            bank: w.marine * lee * 0.875,
            w,
        })
    }

    fn volume(&self, d: f64) -> f64 {
        let marine_w = (self.w.marine / 0.004).clamp(0.0, 1.0);
        let basin = (0.00024 * marine_w * (1.0 - if self.veil { 0.82 } else { 0.0 }) * smooth(80.0, 480.0, d) * d).min(0.1 + 2.3 * marine_w);
        // INFERRED: the aerial perspective's far is about 3 km on a clear day (eo-look `aerial`)
        let far = 3000.0 * self.w.vis_far / CLEAR.vis_far;
        let scale = 1.0 - 0.65 * (self.w.marine / 0.00435).clamp(0.0, 1.0);
        let wv = if self.veil { scale * (1.0 - (-3.0 * d / far).exp()) } else { 0.0 };
        (-(self.clear + self.bank) * d - basin).exp() * (1.0 - wv)
    }

    /// Without the switch, with it as it was, and with the far part.
    fn contrast(&self, d: f64) -> [f64; 3] {
        let off = self.volume(d);
        let near = off * (-self.street * d.min(300.0)).exp();
        [off, near, near * keep_past(self.street, 2.0, 0.0, d, off, self.clear * d)]
    }

    fn want(&self, d: f64) -> f64 {
        (-(self.clear + self.street) * d).exp()
    }
}

#[test]
fn far_hills_follow_the_visual_range() {
    println!("weather   V km   distance m   off      300m-only  new      Koschmieder");
    for air in Air::all() {
        let v = KOSCHMIEDER / (air.clear + air.street) / 1000.0;
        for d in [100.0, 300.0, 1000.0, 2400.0, 5000.0, 10000.0] {
            let [off, before, new] = air.contrast(d);
            let want = air.want(d);
            println!("{:8} {v:5.1} {d:10.0}   {off:.4}   {before:.4}     {new:.4}   {want:.4}", air.name);
            if d < 1000.0 {
                continue;
            }
            // never more contrast than the range allows; and no less, unless the sky's volume alone
            // (a bank, a veil) takes more than the street's haze would
            assert!(new <= want * 1.1, "{} {d}: {new} {want}", air.name);
            let alone = -off.ln() - air.clear * d > air.street * (d - 300.0);
            if !alone {
                assert!((new / want - 1.0).abs() < 0.1, "{} {d}: {new} {want}", air.name);
            }
        }
    }
    // the case in point: thick mist, a hill at the visual range
    let marine = &Air::all()[2];
    let v = KOSCHMIEDER / (marine.clear + marine.street);
    assert!((marine.contrast(v)[2] - 0.02).abs() < 0.002 && marine.contrast(v)[1] > 0.08);
}

#[test]
fn no_step_where_the_froxels_end() {
    for air in Air::all() {
        for ray_y in [0.0, 0.1, -0.005] {
            let k = |d: f64| keep_past(air.street, 2.0, ray_y, d, air.volume(d), air.clear * d);
            assert!(k(100.0) == 1.0 && k(300.0) == 1.0);
            assert!((k(300.5) - 1.0).abs() < 1e-3, "{} {ray_y}: {}", air.name, k(300.5));
        }
    }
}

fn luma(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// `rs_lhz_sky`: the light added before a pixel `c`.
fn lhz_sky(c: [f64; 3], lit: [f64; 3], keep: f64, day: f64) -> [f64; 3] {
    let owed = (luma(c) * (1.0 - keep) - luma(lit) * day).max(0.0) / luma(c);
    std::array::from_fn(|i| lit[i] + c[i] * owed)
}

/// A dark and a bright hill, toward the sun and away from it: at 300 m the pixel is the froxels' own,
/// far off it is what the sky pixel of that colour gets, and on the way it goes from one to the other.
#[test]
fn a_far_hill_fades_into_the_sky_behind_it() {
    let marine = &Air::all()[2];
    let keep = (-marine.street * 300.0).exp();
    for (air, lit) in [([0.9, 0.8, 0.6], [0.3, 0.25, 0.2]), ([0.3, 0.45, 0.8], [0.02, 0.02, 0.03]), ([0.2, 0.2, 0.2], [0.4, 0.3, 0.2])] {
        for hill in [[0.01; 3], [2.0, 1.8, 1.5]] {
            let sky: [f64; 3] = std::array::from_fn(|i| air[i] * keep + lhz_sky(air, lit, keep, 1.0)[i]);
            let near: [f64; 3] = std::array::from_fn(|i| hill[i] * keep + lit[i]);
            let pixel = |d: f64| {
                let k = keep_past(marine.street, 2.0, 0.0, d, marine.volume(d), marine.clear * d);
                std::array::from_fn::<f64, 3, _>(|i| sky[i] + (near[i] - sky[i]) * k)
            };
            for i in 0..3 {
                assert!((pixel(300.0)[i] - near[i]).abs() < 1e-12);
                assert!((pixel(30000.0)[i] - sky[i]).abs() < 1e-6);
                for d in [500.0, 1000.0, 2400.0, 5000.0] {
                    assert!(pixel(d)[i] >= near[i].min(sky[i]) - 1e-12 && pixel(d)[i] <= near[i].max(sky[i]) + 1e-12);
                }
            }
            // by day that sky is no darker than the sky's volume drew it
            assert!(luma(sky) >= luma(air) - 1e-12);
        }
    }
}

#[test]
fn a_hill_top_takes_less_and_a_high_way_almost_none() {
    let sigma = 1.5425e-3;
    let k = |eye_y: f64, top_y: f64, d: f64| keep_past(sigma, eye_y, (top_y - eye_y) / d, d, 0.5, 0.0_f64.max(0.078e-3 * d));
    let path_only = |eye_y: f64, top_y: f64| path(eye_y, top_y, 2400.0);
    assert!(path_only(2.0, 900.0) < 0.6 * path_only(2.0, 2.0));
    // seen from 3 km up, a top at 2.5 km stands above the layer
    assert!(path_only(3000.0, 2500.0) * sigma < 0.05);
    // the sky's volume counted, a level way over the same distance keeps less than the climb
    assert!(k(2.0, 900.0, 2400.0) > k(2.0, 2.0, 2400.0));
}

/// The sun light lit_fog.wgsl `lf_sun_scatter` puts in front of a sky pixel over its 300 m, per unit
/// of the sun's radiance (sun in the open, no cloud): the clear air's own haze (kept with the
/// switch), the strips (rays, coastal glow with its horizon band, street dust: left out with it) and
/// the street haze's (only with it). The play look: cinematic, photoreal, cloud sculpt.
fn froxel_sun(marine: bool, angle_deg: f64, sun_alt_deg: f64, ray_y: f64) -> [f64; 5] {
    let cs = angle_deg.to_radians().cos();
    let sun_y = sun_alt_deg.to_radians().sin();
    let low_haze = smooth(25.0, 8.0, sun_alt_deg);
    let low = smooth(28.0, 6.0, sun_alt_deg);
    let gain = 0.28 + (0.62 - 0.28) * low;
    let ph = (0.8 * hg(cs, 0.78) + 0.2 * hg(cs, -0.25)).min(2.8);
    let clear_day = !marine;
    let weather = if marine { MARINE } else { CLEAR };
    let street = street_haze_ext_per_km(weather.lamp_haze, 0.0) * 1e-3 * (1.0 + 0.4 * low_haze);
    let bank = if marine { MARINE.marine * 0.14 * 0.875 } else { 0.0 };
    let sigma = aerosol_ext_per_km(weather.haze) * 1e-3 * (1.0 + 0.4 * low_haze) + bank;
    let mut out = [0.0; 5];
    let (steps, mut tr) = (3000, 1.0);
    for i in 0..steps {
        let vd = 300.0 * (i as f64 + 0.5) / steps as f64;
        let ds = 300.0 / steps as f64;
        let near_clean = if clear_day { smooth(32.0, 120.0, vd) * 0.22 } else { 1.0 };
        let base = ph * gain * sigma * near_clean;
        let mut rays = 0.0;
        let mut glow = 0.0;
        if cs > 0.0 {
            let fwd = if clear_day { smooth(0.62, 0.94, cs) } else { smooth(0.45, 0.88, cs) };
            let dist = smooth(24.0, 58.0, vd) * (1.0 - smooth(38.0, 68.0, vd));
            let sig_ray = (0.00009 + 0.00019 * low) * dist * if clear_day { 0.4 } else { 1.0 };
            rays = hg(cs, 0.82).min(2.6) * fwd * sig_ray;
            let mie = if clear_day {
                (cs.powf(14.0) * 0.14 + hg(cs, 0.90).min(1.8) * 0.06) * smooth(0.82, 0.97, cs)
            } else {
                (cs.powf(4.5) * 0.28 + hg(cs, 0.84).min(2.2) * 0.13) * smooth(0.0, 0.24, cs)
            };
            let horizon = if clear_day {
                (-ray_y.max(0.0) * 10.0).exp() * (0.2 + 0.8 * low) * cs.powf(12.0) * 0.06 * smooth(0.82, 0.97, cs)
            } else {
                (-ray_y.max(0.0) * 6.5).exp() * (0.28 + 0.72 * low) * cs.powf(2.2) * 0.18 * smooth(0.0, 0.24, cs)
            };
            let sig_mie = (0.00008 + 0.00014 * low) * smooth(45.0, 140.0, vd) * if clear_day { 0.12 } else { 1.0 };
            let colour = luma([1.05 + 0.19 * low, 0.99 - 0.05 * low, 0.90 - 0.30 * low]);
            glow = (mie + horizon) * sig_mie * colour;
        }
        let mut dust = 0.0;
        if cs > 0.12 {
            let w = smooth(0.03, 0.09, sun_y) * (1.0 - smooth(0.24, 0.34, sun_y)) * (1.0 - smooth(0.06, 0.22, ray_y));
            let height = (-(2.0 + ray_y * vd).max(0.0) / 42.0).exp();
            let far = smooth(8.0, 28.0, vd) * (1.0 - smooth(140.0, 260.0, vd));
            let phase = (0.68 * hg(cs, 0.78) + 0.32 * hg(cs, 0.32)).min(2.2) * smooth(0.12, 0.65, cs);
            dust = phase * 0.00026 * w * height * far * luma([1.18, 0.96, 0.68]);
        }
        for (sum, v) in out.iter_mut().zip([base, rays, glow, dust, ph * street]) {
            *sum += tr * v * ds;
        }
        tr *= (-sigma * ds).exp();
    }
    out
}

/// The dimmer day sky with the haze on, away from the sun, is not the strips: at 90 degrees and more
/// they add nothing. It is `rs_lhz_sky` counting the froxels' light toward what the haze hides, so
/// the clear air's own sun light, laid over a sky that already holds that air, is no longer added on
/// top: on less off = max(-old, haze - sky x (1 - keep)).
#[test]
fn the_day_sky_loses_the_air_that_was_counted_twice() {
    println!("weather  angle  kept-air  rays      glow      dust      street-haze   (per unit sun radiance)");
    for marine in [false, true] {
        for angle in [30.0, 60.0, 90.0, 120.0, 180.0] {
            let [base, rays, glow, dust, haze] = froxel_sun(marine, angle, 12.0, 0.087);
            println!("{:8} {angle:5.0}  {base:.6}  {rays:.6}  {glow:.6}  {dust:.6}  {haze:.6}", if marine { "marine" } else { "clear" });
            let strips = rays + glow + dust;
            if angle >= 90.0 {
                // (cos 90 is 6e-17 here, not 0)
                assert!(strips < 1e-20, "{angle}: {strips}");
            }
            assert!(base > 0.0);
            // a sky bright enough that the street haze hides more than it lights
            let (sky, keep) = (haze / (1.0 - 0.95) * 4.0, 0.95);
            let old = base + strips;
            let off = sky + old;
            let lit = base + haze;
            let on = sky * keep + luma(lhz_sky([sky; 3], [lit; 3], keep, 1.0));
            assert!((on - off - (-old).max(haze - sky * (1.0 - keep))).abs() < 1e-12);
            assert!((on - sky).abs() < 1e-12 && on < off, "the sky as the volume drew it");
        }
    }
}

/// Night, dusk and day: the far city hides by the same extinction at every sun height, a lamp on it
/// with it (Allard), and as the sun goes down the pixel changes by small steps from the day's sky to
/// the night's air with the froxels' lamps in it.
#[test]
fn the_mist_stays_through_dusk() {
    let marine = &Air::all()[2];
    let keep = (-marine.street * 300.0).exp();
    let dists = [500.0, 1500.0, 2400.0, 5000.0];
    for d in dists {
        let got = marine.contrast(d)[2];
        let want = marine.want(d);
        println!("marine {d:6.0} m  contrast {got:.4}  Koschmieder {want:.4}  (every sun height)");
        assert!(got <= want * 1.1, "{d}: {got} {want}");
        // (at 500 m the sky volume's bank and the froxels' haze lie on the same air: less than the range)
        assert!(d < 1000.0 || (got / want - 1.0).abs() < 0.1, "{d}: {got} {want}");
    }
    // the day's volume bright, the night's dim, the lamps' froxel light the other way round
    let (raw, night, own) = ([0.6, 0.65, 0.75], [0.012, 0.011, 0.016], [0.004, 0.003, 0.002]);
    for hill in [[0.001; 3], [0.5, 0.4, 0.3]] {
        for d in dists {
            let k = keep_past(marine.street, 2.0, 0.0, d, marine.volume(d), marine.clear * d);
            let pixel = |sun_y: f64| {
                let day = smooth(-0.07, 0.0, sun_y);
                let air: [f64; 3] = std::array::from_fn(|i| night[i] + (raw[i] - night[i]) * day);
                let sum = lhz_sky(air, own, keep, day);
                std::array::from_fn::<f64, 3, _>(|i| {
                    let (meet, lit) = (air[i] * keep + sum[i], hill[i] * keep + own[i]);
                    meet + (lit - meet) * k
                })
            };
            // by night the far end is the air and the lamps, by day the sky's brightness
            let far = keep_past(marine.street, 2.0, 0.0, 1e5, marine.volume(1e5), marine.clear * 1e5);
            assert!(far < 1e-20);
            let mut last = luma(pixel(-0.3));
            for i in 0..=400 {
                let sun_y = -0.3 + 0.6 * i as f64 / 400.0;
                let now = luma(pixel(sun_y));
                assert!((now - last).abs() < 0.05 * luma(raw), "{d} {sun_y}: {last} {now}");
                assert!(now >= last - 1e-12 || luma(hill) * keep > luma(night), "{d} {sun_y}");
                last = now;
            }
            assert!(pixel(-0.3) == pixel(-0.07) && pixel(0.0) == pixel(0.3));
        }
    }
}
