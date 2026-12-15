//! The beaches' breaking surf as the water draws it, on the CPU, for what
//! floats in it (eo-player's swimmer, `--swim-surge`): the analytic surf of
//! water_surf.wgsl (`surf_at`: the JS game's 1:55 surf model with its sets,
//! sections, wobble, crest lobes and McCowan breaking) at a point and a water
//! clock, through the water's own hand-off (water.wgsl `w_surf`: the beach
//! profiles' compressed offshore distance and the surf zone's seaward edge;
//! `w_shore_frame`: the along-shore coordinate), and the push of a broken
//! wave's bore on a body at the surface.
//!
//! This is the surf drawn at Ocean Beach and the bay's beaches: the measured
//! bed's surf (`surf_at_bathy`, eo-water `bathymetry`) covers the Golden Gate
//! from Baker Beach east, not Ocean Beach, and the surf strip (`surf_strip`,
//! eo-render surf.rs) is not drawn (`surf::enabled` is never set), so the
//! analytic surf is the one the player sees there.
//!
//! The numbers are the shader's. What cannot be the same: the shader's f32
//! arithmetic and its GPU `sin` in the per-wave hash (`sf_hash1`, a +-10 %
//! share of a wave's height) differ from the CPU's, so a wave's height may
//! differ by up to a tenth; its timing (the phase) is the same to f32
//! rounding.
//!
//! The push: behind a bore of height H running into water of depth d the
//! water moves shoreward at u = c H / (d + H), c = sqrt(g (d + H)(2d + H) / 2d)
//! the bore's speed (mass and momentum across a moving hydraulic jump:
//! Stoker 1957, "Water Waves", chapter 10; Chanson 2004, "The Hydraulics of
//! Open Channel Flow", 2nd ed., section 17.2). A body at the surface rides the
//! roller's water as the bore passes and is left behind it: the push rises
//! over the face's last `PUSH_RISE` of a period and decays over `ROLLER_S`
//! after the crest (INFERRED: the roller's passage, about one to two
//! seconds; the drawn foam keeps 4.5 s). The return flow runs near the bed
//! (undertow), not at the surface: no backwash push (INFERRED).

const TAU: f64 = std::f64::consts::TAU;
const G: f64 = 9.81;
const TOE: f64 = 0.12;
const SLOPE: f64 = 1.0 / 55.0;
const MAX_DEPTH: f64 = 12.0;
/// The surf's period (s; water_surf.wgsl `SF_PERIOD`).
pub const PERIOD_S: f64 = 11.0;
const AMPLITUDE: f64 = 0.55;
const VARIATION: f64 = 0.2;
const GAMMA: f64 = 0.78;
const BREAK_SPAN: f64 = 0.13;
const CURL: f64 = 1.0;
const RIP_DEPTH: f64 = 0.2;
const RIP_EDGE: f64 = -1.0;
const TROUGH_BLEND_FROM: f64 = 0.25;
/// The surf zone's open-Pacific amplitude (water_surf.wgsl `sf_amp_scale`: 1.9 x the JS's).
pub const PACIFIC_AMP: f64 = 1.9;
/// The push's rise over the face before the crest (a share of a period) and its decay after it (s). INFERRED.
pub const PUSH_RISE: f64 = 0.04;
pub const ROLLER_S: f64 = 1.5;

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn hash1(x: f64) -> f64 {
    // f32 as the shader's (its GPU sin differs at these arguments: see the module notes)
    let v = ((x as f32 * 127.1 + 311.7).sin() * 43758.547) as f64;
    v - v.floor()
}

/// Sand bar with rip channels: (bar, rip) (`sf_bar`).
fn bar(along: f64) -> (f64, f64) {
    let w = (along * 0.021 + 1.9).sin() * 1.4 + (along * 0.009 + 0.3).sin() * 0.9;
    let r = (along * 0.059 + w).sin();
    let width = (along * 0.017 + 4.1).sin() * 0.08 + 0.8;
    let rip = smooth(width + RIP_EDGE, 0.985, r);
    let b = ((along * 0.031 + 7.3).sin() * 0.6 + (along * 0.083 + 1.1).sin() * 0.4) * 0.14 + 0.9;
    (b * (1.0 - rip * RIP_DEPTH), rip)
}

fn wobble(along: f64) -> f64 {
    (along * 0.029 + 0.7).sin() * 0.07 + (along * 0.083 + 2.1).sin() * 0.035 + (along * 0.19 + 0.4).sin() * 0.022 + (along * 0.37 + 2.6).sin() * 0.011 + bar(along).1 * 0.045
}

fn wave_amp(m: f64, along: f64) -> f64 {
    let wave_set = (m * (std::f64::consts::PI / 7.0)).sin().abs() * 0.6 + 0.55;
    let rnd = (hash1(m) - 0.5) * 2.0;
    let warp = (along * 0.016 + m * 0.9).sin() * 1.6;
    let a1 = (along * 0.062 + m * 1.7 + warp).sin();
    let a2 = (along * 0.13 + m * 4.1 + 1.3 - warp * 0.7).sin();
    let a3 = (along * 0.29 + m * 2.3 + warp * 0.5).sin() * 0.6 + (along * 0.47 + m * 5.9 + 0.8).sin() * 0.4;
    let along_v = a1 * 0.6 + a2 * 0.4 + a3 * 0.28;
    (AMPLITUDE * wave_set * (1.0 + rnd * VARIATION * 0.5 + along_v * VARIATION * 0.7) * bar(along).0).max(0.02)
}

fn crest_lobes(along: f64, m: f64) -> f64 {
    let w = (along * 0.043 + m * 1.9).sin() * 1.3;
    0.045 * (along * 0.17 + m * 2.71 + w).sin() + 0.03 * (along * 0.071 + m * 4.3 - w * 0.6).sin() + 0.02 * (along * 0.29 + m * 5.3 + w * 0.4).sin()
}

/// One wave's breaking state (`sf_break`).
#[derive(Clone, Copy, Debug)]
struct Break {
    b: f64,
    ash: f64,
    p: f64,
    mean_p: f64,
    crest_peak: f64,
    w_bore: f64,
    hb: f64,
    yc_b: f64,
    yt_b: f64,
}

fn breaking(a: f64, d: f64) -> Break {
    let db = (a * 3.556 / GAMMA).powf(0.8);
    let b = (db - d) / (db * BREAK_SPAN);
    let shoal = (10.0 / d.clamp(0.35, 10.0)).powf(0.25);
    let ash = a * shoal;
    let p = mix(1.0, 3.0, smooth(-2.5, 0.0, b));
    let mean_p = 1.0 / ((p + 0.25) * std::f64::consts::PI).sqrt();
    let crest_peak = smooth(-1.0, 0.3, b) * 0.22 + 1.0;
    let yc = ash * 2.0 * (1.0 - mean_p) * crest_peak;
    let yt = ash * -2.0 * mean_p * crest_peak;
    let h = yc - yt;
    let w_bore = smooth(0.85, 1.35, b);
    let hb = (h * 0.6).min(d.max(0.0) * 0.75) * (smooth(0.0, 0.3, d) * 0.7 + 0.3);
    Break { b, ash, p, mean_p, crest_peak, w_bore, hb, yc_b: mix(yc, yt * 0.6 + hb, w_bore), yt_b: mix(yt, yt * 0.6, w_bore) }
}

/// The surface's height at local phase `u` (`sf_profile`'s y).
fn profile_y(u: f64, bk: &Break) -> f64 {
    let skew = smooth(-3.0, 0.0, bk.b) * 0.55;
    let phi = u - skew * (1.0 - (u * TAU).cos()) / TAU;
    let c = (((phi * TAU).cos() + 1.0) * 0.5).max(0.0);
    let y_pre = bk.ash * 2.0 * (c.powf(bk.p) - bk.mean_p) * bk.crest_peak;
    let uf = 0.09;
    let in_face = u > -uf;
    let th = (-u / uf).clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2;
    let fy = mix(1.0 - th.sin(), th.cos(), bk.w_bore);
    let y_front = if in_face { bk.yt_b + (bk.yc_b - bk.yt_b) * fy } else { bk.yt_b };
    let cb = (((u * TAU * 0.85).cos() + 1.0) * 0.5).max(0.0).powf(bk.p);
    let y_back = bk.yt_b + (bk.yc_b - bk.yt_b) * mix(cb, (u * -7.0).exp(), bk.w_bore);
    let w_c = smooth(-0.35, 0.25, bk.b) * CURL;
    mix(y_pre, if u < 0.0 { y_front } else { y_back }, w_c)
}

/// The 1:55 model's depth at offshore distance `s` (m).
pub fn model_depth(s: f64) -> f64 {
    (s.max(0.0) * SLOPE + TOE).min(MAX_DEPTH)
}

fn travel_time(s: f64) -> f64 {
    let s_knee = (MAX_DEPTH - TOE) / SLOPE;
    let inner = s.max(0.0).min(s_knee);
    let t_linear = ((inner * SLOPE + TOE).sqrt() - TOE.sqrt()) * (2.0 / (SLOPE * G.sqrt()));
    t_linear + (s - s_knee).max(0.0) / (G * MAX_DEPTH).sqrt()
}

/// The surf at a point now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfPoint {
    /// The surface over the still sea (m), with the surf's weight.
    pub height: f64,
    /// How far this wave has broken into a bore (0..1), with the weight.
    pub bored: f64,
    /// The wave's local phase (-0.5..0.5; 0 the crest passing, negative its face coming).
    pub u: f64,
    /// Incident amplitude before shoaling, for the playable bed.
    pub incident_m: f64,
    /// The model's depth here (m).
    pub depth: f64,
    /// The bore's height (m).
    pub bore_m: f64,
    /// The surf's weight here (0..1).
    pub weight: f64,
}

/// `surf_at(time, offshore, along, weight, amp)` (water_surf.wgsl), the strip's hand-over off.
pub fn surf_at(time: f64, offshore: f64, along: f64, weight: f64, amp: f64) -> SurfPoint {
    let w = weight * smooth(-1.0, 2.0, offshore) * smooth(420.0, 220.0, offshore);
    let d = model_depth(offshore);
    if w <= 0.0 {
        return SurfPoint { depth: d, ..Default::default() };
    }
    let sections = 0.22 * (along * 0.011 + 0.4).sin() + 0.14 * (along * 0.037 + 1.3).sin() + 0.08 * (along * 0.083 + 2.2).sin();
    let phase0 = travel_time(offshore) / PERIOD_S + time / PERIOD_S + wobble(along) + sections;
    let m0 = (phase0 + 0.5).floor();
    let u0 = phase0 - m0;
    let lob_own = crest_lobes(along, m0);
    let lob = mix(lob_own, 0.5 * (lob_own + crest_lobes(along, m0 + if u0 > 0.0 { 1.0 } else { -1.0 })), smooth(0.3, 0.5, u0.abs()));
    let phase = phase0 + lob * smooth(0.0, 40.0, offshore);
    let m = (phase + 0.5).floor();
    let u = phase - m;
    let a_own = wave_amp(m, along) * amp;
    let a_other = wave_amp(m + if u > 0.0 { 1.0 } else { -1.0 }, along) * amp;
    let a = mix(a_own, (a_own + a_other) * 0.5, smooth(TROUGH_BLEND_FROM, 0.5, u.abs()));
    let bk = breaking(a, d);
    SurfPoint {
        incident_m: a,
        height: profile_y(u, &bk).max(-0.7 * d) * w,
        bored: smooth(0.9, 1.3, bk.b) * w,
        u,
        depth: d,
        bore_m: bk.hb,
        weight: w,
    }
}

/// The water's speed behind a bore of height `h` running into depth `d` (m/s).
pub fn bore_water_speed(d: f64, h: f64) -> f64 {
    let d = d.max(0.05);
    let h = h.max(0.0);
    let c = (G * (d + h) * (2.0 * d + h) / (2.0 * d)).sqrt();
    c * h / (d + h)
}

/// The shoreward speed (m/s) the surf gives a body at the surface at `p`.
pub fn push(p: &SurfPoint) -> f64 {
    if p.bored <= 0.0 {
        return 0.0;
    }
    let pulse = if p.u < 0.0 { smooth(-PUSH_RISE, 0.0, p.u) } else { (-p.u * PERIOD_S / ROLLER_S).exp() };
    p.bored * bore_water_speed(p.depth, p.bore_m) * pulse
}

/// Keep the phase and height of the drawn wave. For momentum exchange
/// evaluate breaking on the actual column under the body. The analytic
/// beach profile can be several metres deeper than that bed.
pub fn push_over_bed(p: &SurfPoint, depth: f64) -> f64 {
    if p.incident_m <= 0.0 || depth <= 0.0 || p.weight <= 0.0 {
        return 0.0;
    }
    let b = breaking(p.incident_m, depth);
    push(&SurfPoint {
        depth,
        bored: smooth(0.9, 1.3, b.b) * p.weight,
        bore_m: b.hb,
        ..*p
    })
}

/// (beach profiles) The surf model's compression of the offshore distance at a
/// point (water.wgsl `w_surf_k`): the beach's measured slope over the drawn
/// 1:55, as the water's exposure texture holds it in A (eo-render water.rs:
/// per exposure cell, the ratio / 10 as a byte; sampled bilinearly between
/// the cells' centres, clamped at the edges), at least 0.1.
pub fn profile_k(slopes: &[crate::beaches::BeachSlope], x: f64, z: f64) -> f64 {
    let fallback = crate::field::BEACH_FORESHORE_SLOPE;
    let (origin, cell, w, h) = match crate::exposure::installed() {
        Some(e) => (e.origin, e.cell_m, e.width, e.height),
        None => {
            let d = crate::exposure::DOMAIN;
            let c = crate::exposure::CELL_M;
            ([d[0], d[1]], c, ((d[2] - d[0]) / c).round() as usize, ((d[3] - d[1]) / c).round() as usize)
        }
    };
    let a = |i: usize, j: usize| {
        let (cx, cz) = (origin[0] + (i as f64 + 0.5) * cell, origin[1] + (j as f64 + 0.5) * cell);
        let k = crate::beaches::slope_at(slopes, cx, cz, fallback) / fallback;
        ((k / 10.0).clamp(0.0, 1.0) * 255.0).round() / 255.0
    };
    let fx = ((x - origin[0]) / cell - 0.5).clamp(0.0, (w - 1) as f64);
    let fz = ((z - origin[1]) / cell - 0.5).clamp(0.0, (h - 1) as f64);
    let (i0, j0) = (fx.floor() as usize, fz.floor() as usize);
    let (i1, j1) = ((i0 + 1).min(w - 1), (j0 + 1).min(h - 1));
    let (tx, tz) = (fx - i0 as f64, fz - j0 as f64);
    let top = a(i0, j0) * (1.0 - tx) + a(i1, j0) * tx;
    let bottom = a(i0, j1) * (1.0 - tx) + a(i1, j1) * tx;
    ((top * (1.0 - tz) + bottom * tz) * 10.0).max(0.1)
}

/// The water's surf at a world point (water.wgsl `w_surf` with `w_shore_frame`
/// and `sf_amp_scale`, without the measured bed's surf): the surf and the
/// shoreward direction (x east, z south), None where the water draws none.
/// `storm`: the weather's share of a storm (water.wgsl `w_storm`); `bay_swell`:
/// the bay's surf amplitude (eo-render water.rs `BAY_SWELL`).
pub fn at(field: &crate::field::ShoreField, x: f64, z: f64, time: f64, storm: f64, bay_swell: f64) -> Option<(SurfPoint, [f64; 2])> {
    // where the measured bed's field is drawn (EO_SURVEY_ROOT, `--no-bathymetry` off: the Gate
    // from Baker Beach east), the water draws its own surf (surf_at_bathy), which this twin is not
    if crate::switches::is_on(crate::switches::BATHYMETRY)
        && crate::switches::is_on(crate::switches::SURF_BREAK)
        && let Some(f) = crate::extra::installed().filter(|f| f.width > 0 && f.height > 0)
    {
        let fr = f.frame();
        let (u, v) = ((x - fr[0]) * fr[2], (z - fr[1]) * fr[3]);
        if u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0 {
            return None;
        }
    }
    let signed = field.signed_at(x, z);
    let beach = field.beach_at(x, z);
    if !(beach > 0.01 && signed > -2.0 && signed < 420.0) {
        return None;
    }
    // the shore frame: down the field's gradient, along the axis it mostly runs across (one texel either side)
    let e = field.size[0] / (field.width.max(2) - 1) as f64;
    let gx = field.signed_at(x + e, z) - field.signed_at(x - e, z);
    let gz = field.signed_at(x, z + e) - field.signed_at(x, z - e);
    let (sx, sz) = (-gx + 1e-5, -gz);
    let l = sx.hypot(sz).max(1e-12);
    let shoreward = [sx / l, sz / l];
    let along = if shoreward[0].abs() > shoreward[1].abs() { z } else { x };
    let expo = crate::exposure::installed().filter(|_| crate::switches::is_on(crate::switches::EXPOSURE)).map(|ex| ex.at(x, z));
    let ocean = crate::surf_strip::ocean_share(x);
    let ocean = match expo {
        Some(e) if crate::switches::is_on(crate::switches::BAKER_SURF) => ocean.max(e[0]),
        _ => ocean,
    };
    let amp = mix(bay_swell, PACIFIC_AMP, ocean) * (1.0 + 0.8 * storm);
    let p = match crate::beaches::installed().filter(|_| crate::switches::is_on(crate::switches::BEACH_PROFILES)) {
        Some(slopes) => {
            let off = signed * profile_k(slopes, x, z);
            let a_top = AMPLITUDE * 1.15 * amp;
            let db = (a_top * 3.556 / GAMMA).powf(0.8);
            let zone = smooth(2.5 * db, 1.5 * db, model_depth(off));
            surf_at(time, off, along, beach * zone, amp)
        }
        None => surf_at(time, signed, along, beach, amp),
    };
    Some((p, shoreward))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_travel_time_is_shallow_water_over_the_slope() {
        assert_eq!(travel_time(0.0), 0.0);
        // d(time)/ds = 1 / sqrt(g d) at every s
        for s in [10.0, 100.0, 300.0, 700.0] {
            let rate = (travel_time(s + 0.01) - travel_time(s - 0.01)) / 0.02;
            assert!((rate - 1.0 / (G * model_depth(s)).sqrt()).abs() < 1e-3, "{s}: {rate}");
        }
    }

    #[test]
    fn a_wave_breaks_into_a_bore_shoreward_of_its_break_depth() {
        let deep = breaking(1.0, 8.0);
        let shallow = breaking(1.0, 1.5);
        assert!(deep.w_bore == 0.0 && shallow.w_bore > 0.99, "{deep:?} {shallow:?}");
        assert!(shallow.hb > 0.5 && shallow.hb <= 0.75 * 1.5 + 1e-9);
    }

    #[test]
    fn the_bore_carries_the_water_at_its_mass_balance() {
        assert_eq!(bore_water_speed(2.0, 0.0), 0.0);
        // a 1 m bore on 2 m: c = sqrt(9.81 * 3 * 5 / 4) = 6.07 m/s, u = c / 3
        let u = bore_water_speed(2.0, 1.0);
        assert!((u - (9.81f64 * 3.0 * 5.0 / 4.0).sqrt() / 3.0).abs() < 1e-12, "{u}");
        // in the shallow-bore limit u = sqrt(g d) h / d
        let small = bore_water_speed(2.0, 0.01);
        assert!((small - (9.81f64 * 2.0).sqrt() * 0.005).abs() < 2e-4, "{small}");
    }

    #[test]
    fn the_push_comes_with_the_bore_and_fades_behind_it() {
        // a broken wave's points through one period, 1 m of water: it pushes after the crest and not before its face
        let at = |u: f64| push(&SurfPoint { incident_m: 0.0, height: 0.0, bored: 1.0, u, depth: 1.0, bore_m: 0.6, weight: 1.0 });
        assert_eq!(at(-0.3), 0.0);
        let peak = at(0.0);
        assert!((peak - bore_water_speed(1.0, 0.6)).abs() < 1e-12 && peak > 1.0, "{peak}");
        assert!(at(0.2) < 0.25 * peak && at(0.2) > 0.0);
        // unbroken water does not push
        assert_eq!(push(&SurfPoint { bored: 0.0, u: 0.0, depth: 1.0, bore_m: 0.6, ..Default::default() }), 0.0);
    }

    #[test]
    fn the_same_crest_breaks_over_a_shoal_but_not_in_a_deep_channel() {
        let mut peak = 0.0_f64;
        for i in 0..600 {
            let point = surf_at(i as f64 * 0.1, 190.0, 0.0, 1.0, 1.9);
            assert_eq!(push_over_bed(&point, 30.0), 0.0);
            peak = peak.max(push_over_bed(&point, 1.3));
        }
        assert!(peak > 0.1, "peak push {peak} m/s");
    }

    #[test]
    fn the_surf_moves_shoreward_with_the_clock() {
        // a wave's phase half a second later lies nearer the beach by the distance the wave runs in it
        let along = 1000.0;
        for s in [120.0, 200.0, 300.0] {
            let ds = 0.5 * (G * model_depth(s)).sqrt();
            let (a, b) = (surf_at(100.0, s, along, 1.0, PACIFIC_AMP).u, surf_at(100.5, s - ds, along, 1.0, PACIFIC_AMP).u);
            let d = (a - b).rem_euclid(1.0);
            assert!(d.min(1.0 - d) < 0.01, "{s}: {a} vs {b}");
        }
        // the Pacific's breaking waves lift the surface by metres
        let peak = (0..1100).map(|i| surf_at(i as f64 * 0.01, 150.0, along, 1.0, PACIFIC_AMP).height).fold(f64::MIN, f64::max);
        assert!(peak > 0.5, "{peak}");
    }
}
