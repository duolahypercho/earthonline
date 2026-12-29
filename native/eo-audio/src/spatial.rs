//! 3D placement as pure functions: distance attenuation, equal-power panning
//! relative to the listener, Doppler, and the air/rear high cut. World axes are
//! the game's: x east, y up, z south, metres.

/// Speed of sound in air at 20 C, m/s.
pub const SPEED_OF_SOUND: f32 = 343.0;
/// Doppler ratios are held inside this range (a car at 100 m/s still sounds like a car).
pub const DOPPLER_MIN: f32 = 0.5;
pub const DOPPLER_MAX: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Listener {
    pub pos: [f32; 3],
    /// Unit view direction.
    pub forward: [f32; 3],
    /// Unit up (the world's +y unless the camera rolls).
    pub up: [f32; 3],
    /// m/s, for Doppler.
    pub vel: [f32; 3],
}

impl Default for Listener {
    fn default() -> Self {
        Self { pos: [0.0; 3], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] }
    }
}

/// How a 3D source fades with distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Falloff {
    /// Full level inside this distance, m.
    pub ref_m: f32,
    /// Silent beyond this distance (a fade over its last 20 %), m.
    pub max_m: f32,
    /// 1 = inverse distance (-6 dB per doubling); 0.5 = a line source such as a road (-3 dB).
    pub rolloff: f32,
}

impl Falloff {
    pub const fn new(ref_m: f32, max_m: f32, rolloff: f32) -> Self {
        Self { ref_m, max_m, rolloff }
    }
}

#[inline]
pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = len(a);
    if l > 1e-9 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 0.0, 0.0] }
}

/// Distance gain: `(ref / max(d, ref))^rolloff`, faded to zero over the last
/// 20 % before `max_m`.
pub fn attenuation(d: f32, f: &Falloff) -> f32 {
    let r = f.ref_m.max(0.01);
    let g = (r / d.max(r)).powf(f.rolloff);
    let fade_start = f.max_m * 0.8;
    if d >= f.max_m {
        0.0
    } else if d > fade_start {
        let t = (d - fade_start) / (f.max_m - fade_start);
        g * (1.0 - t * t * (3.0 - 2.0 * t))
    } else {
        g
    }
}

/// Equal-power pan law: `x` in -1 (left) .. +1 (right) to (left, right) gains;
/// both 0.7071 (-3 dB) at the centre.
pub fn pan_gains(x: f32) -> (f32, f32) {
    let t = (x.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
    (t.cos(), t.sin())
}

/// Where a source sits for the listener: (distance m, lateral -1..1, frontal -1..1).
/// Inside `near_m` the image widens to the centre (a source on the listener has no side).
pub fn locate(l: &Listener, pos: [f32; 3], near_m: f32) -> (f32, f32, f32) {
    let v = sub(pos, l.pos);
    let d = len(v);
    if d < 1e-4 {
        return (0.0, 0.0, 1.0);
    }
    let dir = [v[0] / d, v[1] / d, v[2] / d];
    let right = normalize(cross(l.forward, l.up));
    let mut x = dot(dir, right);
    let z = dot(dir, l.forward);
    if d < near_m {
        x *= d / near_m;
    }
    (d, x, z)
}

/// Doppler ratio heard by the listener: `(c + v_l) / (c - v_s)`, with v_l the
/// listener's speed toward the source and v_s the source's speed toward the
/// listener; `factor` scales the shift (1 = physical).
pub fn doppler(l: &Listener, src_pos: [f32; 3], src_vel: [f32; 3], factor: f32) -> f32 {
    let v = sub(l.pos, src_pos);
    let d = len(v);
    if d < 1e-3 || factor <= 0.0 {
        return 1.0;
    }
    let u = [v[0] / d, v[1] / d, v[2] / d]; // source -> listener
    let c = SPEED_OF_SOUND;
    let vs = (dot(src_vel, u) * factor).clamp(-0.9 * c, 0.9 * c);
    let vl = (-dot(l.vel, u) * factor).clamp(-0.9 * c, 0.9 * c);
    ((c + vl) / (c - vs)).clamp(DOPPLER_MIN, DOPPLER_MAX)
}

/// The high cut a distant or rear source gets, Hz: the air and the ground take
/// the top off far sounds; the head shadows a source behind.
pub fn air_cutoff_hz(d: f32, frontal: f32) -> f32 {
    let air = (22_000.0 / (1.0 + d / 40.0)).clamp(1_500.0, 20_000.0);
    let rear = if frontal < 0.0 { 1.0 - 0.45 * (-frontal) } else { 1.0 };
    air * rear
}

/// One-pole low-pass coefficient for a cutoff at a sample rate (`y += a (x - y)`).
pub fn one_pole_coeff(cutoff_hz: f32, rate: f32) -> f32 {
    let c = cutoff_hz.clamp(10.0, rate * 0.49);
    1.0 - (-2.0 * std::f32::consts::PI * c / rate).exp()
}

/// Convert an Earth Online world heading yaw (radians, `atan2(dx, dz)`) to a
/// horizontal unit forward vector (`x` east, `y` up, `z` south).
#[inline]
pub fn speaker_forward_from_yaw(yaw: f32) -> [f32; 3] {
    [yaw.sin(), 0.0, yaw.cos()]
}

/// Street-scale inverse-distance falloff for spatialized NPC speech:
/// full clarity inside 1.5 m, -6 dB per doubling out to 20.8 m, smooth fade to silence at 26 m.
pub const fn voice_falloff() -> Falloff {
    Falloff::new(1.5, 26.0, 1.0)
}

/// Human voice head-orientation directional cone response: returns `(gain_scale, lowpass_hz)`.
///
/// Talking directly toward the listener keeps full level (`1.0`) and crisp consonant clarity
/// (`16 kHz`); turning 90 degrees off-axis gently warms highs (`~5.4 kHz`, `-2.4 dB`);
/// facing directly away from the listener muffles highs (`~1.75 kHz`, `-7.5 dB`) like real
/// body-shadowed speech on a sidewalk.
pub fn head_cone_response(speaker_pos: [f32; 3], speaker_forward: [f32; 3], listener_pos: [f32; 3]) -> (f32, f32) {
    let to_listener = sub(listener_pos, speaker_pos);
    let d = len(to_listener);
    if d < 1e-4 {
        return (1.0, 16_000.0);
    }
    let dir = [to_listener[0] / d, to_listener[1] / d, to_listener[2] / d];
    let fwd = normalize(speaker_forward);
    if dot(fwd, fwd) < 1e-6 {
        return (1.0, 16_000.0);
    }
    let cos_theta = dot(fwd, dir).clamp(-1.0, 1.0);
    // Map cos_theta in [-1.0, 0.70] -> u in [0.0, 1.0] (front ~90° vocal mouth cone is fully open;
    // 90° side off-axis drops ~2.6 dB and rolls highs to ~5.8 kHz; 180° rear drops ~7.5 dB / 1.75 kHz).
    let raw = ((cos_theta + 1.0) / 1.70).clamp(0.0, 1.0);
    let smooth = raw * raw * (3.0 - 2.0 * raw);
    let u = smooth.powf(1.25);
    let gain = 0.42 + 0.58 * u;
    // Exponential perceptual frequency sweep from 1.75 kHz (rear) to 16.0 kHz (front).
    let lp_hz = 1_750.0 * (16_000.0f32 / 1_750.0).powf(u);
    (gain, lp_hz)
}

/// Outdoor street-scale voice distance attenuation and air/boundary HF absorption:
/// returns `(distance_gain, air_lowpass_hz)`.
///
/// Follows inverse-distance (`1.5 m .. 9 m`), then steepens gently beyond `9 m` to model
/// urban ground/clutter excess attenuation and stronger HF air rolloff (`~5.6 kHz` at 16 m,
/// `~2.4 kHz` near 24 m) so approaching and receding sidewalk speech clearly emerges from
/// down the block before blooming at 2 m.
pub fn voice_distance_response(distance_m: f32, frontal: f32) -> (f32, f32) {
    let f = voice_falloff();
    let base = attenuation(distance_m, &f);
    let far_excess = if distance_m > 9.0 {
        (9.0 / distance_m).powf(0.55)
    } else {
        1.0
    };
    let gain = base * far_excess;
    let d = distance_m.max(0.0);
    // Voice-band outdoor air & ground absorption: 18 kHz up close, ~5.6 kHz at 16 m, ~2.4 kHz at 24 m.
    let air = (18_000.0 / (1.0 + (d / 11.0).powf(1.85))).clamp(1_600.0, 18_000.0);
    let rear = if frontal < 0.0 { 1.0 - 0.48 * (-frontal) } else { 1.0 };
    (gain, (air * rear).clamp(1_100.0, 18_000.0))
}

/// Outdoor street-canyon early-reflection parameters for human voices:
/// returns `(delay_left_s, delay_right_s, tap_gain, tap_lowpass_hz)`.
///
/// Models a subtle stereo outdoor pavement/near-facade reflection pair:
/// - Left-biased pavement / near-storefront bounce around `14 ms` (`13.0–17.5 ms`)
/// - Right-biased opposite-facade bounce around `27 ms` (`24.5–33.5 ms`)
/// Both are gently low-passed near `3.5 kHz` (warm air/brick damping) at `-19 to -16 dB`
/// scaled by `street_density` (`0.0` open park .. `1.0` dense downtown facades) and distance
/// so close-range `2 m` voices sit naturally outdoors instead of sounding studio-dry.
pub fn street_canyon_reflection(distance_m: f32, street_density: f32) -> (f32, f32, f32, f32) {
    let density = street_density.clamp(0.0, 1.0);
    let dist_t = (distance_m / 26.0).clamp(0.0, 1.0);
    // ~14 ms left-biased pavement/near-building bounce & ~27 ms right-biased opposite facade.
    let delay_l_s = (15.4 - 2.1 * density + 1.6 * dist_t).clamp(13.0, 17.5) * 1e-3;
    let delay_r_s = (29.8 - 4.2 * density + 2.8 * dist_t).clamp(24.5, 33.5) * 1e-3;
    // Calibrated so urban sidewalks (density 0.55..1.0) land in -19 to -16 dB up close
    // and gently raise wet/dry ratio as the speaker moves down the block.
    let tap_gain = (0.068 + 0.088 * density) * (0.94 + 0.36 * dist_t);
    let tap_lp_hz = (3_580.0 - 900.0 * dist_t).clamp(2_500.0, 3_600.0);
    (delay_l_s, delay_r_s, tap_gain, tap_lp_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn inverse_distance_halves_per_doubling() {
        let f = Falloff::new(2.0, 1000.0, 1.0);
        assert_eq!(attenuation(0.5, &f), 1.0, "inside the reference distance: full level");
        assert!(near(attenuation(4.0, &f), 0.5, 1e-6));
        assert!(near(attenuation(8.0, &f), 0.25, 1e-6));
        // -6.02 dB per doubling.
        let db = 20.0 * (attenuation(16.0, &f) / attenuation(8.0, &f)).log10();
        assert!(near(db, -6.0206, 1e-3), "{db}");
    }

    #[test]
    fn line_source_loses_three_db_per_doubling() {
        let f = Falloff::new(1.0, 1000.0, 0.5);
        let db = 20.0 * (attenuation(20.0, &f) / attenuation(10.0, &f)).log10();
        assert!(near(db, -3.0103, 1e-3), "{db}");
    }

    #[test]
    fn silent_at_and_beyond_max_and_monotonic() {
        let f = Falloff::new(1.0, 100.0, 1.0);
        assert_eq!(attenuation(100.0, &f), 0.0);
        assert_eq!(attenuation(250.0, &f), 0.0);
        let mut last = f32::MAX;
        for i in 0..400 {
            let g = attenuation(i as f32 * 0.25, &f);
            assert!(g <= last + 1e-7, "not monotonic at {}", i as f32 * 0.25);
            last = g;
        }
        // Continuous where the fade starts.
        assert!(near(attenuation(79.999, &f), attenuation(80.001, &f), 1e-4));
    }

    #[test]
    fn equal_power_pan() {
        for i in 0..=20 {
            let x = -1.0 + i as f32 * 0.1;
            let (l, r) = pan_gains(x);
            assert!(near(l * l + r * r, 1.0, 1e-5), "power at {x}");
        }
        let (l, r) = pan_gains(0.0);
        assert!(near(l, r, 1e-6) && near(l, std::f32::consts::FRAC_1_SQRT_2, 1e-6));
        assert_eq!(pan_gains(-1.0).1.abs() < 1e-6, true);
        assert_eq!(pan_gains(1.0).0.abs() < 1e-6, true);
    }

    #[test]
    fn sides_follow_the_view() {
        // Looking north (-z): east (+x) is on the right.
        let l = Listener { forward: [0.0, 0.0, -1.0], ..Default::default() };
        let (d, x, z) = locate(&l, [10.0, 0.0, 0.0], 1.0);
        assert!(near(d, 10.0, 1e-5) && near(x, 1.0, 1e-5) && near(z, 0.0, 1e-5));
        let (_, x, _) = locate(&l, [-10.0, 0.0, 0.0], 1.0);
        assert!(near(x, -1.0, 1e-5));
        let (_, x, z) = locate(&l, [0.0, 0.0, -10.0], 1.0);
        assert!(near(x, 0.0, 1e-5) && near(z, 1.0, 1e-5), "ahead");
        // Turned to look east, the same east source is ahead.
        let l2 = Listener { forward: [1.0, 0.0, 0.0], ..Default::default() };
        let (_, x, z) = locate(&l2, [10.0, 0.0, 0.0], 1.0);
        assert!(near(x, 0.0, 1e-5) && near(z, 1.0, 1e-5));
        // Inside the near field the image narrows to the centre.
        let (_, x, _) = locate(&l, [0.25, 0.0, 0.0], 1.0);
        assert!(near(x, 0.25, 1e-5));
    }

    #[test]
    fn doppler_matches_the_formula() {
        let l = Listener::default();
        // A car 50 m east driving west (toward the listener) at 15 m/s.
        let up = doppler(&l, [50.0, 0.0, 0.0], [-15.0, 0.0, 0.0], 1.0);
        assert!(near(up, 343.0 / (343.0 - 15.0), 1e-5), "{up}");
        // Driving away.
        let down = doppler(&l, [50.0, 0.0, 0.0], [15.0, 0.0, 0.0], 1.0);
        assert!(near(down, 343.0 / (343.0 + 15.0), 1e-5), "{down}");
        // Passing broadside: no shift.
        let side = doppler(&l, [0.0, 0.0, 20.0], [15.0, 0.0, 0.0], 1.0);
        assert!(near(side, 1.0, 1e-6));
        // The listener moving toward a still source.
        let lm = Listener { vel: [10.0, 0.0, 0.0], ..Default::default() };
        let r = doppler(&lm, [50.0, 0.0, 0.0], [0.0; 3], 1.0);
        assert!(near(r, (343.0 + 10.0) / 343.0, 1e-5));
        // Clamped.
        assert_eq!(doppler(&l, [50.0, 0.0, 0.0], [-340.0, 0.0, 0.0], 1.0), DOPPLER_MAX);
    }

    #[test]
    fn far_and_rear_sources_are_duller() {
        assert!(air_cutoff_hz(200.0, 1.0) < air_cutoff_hz(20.0, 1.0));
        assert!(air_cutoff_hz(20.0, -1.0) < air_cutoff_hz(20.0, 1.0));
        assert!(air_cutoff_hz(5000.0, 1.0) >= 1_500.0 * 0.55 - 1e-3);
        let a = one_pole_coeff(1000.0, 48_000.0);
        assert!(a > 0.0 && a < 1.0);
    }

    #[test]
    fn head_cone_muffles_speaker_facing_away() {
        let speaker = [0.0, 1.6, 0.0];
        let listener = [0.0, 1.6, 4.0]; // listener is due south (+z) of speaker
        let (g_front, lp_front) = head_cone_response(speaker, speaker_forward_from_yaw(0.0), listener);
        let (g_side, lp_side) = head_cone_response(speaker, speaker_forward_from_yaw(std::f32::consts::FRAC_PI_2), listener);
        let (g_back, lp_back) = head_cone_response(speaker, speaker_forward_from_yaw(std::f32::consts::PI), listener);
        assert!(near(g_front, 1.0, 1e-5) && near(lp_front, 16_000.0, 1.0));
        assert!(g_side < g_front && g_back < g_side, "gains {g_front} > {g_side} > {g_back}");
        assert!(lp_side < lp_front && lp_back < lp_side, "cutoffs {lp_front} > {lp_side} > {lp_back}");
        assert!(lp_back <= 1_900.0 && g_back >= 0.35 && g_back <= 0.48);
        assert!(lp_side < 6_500.0 && g_side < 0.82, "clear side off-axis contrast: {g_side}, {lp_side}");
    }

    #[test]
    fn voice_distance_response_steepens_and_absorbs_highs_beyond_10m() {
        let (g2, lp2) = voice_distance_response(2.0, 1.0);
        let (g16, lp16) = voice_distance_response(16.0, 1.0);
        let (g26, _) = voice_distance_response(26.0, 1.0);
        let drop_db = 20.0 * (g16 / g2).log10();
        assert!(drop_db < -20.5, "16 m should sit noticeably deeper than pure 1/d: {drop_db:.1} dB");
        assert!(lp2 > 14_000.0 && lp16 < 7_000.0, "HF air absorption at 16 m: {lp2:.0} -> {lp16:.0} Hz");
        assert_eq!(g26, 0.0, "silent at 26 m cutoff");
    }

    #[test]
    fn street_canyon_reflection_stays_in_realistic_tap_window() {
        for density in [0.0f32, 0.5, 0.72, 1.0] {
            for dist in [1.5f32, 2.0, 6.0, 20.0] {
                let (dl, dr, g, lp) = street_canyon_reflection(dist, density);
                assert!((0.013..=0.018).contains(&dl), "left pavement delay {dl}");
                assert!((0.0245..=0.034).contains(&dr), "right facade delay {dr}");
                assert!(dr - dl >= 0.010, "well-separated L/R early taps: {dl} vs {dr}");
                assert!(g > 0.05 && g < 0.25, "subtle outdoor tap gain {g}");
                assert!((2_500.0..=3_650.0).contains(&lp), "warm damped reflection {lp}");
            }
        }
        // Close-range 2 m SF sidewalk calibration: ~14 ms L, ~27 ms R, ~3.5 kHz LP, -19..-16 dB.
        let (dl2, dr2, g2, lp2) = street_canyon_reflection(2.0, 0.72);
        assert!((dl2 - 0.014).abs() < 0.001, "expected ~14 ms L tap at 2 m: {dl2}");
        assert!((dr2 - 0.027).abs() < 0.001, "expected ~27 ms R tap at 2 m: {dr2}");
        assert!((lp2 - 3_500.0).abs() < 120.0, "expected ~3.5 kHz LP at 2 m: {lp2}");
        let db2 = 20.0 * g2.log10();
        assert!((-19.2..=-16.0).contains(&db2), "expected -19..-16 dB sidewalk tap: {db2:.2} dB");

        let (_, _, g_park, _) = street_canyon_reflection(5.0, 0.0);
        let (_, _, g_canyon, _) = street_canyon_reflection(5.0, 1.0);
        assert!(g_canyon > g_park * 2.0, "dense downtown street canyon reflects more than open park");
        let (_, _, g_far, _) = street_canyon_reflection(18.0, 0.72);
        assert!(g_far > g2, "wet/dry reflection proportion increases gently with distance");
    }
}
