//! (`--indoor-white`, off by default; `--no-indoor-white`) The camera's white in a room. The street's
//! white balance leaves a warm lamp nearly as it is (4 to 25 % corrected at night), which is right
//! for a lamp seen from a dark street. Somebody who stands in the lamps' own light has adapted to
//! it, and so has a photographer's camera: white cups look nearly white, oak looks like oak.
//!
//! How far: CIECAM02's degree of adaptation (CIE 159:2004, `degree`) for a room of 300 lx. The light
//! of a 3000 K lamp, blue 2.7 stops under red, is left 0.3 to 0.5 stops warm, so a warm lamp still
//! reads warm. The engine's records give a 3000 K lamp as [1, 0.76, 0.5], one stop, partly balanced
//! already, so the camera takes only the rest.
//!
//! Beside `--room-exposure` without `--white-balance` it does nothing: the room's measured balance
//! is applied in its fixed one's place (hyper_tonemap.wgsl), from a fifth to three fifths of the
//! cast, as far as this one goes.
//!
//! The balance itself is the camera's own (`--white-balance`, cine_camera.wgsl): this only says how
//! much of what it measures it corrects while the eye is in an interior volume. A station keeps the
//! balance it was given.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--indoor-white", "--no-indoor-white"];

/// Stops of blue under red that a 3000 K lamp has in this engine: log2(1 / 0.5).
pub const LAMP_STOPS: f64 = 1.0;
/// Stops it keeps after adaptation: 0.31 in an average surround, 0.49 in a dim one; their middle.
pub const KEPT_STOPS: f64 = 0.40;
/// The share of a warm cast that the camera corrects (`CAM_WB_DEGREE`'s place for the street).
pub const WARM_DEGREE: f64 = 1.0 - KEPT_STOPS / LAMP_STOPS;
/// The most it moves a channel (log2). Red and blue move apart, so a room with a lot of wood in it
/// never loses the 0.31 stops the lamp keeps in an average surround.
pub const LIMIT: f64 = (LAMP_STOPS - 0.31) / 2.0;

/// CIECAM02's degree of adaptation (CIE 159:2004, equation 2): `f` 1.0 in an average surround, 0.9
/// in a dim one; `la` the adapting field's luminance (cd/m2), a fifth of white's.
pub fn degree(f: f64, la: f64) -> f64 {
    f * (1.0 - (1.0 / 3.6) * ((-la - 42.0) / 92.0).exp())
}

/// The share of the room's lamps' colour an eye or a camera's balance takes out after dark:
/// `degree` for an average surround (f 1.0) and the adapting field of a 300 lx room (19 cd/m2).
pub const NIGHT_DEGREE: f64 = 0.85;
/// A lamp counts for the eye's white within this distance (m).
pub const LAMP_REACH_M: f32 = 8.0;

/// The colour of the lamps about the eye: each lit lamp's colour by its candela over its squared
/// distance (1 m added), those inside a room the eye is in (`inside`) alone where there are any.
pub fn lamps_colour(lamps: &[([f32; 3], [f32; 3], f32)], eye: [f32; 3], inside: impl Fn([f32; 3]) -> bool) -> Option<[f32; 3]> {
    let mut sums = [[0.0f32; 4]; 2];
    for &(pos, colour, candela) in lamps {
        let d2: f32 = (0..3).map(|i| (pos[i] - eye[i]).powi(2)).sum();
        if candela <= 0.0 || d2 > LAMP_REACH_M * LAMP_REACH_M || !colour.iter().any(|&c| c > 0.) {
            continue;
        }
        let w = candela / (d2 + 1.0);
        let s = &mut sums[usize::from(inside(pos))];
        for i in 0..3 {
            s[i] += colour[i] * w;
        }
        s[3] += w;
    }
    let s = if sums[1][3] > 0.0 { sums[1] } else { sums[0] };
    (s[3] > 0.0).then(|| [s[0] / s[3], s[1] / s[3], s[2] / s[3]])
}

/// The balance toward lamps of this colour: green's and blue's gains over red's (the display pass
/// holds the luminance). `NIGHT_DEGREE` of the cast, ten to one at most. Paint is not read.
pub fn lamp_balance(lamp: [f32; 3]) -> [f32; 2] {
    // Keep the measured colour intact. A saturated lamp can have no red
    // reference, so bound the adaptation relative to its strongest channel.
    let floor = lamp[0].max(lamp[1]).max(lamp[2]) * 0.1;
    if floor <= 0.0 { return [0.; 2]; }
    let gain = |c: f32| (lamp[0].max(floor) / c.max(floor)).powf(NIGHT_DEGREE as f32);
    [gain(lamp[1]), gain(lamp[2])]
}

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
#[cfg(test)]
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// `--indoor-white`, or a live A/B job's `indoor_white` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]));
    crate::lab::toggle_bool("indoor_white", on)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--indoor-white"]) && !a(&["--indoor-white", "--no-indoor-white"]));
    }

    #[test]
    fn red_free_room_lamps_keep_their_colour_and_produce_finite_adaptation() {
        let eye = [0.; 3];
        let minimum = 0.1f32.powf(NIGHT_DEGREE as f32);
        for (colour, expected) in [
            ([0., 1., 0.], [minimum, 1.]),
            ([0., 0., 1.], [1., minimum]),
            ([0., 1., 1.], [minimum, minimum]),
        ] {
            let sample = lamps_colour(&[(eye, [0.; 3], 20.), (eye, colour, 60.)], eye, |_| true);
            assert_eq!(sample, Some(colour));
            assert_eq!(lamp_balance(sample.unwrap()), expected);
        }
        assert_eq!(lamps_colour(&[(eye, [0.; 3], 10.)], eye, |_| true), None);
        assert_eq!(lamp_balance([0.; 3]), [0.; 2]);
    }

    /// After dark the balance is by the lamps in the eye's room, 85 %: paint keeps its colour.
    #[test]
    fn a_room_at_night_is_balanced_to_its_lamps_not_its_paint() {
        let la = 300.0 / std::f64::consts::PI / 5.0;
        assert!((degree(1.0, la) - NIGHT_DEGREE).abs() < 0.01, "{}", degree(1.0, la));
        let warm = [1.0, 0.664, 0.309];
        let lamps = [([0.0, 2.5, 0.0], warm, 60.0), ([4.0, 2.5, 0.0], [0.6, 0.8, 1.0], 600.0)];
        // the neighbour's lamp through the wall does not count
        let lamp = lamps_colour(&lamps, [0.0, 1.6, 0.0], |p| p[0] < 2.0).unwrap();
        assert!((0..3).all(|i| (lamp[i] - warm[i]).abs() < 1e-5));
        assert!(lamps_colour(&lamps, [50.0, 1.6, 0.0], |_| true).is_none());
        let [g, b] = lamp_balance(lamp);
        let white = [lamp[0], lamp[1] * g, lamp[2] * b];
        let linear = (white[0] / white[2]) as f64;
        assert!((linear - (1.0f64 / 0.309).powf(0.15)).abs() < 1e-3, "{linear}");
        // a salmon paint keeps its own ratio over the white
        let salmon = [0.72f32, 0.45, 0.38];
        let seen = salmon[0] * white[0] / (salmon[2] * white[2]);
        assert!((seen / (white[0] / white[2]) - salmon[0] / salmon[2]).abs() < 1e-5);
    }

    /// What the constants say of a 3000 K lamp follows from CIECAM02 at 300 lx.
    #[test]
    fn a_warm_lamp_keeps_what_an_adapted_eye_keeps() {
        // 300 lx on a white of reflectance 1, and the adapting field a fifth of its luminance
        let la = 300.0 / std::f64::consts::PI / 5.0;
        type M = [[f64; 3]; 3];
        const CAT02: M = [[0.7328, 0.4296, -0.1624], [-0.7036, 1.6975, 0.0061], [0.0030, 0.0136, 0.9834]];
        const BACK: M = [[1.096124, -0.278869, 0.182745], [0.454369, 0.473533, 0.072098], [-0.009628, -0.005698, 1.015326]];
        const SRGB: M = [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]];
        let mul = |m: &M, v: [f64; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
        // 3000 K black body (x 0.4369, y 0.4041) and D65, XYZ
        let (lamp, white) = (mul(&CAT02, [1.0812, 1.0, 0.3935]), mul(&CAT02, [0.95047, 1.0, 1.08883]));
        let kept = |f: f64| {
            let d = degree(f, la);
            let rgb = mul(&SRGB, mul(&BACK, std::array::from_fn(|k| lamp[k] * (d * white[k] / lamp[k] + 1.0 - d))));
            (rgb[0] / rgb[2]).log2()
        };
        let (average, dim) = (kept(1.0), kept(0.9));
        assert!((average - 0.31).abs() < 0.03 && (dim - 0.49).abs() < 0.03, "{average} {dim}");
        assert!(KEPT_STOPS > average && KEPT_STOPS < dim);
        assert!((WARM_DEGREE - 0.6).abs() < 1e-9);
        assert!(LAMP_STOPS - 2.0 * LIMIT >= 0.31 - 1e-9, "the lamp stays warm however brown the room");
    }
}
