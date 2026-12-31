//! (`--room-pixels`, off by default; `--no-room-pixels`) The rooms behind glass are filtered for the
//! pixel they are seen through.
//!
//! rooms.wgsl picks the level of a room's picture, and how soft a frame's, a blind's or a pane's own
//! pattern is, by the angle of a pixel. That was one number (`rooms::drive`, 0.00123: a 67 degree lens
//! over 1080 rows). Over 2160 rows it is twice a pixel, so every room lost half its sharpness; through
//! a 16 degree lens nearly five times, and an office floor was a row of smears. The look's uniform
//! carries the angle, so a live A/B job can flip it (`room_pixels`).

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--room-pixels", "--no-room-pixels"];

/// Whether `args` ask for it (the last of the two wins).
pub fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("room_pixels", on)
}

/// (`--even-slats`, on with `--room-pixels`; `--no-even-slats`; lab toggle `even_slats`) A blind's slats
/// averaged over the pixel. With the true pixel's angle slats of one to four pixels show, and each frame
/// tested one point of them. Their gaps are thinner than a pixel, so most frames missed them, and the
/// resolve (sky_resolve.wgsl), which holds a pixel to what its neighbours show in this frame, wiped them
/// off the even middle of a blind and kept them in the soft shade beside its frame: a comb of dark teeth
/// down every edge, and a middle several per cent too bright.
pub const SLATS: [&str; 2] = ["--even-slats", "--no-even-slats"];

pub fn slats_asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SLATS.contains(&a.as_str())).map_or_else(|| asked(args), |a| a == SLATS[0])
}

pub fn even_slats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = SLATS_HERE.get() {
        return on;
    }
    let on = *ON.get_or_init(|| slats_asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("even_slats", on)
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds.
    static SLATS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The rooms' drive (`rooms::drive_look`'s second row) with the pixel's angle of this frame: a lens of
/// `focal_px` rendered pixels, `scale` of the output's rows, whose frames add up to the output's
/// pixels (`temporal`) or are only drawn larger.
pub(crate) fn drive(mut work: [f32; 4], focal_px: f32, scale: f32, temporal: bool) -> [f32; 4] {
    if on() {
        work[1] = angle(focal_px, scale, temporal);
    }
    work
}

fn angle(focal_px: f32, scale: f32, temporal: bool) -> f32 {
    (if temporal { scale.min(1.0) } else { 1.0 }) / focal_px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_off_and_the_last_switch_wins() {
        let a = |s: &[&str]| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--room-pixels"]) && !a(&["--room-pixels", "--no-room-pixels"]) && a(&["--no-room-pixels", "--room-pixels"]));
    }

    #[test]
    fn even_slats_come_with_the_true_pixel() {
        let a = |s: &[&str]| slats_asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--room-pixels"]) && !a(&["--room-pixels", "--no-even-slats"]) && a(&["--even-slats"]));
    }

    /// Both forms build, every blind asks the one function, and only one form is in a shader.
    #[test]
    fn every_blind_is_averaged_over_its_pixel() {
        use crate::look::{self, ShaderFeatures, with_shader_features};
        let text = crate::wgsl!("rooms.wgsl");
        assert_eq!(text.matches("rm_slats(").count(), 2 + 7, "two forms, seven blinds");
        assert!(!text.contains(", slat), 0."), "a blind still tests one point");
        for hybrid in [false, true] {
            let f = ShaderFeatures { hybrid_rooms: hybrid, ..ShaderFeatures::ALL };
            for on in [false, true] {
                SLATS_HERE.set(Some(on));
                let src = with_shader_features(f, look::city_shader_source);
                SLATS_HERE.set(None);
                crate::cache_visibility_test::validate(&src);
                assert_eq!(src.matches("rm_pulse(slat + open").count(), usize::from(on));
                assert_eq!(src.matches("fn rm_slats(").count(), 1);
            }
        }
    }

    /// The shader's two forms in the numbers of rooms.wgsl.
    fn slats(even: bool, t: f64, px: f64) -> f64 {
        let ss = |a: f64, b: f64, x: f64| { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
        let (lo, hi, slat) = (0.74, 0.86, t.rem_euclid(1.0));
        if !even {
            let p = ss(lo, hi, slat);
            return p + (0.18 - p) * ss(0.25, 1.0, px);
        }
        let open = 1.0 - 0.5 * (lo + hi);
        let int = |x: f64| x.floor() * open + (x - x.floor()).min(open);
        let w = (px * (1.0 + ss(0.2, 0.4, px))).max(hi - lo);
        (int(slat + open + 0.5 * w) - int(slat + open - 0.5 * w)) / w
    }

    /// The picture after many frames, down the middle of a blind: each frame's rows moved by the camera's
    /// jitter, the past held to 2 deviations of this frame's three rows (`CAM_RESOLVE_GAMMA`), a tenth new.
    /// `soft`: beside a frame the shade varies across the pixel's neighbours, so the past is let through.
    fn seen(even: bool, slat_px: f64, soft: bool) -> Vec<f64> {
        let rows = 64;
        let mut past = vec![0.0f64; rows];
        for n in 0..160 {
            let (mut i, mut f, mut jitter) = (n % 16 + 1, 1.0, -0.5);
            while i > 0 {
                f /= 3.0;
                jitter += f * (i % 3) as f64;
                i /= 3;
            }
            let now: Vec<f64> = (0..rows).map(|y| 1.0 - 0.5 * slats(even, (y as f64 + 0.5 + jitter) / slat_px, 1.0 / slat_px)).collect();
            for y in 0..rows {
                let near = [now[y.max(1) - 1], now[y], now[(y + 1).min(rows - 1)]];
                let mean = near.iter().sum::<f64>() / 3.0;
                let dev = (near.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 3.0).sqrt() + if soft { 0.2 } else { 0.0 };
                let held = past[y].clamp(mean - 2.0 * dev, mean + 2.0 * dev);
                past[y] = held + (now[y] - held) * (1.0 / (n + 1) as f64).max(0.1);
            }
        }
        past[4..rows - 4].to_vec()
    }

    #[test]
    fn a_blinds_edge_and_its_middle_show_the_same_slats() {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let comb = |v: &[f64]| (v.iter().map(|x| (x - mean(v)).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        // the Financial District's second floor: slats 2.5 pixels high
        let (edge, middle) = (seen(false, 2.51, true), seen(false, 2.51, false));
        assert!(comb(&edge) > 3.0 * comb(&middle) && mean(&middle) > mean(&edge) + 0.04, "the fault: {} {}", comb(&edge), comb(&middle));
        for px in [1.3, 1.7, 2.0, 2.51, 3.0, 4.0, 6.0, 12.0] {
            let (edge, middle) = (seen(true, px, true), seen(true, px, false));
            assert!((comb(&edge) - comb(&middle)).abs() < 0.025, "{px} px: {} beside the frame, {} in the middle", comb(&edge), comb(&middle));
            assert!((mean(&edge) - mean(&middle)).abs() < 0.02, "{px} px: {} and {}", mean(&edge), mean(&middle));
        }
        assert!(comb(&seen(true, 2.0, true)) < 0.002, "slats of two pixels are an even tone");
        assert!(comb(&seen(true, 12.0, true)) > 0.12, "slats of twelve pixels are seen");
    }

    fn focal(rows: f32, lens_deg: f32) -> f32 {
        0.5 * rows / (0.5 * lens_deg.to_radians()).tan()
    }

    /// How many levels too coarse the one number is: none where it was made for, one over 2160 rows,
    /// more than two through a long lens. An upscaled frame is filtered for the output's pixels.
    #[test]
    fn the_angle_follows_the_rows_the_lens_and_the_upscaler() {
        let old = crate::rooms::drive(-20.0, 20.5).1[1];
        let levels = |focal_px: f32, scale: f32, temporal: bool| (old / angle(focal_px, scale, temporal)).log2();
        for (rows, lens, scale, temporal, want) in [
            (1080.0, 67.0, 1.0, true, 0.0),
            (2160.0, 67.0, 1.0, true, 1.0),
            (1080.0, 40.0, 1.0, true, 0.87),
            (1080.0, 16.0, 1.0, true, 2.24),
            (1080.0, 67.0, 0.5, true, 1.0),
            (1080.0, 67.0, 0.5, false, 0.0),
        ] {
            let got = levels(focal(rows, lens), scale, temporal);
            assert!((got - want).abs() < 0.02, "{rows} rows, {lens} degrees, {scale}: {got}");
        }
    }

    #[test]
    fn a_job_flips_it_and_off_is_the_old_number() {
        let _toggles = crate::lab::test_toggles();
        let work = [0.3, 0.00123, 0.1, 9.0];
        let with = |v: &str| {
            crate::lab::set_toggles(Some(std::collections::HashMap::from([("room_pixels".to_string(), v.to_string())])));
            drive(work, 2000.0, 1.0, true)
        };
        assert_eq!(with("0"), work);
        assert_eq!(with("1"), [0.3, 1.0 / 2000.0, 0.1, 9.0]);
        crate::lab::set_toggles(None);
    }
}
