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
fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("room_pixels", on)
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
