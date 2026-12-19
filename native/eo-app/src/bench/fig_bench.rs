//! Explicit aerial paths over DataSF tree 190157. The camera stays fixed to
//! the surveyed site even when the optional tree or its pages are absent.

use super::{FRAME_PERIOD_S, Segment, shots};
use glam::DVec3;

// Swept centre on the 1:1 SF plan and the clear sightline past tree 195341.
// The eye moves in game metres. FOVs are vertical, as in the matching shots.
const CENTRE: DVec3 = DVec3::new(2199.44970703125, 5.656991481781006, -1781.0526123046875);
const FORWARD: DVec3 = DVec3::new(
    0.13000193655216954,
    -0.25881904510252074,
    0.9571375023396096,
);
const STEPS: usize = 204; // 3.4 seconds at 60 Hz, including both endpoints takes 205 frames.
const WIDE: f64 = 62.0;
const LONG: f64 = 14.0;

#[derive(Clone, Copy)]
enum Motion {
    Approach,
    Zoom,
}

const PATHS: [(&str, Motion, &str); 2] = [
    (
        "fig_approach",
        Motion::Approach,
        "122 to 105 m at 5 m/s, 62 deg",
    ),
    (
        "fig_zoom",
        Motion::Zoom,
        "stationary at 150 m, 62 to 14 deg",
    ),
];

pub(super) fn segments(
    only: &[String],
    frames: usize,
    warmup: usize,
    aspect: f32,
    far: f32,
) -> Vec<Segment> {
    let mut paths = Vec::new();
    for (name, motion, label) in PATHS {
        if !only.iter().any(|s| s == name) {
            continue;
        }
        let (yaw, pitch) = shots::aim(DVec3::ZERO, FORWARD, 0.0);
        let span = STEPS + 1;
        let coverage = match frames.cmp(&span) {
            std::cmp::Ordering::Less => format!("partial, {frames}/{span} samples"),
            std::cmp::Ordering::Equal => format!("{span} samples"),
            std::cmp::Ordering::Greater => {
                format!("{span} samples then hold for {} frames", frames - span)
            }
        };
        paths.push(Segment {
            name,
            description: format!("Tree 190157 aerial, 1:1 SF plan, {label} ({coverage})"),
            camera: Box::new(move |i, _| {
                // Warm up at the first pose. Short runs truncate the motion
                // instead of speeding it up. Longer runs hold the last pose.
                let step = i.saturating_sub(warmup).min(STEPS) as f64;
                let (distance, fov) = match motion {
                    Motion::Approach => (122.0 - 5.0 * FRAME_PERIOD_S * step, WIDE),
                    Motion::Zoom => {
                        // Ease in log focal length for continuous magnification.
                        let u = step / STEPS as f64;
                        let ease = u * u * (3.0 - 2.0 * u);
                        let a = (0.5 * WIDE.to_radians()).tan();
                        let b = (0.5 * LONG.to_radians()).tan();
                        (150.0, 2.0 * (a * (b / a).powf(ease)).atan().to_degrees())
                    }
                };
                shots::camera(CENTRE - FORWARD * distance, yaw, pitch, fov, far, aspect)
            }),
            frames,
            paced: false,
            streams: true,
        });
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(name: &str, frames: usize, warmup: usize) -> Segment {
        let mut paths = segments(&[name.to_owned()], frames, warmup, 16.0 / 9.0, 4200.0);
        assert_eq!(paths.len(), 1);
        paths.pop().unwrap()
    }

    #[test]
    fn fig_paths_require_explicit_names_and_keep_requested_frames() {
        assert!(segments(&[], 205, 0, 1.0, 4200.0).is_empty());
        let mut names = [
            "veg",
            "fig",
            "fig_zoom_extra",
            "FIG_APPROACH",
            "street_walk",
        ]
        .map(String::from)
        .to_vec();
        assert!(segments(&names, 205, 0, 1.0, 4200.0).is_empty());
        names.extend(["fig_zoom", "fig_approach", "fig_zoom"].map(String::from));
        let paths = segments(&names, 89, 2, 1.0, 4200.0);
        assert_eq!(
            paths.iter().map(|p| p.name).collect::<Vec<_>>(),
            ["fig_approach", "fig_zoom"]
        );
        for p in paths {
            assert!(p.streams && !p.paced && p.frames == 89);
            assert!(p.description.contains("partial"));
            let full = route(p.name, 205, 0);
            let short_last = (p.camera)(90, 91);
            let same_time = (full.camera)(88, 205);
            assert_eq!(short_last.eye, same_time.eye);
            assert_eq!(short_last.fov_y_deg, same_time.fov_y_deg);
        }
    }

    #[test]
    fn fig_approach_crosses_the_site_at_five_metres_per_second() {
        let p = route("fig_approach", 220, 60);
        let a = DVec3::new(2183.58947077, 37.23291498, -1897.82338759);
        let b = DVec3::new(2185.79950369, 32.83299122, -1881.55205005);
        for i in 0..280 {
            let c = (p.camera)(i, 280);
            let elapsed = (i as f64 - 60.0).clamp(0.0, 204.0) / 60.0;
            assert!(c.eye.as_dvec3().distance(a.lerp(b, elapsed / 3.4)) < 0.0002);
            assert!(
                (c.eye.as_dvec3() + c.forward().as_dvec3() * (122.0 - elapsed * 5.0))
                    .distance(CENTRE)
                    < 0.0003
            );
            assert_eq!((c.fov_y_deg, c.far, c.aspect), (62.0, 4200.0, 16.0 / 9.0));
        }
    }

    #[test]
    fn fig_zoom_changes_only_the_lens_and_holds_endpoints() {
        let p = route("fig_zoom", 220, 60);
        let start = (p.camera)(0, 280);
        let eye = DVec3::new(2179.94941655, 44.47984825, -1924.62323766);
        assert!(start.eye.as_dvec3().distance(eye) < 0.0002);
        assert!((eye + start.forward().as_dvec3() * 150.0).distance(CENTRE) < 0.0003);
        let mut prior = 62.0_f32;
        for i in 0..280 {
            let c = (p.camera)(i, 280);
            assert_eq!((c.eye, c.yaw, c.pitch), (start.eye, start.yaw, start.pitch));
            let fov = c.fov_y_deg;
            if i <= 60 {
                assert_eq!(fov, 62.0);
            } else if i >= 264 {
                assert_eq!(fov, 14.0);
            } else {
                assert!(fov < prior);
                let ratio = (0.5 * prior.to_radians()).tan() / (0.5 * fov.to_radians()).tan();
                assert!(ratio < 1.012);
            }
            prior = fov;
        }
    }
}
