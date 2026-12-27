//! `--water-line` (off by default): the lens crossing the water, sea, bay or
//! lake. underwater.wgsl reads it through `UW_WATER_LINE`:
//!
//! - the split is made where the drawn wave surface itself cuts the near
//!   plane, not where its tangent at the eye does;
//! - the underwater exposure is the air's at the surface and opens with depth,
//!   so the two halves of one frame match and nothing jumps;
//! - after the eye comes out, the meniscus lip sinks off the frame, the picture
//!   swims for a third of a second and a few drops stay on the port.
//!
//! Every part is gated to an eye within 2 m of the surface or just out of it.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--water-line", "--no-water-line"];

/// How long the port takes to clear (the last drops fade), s.
pub const DRAIN_S: f64 = 2.4;
/// The radius of the lens's port (m): the waterline is read there
/// (underwater.wgsl `UW_PORT_M`), and the port is out of the water only once
/// the eye stands that far over the mean level.
pub const PORT_M: f32 = 0.15;
/// The near plane while the eye is within `NEAR_BAND_M` of the sea.
pub const NEAR_M: f32 = 0.045;
pub const NEAR_BAND_M: f32 = 1.0;
/// A camera moved further than this in one frame is a new shot: no sheet.
pub const CUT_M: f32 = 8.0;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn from_args(args: &[String]) -> bool {
    crate::facade::last_switch(args, SWITCHES[0], SWITCHES[1])
}

fn cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| AtomicBool::new(from_args(&std::env::args().collect::<Vec<_>>())))
}

pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

static AGE: AtomicU32 = AtomicU32::new(0);

/// The seconds since the eye left the water, for the display pass (0: dry).
pub fn set_age(age: f32) {
    AGE.store(age.to_bits(), Ordering::Relaxed);
}

pub fn age() -> f32 {
    f32::from_bits(AGE.load(Ordering::Relaxed))
}

/// The eye's last time under the water, and the sheet's age since then.
#[derive(Clone, Copy, Default)]
pub struct Drain {
    under_at: Option<f64>,
    eye: glam::Vec3,
}

impl Drain {
    /// The age (s) of the sheet on the port at `time`, 0 with none: the eye is
    /// out of the water, was under it under `DRAIN_S` ago, and has not jumped.
    pub fn age(&mut self, under: bool, eye: glam::Vec3, time: f64) -> f64 {
        if (eye - self.eye).length() > CUT_M {
            self.under_at = None;
        }
        self.eye = eye;
        if under {
            self.under_at = Some(time);
            return 0.0;
        }
        match self.under_at.map(|t| time - t) {
            Some(age) if age > 0.0 && age < DRAIN_S => age,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_line_is_off_unless_asked_and_the_last_word_wins() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!from_args(&line("eo-app")));
        assert!(from_args(&line("eo-app --water-line")));
        assert!(!from_args(&line("eo-app --water-line --no-water-line")));
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }

    /// look_cine.wgsl `cn_port_water` in Rust: the frame's light kept at row `y`
    /// (0 the top), mid frame.
    fn kept(age: f32, y: f32) -> f32 {
        let s = |a: f32, b: f32, x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        if age <= 0.0 || age >= 0.45 {
            return 1.0;
        }
        let top = 0.91 + s(0.10, 0.32, age) * 0.2;
        1.0 - 0.38 * s(top - 0.025, top + 0.02, y)
    }

    #[test]
    fn coming_up_changes_the_exposure_by_under_a_quarter_stop_a_frame() {
        let shader = crate::wgsl!("look_cine.wgsl");
        assert!(shader.contains("fn cn_port_water(") && shader.contains("1.0 - 0.38 * lip"), "the mirrored function");
        // the sheet is no longer a repainting of the frame at another exposure
        assert!(!crate::wgsl!("underwater.wgsl").contains("uw_soft("));
        let stops = |age: f32| {
            let mean: f32 = (0..100).map(|i| kept(age, (i as f32 + 0.5) / 100.0)).sum::<f32>() / 100.0;
            mean.log2()
        };
        let mut was = 0.0;
        for frame in 0..=24 {
            let now = stops(frame as f32 / 30.0);
            assert!((now - was).abs() < 0.25, "frame {frame}: {was} to {now}");
            was = now;
        }
    }

    /// Rows of the frame from the bottom: wet where the port's point is under
    /// the wave (underwater.wgsl: `dry = d_near <= 0`).
    fn wet_rows(eye_y: f32, t: f32) -> Vec<bool> {
        let (pitch, half) = (0.3_f32, 0.4_f32);
        (0..200)
            .map(|row| {
                let a = pitch - half + 2.0 * half * (row as f32 + 0.5) / 200.0;
                let (ahead, up) = (PORT_M * a.cos(), PORT_M * a.sin());
                wave(ahead, t) - (eye_y + up) > 0.0
            })
            .collect()
    }

    /// A 4 m swell and a 0.6 m ripple, moving.
    fn wave(x: f32, t: f32) -> f32 {
        0.05 * (1.57 * x - 2.2 * t).sin() + 0.008 * (10.5 * x - 6.0 * t).sin()
    }

    #[test]
    fn crossing_the_surface_the_line_runs_down_the_frame_and_the_sea_stays_drawn() {
        let shader = crate::wgsl!("underwater.wgsl");
        assert!(shader.contains("const UW_PORT_M: f32 = 0.15;") && shader.contains("port = ray * max(length(to_near), UW_PORT_M);"));
        assert!(NEAR_M < PORT_M);
        for step in 0..=200 {
            let eye_y = -1.0 + step as f32 * 0.01;
            let t = step as f32 / 30.0;
            let rows = wet_rows(eye_y, t);
            // one side a pixel, wet below dry: never a dry row under a wet one
            let wet = rows.iter().take_while(|w| **w).count();
            assert!(rows.iter().skip(wet).all(|w| !w), "a hole in the line at {eye_y}");
            if eye_y < -0.25 {
                assert_eq!(wet, rows.len(), "all under at {eye_y}");
            }
            if eye_y > 0.25 {
                assert_eq!(wet, 0, "all out at {eye_y}");
            }
            // a dry row that looks down meets the sea beyond the near plane
            let (pitch, half) = (0.3_f32, 0.4_f32);
            for (row, w) in rows.iter().enumerate() {
                let a = pitch - half + 2.0 * half * (row as f32 + 0.5) / 200.0;
                if !w && a < -0.01 && eye_y > wave(0.0, t) {
                    let hit = (eye_y - wave(0.0, t)) / -a.sin();
                    assert!(hit > NEAR_M, "the sea is clipped at {eye_y}: {hit}");
                }
            }
        }
        // still water: the line takes several 3.5 cm steps (the film's rise a
        // frame at 30 fps) to cross, never the frame at once
        let share = |eye_y: f32| {
            let (pitch, half) = (0.0_f32, 0.4_f32);
            (0..200).filter(|row| eye_y + PORT_M * (pitch - half + 2.0 * half * (*row as f32 + 0.5) / 200.0).sin() < 0.0).count() as f32 / 200.0
        };
        let mut was = share(-0.2);
        let mut steps = 0;
        for i in 1..=12 {
            let now = share(-0.2 + i as f32 * 0.035);
            assert!(was - now <= 0.45, "step {i}: {was} to {now}");
            steps += (was != now) as u32;
            was = now;
        }
        assert!(steps >= 3, "the line crossed in {steps} steps");
    }

    #[test]
    fn a_sheet_drains_only_after_coming_up_and_not_after_a_cut() {
        let at = |y: f32| glam::Vec3::new(0.0, y, 0.0);
        let mut d = Drain::default();
        assert_eq!(d.age(false, at(2.0), 0.0), 0.0);
        assert_eq!(d.age(true, at(-1.0), 1.0), 0.0);
        assert!((d.age(false, at(0.5), 1.25) - 0.25).abs() < 1e-9);
        assert_eq!(d.age(false, at(1.0), 1.0 + DRAIN_S + 0.1), 0.0);
        d.age(true, at(-1.0), 5.0);
        assert_eq!(d.age(false, at(40.0), 5.2), 0.0);
    }
}
