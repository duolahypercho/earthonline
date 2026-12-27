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

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--water-line", "--no-water-line"];

/// How long the port takes to clear (the last drops fade), s.
pub const DRAIN_S: f64 = 2.4;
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
