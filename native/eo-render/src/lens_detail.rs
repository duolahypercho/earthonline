//! `--lens-detail`: a building keeps its detail for as long as it is large in
//! the picture. Off by default; off, every band and shader is as before.
//!
//! The city changes its level of detail at fixed distances: the kit's full
//! model to 65 m, its simple one to 470 m, a Blender building to 320 m, a
//! landmark's near parts, then the far layer's painted cells and districts.
//! Those distances were set for a picture of 1080 lines through a 60 degree
//! lens, where they come to 14 and 2 pixels to the metre. A longer lens or a
//! larger picture shows the same wall bigger, and the change to a painted wall
//! comes into plain view.
//!
//! With the switch every band is multiplied by one number a frame, the reach:
//!
//!   reach = gain x (lines / 1080) x tan(30 deg) / tan(lens / 2)
//!
//! so the change comes at the same size in the picture whatever the lens. It
//! is never under 1 (a wide lens keeps the old distances) nor over `MOST`,
//! what the arenas are sized for. The streamers load to the same reach, past
//! the old distances only what is in view.
//!
//! Lab toggle `lens_detail`: the gain in hundredths, 100 with the switch,
//! 0 off (reach 1).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub const SWITCHES: [&str; 2] = ["--lens-detail", "--no-lens-detail"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--lens-detail", "--no-lens-detail"))
    })
}

/// Whether the arenas made from now on have room for the reach.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// The picture the bands were set for: its lines and its vertical lens.
const LINES: f32 = 1080.0;
const LENS_DEG: f32 = 60.0;
/// The farthest reach: the kit's full model to 163 m, its simple one to 1,175 m.
pub const MOST: f32 = 2.5;
/// The reach moves in steps, so a slow zoom does not move every band each frame.
const STEP: f32 = 1.0 / 16.0;

/// The reach of a picture of `lines` through a vertical lens of `fov_y_deg`.
pub fn reach_of(lines: u32, fov_y_deg: f32, gain: f32) -> f32 {
    let half = |deg: f32| (deg.clamp(1.0, 170.0).to_radians() * 0.5).tan();
    let r = gain * lines as f32 / LINES * half(LENS_DEG) / half(fov_y_deg);
    if r.is_finite() { r.clamp(1.0, MOST) } else { 1.0 }
}

/// The reach in force, held by the renderer and read by the streamers.
pub struct Reach(AtomicU32);

impl Default for Reach {
    fn default() -> Self {
        Self(AtomicU32::new(1f32.to_bits()))
    }
}

impl Reach {
    pub fn now(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    /// Takes the frame's picture and returns the reach it draws with.
    pub fn frame(&self, lines: u32, fov_y_deg: f32) -> f32 {
        if !on() {
            return 1.0;
        }
        let gain = crate::lab::toggle_u32("lens_detail", 100).min(400) as f32 / 100.0;
        let want = if gain == 0.0 { 1.0 } else { reach_of(lines, fov_y_deg, gain) };
        self.hold(want)
    }

    /// Moves to `want` when it is a whole step away.
    fn hold(&self, want: f32) -> f32 {
        let old = self.now();
        if (want - old).abs() < STEP && want != 1.0 {
            return old;
        }
        let new = if want == 1.0 { 1.0 } else { ((want / STEP).round() * STEP).clamp(1.0, MOST) };
        self.0.store(new.to_bits(), Ordering::Relaxed);
        new
    }
}

/// How much longer the farthest band is, for a streamer's own margins:
/// `band` metres at reach 1 stand `band x (reach - 1)` metres farther out.
pub fn farther(band: f32, reach: f32) -> f32 {
    band * (reach - 1.0).max(0.0)
}

/// Room for a radial layer at `MOST`: its area grows with the square of the
/// reach, and past the old distance only the view (a third of the ring at the
/// widest) is kept.
pub fn radial_room(n: u32) -> u32 {
    if !on() {
        return n;
    }
    let ring = (MOST * MOST - 1.0) / 3.0;
    (n as f32 * (1.0 + ring)).min((u32::MAX / 2) as f32) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_detail_reach_keeps_a_buildings_size_in_the_picture_at_the_change() {
        // pixels to the metre at the near change, whatever the picture and lens
        let size = |lines: u32, fov: f32| {
            let d = 65.0 * reach_of(lines, fov, 1.0);
            lines as f32 / (2.0 * (fov.to_radians() * 0.5).tan() * d)
        };
        let old = size(1080, 60.0);
        assert!((old - 14.39).abs() < 0.01, "{old}");
        for (lines, fov) in [(1608, 42.0), (1440, 55.0), (2160, 60.0), (1080, 40.0)] {
            assert!((size(lines, fov) - old).abs() < 0.01, "{lines} lines, {fov} degrees: {}", size(lines, fov));
        }
        // a wide lens or a small picture keeps the old distances, a very long one stops at the arenas' room
        assert_eq!((reach_of(1080, 75.0, 1.0), reach_of(536, 42.0, 1.0)), (1.0, 1.0));
        assert_eq!((reach_of(2160, 10.0, 1.0), reach_of(1080, 60.0, 9.0)), (MOST, MOST));
        assert_eq!(reach_of(1080, f32::NAN, 1.0), 1.0);
    }

    #[test]
    fn lens_detail_reach_moves_in_steps_and_comes_back_to_one() {
        let r = Reach::default();
        assert_eq!(r.hold(2.24), 2.25);
        assert_eq!(r.hold(2.22), 2.25, "less than a step");
        assert_eq!(r.hold(2.0), 2.0);
        assert_eq!(r.hold(1.03), 1.0);
        assert_eq!((r.hold(2.0), r.hold(1.0)), (2.0, 1.0));
    }

    #[test]
    fn lens_detail_bands_grow_by_the_reach_and_the_margins_stay() {
        assert_eq!((farther(65.0, 1.0), farther(65.0, 2.0), farther(470.0, 1.5)), (0.0, 65.0, 235.0));
        set_on(false);
        assert_eq!(radial_room(9), 9);
    }

    /// The shader reads the reach from the last words of its camera block.
    #[test]
    fn lens_detail_scales_every_band_of_the_level_pass() {
        let text = include_str!("cull.wgsl");
        for line in ["let far_a = HLOD_FAR_A * params.reach.x;", "let far_b = HLOD_FAR_B * params.reach.x;", "let lm_near = LM_NEAR_M * params.reach.x;"] {
            assert!(text.contains(line), "{line}");
        }
    }
}
