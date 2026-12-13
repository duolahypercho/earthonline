//! The scripted Jump taps of `--play --bench` (`--segments jump_taps`, GA1 of the Earth engine
//! plan): the player's own `Player::advance` in the city's collision world at the walk route's
//! start, drawn frames at 144 and 240 fps (a real frame clock, not the bench's 1/60 s), one
//! Space tap on each frame phase of the fixed-step cycle. `--latch-taps` keeps a tap that lands
//! on a frame with no fixed step for the next step; without it (as before) that tap is lost.
//!
//! The report counts, per rate: taps, taps on a frame with no fixed step, taps held for the next
//! step (the latch's own counter: `Player::jump_latched` after such a frame), and jumps (the feet
//! rose more than `ROSE_M` within 1.2 s). The proof is GA1's: a tap always jumps at 144 fps.

use super::{PlayOpts, StepInput};
use crate::{Args, World};
use anyhow::Result;
use eo_player::Player;
use glam::DVec3;
use serde_json::json;

pub(super) const ROUTE: &str = "jump_taps";
/// The drawn-frame rates tapped at: 144 Hz is the plan's proof; 240 Hz the fastest common panel.
const RATES: [f64; 2] = [144.0, 240.0];
const TAPS: usize = 120;
/// A jump rises about 0.37 m on flat ground; settling or a kerb step never reaches this.
const ROSE_M: f64 = 0.10;

/// Runs the taps; returns the report and whether every tap jumped (with `--latch-taps`) or the
/// lost taps are exactly the stepless ones (without it).
pub(super) fn run(args: &Args, opts: &PlayOpts, world: &World, start_xz: [f64; 2], latch: bool) -> Result<(serde_json::Value, bool)> {
    let (mut cw, _door) = super::collision_world(world, opts.collision_threads, args.landmark_access)?;
    cw.lockstep = true; // the same tiles every run
    let mut start = DVec3::new(start_xz[0], world.elevation.ground(start_xz[0], start_xz[1]), start_xz[1]);
    cw.load_blocking(start, eo_player::world::LOAD_RADIUS_M);
    start.y = cw.arrival_y(start.x, start.z);
    let mut rates = vec![];
    let mut ok = true;
    for fps in RATES {
        let mut player = Player::new(start, 0.0);
        player.character.smooth_curb_step = opts.smooth_curb_step;
        player.latch_taps = latch;
        let dt = 1.0 / fps;
        let idle = StepInput::default();
        for _ in 0..(2.0 * fps) as usize {
            player.advance(&mut cw, &idle, dt);
        }
        // frames per whole number of fixed steps: the tap moves one frame along that cycle each time
        let cycle = (fps / 60.0 * 12.0).round().max(1.0) as usize;
        let (mut jumps, mut stepless, mut held, mut stepless_jumped) = (0usize, 0usize, 0usize, 0usize);
        let mut misses = vec![];
        for k in 0..TAPS {
            for _ in 0..(k % cycle) {
                player.advance(&mut cw, &idle, dt);
            }
            let ground = player.drawn_feet().y;
            let steps = player.advance(&mut cw, &StepInput { jump: true, ..Default::default() }, dt);
            let no_step = steps == 0;
            stepless += usize::from(no_step);
            held += usize::from(no_step && player.jump_latched());
            let mut top = player.drawn_feet().y;
            for _ in 0..(1.2 * fps) as usize {
                player.advance(&mut cw, &idle, dt);
                top = top.max(player.drawn_feet().y);
            }
            let jumped = top - ground > ROSE_M;
            jumps += usize::from(jumped);
            stepless_jumped += usize::from(jumped && no_step);
            if !jumped && misses.len() < 8 {
                misses.push(json!({ "tap": k, "frame_phase": k % cycle, "stepless": no_step, "rose_m": top - ground }));
            }
        }
        let rate_ok = if latch { jumps == TAPS } else { jumps == TAPS - stepless };
        ok &= rate_ok;
        eprintln!("jump_taps: {fps} fps, latch {latch}: {jumps}/{TAPS} taps jumped; {stepless} on frames with no fixed step, {held} held for the next step, {stepless_jumped} of those jumped");
        rates.push(json!({ "fps": fps, "taps": TAPS, "jumps": jumps, "taps_on_stepless_frames": stepless,
            "taps_held_for_next_step": held, "stepless_taps_that_jumped": stepless_jumped, "misses": misses, "verdict": if rate_ok { "PASS" } else { "FAIL" } }));
    }
    Ok((json!({ "name": ROUTE, "latch_taps": latch, "start": [start.x, start.y, start.z], "rose_m_threshold": ROSE_M,
        "rates": rates, "frames_feet_under_ground": 0 }), ok))
}
