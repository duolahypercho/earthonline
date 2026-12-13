//! (`Player::latch_taps`, eo-app `--latch-taps`) A Jump tap on a drawn frame that runs no fixed
//! step is kept for the next step. At 144 fps (5 fixed steps in every 12 frames) a tap on each
//! frame phase must jump: on, 100 taps give 100 jumps; off, as before, the taps on frames with no
//! step are lost (the count is printed for the report).
use eo_player::input::{Action, ActionMap, RawInput};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

const FPS: f64 = 144.0;
const TAPS: usize = 100;
/// A jump at 2.7 m/s rises about 0.37 m; a step down a kerb or settling never reaches this.
const ROSE_M: f64 = 0.10;

/// Taps `TAPS` times at 144 fps, each tap one frame later in the 12-frame step cycle than the
/// last, and returns (jumps seen, frames whose tap ran no fixed step).
fn taps(latch: bool) -> (usize, usize) {
    let (jumps, stepless, _) = taps_counted(latch);
    (jumps, stepless)
}

fn taps_counted(latch: bool) -> (usize, usize, eo_player::JumpCounts) {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.0, 20.0);
    world.load_blocking(start, 200.0);
    let mut player = Player::new(start, 0.0);
    player.latch_taps = latch;
    let dt = 1.0 / FPS;
    // settle on the ground
    for _ in 0..144 {
        player.advance(&mut world, &StepInput::default(), dt);
    }
    let ground = player.drawn_feet().y;
    let (mut jumps, mut stepless) = (0, 0);
    for k in 0..TAPS {
        // move the next tap one frame along the 12-frame cycle
        for _ in 0..(k % 12) {
            player.advance(&mut world, &StepInput::default(), dt);
        }
        let steps = player.advance(&mut world, &StepInput { jump: true, ..Default::default() }, dt);
        if steps == 0 {
            stepless += 1;
        }
        let mut top = player.drawn_feet().y;
        // 1.2 s: up, down and settled again
        for _ in 0..(1.2 * FPS) as usize {
            player.advance(&mut world, &StepInput::default(), dt);
            top = top.max(player.drawn_feet().y);
        }
        if top - ground > ROSE_M {
            jumps += 1;
        }
    }
    (jumps, stepless, player.jump_counts)
}

#[test]
fn tap_latch_every_tap_jumps_at_144_fps() {
    let (jumps, stepless) = taps(true);
    eprintln!("tap_latch on: {jumps}/{TAPS} taps jumped at {FPS} fps ({stepless} taps on frames with no fixed step)");
    assert!(stepless > 0, "the test must tap on frames with no fixed step");
    assert_eq!(jumps, TAPS);
}

#[test]
fn tap_latch_off_loses_the_stepless_taps() {
    let (jumps, stepless) = taps(false);
    eprintln!("tap_latch off: {jumps}/{TAPS} taps jumped at {FPS} fps ({stepless} taps on frames with no fixed step)");
    assert_eq!(jumps, TAPS - stepless, "off keeps the old behaviour: a tap with no step is lost");
}

/// The player's own counters (what play writes to `play-counters.json`) agree with the feet:
/// every jump seen is a jump started, every stepless tap is counted, and with the latch every
/// stepless tap is held and then taken.
#[test]
fn tap_latch_counters_match_the_feet() {
    for latch in [false, true] {
        let (jumps, stepless, c) = taps_counted(latch);
        assert_eq!(c.inputs, TAPS as u64, "latch {latch}");
        assert_eq!(c.jumps_started, jumps as u64, "latch {latch}");
        assert_eq!(c.inputs_on_stepless_frames, stepless as u64, "latch {latch}");
        let held = if latch { stepless as u64 } else { 0 };
        assert_eq!(c.latched_on_stepless_frames, held, "latch {latch}");
        assert_eq!(c.taken_from_latch, held, "latch {latch}");
    }
}

/// A Space press and release that both fall between two redraws: the action map sees no key
/// held. Off (as before) the tap is lost; with `latch_taps` it is a Jump tap, through the
/// map's own bindings (the action, not a hard-coded key), and counted once.
#[test]
fn tap_latch_a_press_and_release_between_redraws_is_a_tap() {
    for latch in [false, true] {
        let mut map = ActionMap::default();
        map.latch_taps = latch;
        let mut raw = RawInput::default();
        let _ = map.resolve(&mut raw, 1.0 / 144.0, false);
        let key = Action::Jump.default_keys()[0];
        raw.held.insert(key.to_owned());
        raw.down_since.insert(key.to_owned());
        raw.held.remove(key); // released before the frame
        let f = map.resolve(&mut raw, 1.0 / 144.0, false);
        assert_eq!(StepInput::from_frame(&f).jump, latch, "latch {latch}");
        assert!(!f.held(Action::Jump));
        assert!(raw.down_since.is_empty(), "resolve clears the presses it read");
        assert_eq!(map.edges_between_redraws, u64::from(latch));
        // the next frame has no tap left
        let f = map.resolve(&mut raw, 1.0 / 144.0, false);
        assert!(!f.tapped(Action::Jump));
    }
}

/// Deep water everywhere: 30 m, its surface at y = 0.
struct Deep;
impl GroundProvider for Deep {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        -30.0
    }
    fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> {
        Some((-30.0, 0.0))
    }
}

/// A swimmer's held Jump (eo-app ORs the held key into it while swimming) rises on the steps
/// it is down and is never latched: after release no rise step is left over, so the latch
/// changes nothing for a swimmer, frame for frame.
#[test]
fn tap_latch_does_not_latch_a_swimmers_held_rise() {
    let run = |latch: bool| {
        let mut world = CollisionWorld::new(Arc::new(Deep), Arc::new(BuildingSet::empty()), 1);
        let start = DVec3::new(0.0, -10.0, 0.0);
        world.load_blocking(start, 32.0);
        let mut player = Player::new(start, 0.0);
        player.latch_taps = latch;
        assert!(player.is_swimming(&world));
        let dt = 1.0 / FPS;
        let mut ys = vec![];
        // held for 0.5 s at 144 fps (many frames with no step), then released
        for k in 0..288 {
            let input = StepInput { jump: k < 72, ..Default::default() };
            player.advance(&mut world, &input, dt);
            assert!(!player.jump_latched(), "latch {latch}: a swimmer's held rise is never latched (frame {k})");
            ys.push(player.drawn_feet().y);
        }
        (ys, player.jump_counts)
    };
    let (off, c_off) = run(false);
    let (on, c_on) = run(true);
    assert_eq!(off, on, "the latch changes nothing for a swimmer");
    assert_eq!(c_on.inputs, 0, "a swimmer's held rise is not a Jump tap");
    assert_eq!(c_on, c_off);
}
