//! (`Character::jump_assist`, eo-app `--jump-assist`; the Earth engine plan's GA2 F4) Coyote time
//! and a jump buffer, counted in fixed steps (`tuning::jump_assist`).
//!
//! A walker steps off a 1.5 m ledge (a deck over open ground) and presses Jump some steps after its
//! feet left the edge; a walker hopping on the deck presses Jump again some steps before it lands.
//! On: 60 ms late still jumps and 200 ms late does not; 100 ms early jumps on the landing step and
//! 250 ms early does not; no second jump ever starts in the air. Off: each of those presses changes
//! nothing, step for step, as before. A replay of the same inputs, from the start in a new world or
//! from a state saved inside either window, gives the same body bit for bit.

use eo_player::tuning::{
    self,
    jump_assist::{BUFFER_STEPS, COYOTE_STEPS},
};
use eo_player::{BuildingSet, CollisionWorld, DeckPart, Decks, GroundProvider, JumpCounts, Player, PlayerState, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// The deck's height over the open ground, m, and its far edge (+z), m.
const LEDGE_Y: f64 = 1.5;
const EDGE_Z: f64 = 6.0;
/// Steps standing still first, so the body is settled on the deck.
const SETTLE: usize = 30;
/// The step a hop on the deck jumps on.
const HOP: usize = 10;

fn ledge_world() -> CollisionWorld {
    let (a, b, c, d) = ([-10.0, LEDGE_Y, -12.0], [-10.0, LEDGE_Y, EDGE_Z], [10.0, LEDGE_Y, EDGE_Z], [10.0, LEDGE_Y, -12.0]);
    let part = DeckPart { walk: vec![[a, b, c], [a, c, d]], ..Default::default() };
    let buildings = BuildingSet::empty().with_decks(Decks { parts: vec![part], ..Default::default() });
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::new(0.0, LEDGE_Y, 0.0), 60.0);
    world
}

/// A settled player on the deck at `z`, facing the edge (+z).
fn player_at(world: &mut CollisionWorld, z: f64, assist: bool) -> Player {
    let mut p = Player::new(DVec3::new(0.0, LEDGE_Y, z), 0.0);
    p.character.jump_assist = assist;
    for _ in 0..SETTLE {
        p.fixed_step(world, &StepInput::default());
    }
    assert!(p.character.grounded, "the walker stands on the deck");
    p
}

/// `ms` in whole fixed steps.
fn steps(ms: f64) -> usize {
    (ms / 1000.0 / tuning::FIXED_STEP_S).round() as usize
}

fn walk(jump: bool) -> StepInput {
    StepInput { move_y: 1.0, jump, ..Default::default() }
}

/// One scripted run: the state after every step, and the player's jump counters.
struct Run {
    states: Vec<PlayerState>,
    counts: JumpCounts,
}

impl Run {
    /// The steps (indices into `states`) on which a jump started: the vertical speed turned
    /// upward. A fall, a landing and a refused fall's press never make it positive.
    fn launches(&self) -> Vec<usize> {
        let v = |i: usize| self.states[i].character.vertical_velocity;
        (1..self.states.len()).filter(|&i| v(i) > 0.0 && v(i - 1) <= 0.0).collect()
    }

    /// The highest capsule centre from step `from` on, m.
    fn top(&self, from: usize) -> f64 {
        self.states[from..].iter().map(|s| s.character.position[1]).fold(f64::MIN, f64::max)
    }
}

/// Walks off the ledge, pressing Jump on the steps `late` counts from the fall's first step (0: the
/// step right after the one that left the ground, which starts 0 ms into the fall; `k` starts
/// `k` x 16.7 ms into it). Returns the run and the index of the step that left the ground.
fn walk_off(assist: bool, late: &[usize]) -> (Run, usize) {
    let mut world = ledge_world();
    let mut p = player_at(&mut world, EDGE_Z - 2.0, assist);
    let mut states = Vec::new();
    let mut left: Option<usize> = None;
    for i in 0..600 {
        let jump = left.is_some_and(|l| late.contains(&(i - l - 1)));
        p.fixed_step(&mut world, &walk(jump));
        states.push(p.state(&world));
        if left.is_none() && !p.character.grounded {
            left = Some(i);
        }
        if left.is_some_and(|l| i >= l + 120) {
            break;
        }
    }
    let left = left.expect("the walker reached the edge");
    (Run { states, counts: p.jump_counts }, left)
}

/// Stands on the deck, jumps on step `HOP`, and presses Jump again on the steps `early` counts back
/// from the landing step `land` (0: the landing step itself; `k` starts `k` x 16.7 ms before it).
fn hop(assist: bool, land: Option<usize>, early: &[usize]) -> Run {
    let mut world = ledge_world();
    let mut p = player_at(&mut world, 0.0, assist);
    let mut states = Vec::new();
    for i in 0..120 {
        let jump = i == HOP || land.is_some_and(|g| early.iter().any(|&k| k <= g && g - k == i));
        p.fixed_step(&mut world, &StepInput { jump, ..Default::default() });
        states.push(p.state(&world));
    }
    Run { states, counts: p.jump_counts }
}

/// A hop's landing step: the first step that starts on the ground again (the step after the one
/// that came down), the first on which a press could start a jump.
fn landing_step(run: &Run) -> usize {
    let down = (HOP + 1..run.states.len()).find(|&i| run.states[i].character.grounded).expect("the hop comes down");
    down + 1
}

/// The state without the assist's two windows, for comparing a run with it on and off.
fn physical(s: &PlayerState) -> PlayerState {
    let mut s = s.clone();
    s.character.coyote_steps = 0;
    s.character.jump_buffer_steps = 0;
    s
}

#[test]
fn jump_assist_coyote_time_jumps_60_ms_after_the_edge_and_not_200_ms() {
    let (none, left) = walk_off(true, &[]);
    assert!(none.launches().is_empty(), "no press, no jump");
    assert!(
        none.states[left + 1..left + 20].iter().all(|s| !s.character.grounded),
        "the walker falls from the edge: in the air for 20 steps after it"
    );
    let at_edge = none.states[left].character.position[1];
    for (ms, jumps) in [(60.0, true), (200.0, false)] {
        let k = steps(ms);
        let (run, l) = walk_off(true, &[k]);
        assert_eq!(l, left, "the same walk to the edge");
        eprintln!(
            "jump_assist coyote: Jump {ms} ms after the edge (step {k} of the fall): launches {:?} (left the edge on step {left}), rise over the edge {:.3} m, counts {:?}",
            run.launches(),
            run.top(left + 1) - at_edge,
            run.counts
        );
        if jumps {
            assert_eq!(run.launches(), vec![left + 1 + k], "{ms} ms after the edge: a jump on the step pressed");
            assert_eq!((run.counts.jumps_started, run.counts.coyote_jumps), (1, 1));
            let rise = run.top(left + 1) - at_edge;
            assert!(rise > 0.2, "{ms} ms after the edge: the body rose {rise:.3} m over the edge");
        } else {
            assert!(run.launches().is_empty(), "{ms} ms after the edge: no jump");
            assert_eq!(run.counts.jumps_started, 0);
        }
    }
    // the window's edge, to the step: its last step still jumps, the next does not
    assert_eq!(COYOTE_STEPS, 6, "100 ms at 60 Hz");
    let (last, _) = walk_off(true, &[COYOTE_STEPS as usize - 1]);
    assert_eq!(last.launches(), vec![left + COYOTE_STEPS as usize]);
    let (past, _) = walk_off(true, &[COYOTE_STEPS as usize]);
    assert!(past.launches().is_empty());
}

#[test]
fn jump_assist_buffer_jumps_on_landing_100_ms_early_and_not_250_ms() {
    let reference = hop(true, None, &[]);
    let land = landing_step(&reference);
    assert_eq!(reference.launches(), vec![HOP], "one hop");
    assert!(!reference.states[land - 2].character.grounded && reference.states[land - 1].character.grounded);
    for (ms, jumps) in [(100.0, true), (250.0, false)] {
        let k = steps(ms);
        let run = hop(true, Some(land), &[k]);
        assert!(!run.states[land - k - 1].character.grounded, "the press {ms} ms before landing is made in the air");
        eprintln!(
            "jump_assist buffer: Jump {ms} ms before landing (step {}, {k} before the landing step {land}): launches {:?}, counts {:?}",
            land - k,
            run.launches(),
            run.counts
        );
        if jumps {
            assert_eq!(run.launches(), vec![HOP, land], "{ms} ms before landing: a jump on the landing step");
            assert_eq!((run.counts.jumps_started, run.counts.buffered_jumps), (2, 1));
        } else {
            assert_eq!(run.launches(), vec![HOP], "{ms} ms before landing: no second jump");
            assert_eq!(run.states[land..], reference.states[land..], "an expired press leaves nothing behind");
        }
    }
    // the window's edge, to the step
    assert_eq!(BUFFER_STEPS, 7, "120 ms at 60 Hz, 117 ms in whole steps");
    let last = hop(true, Some(land), &[BUFFER_STEPS as usize]);
    assert_eq!(last.launches(), vec![HOP, land]);
    let past = hop(true, Some(land), &[BUFFER_STEPS as usize + 1]);
    assert_eq!(past.launches(), vec![HOP]);
}

/// A pause or a hand-off of the controls (`Player::clear_pending_taps`) drops a press held for the
/// landing, as it drops a latched tap.
#[test]
fn jump_assist_a_pause_drops_a_press_held_for_the_landing() {
    let land = landing_step(&hop(true, None, &[]));
    let k = steps(100.0);
    for pause in [false, true] {
        let mut world = ledge_world();
        let mut p = player_at(&mut world, 0.0, true);
        for i in 0..=land {
            if pause && i == land - 2 {
                p.clear_pending_taps();
            }
            p.fixed_step(&mut world, &StepInput { jump: i == HOP || i == land - k, ..Default::default() });
        }
        let jumped = p.character.vertical_velocity > 0.0;
        assert_eq!(jumped, !pause, "pause {pause}: the held press jumps on landing only when not dropped");
    }
}

#[test]
fn jump_assist_never_starts_a_second_jump_in_the_air() {
    // a coyote jump one step into the fall, then Jump on each of the next four steps
    let (run, left) = walk_off(true, &[1, 2, 3, 4, 5]);
    assert_eq!(run.launches(), vec![left + 2], "one jump: the coyote window closes with it");
    assert_eq!((run.counts.jumps_started, run.counts.coyote_jumps, run.counts.buffered_jumps), (1, 1, 0));
    // a hop with Jump on every step of its flight but the buffer's last steps before landing
    let reference = hop(true, None, &[]);
    let land = landing_step(&reference);
    let early: Vec<usize> = (BUFFER_STEPS as usize + 1..land - HOP).collect();
    let run = hop(true, Some(land), &early);
    assert_eq!(run.launches(), vec![HOP], "Jump held through the flight never jumps again in the air");
    assert_eq!(run.top(0), reference.top(0), "the same apex");
    assert_eq!(run.counts.jumps_started, 1);
}

#[test]
fn jump_assist_off_every_late_and_early_press_changes_nothing() {
    let (none, left) = walk_off(false, &[]);
    for ms in [60.0, 200.0] {
        let (run, l) = walk_off(false, &[steps(ms)]);
        assert_eq!(l, left);
        assert_eq!(run.states, none.states, "off: a Jump {ms} ms after the edge is dropped, as before");
        assert_eq!(run.counts.jumps_started, 0);
    }
    let reference = hop(false, None, &[]);
    let land = landing_step(&reference);
    for ms in [100.0, 250.0] {
        let run = hop(false, Some(land), &[steps(ms)]);
        assert_eq!(run.states, reference.states, "off: a Jump {ms} ms before landing is dropped, as before");
        assert_eq!(run.counts.jumps_started, 1);
    }
    for s in none.states.iter().chain(&reference.states) {
        assert_eq!((s.character.coyote_steps, s.character.jump_buffer_steps), (0, 0), "off: both windows stay empty");
    }
    eprintln!(
        "jump_assist off: Jump 60 and 200 ms after the edge, 100 and 250 ms before landing: every run equal step for step to the run without the press ({} and {} steps compared)",
        none.states.len(),
        reference.states.len()
    );
}

#[test]
fn jump_assist_on_without_an_assisted_press_moves_as_off() {
    let (on, l_on) = walk_off(true, &[]);
    let (off, l_off) = walk_off(false, &[]);
    assert_eq!(l_on, l_off);
    assert_eq!(on.states.iter().map(physical).collect::<Vec<_>>(), off.states);
    let on = hop(true, None, &[]);
    let off = hop(false, None, &[]);
    assert_eq!(on.states.iter().map(physical).collect::<Vec<_>>(), off.states, "a jump from the ground is the same jump");
}

#[test]
fn jump_assist_a_replay_gives_the_same_body_bit_for_bit() {
    let (_, left) = walk_off(true, &[]);
    // walk off the ledge, Jump 3 steps into the fall (coyote), then every 4th step from 30 steps
    // into it: on the ground below a jump, in the air a press held for the landing
    let script: Vec<StepInput> = (0..left + 160)
        .map(|i| walk(i.checked_sub(left + 1).is_some_and(|k| k == 3 || (k >= 30 && k % 4 == 0))))
        .collect();
    let play = |world: &mut CollisionWorld, p: &mut Player, inputs: &[StepInput]| -> Vec<PlayerState> {
        inputs
            .iter()
            .map(|i| {
                p.fixed_step(world, i);
                p.state(world)
            })
            .collect()
    };
    let mut world = ledge_world();
    let mut p = player_at(&mut world, EDGE_Z - 2.0, true);
    let states = play(&mut world, &mut p, &script);
    let c = p.jump_counts;
    assert!(c.coyote_jumps >= 1 && c.buffered_jumps >= 1, "the script uses both windows: {c:?}");
    // the same inputs in a new world
    let mut world2 = ledge_world();
    let mut p2 = player_at(&mut world2, EDGE_Z - 2.0, true);
    assert!(play(&mut world2, &mut p2, &script) == states, "a new world replays to the same states");
    // rewound to a state inside the coyote window, and to one holding a press, then replayed
    let in_coyote = left + 2;
    assert!(states[in_coyote].character.coyote_steps > 0 && !states[in_coyote].character.grounded);
    let in_buffer = (0..states.len()).find(|&i| states[i].character.jump_buffer_steps > 0).expect("a press held for a landing");
    for at in [in_coyote, in_buffer] {
        p.set_state(&mut world, &states[at]);
        assert!(play(&mut world, &mut p, &script[at + 1..]) == states[at + 1..], "replayed from step {at}: the same states");
    }
}

/// At 144 fps a tap on a frame that runs no fixed step reaches the body only with `latch_taps`
/// (tap_latch.rs); with the jump assist the latched tap then starts a coyote jump.
#[test]
fn jump_assist_takes_a_latched_tap_from_a_frame_with_no_step() {
    let run = |latch: bool, assist: bool| -> bool {
        let mut world = ledge_world();
        let mut p = player_at(&mut world, EDGE_Z - 2.0, assist);
        p.latch_taps = latch;
        let dt = 1.0 / 144.0;
        let mut frames = 0;
        while p.character.grounded {
            p.advance(&mut world, &walk(false), dt);
            frames += 1;
            assert!(frames < 2000, "the walker reaches the edge");
        }
        // three steps (50 ms) into the fall, then a tap on the next frame that runs no step
        let mut fell = 0;
        while fell < 3 {
            fell += p.advance(&mut world, &walk(false), dt);
        }
        while p.accumulator_s() + dt >= tuning::FIXED_STEP_S - 1e-9 {
            fell += p.advance(&mut world, &walk(false), dt);
        }
        assert!(fell < COYOTE_STEPS as usize, "the tap comes inside the window ({fell} steps)");
        assert_eq!(p.advance(&mut world, &walk(true), dt), 0, "the tap lands on a frame with no step");
        (0..43).any(|_| {
            p.advance(&mut world, &walk(false), dt);
            p.character.vertical_velocity > 0.0
        })
    };
    assert!(run(true, true), "latched and assisted: the tap jumps");
    assert!(!run(true, false), "latched, no assist: the body is in the air and the tap is dropped, as before");
    assert!(!run(false, true), "assisted, no latch: a tap on a frame with no step is lost, as before");
}
