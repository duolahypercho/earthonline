//! (`--tap-script N`, game_lane.rs) Scripted Jump taps in the real play window: the proof of
//! GA1 in the build a player runs, not in a harness beside it.
//!
//! The script only decides when a key goes down or up; the window feeds each one through its
//! own key handler (`App::key_input`, the code winit's key events run), before the frame's
//! redraw, so the taps take the player's whole path: the action map, `StepInput`, the latch and
//! `Player::advance` at the window's real frame times. Only winit's decoding of the OS event
//! into a key code is not run.
//!
//! Two kinds of tap alternate:
//! - `between`: the press and the release both land before one redraw (no frame sees the key
//!   held; a hitch of the window does this to a real tap). Before `--latch-taps` every such tap
//!   is lost, at any frame rate.
//! - `one_frame`: the press lands before one redraw and the release before the next. Only the
//!   press's frame matters (Jump acts on its edge), so a longer hold is lost the same way:
//!   before `--latch-taps` it is lost when that frame runs no fixed step. The script aims these
//!   at such frames: it presses when the accumulator and the last frame's time predict no step
//!   (`AIM_FRAMES` at most), so the check does not rest on the machine's load.
//!
//! A tap is given only when the body has stood on the ground for `READY_S`; it jumped if
//! `Player::jump_counts.jumps_started` rose within `MEASURE_S`; it landed on a stepless frame
//! if `jump_counts.inputs_on_stepless_frames` rose. Until `MIN_STEPLESS` taps have landed on
//! stepless frames the script taps on, up to `MAX_TAPS_FACTOR` times the taps asked; with
//! `--latch-taps` fewer is a failed run (inconclusive), never a pass.
//!
//! Then the fly-mode probe: a Jump tap latched on a stepless frame, and the fly toggle before
//! the next frame (the body's steps run on under the flight); the body must not jump. Then, in
//! fly mode, taps and a hold of the Jump key (Space flies the camera up there): no body jump;
//! then it lands back and the window closes.

use serde_json::json;
use winit::keyboard::KeyCode;

/// The world settles before the first tap (tiles, the spawn's fall to the ground).
const WARM_S: f64 = 10.0;
/// The body stands this long before a tap (a jump lands and settles in under a second).
const READY_S: f64 = 0.6;
/// A jump starts on the step that takes the tap; this is ample.
const MEASURE_S: f64 = 1.0;
/// Frames on screen before the first tap: the run is of a window a player sees.
const PRESENTED_BEFORE: u64 = 120;
/// The script gives up if the body is not on the ground for this long.
const STUCK_S: f64 = 120.0;
/// Fly mode: the Jump key's taps and the hold, then how long the body is watched.
const FLY_TAPS: u32 = 4;
const FLY_GAP_S: f64 = 0.3;
const FLY_HOLD_S: f64 = 0.4;
/// A `one_frame` tap waits at most this many frames for a frame predicted to run no step.
const AIM_FRAMES: u32 = 30;
/// With `--latch-taps`, a pass needs this many taps measured on frames that ran no step.
const MIN_STEPLESS: usize = 6;
/// The script taps on, past the taps asked, to at most this many times them.
const MAX_TAPS_FACTOR: u32 = 4;
/// The fly-mode probe: tries for a latched tap before the fly toggle.
const PROBE_TRIES: u32 = 12;

/// The Jump key the script presses: the action map's own first binding.
pub(super) fn jump_key() -> KeyCode {
    let name = eo_player::input::Action::Jump.default_keys()[0];
    assert_eq!(name, format!("{:?}", KeyCode::Space), "the script presses the Jump action's first key");
    KeyCode::Space
}

/// What the window tells the script before each frame.
pub(super) struct Seen {
    pub now_s: f64,
    pub grounded: bool,
    pub jumps_started: u64,
    pub fly_exists: bool,
    pub fly_on: bool,
    /// Frames that reached the screen so far (a covered window presents none).
    pub presented_frames: u64,
    /// The player's time drawn but not stepped, and the last frame of play's time, seconds:
    /// the next frame runs no step if their sum is short of a fixed step.
    pub accumulator_s: f64,
    pub last_frame_s: f64,
    /// `JumpCounts::inputs_on_stepless_frames` so far.
    pub stepless_jump_inputs: u64,
    /// A Jump tap waits for the next fixed step (`Player::jump_latched`).
    pub jump_latched: bool,
}

impl Seen {
    /// The coming frame is predicted to run no fixed step.
    fn stepless_next(&self) -> bool {
        self.last_frame_s > 0.0 && self.accumulator_s + self.last_frame_s < eo_player::tuning::FIXED_STEP_S * 0.9
    }
}

/// What the script asks of the window before the frame.
#[derive(Debug, PartialEq)]
pub(super) enum Act {
    Key(KeyCode, bool),
    /// Save the next presented frame (`play-frame.png`).
    Grab,
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Between,
    OneFrame,
}

#[derive(Debug)]
enum Phase {
    Warm,
    Ready,
    Measure { at: f64, jumps_before: u64, kind: Kind, release: bool, presented_before: u64, stepless_before: u64 },
    Grabbed { at: f64 },
    /// The fly-mode probe: waiting to press, pressed (next frame: latched or not), watching.
    Probe { tries: u32, aim: u32 },
    ProbePressed { tries: u32 },
    ProbeWatch { at: f64, jumps_before: u64 },
    FlyEnter { at: f64 },
    FlyTaps { at: f64, k: u32, jumps_before: u64 },
    FlyLeave { at: f64 },
    Done,
}

pub(super) struct TapScript {
    taps: u32,
    phase: Phase,
    ground_since: Option<f64>,
    phase_since: f64,
    /// Frames a `one_frame` tap has waited for a stepless frame.
    aim: u32,
    /// Each tap: its kind, whether it jumped, when, whether frames reached the screen while it
    /// was measured, and whether its press landed on a frame that ran no step.
    given: Vec<(Kind, bool, f64, bool, bool)>,
    fly: Option<serde_json::Value>,
    probe: Option<serde_json::Value>,
    failure: Option<String>,
}

impl TapScript {
    pub fn new(taps: u32) -> Self {
        Self { taps, phase: Phase::Warm, ground_since: None, phase_since: 0.0, aim: 0, given: vec![], fly: None, probe: None, failure: None }
    }

    /// The keys to feed before this frame, and whether the run is over.
    pub fn before_frame(&mut self, s: &Seen) -> Vec<Act> {
        let key = jump_key();
        self.ground_since = if s.grounded { self.ground_since.or(Some(s.now_s)) } else { None };
        let stood = self.ground_since.is_some_and(|t| s.now_s - t >= READY_S);
        let mut acts = vec![];
        match self.phase {
            Phase::Warm => {
                if s.now_s >= WARM_S && stood && s.presented_frames >= PRESENTED_BEFORE {
                    self.phase = Phase::Ready;
                    self.phase_since = s.now_s;
                } else if s.now_s > STUCK_S {
                    self.failure = Some(format!("{STUCK_S} s after start: on the ground {stood}, {} frames on screen", s.presented_frames));
                    self.phase = Phase::Done;
                }
            }
            Phase::Ready => {
                let stepless = self.given.iter().filter(|g| g.4).count();
                let n = self.given.len() as u32;
                if n >= self.taps && (stepless >= MIN_STEPLESS || n >= self.taps * MAX_TAPS_FACTOR) {
                    acts.push(Act::Grab); // on foot, standing: the HUD as the player sees it
                    self.phase = Phase::Grabbed { at: s.now_s };
                } else if stood {
                    // past the taps asked, only aimed taps (the stepless ones are short)
                    let kind = if n < self.taps && n % 2 == 0 { Kind::Between } else { Kind::OneFrame };
                    if kind == Kind::OneFrame && !s.stepless_next() && self.aim < AIM_FRAMES {
                        self.aim += 1;
                        return acts;
                    }
                    self.aim = 0;
                    acts.push(Act::Key(key, true));
                    if kind == Kind::Between {
                        acts.push(Act::Key(key, false));
                    }
                    self.phase = Phase::Measure {
                        at: s.now_s, jumps_before: s.jumps_started, kind, release: kind == Kind::OneFrame,
                        presented_before: s.presented_frames, stepless_before: s.stepless_jump_inputs,
                    };
                } else if s.now_s - self.phase_since > STUCK_S {
                    self.failure = Some(format!("tap {}: the body was not on the ground for {STUCK_S} s", self.given.len()));
                    self.phase = Phase::Done;
                }
            }
            Phase::Measure { at, jumps_before, kind, ref mut release, presented_before, stepless_before } => {
                if std::mem::take(release) {
                    acts.push(Act::Key(key, false));
                }
                if s.jumps_started > jumps_before || s.now_s - at >= MEASURE_S {
                    self.given.push((kind, s.jumps_started > jumps_before, at, s.presented_frames > presented_before, s.stepless_jump_inputs > stepless_before));
                    self.phase = Phase::Ready;
                    self.phase_since = s.now_s;
                    self.ground_since = None; // stand again before the next tap
                }
            }
            Phase::Grabbed { at } => {
                // the grabbed frame is drawn on foot; fly mode starts after it
                if s.now_s - at >= 0.25 {
                    self.phase = if s.fly_exists { Phase::Probe { tries: 0, aim: 0 } } else { Phase::Done };
                }
            }
            Phase::Probe { tries, ref mut aim } => {
                if tries >= PROBE_TRIES {
                    // no tap was latched (the latch is off, or no frame ran without a step): fly plainly
                    self.probe = Some(json!({ "tries": tries, "latched": false }));
                    acts.push(Act::Key(crate::fly::TOGGLE, true));
                    acts.push(Act::Key(crate::fly::TOGGLE, false));
                    self.phase = Phase::FlyEnter { at: s.now_s };
                } else if stood && (s.stepless_next() || *aim >= AIM_FRAMES) {
                    acts.push(Act::Key(key, true));
                    self.phase = Phase::ProbePressed { tries };
                } else if stood {
                    *aim += 1;
                }
            }
            Phase::ProbePressed { tries } => {
                acts.push(Act::Key(key, false));
                if s.jump_latched {
                    // the tap waits for a step; fly mode starts before the next frame
                    acts.push(Act::Key(crate::fly::TOGGLE, true));
                    acts.push(Act::Key(crate::fly::TOGGLE, false));
                    self.phase = Phase::ProbeWatch { at: s.now_s, jumps_before: s.jumps_started };
                } else {
                    self.ground_since = None; // it jumped (a step ran) or nothing latched: stand again
                    self.phase = Phase::Probe { tries: tries + 1, aim: 0 };
                }
            }
            Phase::ProbeWatch { at, jumps_before } => {
                if s.now_s - at >= MEASURE_S {
                    let body = s.jumps_started - jumps_before;
                    self.probe = Some(json!({ "latched": true, "fly_on": s.fly_on, "body_jumps": body }));
                    if !s.fly_on {
                        self.failure = Some("the fly-mode probe: fly mode did not start".into());
                        self.phase = Phase::Done;
                    } else {
                        self.phase = Phase::FlyTaps { at: s.now_s, k: 0, jumps_before: s.jumps_started };
                    }
                }
            }
            Phase::FlyEnter { at } => {
                if s.now_s - at >= 0.5 {
                    if !s.fly_on {
                        self.fly = Some(json!({ "entered": false }));
                        self.phase = Phase::Done;
                    } else {
                        self.phase = Phase::FlyTaps { at: s.now_s, k: 0, jumps_before: s.jumps_started };
                    }
                }
            }
            Phase::FlyTaps { at, ref mut k, jumps_before } => {
                let t = s.now_s - at;
                if *k < FLY_TAPS && t >= f64::from(*k) * FLY_GAP_S {
                    acts.push(Act::Key(key, true));
                    acts.push(Act::Key(key, false));
                    *k += 1;
                } else if *k == FLY_TAPS && t >= f64::from(FLY_TAPS) * FLY_GAP_S {
                    acts.push(Act::Key(key, true)); // then held
                    *k += 1;
                } else if *k == FLY_TAPS + 1 && t >= f64::from(FLY_TAPS) * FLY_GAP_S + FLY_HOLD_S {
                    acts.push(Act::Key(key, false));
                    *k += 1;
                } else if *k == FLY_TAPS + 2 && t >= f64::from(FLY_TAPS) * FLY_GAP_S + FLY_HOLD_S + MEASURE_S {
                    let body = s.jumps_started - jumps_before;
                    self.fly = Some(json!({ "entered": true, "jump_key_taps": FLY_TAPS, "jump_key_holds": 1, "body_jumps": body }));
                    acts.push(Act::Key(crate::fly::TOGGLE, true));
                    acts.push(Act::Key(crate::fly::TOGGLE, false));
                    self.phase = Phase::FlyLeave { at: s.now_s };
                }
            }
            Phase::FlyLeave { at } => {
                if s.now_s - at >= 0.5 {
                    if s.fly_on {
                        self.failure = Some("fly mode did not end on the toggle key".into());
                    }
                    self.phase = Phase::Done;
                }
            }
            Phase::Done => {}
        }
        if matches!(self.phase, Phase::Done) {
            acts.push(Act::Exit);
        }
        acts
    }

    /// The script's report; `latch` decides the verdict: with `--latch-taps` every tap jumps
    /// and at least `MIN_STEPLESS` of them landed on frames that ran no step (fewer: the run
    /// proves nothing about such frames, and fails); in fly mode, and after the fly-mode probe,
    /// no Jump key ever makes the body jump.
    pub fn report(&self, latch: bool) -> (serde_json::Value, bool) {
        let count = |k: Kind| self.given.iter().filter(|g| g.0 == k).count();
        let jumped = |k: Kind| self.given.iter().filter(|g| g.0 == k && g.1).count();
        let all = self.given.len();
        let all_jumped = self.given.iter().filter(|g| g.1).count();
        let stepless = self.given.iter().filter(|g| g.4).count();
        let stepless_jumped = self.given.iter().filter(|g| g.4 && g.1).count();
        let no_body_jump = |v: &Option<serde_json::Value>| v.as_ref().is_none_or(|f| f["body_jumps"].as_u64().is_none_or(|b| b == 0));
        let fly_ok = no_body_jump(&self.fly) && no_body_jump(&self.probe);
        let conclusive = stepless >= MIN_STEPLESS;
        let taps_ok = all as u32 >= self.taps && (!latch || (all_jumped == all && conclusive));
        let ok = self.failure.is_none() && taps_ok && fly_ok;
        let misses: Vec<_> = self.given.iter().enumerate().filter(|g| !g.1.1).take(12)
            .map(|(i, g)| json!({ "tap": i, "kind": if g.0 == Kind::Between { "between" } else { "one_frame" }, "at_s": g.2, "stepless": g.4 })).collect();
        (
            json!({
                "taps": self.taps, "given": all, "jumped": all_jumped,
                "on_stepless_frames": { "given": stepless, "jumped": stepless_jumped, "needed": MIN_STEPLESS },
                "given_on_screen": self.given.iter().filter(|g| g.3).count(),
                "between": { "given": count(Kind::Between), "jumped": jumped(Kind::Between) },
                "one_frame": { "given": count(Kind::OneFrame), "jumped": jumped(Kind::OneFrame) },
                "misses": misses, "fly": self.fly, "fly_probe": self.probe, "failure": self.failure,
                "verdict": if !ok && latch && !conclusive { "FAIL (inconclusive: too few taps on frames with no step)" }
                    else if !ok { "FAIL" } else if latch { "PASS" } else { "PASS (off: the losses are reported, not judged; fly checked)" },
            }),
            ok,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for the window and `Player::advance` at a frame time: the accumulator, the
    /// steps, the latch, and fly mode (whose toggle drops a latched tap unless `leak`).
    struct Sim {
        latch: bool,
        leak: bool,
        t: f64,
        acc: f64,
        last: f64,
        pending: bool,
        fly_on: bool,
        jumps: u64,
        stepless_inputs: u64,
        keys: Vec<(KeyCode, bool, f64)>,
    }

    impl Sim {
        fn new(latch: bool, leak: bool) -> Self {
            Self { latch, leak, t: 0.0, acc: 0.0, last: 0.0, pending: false, fly_on: false, jumps: 0, stepless_inputs: 0, keys: vec![] }
        }

        /// Runs the script to its end at `fps`; its report.
        fn run(mut self, taps: u32, fps: f64) -> (serde_json::Value, bool, Vec<(KeyCode, bool, f64)>) {
            let mut sc = TapScript::new(taps);
            let dt = 1.0 / fps;
            let mut ended = false;
            while self.t < 600.0 && !ended {
                let seen = Seen {
                    now_s: self.t, grounded: true, jumps_started: self.jumps, fly_exists: true, fly_on: self.fly_on,
                    presented_frames: (self.t * fps) as u64, accumulator_s: self.acc, last_frame_s: self.last,
                    stepless_jump_inputs: self.stepless_inputs, jump_latched: self.pending,
                };
                let mut edge = false;
                for a in sc.before_frame(&seen) {
                    match a {
                        Act::Key(k, down) => {
                            self.keys.push((k, down, self.t));
                            edge |= k == jump_key() && down && !self.fly_on;
                            if k == crate::fly::TOGGLE && down {
                                self.fly_on = !self.fly_on;
                                if !self.leak {
                                    self.pending = false;
                                }
                            }
                        }
                        Act::Exit => ended = true,
                        Act::Grab => {}
                    }
                }
                // `Player::advance`
                self.acc += dt;
                let mut n = 0;
                self.pending |= self.latch && edge;
                while self.acc >= eo_player::tuning::FIXED_STEP_S - 1e-9 {
                    self.acc -= eo_player::tuning::FIXED_STEP_S;
                    if n == 0 && (std::mem::take(&mut self.pending) || edge) {
                        self.jumps += 1;
                    }
                    n += 1;
                }
                self.stepless_inputs += u64::from(edge && n == 0);
                self.last = dt;
                self.t += dt;
            }
            assert!(ended, "the script ended");
            let (r, ok) = sc.report(self.latch);
            (r, ok, self.keys)
        }
    }

    /// At 144 fps the script taps both kinds on standing ground, aims its one-frame taps at
    /// frames with no step until enough landed there, probes fly mode and ends: on, every tap
    /// jumps and the run passes; off, the stepless taps are lost.
    #[test]
    fn the_tap_script_aims_at_stepless_frames_then_flies_and_ends() {
        let (r, ok, keys) = Sim::new(true, false).run(4, 144.0);
        assert!(ok, "{r}");
        assert!(r["on_stepless_frames"]["given"].as_u64() >= Some(MIN_STEPLESS as u64), "{r}");
        assert_eq!(r["fly"]["body_jumps"], 0);
        assert_eq!(r["fly_probe"]["latched"], true, "{r}");
        assert_eq!(r["fly_probe"]["body_jumps"], 0);
        let space: Vec<_> = keys.iter().filter(|k| k.0 == KeyCode::Space).collect();
        assert_eq!(space[0].2, space[1].2, "a between tap's press and release on one frame");
        assert!(space[0].2 >= WARM_S);
        let (r, _, _) = Sim::new(false, false).run(4, 144.0);
        assert_eq!(r["on_stepless_frames"]["jumped"], 0, "off: {r}");
        assert!(r["on_stepless_frames"]["given"].as_u64() >= Some(MIN_STEPLESS as u64), "off: {r}");
    }

    /// The checks find their faults: a fly toggle that keeps a latched tap (the body jumps under
    /// the flight); a run whose frames never lack a step (60 fps exactly) is inconclusive, not
    /// a pass.
    #[test]
    fn the_tap_script_fails_a_fly_leak_and_a_run_with_no_stepless_frame() {
        let (r, ok, _) = Sim::new(true, true).run(4, 144.0);
        assert!(!ok, "{r}");
        assert_eq!(r["fly_probe"]["body_jumps"], 1, "{r}");
        let (r, ok, _) = Sim::new(true, false).run(4, 1.0 / eo_player::tuning::FIXED_STEP_S);
        assert!(!ok, "{r}");
        assert!(r["verdict"].as_str().is_some_and(|v| v.contains("inconclusive")), "{r}");
    }
}
