//! Client-side prediction and server reconciliation of the local player.
//!
//! The client steps its own player at once with every input it sends (no
//! waiting a round trip), keeps each unacknowledged input with the position
//! it predicted, and compares with what the server reports for the same
//! input sequence. Because the step is deterministic and the client steps
//! with the quantised input the server receives, the two agree bit for bit
//! in the normal case and nothing is corrected. When they do not (the
//! server substituted a lost input, or the worlds differ), the server sends
//! its whole player state after input `k`; the client puts its player in
//! that state and replays inputs `k+1..` again. The jump that makes on
//! screen is not shown at once: the drawn body and camera carry an offset
//! that decays over `SMOOTH_S`.
//!
//! (`--crash-crumple` on the server, `game::fold_cars`) A crash takes several steps and is
//! no part of the player state: how far the metal is in is kept with each input, and a
//! correction goes back to it before it replays. Without that the replayed car would meet a
//! front already folded, and run on.

use crate::game::{check_of, step_player_in_weather};
use crate::snapshot::{Correction, Own};
use crate::wire::{NetInput, read_player_state};
use eo_player::crash_marks::Dent;
use eo_player::crumple::Moment;
use eo_player::damage::PLAYER_KEY;
use eo_player::world::CollisionWorld;
use eo_player::{Player, StepInput};
use glam::DVec3;
use std::collections::VecDeque;
use std::time::Instant;

pub const STEP_S: f64 = eo_player::tuning::FIXED_STEP_S;
/// The visible correction decays with this time constant.
pub const SMOOTH_S: f64 = 0.1;
/// Fixed steps one drawn frame may catch up at most.
pub const MAX_STEPS_PER_FRAME: usize = 8;
/// A correction that moves the player farther than this is an arrival (fast
/// travel): drawn at once, not glided over the city.
pub const TELEPORT_M: f64 = 30.0;

struct Hist {
    seq: u32,
    input: NetInput,
    pos_mm: [i32; 3],
    /// The crashes under way after it.
    crashes: Option<Box<Moment>>,
}

#[derive(Clone, Debug, Default)]
pub struct PredictStats {
    pub steps: u64,
    pub corrections: u64,
    pub replayed_steps: u64,
    pub replay_ms_max: f64,
    /// |server - predicted| at each acknowledged input, mm (after any correction).
    pub error_mm: Vec<f64>,
    /// The visible jump each correction would have made, m (before smoothing).
    pub correction_m: Vec<f64>,
    /// Corrections that were arrivals (no smoothing).
    pub arrivals: u64,
}

pub struct Predictor {
    pub player: Player,
    pub cw: CollisionWorld,
    /// The last input sequence stepped.
    pub seq: u32,
    pub weather: crate::weather::RoadWeather,
    history: VecDeque<Hist>,
    /// The crashes under way after the last input forgotten.
    acked_crashes: Option<Box<Moment>>,
    acc: f64,
    tap_jump: bool,
    tap_toggle: bool,
    tap_shift: bool,
    tap_interact: bool,
    /// Drawn offset left by the last correction (decays to zero).
    pub smooth: DVec3,
    /// The newest correction applied.
    pub applied: u16,
    pub stats: PredictStats,
}

impl Predictor {
    /// Offline prediction starts in the default clear weather.
    pub fn new(player: Player, cw: CollisionWorld, seq: u32) -> Self {
        Self::with_weather(player, cw, seq, Default::default())
    }

    pub fn with_weather(mut player: Player, cw: CollisionWorld, seq: u32, weather: crate::weather::WeatherEpoch) -> Self {
        let mut weather = crate::weather::RoadWeather::new(weather);
        player.set_weather(weather.at(seq));
        Self { player, cw, seq, weather, history: VecDeque::new(), acked_crashes: None, acc: 0.0, tap_jump: false, tap_toggle: false, tap_shift: false, tap_interact: false, smooth: DVec3::ZERO, applied: 0, stats: PredictStats::default() }
    }

    /// Reset to a player rebuilt from the state the server sent (a reconnect),
    /// in the world it was rebuilt in.
    pub fn reset(&mut self, player: Player, cw: CollisionWorld, seq: u32) {
        self.reset_with_weather(player, cw, seq, self.weather.epoch);
    }

    pub fn reset_with_weather(&mut self, player: Player, cw: CollisionWorld, seq: u32, weather: crate::weather::WeatherEpoch) {
        let stats = std::mem::take(&mut self.stats);
        *self = Self::with_weather(player, cw, seq, weather);
        self.stats = stats;
    }

    /// One drawn frame: run the fixed steps due with this frame's input (taps
    /// act on the first step that runs), streaming the collision tiles after.
    /// The new inputs are appended to `out` to be sent.
    pub fn frame(&mut self, input: &StepInput, dt: f64, out: &mut Vec<(u32, NetInput)>) -> usize {
        self.acc += dt.clamp(0.0, 0.25);
        self.tap_jump |= input.jump;
        self.tap_shift |= input.shift_direction;
        self.tap_toggle |= input.vehicle_toggle;
        self.tap_interact |= input.interact;
        let mut n = 0;
        while self.acc >= STEP_S - 1e-9 {
            self.acc -= STEP_S;
            let mut s = *input;
            s.jump = std::mem::take(&mut self.tap_jump);
            s.shift_direction = std::mem::take(&mut self.tap_shift);
            s.vehicle_toggle = std::mem::take(&mut self.tap_toggle);
            s.interact = std::mem::take(&mut self.tap_interact);
            let q = NetInput::quantize(&s, self.player.yaw);
            self.seq = self.seq.wrapping_add(1);
            step_player_in_weather(&mut self.player, &mut self.cw, &q, self.seq, &mut self.weather);
            let c = check_of(self.seq, &self.player, &self.cw);
            self.history.push_back(Hist { seq: self.seq, input: q, pos_mm: c.pos_mm, crashes: self.cw.damage.crumple.moment() });
            if self.history.len() > 600 {
                self.history.pop_front();
            }
            out.push((self.seq, q));
            self.stats.steps += 1;
            n += 1;
            if n >= MAX_STEPS_PER_FRAME {
                self.acc = self.acc.min(STEP_S);
                break;
            }
        }
        let p = self.player.position(&self.cw);
        self.cw.pump(p);
        n
    }

    /// The check of the newest predicted step (sent with the inputs).
    pub fn check(&self) -> Option<crate::wire::Check> {
        self.history.back().map(|h| crate::wire::Check { seq: h.seq, pos_mm: h.pos_mm, driving: matches!(self.player.mode, eo_player::Mode::Driving(_)) })
    }

    /// What the server reported for this client's player: the error metric,
    /// and inputs it has run are forgotten.
    pub fn on_own(&mut self, own: &Own) {
        if let Some(h) = self.history.iter().find(|h| h.seq == own.ack_input) {
            let d = (0..3).map(|k| ((h.pos_mm[k] - own.check.pos_mm[k]) as f64).powi(2)).sum::<f64>().sqrt();
            self.stats.error_mm.push(d);
        }
        while self.history.front().is_some_and(|h| h.seq <= own.ack_input) {
            self.acked_crashes = self.history.pop_front().and_then(|h| h.crashes);
        }
    }

    /// The settled dents of the player's car `car` as the server sent them: its front stands
    /// there, and folds on only past them.
    pub fn know_dents(&mut self, car: usize, dents: Vec<Dent>) {
        self.cw.damage.tell(PLAYER_KEY | car as u64, dents);
    }

    /// Apply a correction (once): the server's state after input `c.seq`,
    /// then every later input again. Returns the visible jump, metres.
    pub fn correct(&mut self, c: &Correction) -> Option<f64> {
        if c.id == 0 || (c.id.wrapping_sub(self.applied) as i16) <= 0 {
            return None;
        }
        let state = read_player_state(&c.state).ok()?;
        let t0 = Instant::now();
        let before = self.player.position(&self.cw) + self.smooth;
        self.player.set_state(&mut self.cw, &state);
        let crashes = self.history.iter().find(|h| h.seq == c.seq).map_or(&self.acked_crashes, |h| &h.crashes);
        self.cw.damage.crumple.go_back(crashes.as_deref());
        // A state somewhere this world has no ground yet (an arrival): its
        // tiles in, and the broad phase told, before the first replayed step.
        let at = self.player.position(&self.cw);
        if self.cw.ensure_step_tiles(at) > 0 {
            self.cw.physics.detect_collisions(&(), &());
        }
        self.weather.epoch = c.weather;
        self.player.set_weather(self.weather.at(c.seq));
        let replayed = self.replay_after(c.seq);
        let after = self.player.position(&self.cw);
        self.finish_correction(c, before, after, replayed, t0)
    }

    /// An arrival prepared off the render thread: the player rebuilt from
    /// the correction's state in a world already loaded round it
    /// (`game::rebuild_player`), then every later input replayed there.
    pub fn adopt(&mut self, player: Player, cw: CollisionWorld, c: &Correction) -> Option<f64> {
        if c.id == 0 || (c.id.wrapping_sub(self.applied) as i16) <= 0 {
            return None;
        }
        let t0 = Instant::now();
        let before = self.player.position(&self.cw) + self.smooth;
        self.player = player;
        let old = std::mem::replace(&mut self.cw, cw);
        self.cw.damage.take_over(old.damage);
        self.weather.epoch = c.weather;
        self.player.set_weather(self.weather.at(c.seq));
        let replayed = self.replay_after(c.seq);
        let after = self.player.position(&self.cw);
        self.finish_correction(c, before, after, replayed, t0)
    }

    fn replay_after(&mut self, seq: u32) -> u64 {
        let mut replayed = 0;
        for h in self.history.iter_mut() {
            if h.seq < seq {
                continue;
            }
            if h.seq == seq {
                // The server's own state at that input is what the client now holds for it.
                h.pos_mm = check_of(h.seq, &self.player, &self.cw).pos_mm;
                continue;
            }
            step_player_in_weather(&mut self.player, &mut self.cw, &h.input, h.seq, &mut self.weather);
            h.pos_mm = check_of(h.seq, &self.player, &self.cw).pos_mm;
            h.crashes = self.cw.damage.crumple.moment();
            replayed += 1;
        }
        replayed
    }

    fn finish_correction(&mut self, c: &Correction, before: DVec3, after: DVec3, replayed: u64, t0: Instant) -> Option<f64> {
        self.smooth = before - after;
        if self.smooth.length() > TELEPORT_M {
            // An arrival: a cut, not a glide over the city.
            self.smooth = DVec3::ZERO;
            self.stats.arrivals += 1;
        }
        self.applied = c.id;
        let jump = self.smooth.length();
        self.stats.corrections += 1;
        self.stats.replayed_steps += replayed;
        self.stats.correction_m.push(jump);
        self.stats.replay_ms_max = self.stats.replay_ms_max.max(t0.elapsed().as_secs_f64() * 1e3);
        Some(jump)
    }

    /// The drawn offset this frame (decaying), metres.
    pub fn offset(&mut self, dt: f64) -> DVec3 {
        self.smooth *= (-dt / SMOOTH_S).exp();
        if self.smooth.length() < 1e-4 {
            self.smooth = DVec3::ZERO;
        }
        self.smooth
    }

    pub fn unacked(&self) -> usize {
        self.history.len()
    }
}
