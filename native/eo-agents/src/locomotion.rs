//! Unified biomechanical locomotion controller shared by the player, remote
//! players, and street NPCs (`--people-gait`).
//!
//! Turns ground position, facing, speed, posture (crouch / airborne) and a
//! standing clip choice into a `GpuAgent`'s orientation, `anim`, `clip`,
//! `clip_phase` and explicit blend weight (`steer = 1.0 + w`):
//!
//! * Smooth speed easing (asymmetric rise/fall) so starts and stops never snap
//!   in a single frame.
//! * Displacement-matched cycle odometer divided by the active blended stride,
//!   eliminating foot skating across slowdowns, slopes, jogs, runs, and sprints.
//! * Passing-point stop settle (`0.25` or `0.75`, where the swing foot passes
//!   under the hips) as the walk fades into standing, preventing scissored stops.
//! * Stepping turns when rotating in place (`|yaw_rate| > 0.70 rad/s`).
//! * Continuous phase-locked multi-gait blending across Idle <-> Walk <-> Jog
//!   <-> Run <-> Sprint (and Crouch Idle <-> Crouch Walk), using slot-0-to-slot-0
//!   blending (`clip = CLIP_WALK`) with zero extra GPU fetches.
//! * Dynamic body inclination: centripetal turn bank into curves and subtle
//!   acceleration/braking pitch, plus brief landing knee-absorption after jumps.

use crate::motion::MotionMeta;
use crate::{CLIP_IDLE, CLIP_WALK};
use glam::{Quat, Vec3};

/// Asymmetric speed easing time constants (seconds).
pub const RISE_S: f64 = 0.11;
pub const FALL_S: f64 = 0.22;
/// Speed below which a stopping walker glides to a passing point, m/s.
const STOP_TARGET_MPS: f64 = 0.12;
/// Cycle phases where the swing foot passes beside the stance foot under the hips.
pub const STOP_PHASES: [f64; 2] = [0.25, 0.75];
/// Stationary yaw-rate threshold for stepping turns, rad/s.
const TURN_STEP_RAD_PER_S: f64 = 0.70;
const TURN_FOOTWORK_M_PER_RAD: f64 = 0.22;
/// Human walk-to-jog, jog-to-run, and run-to-sprint transition speed bands (m/s).
const WALK_TO_JOG_LO: f64 = 2.15;
const WALK_TO_JOG_HI: f64 = 2.85;
const JOG_TO_RUN_LO: f64 = 2.95;
const JOG_TO_RUN_HI: f64 = 4.75;
const RUN_TO_SPRINT_LO: f64 = 4.90;
const RUN_TO_SPRINT_HI: f64 = 7.05;

/// Encode an explicit `[0, 1]` blend weight into `GpuAgent::steer`.
/// `agents_common.wgsl`, `people_contact.wgsl`, `people_capsules.wgsl`, and
/// `rig::joint_rows` interpret `steer >= 1.0` as `ww = clamp(steer - 1.0, 0, 1)`.
#[inline]
pub fn encode_blend(w: f32) -> f32 {
    1.0 + w.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_angle(a: f64) -> f64 {
    (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// One frame's inputs to [`LocomotionState::step`].
#[derive(Clone, Copy, Debug)]
pub struct LocomotionInput {
    /// World horizontal position `[x, z]` in metres (for exact odometer).
    pub pos_xz: [f64; 2],
    /// Facing yaw (radians; forward = `(sin yaw, 0, cos yaw)`).
    pub yaw: f64,
    /// Instantaneous ground speed, m/s (kept intact on `GpuAgent::speed` for TAA).
    pub speed: f64,
    /// Frame delta time, seconds.
    pub dt: f64,
    /// Visual scale factor (`eo_data::groundscale::people()` * body height scale).
    pub scale: f32,
    /// Person pool index into `MotionMeta::person_group`.
    pub pool: usize,
    /// Base walk style index in slot 0 (e.g. `0` Neutral for player, or walker's picked style).
    pub walk_style: usize,
    /// Optional preferred jog style index in slot 0 (falls back to `MotionMeta::jog_style`).
    pub jog_style: Option<usize>,
    /// Optional preferred fast-run style index in slot 0 (falls back to `MotionMeta::run_style`).
    pub run_style: Option<usize>,
    /// Optional preferred full-sprint style index in slot 0 (falls back to `MotionMeta::sprint_style`).
    pub sprint_style: Option<usize>,
    /// Standing slot (`1..=3`) and normalized phase (`0..1`) when stopped / blending from stand.
    pub stand_clip: u32,
    pub stand_phase: f32,
    /// Optional crouch-idle slot and phase (`Family::Sit`) used when `crouching` is true.
    pub crouch_idle: Option<(u32, f32)>,
    /// Posture flags.
    pub crouching: bool,
    pub airborne: bool,
    /// Allow turning-in-place footwork (disabled during emotes / talking poses).
    pub allow_turn_step: bool,
    /// Allow centripetal turn bank & acceleration pitch.
    pub allow_lean: bool,
}

impl Default for LocomotionInput {
    fn default() -> Self {
        Self {
            pos_xz: [0.0, 0.0],
            yaw: 0.0,
            speed: 0.0,
            dt: 1.0 / 60.0,
            scale: 1.0,
            pool: 0,
            walk_style: 0,
            jog_style: None,
            run_style: None,
            sprint_style: None,
            stand_clip: CLIP_IDLE,
            stand_phase: 0.0,
            crouch_idle: None,
            crouching: false,
            airborne: false,
            allow_turn_step: true,
            allow_lean: true,
        }
    }
}

/// Computed pose fields ready to write onto a `GpuAgent`.
#[derive(Clone, Copy, Debug)]
pub struct LocomotionOutput {
    pub rot: [f32; 4],
    pub anim: f32,
    pub steer: f32,
    pub clip: u32,
    pub clip_phase: f32,
    /// Active primary slot-0 style index (for diagnostics / `WalkerSlot`).
    pub active_style: usize,
    /// Active cycle phase `0..1` (0 = left heel strike).
    pub phase: f64,
    /// Blended stride of the active gait(s), metres.
    pub stride_m: f32,
    /// Whether the character is currently stepping through an on-the-spot turn.
    pub stepping_turn: bool,
}

/// Persistent per-character locomotion state.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocomotionState {
    pub phase: f64,
    pub shown_speed: f64,
    pub yaw_rate: f64,
    pub accel_fwd: f64,
    pub roll_z: f64,
    pub pitch_x: f64,
    pub stepping_turn: bool,
    last_pos: Option<[f64; 2]>,
    last_yaw: Option<f64>,
    last_speed: f64,
    stop_at: Option<f64>,
    was_airborne: bool,
    air_phase: f64,
    land_timer: f64,
    initialized: bool,
    /// (`--player-stance`) the body was fully walking at the last step.
    pub stance_walking: bool,
}

impl LocomotionState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Seed initial cycle phase (e.g. from a walker's deterministic offset) before first step.
    pub fn seed_phase(&mut self, phase: f64) {
        self.phase = phase.rem_euclid(1.0);
    }

    /// Advance locomotion by one frame and return shader-ready pose fields.
    pub fn step(&mut self, mo: &MotionMeta, inp: &LocomotionInput) -> LocomotionOutput {
        let dt = inp.dt.clamp(0.0, 0.25);
        let scale = (inp.scale as f64).max(0.25);
        let target_speed = if inp.airborne {
            self.shown_speed
        } else {
            inp.speed.max(0.0)
        };

        // 1. Asymmetric speed easing (snap on very first observation so spawn starts settled).
        if !self.initialized {
            self.initialized = true;
            self.shown_speed = target_speed;
            self.last_pos = Some(inp.pos_xz);
            self.last_yaw = Some(inp.yaw);
            self.last_speed = target_speed;
            self.was_airborne = inp.airborne;
        } else if dt > 0.0 {
            let tau = if target_speed > self.shown_speed { RISE_S } else { FALL_S };
            let a = 1.0 - (-dt / tau).exp();
            self.shown_speed += (target_speed - self.shown_speed) * a;
        }

        // 2. Yaw rate & forward acceleration estimation.
        let mut step_dist = self.shown_speed * dt;
        if let Some(prev_p) = self.last_pos {
            let moved = (inp.pos_xz[0] - prev_p[0]).hypot(inp.pos_xz[1] - prev_p[1]);
            // Use actual rendered horizontal travel when continuous (not teleported),
            // eliminating foot skating on slowdowns, slopes, and crowd passing.
            if dt > 0.0 && moved < 3.0 && target_speed > STOP_TARGET_MPS && !inp.airborne {
                let cap = (target_speed.max(self.shown_speed) * 1.35 + 0.25) * dt;
                step_dist = moved.min(cap);
            }
        }
        if dt > 0.0 {
            if let Some(y0) = self.last_yaw {
                let raw_rate = wrap_angle(inp.yaw - y0) / dt;
                // Ignore teleport yaw jumps (> 20 rad/s).
                if raw_rate.abs() < 20.0 {
                    let ay = 1.0 - (-dt / 0.09).exp();
                    self.yaw_rate += (raw_rate - self.yaw_rate) * ay;
                }
            }
            let raw_acc = ((target_speed - self.last_speed) / dt).clamp(-12.0, 12.0);
            let aa = 1.0 - (-dt / 0.14).exp();
            self.accel_fwd += (raw_acc - self.accel_fwd) * aa;
        }
        self.last_pos = Some(inp.pos_xz);
        self.last_yaw = Some(inp.yaw);
        self.last_speed = target_speed;

        // 3. Takeoff & landing tracking.
        if inp.airborne && !self.was_airborne {
            // Freeze near an athletic mid-stride airborne split (0.16 or 0.66).
            let d0 = (self.phase - 0.16).rem_euclid(1.0).min((0.16 - self.phase).rem_euclid(1.0));
            let d1 = (self.phase - 0.66).rem_euclid(1.0).min((0.66 - self.phase).rem_euclid(1.0));
            self.air_phase = if d0 <= d1 { 0.16 } else { 0.66 };
        }
        if !inp.airborne && self.was_airborne {
            self.land_timer = 0.18;
        }
        self.was_airborne = inp.airborne;
        if self.land_timer > 0.0 {
            self.land_timer = (self.land_timer - dt).max(0.0);
        }

        // 4. Turning on the spot -> gentle stepping footwork instead of spinning on planted feet.
        self.stepping_turn = inp.allow_turn_step
            && !inp.airborne
            && self.shown_speed < 0.28
            && self.yaw_rate.abs() > TURN_STEP_RAD_PER_S;
        let footwork = if self.stepping_turn {
            (self.yaw_rate.abs() * TURN_FOOTWORK_M_PER_RAD).min(0.55)
        } else {
            0.0
        };
        let v_eff = self.shown_speed.max(footwork);
        if self.stepping_turn {
            step_dist = step_dist.max(footwork * dt);
        }

        // 5. Select active gait pair `(style_a_or_stand, style_b, blend_w)` and blended stride.
        let multi_gait = mo.realistic_gait || mo.npc_hero_gait;
        let base_walk = inp.walk_style.min(mo.styles.len().saturating_sub(1));
        let jog_style = inp.jog_style.or(mo.jog_style).unwrap_or(base_walk);
        let run_style = inp.run_style.or(mo.run_style).unwrap_or(jog_style);
        let sprint_style = inp.sprint_style.or(mo.sprint_style).unwrap_or(run_style);
        let crouch_style = mo.crouch_style.unwrap_or(base_walk);
        let stride_of = |st: usize| -> f64 { (mo.walk_of(inp.pool, st)[0] as f64 * scale).max(0.35) };

        let (pair_clip, pair_style_a, pair_style_b, mut blend_w, active_stride) = if inp.airborne {
            // Mid-air athletic split pose from jog/run cycle.
            let st = if self.shown_speed > 3.5 { run_style } else { jog_style };
            (inp.stand_clip, None, st, 1.0, stride_of(st))
        } else if inp.crouching {
            let (c_clip, _c_phase) = inp.crouch_idle.unwrap_or((inp.stand_clip, inp.stand_phase));
            let w = smoothstep(0.08, 0.42, v_eff);
            (c_clip, None, crouch_style, w, stride_of(crouch_style))
        } else if v_eff < WALK_TO_JOG_LO || !multi_gait || jog_style == base_walk {
            let w = smoothstep(0.08, 0.58, v_eff);
            (inp.stand_clip, None, base_walk, w, stride_of(base_walk))
        } else if v_eff < WALK_TO_JOG_HI {
            let w = smoothstep(WALK_TO_JOG_LO, WALK_TO_JOG_HI, v_eff);
            let s = stride_of(base_walk) * (1.0 - w) + stride_of(jog_style) * w;
            (CLIP_WALK, Some(base_walk), jog_style, w, s)
        } else if v_eff < JOG_TO_RUN_LO || run_style == jog_style {
            (inp.stand_clip, None, jog_style, 1.0, stride_of(jog_style))
        } else if v_eff < JOG_TO_RUN_HI {
            let w = smoothstep(JOG_TO_RUN_LO, JOG_TO_RUN_HI, v_eff);
            let s = stride_of(jog_style) * (1.0 - w) + stride_of(run_style) * w;
            (CLIP_WALK, Some(jog_style), run_style, w, s)
        } else if v_eff < RUN_TO_SPRINT_LO || sprint_style == run_style {
            (inp.stand_clip, None, run_style, 1.0, stride_of(run_style))
        } else {
            let w = smoothstep(RUN_TO_SPRINT_LO, RUN_TO_SPRINT_HI, v_eff);
            let s = stride_of(run_style) * (1.0 - w) + stride_of(sprint_style) * w;
            (CLIP_WALK, Some(run_style), sprint_style, w, s)
        };

        // 6. Advance gait cycle phase (odometer + passing-point stop settle + airborne ease).
        if inp.airborne {
            // Ease smoothly toward the athletic mid-air split phase.
            let diff = ((self.air_phase - self.phase + 0.5).rem_euclid(1.0)) - 0.5;
            self.phase = (self.phase + diff * (1.0 - (-dt / 0.10).exp())).rem_euclid(1.0);
            self.stop_at = None;
        } else {
            let mut dphase = step_dist / active_stride;
            if target_speed < STOP_TARGET_MPS && self.shown_speed < 0.65 && !self.stepping_turn {
                let p = self.phase;
                let goal = *self.stop_at.get_or_insert_with(|| {
                    STOP_PHASES
                        .iter()
                        .copied()
                        .find(|&sp| sp > p)
                        .unwrap_or(STOP_PHASES[0])
                });
                let left = (goal - self.phase).rem_euclid(1.0);
                dphase = if left < 1e-4 || left > 0.75 {
                    0.0
                } else {
                    dphase.max(0.85 * dt).min(left)
                };
            } else {
                self.stop_at = None;
            }
            self.phase = (self.phase + dphase).rem_euclid(1.0);
        }

        // 7. Compute final `(clip, clip_phase, anim, steer)`.
        let mut clip = pair_clip;
        let mut clip_phase = if let Some(st_a) = pair_style_a {
            mo.walk_anim(st_a, self.phase)
        } else if inp.crouching {
            inp.crouch_idle.map(|(_, cp)| cp).unwrap_or(inp.stand_phase)
        } else {
            inp.stand_phase
        };
        let anim = if mo.styled() {
            mo.walk_anim(pair_style_b, self.phase)
        } else {
            self.phase as f32
        };

        // Brief landing knee-absorption crouch pulse when touching down at low speed.
        if self.land_timer > 0.0 && !inp.airborne && !inp.crouching && pair_style_a.is_none() {
            if let Some((c_clip, c_phase)) = inp.crouch_idle {
                if self.shown_speed < 1.2 {
                    let pulse = (self.land_timer / 0.18).sin().max(0.0) * 0.28;
                    clip = c_clip;
                    clip_phase = c_phase;
                    blend_w = (blend_w * (1.0 - pulse)).clamp(0.0, 1.0);
                }
            }
        }

        // 8. Dynamic body inclination (centripetal turn bank + acceleration/braking pitch).
        // Right-handed +X left, +Y up, +Z forward:
        // - yaw_rate > 0 turns left -> lean top (+Y) toward +X (left) => negative roll_z.
        // - accel_fwd > 0 accelerates forward -> lean top (+Y) toward +Z => positive pitch_x.
        let (want_roll, want_pitch) = if inp.allow_lean && !inp.airborne {
            let speed_gate = (self.shown_speed / 1.2).clamp(0.0, 1.0);
            let r = -(self.shown_speed * self.yaw_rate / 9.81 * 0.55 * speed_gate).clamp(-0.15, 0.15);
            let p_acc = (self.accel_fwd * 0.014 * speed_gate).clamp(-0.06, 0.08);
            let p_land = if self.land_timer > 0.0 {
                (self.land_timer / 0.18).sin().max(0.0) * 0.045
            } else {
                0.0
            };
            // (`--people-alive`) a walker stays upright: 3.5 degrees at most
            let most = if crate::alive::on() { 0.06 } else { 1.0 };
            (r.clamp(-most, most), (p_acc + p_land).clamp(-most, most))
        } else {
            (0.0, 0.0)
        };
        if dt > 0.0 {
            let al = 1.0 - (-dt / 0.10).exp();
            self.roll_z += (want_roll - self.roll_z) * al;
            self.pitch_x += (want_pitch - self.pitch_x) * al;
        }
        let rot = (Quat::from_rotation_y(inp.yaw as f32)
            * Quat::from_rotation_z(self.roll_z as f32)
            * Quat::from_rotation_x(self.pitch_x as f32))
            .normalize();

        let active_style = if blend_w >= 0.5 {
            pair_style_b
        } else {
            pair_style_a.unwrap_or(pair_style_b)
        };

        LocomotionOutput {
            rot: rot.to_array(),
            anim,
            steer: encode_blend(blend_w as f32),
            clip,
            clip_phase,
            active_style,
            phase: self.phase,
            stride_m: active_stride as f32,
            stepping_turn: self.stepping_turn,
        }
    }
}

/// Helper to check whether a world-space vector tilts toward the character's
/// local left (`+X`) or forward (`+Z`) — used by biomechanics unit tests.
pub fn local_up(rot: [f32; 4], yaw: f32) -> Vec3 {
    let q = Quat::from_array(rot);
    Quat::from_rotation_y(-yaw) * (q * Vec3::Y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{GaitKind, StyleMeta, WALK_FRAMES};

    fn test_meta() -> MotionMeta {
        let mut m = MotionMeta {
            walk: "100style".into(),
            walk_frames: WALK_FRAMES,
            realistic_gait: true,
            ..Default::default()
        };
        let specs = [
            ("Neutral", GaitKind::Walk, 1.40, 1.07),
            ("Rushed", GaitKind::Walk, 1.47, 2.26),
            ("NeutralJog", GaitKind::Jog, 1.76, 2.19),
            ("RushedRun", GaitKind::Run, 2.49, 4.53),
            ("RushedSprint", GaitKind::Sprint, 2.98, 6.31),
            ("Crouched", GaitKind::Crouch, 0.85, 0.74),
        ];
        m.styles = specs
            .iter()
            .map(|(n, k, s, v)| StyleMeta {
                name: (*n).into(),
                kind: *k,
                stride: *s,
                speed: *v,
                ..Default::default()
            })
            .collect();
        m.group_walk = vec![specs.iter().map(|(_, _, s, v)| [*s, *v]).collect()];
        m.person_group = vec![0];
        m.slot_frames = [specs.len() as u32 * (WALK_FRAMES + 1), 100, 100, 100];
        m.brisk_style = Some(1);
        m.jog_style = Some(2);
        m.run_style = Some(3);
        m.sprint_style = Some(4);
        m.crouch_style = Some(5);
        m.jog_styles = vec![2];
        m
    }

    #[test]
    fn speed_ladder_blends_smoothly_and_matches_odometer() {
        let mo = test_meta();
        let dt = 1.0 / 60.0;
        // Sweep from 0 -> 7.4 m/s and verify each regime selects expected gait and zero-slide odometer.
        for &(speed, expect_style, expect_clip_slot) in &[
            (1.35, 0usize, CLIP_IDLE),
            (2.85, 2usize, CLIP_IDLE),
            (4.80, 3usize, CLIP_IDLE),
            (7.40, 4usize, CLIP_WALK),
        ] {
            let mut st = LocomotionState::default();
            let mut x = 0.0;
            let mut last = LocomotionOutput {
                rot: [0.0, 0.0, 0.0, 1.0],
                anim: 0.0,
                steer: 0.0,
                clip: 0,
                clip_phase: 0.0,
                active_style: 0,
                phase: 0.0,
                stride_m: 1.0,
                stepping_turn: false,
            };
            // Warm up speed easing.
            for _ in 0..120 {
                x += speed * dt;
                last = st.step(
                    &mo,
                    &LocomotionInput {
                        pos_xz: [x, 0.0],
                        yaw: std::f64::consts::FRAC_PI_2,
                        speed,
                        dt,
                        ..Default::default()
                    },
                );
            }
            assert_eq!(last.active_style, expect_style, "speed {speed}");
            assert_eq!(last.clip, expect_clip_slot, "speed {speed}");
            assert!((1.0..=2.0).contains(&last.steer), "steer {}", last.steer);

            // Walk exactly 10 m and verify phase advances by 10 / stride cycles.
            let p0 = st.phase;
            let stride = last.stride_m as f64;
            let mut dist = 0.0;
            let mut cycles = 0.0;
            let mut prev_p = p0;
            while dist < 10.0 - 1e-9 {
                let d = (speed * dt).min(10.0 - dist);
                dist += d;
                x += d;
                last = st.step(
                    &mo,
                    &LocomotionInput {
                        pos_xz: [x, 0.0],
                        yaw: std::f64::consts::FRAC_PI_2,
                        speed,
                        dt: d / speed,
                        ..Default::default()
                    },
                );
                cycles += (last.phase - prev_p).rem_euclid(1.0);
                prev_p = last.phase;
            }
            let expected = 10.0 / stride;
            assert!(
                (cycles - expected).abs() < 0.03,
                "speed {speed}: got {cycles:.4} cycles over 10m, expected {expected:.4} (stride {stride:.3})"
            );
        }
    }

    #[test]
    fn stop_settles_at_passing_point_and_turning_steps() {
        let mo = test_meta();
        let dt = 1.0 / 60.0;
        let mut st = LocomotionState::default();
        let mut z = 0.0;
        let mut out = st.step(&mo, &LocomotionInput::default());
        for f in 0..300 {
            let speed = if f < 150 { 1.4 } else { 0.0 };
            z += speed * dt;
            out = st.step(&mo, &LocomotionInput { pos_xz: [0.0, z], speed, dt, ..Default::default() });
        }
        assert!(out.steer < 1.05, "walk did not fade to idle: steer={}", out.steer);
        let dist = STOP_PHASES.iter().map(|p| (st.phase - p).abs()).fold(f64::MAX, f64::min);
        assert!(dist < 0.02, "did not settle on passing point: phase={}", st.phase);

        // Turning on the spot steps smoothly.
        let mut turn = LocomotionState::default();
        let mut tout = turn.step(&mo, &LocomotionInput::default());
        for f in 1..60 {
            tout = turn.step(&mo, &LocomotionInput { yaw: f as f64 * 0.04, speed: 0.0, dt, ..Default::default() });
        }
        assert!(tout.stepping_turn, "fast stationary turn should step");
        assert!(tout.steer > 1.2, "stepping turn should blend walk weight: {}", tout.steer);
    }

    #[test]
    fn turn_bank_leans_into_curve_and_accel_leans_forward() {
        let mo = test_meta();
        let dt = 1.0 / 60.0;
        let mut st = LocomotionState::default();
        let mut yaw = 0.0f64;
        let mut pos = [0.0, 0.0];
        let mut out = st.step(&mo, &LocomotionInput::default());
        // Run while turning LEFT (+yaw_rate): body up vector must tilt toward local +X (left).
        for _ in 0..60 {
            yaw += 1.5 * dt;
            pos[0] += yaw.sin() * 5.0 * dt;
            pos[1] += yaw.cos() * 5.0 * dt;
            out = st.step(&mo, &LocomotionInput { pos_xz: pos, yaw, speed: 5.0, dt, ..Default::default() });
        }
        let up_left = local_up(out.rot, yaw as f32);
        assert!(up_left.x > 0.05, "left turn must bank toward +X (left), got up={up_left:?}");

        // Hard acceleration from rest -> lean forward (+Z).
        let mut acc = LocomotionState::default();
        acc.step(&mo, &LocomotionInput { speed: 0.0, dt, ..Default::default() });
        let mut aout = acc.step(&mo, &LocomotionInput { speed: 0.0, dt, ..Default::default() });
        for f in 1..20 {
            let v = (f as f64 / 19.0) * 6.0;
            aout = acc.step(&mo, &LocomotionInput { pos_xz: [0.0, f as f64 * v * dt], speed: v, dt, ..Default::default() });
        }
        let up_acc = local_up(aout.rot, 0.0);
        assert!(up_acc.z > 0.02, "forward acceleration must lean toward +Z, got up={up_acc:?}");
    }

    #[test]
    fn crouch_and_airborne_use_expected_slots() {
        let mo = test_meta();
        let dt = 1.0 / 60.0;
        let mut st = LocomotionState::default();
        let mut out = st.step(&mo, &LocomotionInput::default());
        for f in 0..45 {
            out = st.step(
                &mo,
                &LocomotionInput {
                    pos_xz: [0.0, f as f64 * 1.25 * dt],
                    speed: 1.25,
                    dt,
                    crouching: true,
                    crouch_idle: Some((3, 0.5)),
                    ..Default::default()
                },
            );
        }
        assert_eq!(out.active_style, 5, "crouch walk must use Crouched style");
        assert_eq!(out.clip, 3, "crouch idle slot must stay 3");
        assert!(out.steer > 1.9, "moving crouch walk should reach full crouch walk blend");

        // Jump: airborne freezes near athletic split phase instead of spinning cycles.
        let air = st.step(
            &mo,
            &LocomotionInput { pos_xz: [0.0, 2.0], speed: 5.0, dt, airborne: true, ..Default::default() },
        );
        let p_air = air.phase;
        let mut air2 = air;
        for _ in 0..20 {
            air2 = st.step(
                &mo,
                &LocomotionInput { pos_xz: [0.0, 3.0], speed: 5.0, dt, airborne: true, ..Default::default() },
            );
        }
        assert!((air2.phase - p_air).abs() < 0.25, "airborne should hold split pose");
    }
}
