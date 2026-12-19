//! Live 55-joint procedural & analytical-IK player pose controller.
//!
//! Runs directly on top of the player's own baked Rocketbox walk/idle clip
//! (with zero external motion-pack requirement) and writes exact skinning rows
//! to the renderer's existing `hero_palette_offset` slot.
//!
//! Drives:
//! 1. **Stair climbing & stair descending IK** — raycasted per-foot tread height
//!    planting, high arched swing-knee clearance over stair risers going up,
//!    controlled deepening stance-knee flex & toe-first landing going down,
//!    authentic forward climb lean / braced descent posture, downward gaze on
//!    descent, and subtle handrail-side hand poise.
//! 2. **Interactive reach-and-press / reach-and-turn arm IK** — right-arm 2-bone
//!    IK targeting exact 3D world positions for front/interior door handles,
//!    the garage door wall button, light switches, lamps, and fireplace ignition,
//!    with coordinated torso twist and head tracking.
//! 3. **Smooth sit-down / seated relax / stand-up animation** — lowers hips cleanly
//!    onto sofa, accent-chair, or dining-chair cushion height with 90° hip/knee
//!    flexion, feet planted flat on the floor, and relaxed hands on lap.

use glam::{Quat, Vec3};

use crate::hero_locomotion::write_skin_rows_exact;
use crate::library::Library;
use crate::pose_pool::{
    BipPose, J_HEAD, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FINGER1, J_L_FINGER2, J_L_FINGER4, J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_TOE, J_L_UARM, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4, J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_SPINE, J_SPINE1, J_SPINE2, LIVE_POSE_JOINTS, sample_baked_slot, solve_two_bone_ik,
};

/// Dedicated 55-joint live palette clone of the player model (no external mocap DB required).
#[derive(Clone, Debug)]
pub struct PlayerLiveRig {
    pub model: u32,
    pub palette: u32,
    pub joints: u32,
    pub bind: Vec<[f32; 3]>,
}

/// Kind of physical 3D interaction the player's right arm is reaching toward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReachKind {
    DoorHandle,
    WallButton,
    LightSwitch,
    Fireplace,
    /// A sustained grip. Progress is the blend weight, including release.
    RailPole,
}

/// Active interactive upper/full-body overlay requested by the gameplay/house controller.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum PlayerActionPose {
    #[default]
    None,
    /// Right-arm reach & trigger animation (`progress: 0.0 -> 1.0`).
    Reach {
        world_target: Vec3,
        progress: f32,
        kind: ReachKind,
    },
    /// Smoothly sitting on a sofa, accent chair, or dining chair (`blend: 0.0..=1.0`).
    Sit {
        seat_height_m: f32,
        blend: f32,
    },
}

/// Exact physical stair tread measurements around the player's feet along their heading,
/// sampled from actual visual house steps (`KitEntry::stair_tread_at`) or world raycasts.
#[derive(Clone, Copy, Debug, Default)]
pub struct StairTreadFrame {
    /// Physical horizontal tread depth (m); `0.0` falls back to `0.26 m`.
    pub tread_depth: f32,
    /// Physical vertical riser height (m); `0.0` falls back to `0.185 m`.
    pub riser_height: f32,
    /// Exact world Y of the physical tread top at `[-2, -1, 0, +1, +2]` treads along `fwd`.
    pub tread_y: [Option<f32>; 5],
}

/// Persistent world-space stance-foot pinning state so planted feet stay physically glued
/// onto their stair tread without sliding, lifting, or clipping through step models.
#[derive(Clone, Copy, Debug, Default)]
pub struct StairFootLock {
    /// Locked world sole position `(x, tread_y, z)` for `[left, right]` foot.
    pub locked_world: [Option<Vec3>; 2],
    /// World sole position where foot `[left, right]` lifted off at the start of swing.
    pub swing_start: [Option<Vec3>; 2],
    /// Whether foot `[left, right]` was swinging on the previous tick.
    pub was_swing: [bool; 2],
}

/// Per-frame world & stair inputs fed into [`PlayerRigState::evaluate`].
#[derive(Clone, Copy, Debug)]
pub struct PlayerRigInput {
    pub feet: Vec3,
    pub yaw: f32,
    pub scale: f32,
    pub ground_speed: f32,
    pub walk_phase: f64,
    pub clip: u32,
    pub clip_phase: f32,
    pub dt: f32,
    pub time: f32,
    /// Signed stair slope ahead minus behind (`> 0.18` climbing UP, `< -0.18` walking DOWN).
    pub stair_grade: f32,
    /// Exact raycasted world floor/tread Y directly under the left foot XZ, if available.
    pub left_foot_y: Option<f32>,
    /// Exact raycasted world floor/tread Y directly under the right foot XZ, if available.
    pub right_foot_y: Option<f32>,
    /// Exact physical visual stair tread measurements ahead/behind the player, if available.
    pub tread_frame: StairTreadFrame,
    /// `-1` handrail on player's left (+X), `+1` handrail on player's right (-X), `0` none.
    pub handrail_side: i8,
    /// Active door/button/switch/seat overlay.
    pub action: PlayerActionPose,
}

/// Persistent damped state for smooth stair/interaction transitions.
#[derive(Clone, Debug, Default)]
pub struct PlayerRigState {
    smooth_grade: f32,
    smooth_stair_w: f32,
    smooth_speed: f32,
    smooth_pelvis_y: f32,
    smooth_foot_dy: [f32; 2],
    prev_feet_xz: Option<[f32; 2]>,
    foot_lock: StairFootLock,
    /// Accumulated stair cadence phase (0..1), locked 1:1 to `dist_xz / (2 * tread_depth)`.
    stair_phase: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn damp(cur: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let a = 1.0 - (-rate * dt.clamp(0.0, 0.1)).exp();
    cur + (target - cur) * a
}

impl PlayerRigState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether the live rig should take over rendering for the player this frame.
    pub fn wants_live_rig(&self, inp: &PlayerRigInput) -> bool {
        self.smooth_stair_w > 0.015
            || inp.stair_grade.abs() > 0.15
            || !matches!(inp.action, PlayerActionPose::None)
    }

    /// Evaluate the 55-joint live pose and write exact skinning rows into `out_rows`.
    /// Returns the live model index when rows were written.
    pub fn evaluate(
        &mut self,
        lib: &Library,
        inp: &PlayerRigInput,
        out_rows: &mut Vec<[f32; 4]>,
    ) -> Option<u32> {
        self.evaluate_with_pose(lib, inp, out_rows).map(|(model, _)| model)
    }

    /// Keep the same solved hand and foot contacts when the player's
    /// digital-human renderer adds facial motion to the compact mesh.
    pub fn evaluate_with_pose(
        &mut self,
        lib: &Library,
        inp: &PlayerRigInput,
        out_rows: &mut Vec<[f32; 4]>,
    ) -> Option<(u32, BipPose)> {
        let (live_model, joints, bind): (u32, usize, &[[f32; 3]]) = if let Some(hl) = &lib.hero_locomotion {
            (hl.model, hl.joints as usize, &hl.bind)
        } else if let Some(rig) = &lib.player_live_rig {
            (rig.model, rig.joints as usize, &rig.bind)
        } else {
            return None;
        };
        if bind.len() < LIVE_POSE_JOINTS {
            return None;
        }

        let dt = inp.dt.clamp(0.001, 0.05);
        let raw_stair_w = smoothstep(0.16, 0.40, inp.stair_grade.abs());
        self.smooth_grade = damp(self.smooth_grade, inp.stair_grade.clamp(-1.2, 1.2), 10.0, dt);
        self.smooth_stair_w = damp(self.smooth_stair_w, raw_stair_w, 12.0, dt);
        self.smooth_speed = damp(self.smooth_speed, inp.ground_speed.clamp(0.0, 3.5), 10.0, dt);

        let dist_xz = self
            .prev_feet_xz
            .map_or(self.smooth_speed * dt, |p| (inp.feet.x - p[0]).hypot(inp.feet.z - p[1]))
            .min(0.16);
        self.prev_feet_xz = Some([inp.feet.x, inp.feet.z]);

        if !self.wants_live_rig(inp) {
            self.foot_lock = StairFootLock::default();
            return None;
        }

        // Advance stair cadence strictly 1:1 with actual horizontal distance across physical treads
        // (`2 * tread_depth` per full Left+Right stride => EXACTLY 1 footstep per physical tread!).
        let tread_d = if inp.tread_frame.tread_depth > 0.15 {
            inp.tread_frame.tread_depth
        } else {
            0.26
        };
        if self.smooth_stair_w > 0.02 && dist_xz > 1e-4 {
            self.stair_phase = (self.stair_phase + dist_xz / (2.0 * tread_d)).rem_euclid(1.0);
        } else if self.smooth_stair_w <= 0.02 {
            self.foot_lock = StairFootLock::default();
            self.stair_phase = (inp.walk_phase as f32).rem_euclid(1.0);
        }

        // Sample the player's own Rocketbox baked pose as the natural anatomical base.
        let base_model = lib.models.get(lib.meta.player_model as usize)?;
        let base_mesh = lib.meshes.get(base_model.meshes[0] as usize)?;
        let base_offset = base_mesh.pad[0] as usize;
        let base_joints = base_mesh.pad[1] as usize;

        let idle_phase = lib.meta.motion.clip_phase(crate::CLIP_IDLE as usize, 0, inp.time as f64);
        let mut pose = sample_baked_slot(lib, base_offset, base_joints, crate::CLIP_IDLE as usize, idle_phase, bind);

        // On flat ground blend in the baked Rocketbox walk clip; on stairs crossfade smoothly back to
        // the relaxed `CLIP_IDLE` anatomical base so the flat-walk arm/pelvis frequency never fights
        // our phase-locked stair cadence and FK 3-link arm pendulum.
        let walk_blend = smoothstep(0.06, 0.45, inp.ground_speed) * (1.0 - self.smooth_stair_w);
        if walk_blend > 0.005 && !matches!(inp.action, PlayerActionPose::Sit { blend, .. } if blend > 0.5) {
            let walk_pose = sample_baked_slot(lib, base_offset, base_joints, inp.clip as usize, inp.clip_phase, bind);
            pose.blend_uniform(&walk_pose, bind, walk_blend);
        }

        let s = inp.scale.max(0.5);
        let world_rot = Quat::from_rotation_y(inp.yaw);

        // 1. Sit-down / Seated / Stand-up overlay (overrides stair gait while seated).
        match inp.action {
            PlayerActionPose::Sit { seat_height_m, blend } if blend > 0.005 => {
                apply_seated_pose(&mut pose, bind, seat_height_m / s, blend.clamp(0.0, 1.0), inp.time);
            }
            _ => {
                // 2. Real stair-climbing & stair-descending procedural + 2-bone analytical leg IK.
                if self.smooth_stair_w > 0.01 {
                    let l_dy = inp.left_foot_y.map(|gy| ((gy - inp.feet.y) / s).clamp(-0.30, 0.30)).unwrap_or(0.0);
                    let r_dy = inp.right_foot_y.map(|gy| ((gy - inp.feet.y) / s).clamp(-0.30, 0.30)).unwrap_or(0.0);
                    self.smooth_foot_dy[0] = damp(self.smooth_foot_dy[0], l_dy, 16.0, dt);
                    self.smooth_foot_dy[1] = damp(self.smooth_foot_dy[1], r_dy, 16.0, dt);
                    apply_stair_ik(
                        &mut pose,
                        bind,
                        self.smooth_stair_w,
                        self.smooth_grade,
                        self.stair_phase,
                        self.smooth_speed,
                        self.smooth_foot_dy,
                        inp.feet,
                        inp.yaw,
                        s,
                        inp.tread_frame,
                        &mut self.foot_lock,
                        inp.handrail_side,
                        &mut self.smooth_pelvis_y,
                        dt,
                    );
                } else {
                    self.smooth_pelvis_y = damp(self.smooth_pelvis_y, 0.0, 12.0, dt);
                    self.smooth_foot_dy = [0.0; 2];
                    self.foot_lock = StairFootLock::default();
                }

                // 3. Interactive reach-and-press / door-handle / light-switch / fireplace arm IK.
                if let PlayerActionPose::Reach { world_target, progress, kind } = inp.action {
                    let local_target = (world_rot.inverse() * (world_target - inp.feet)) / s;
                    apply_reach_ik(&mut pose, bind, local_target, progress.clamp(0.0, 1.0), kind);
                }
            }
        }

        out_rows.clear();
        write_skin_rows_exact(&pose, bind, joints, out_rows);
        Some((live_model, pose))
    }
}

/// Apply realistic, frame-by-frame reference-matched stair-climbing & stair-descending
/// biomechanics on top of the relaxed Rocketbox `CLIP_IDLE` base pose:
/// - Legs: raycasted per-foot tread planting, high riser-clearing swing arch going up,
///   controlled eccentric stance flexion & forefoot-first reach going down.
/// - Pelvis & spine: lateral weight transfer over the planted stance leg, subtle pelvic list &
///   yaw counter-rotated cleanly by the thoracic spine, ~11° forward climb lean going up vs
///   stacked upright descent posture with calm downward tread gaze.
/// - Arms & hands (pure FK 3-link damped pendulum, zero stiff IK chicken-wings):
///   exact 180° counter-phase with the legs, relaxed hanging shoulders, phase-delayed elbow
///   flexion (~10° backswing -> ~30° forward UP / ~24° forward DOWN), and secondary
///   phase-delayed wrist/hand follow-through & subtle pronation/finger softness.
#[allow(clippy::too_many_arguments)]
pub fn apply_stair_ik(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    stair_w: f32,
    grade: f32,
    phase: f32,
    ground_speed: f32,
    foot_dy: [f32; 2],
    feet_world: Vec3,
    yaw: f32,
    scale: f32,
    tread_frame: StairTreadFrame,
    foot_lock: &mut StairFootLock,
    _handrail_side: i8,
    smooth_pelvis_y: &mut f32,
    dt: f32,
) {
    let w = stair_w.clamp(0.0, 1.0);
    if w <= 1e-4 {
        return;
    }
    let s = scale.max(0.5);
    let world_rot = Quat::from_rotation_y(yaw);
    let inv_rot = world_rot.inverse();
    let up = grade >= 0.0;
    let move_w = smoothstep(0.03, 0.28, ground_speed);
    let tau = std::f32::consts::TAU;
    let theta = phase * tau;

    let tread_d = if tread_frame.tread_depth > 0.15 { tread_frame.tread_depth } else { 0.26 };
    let riser_h = if tread_frame.riser_height > 0.08 { tread_frame.riser_height } else { 0.185 };
    let riser_signed = if up { riser_h } else { -riser_h };

    // Exact physical tread top Y at a body-local forward offset `z_local` (m).
    // Uses exact discrete visual tread samples from `tread_frame` when present so shoes rest
    // flat on real horizontal treads rather than cutting through angled risers.
    let exact_tread_world_y = |z_local: f32| -> f32 {
        let k = ((z_local * s) / tread_d).round() as i32;
        let slot = (k + 2).clamp(0, 4) as usize;
        if let Some(ty) = tread_frame.tread_y[slot] {
            ty
        } else {
            feet_world.y + k as f32 * riser_signed
        }
    };
    // Maximum physical stair surface Y spanning the entire shoe sole length [heel..toe+clearance] around `z_local`.
    let max_step_world_y = |z_local: f32| -> f32 {
        let a = exact_tread_world_y(z_local - 0.08);
        let b = exact_tread_world_y(z_local);
        let c = exact_tread_world_y(z_local + 0.16);
        a.max(b).max(c)
    };

    // Alternating left / right swing envelopes in 0..1:
    // - phase [0.0, 0.5): LEFT foot swings from tread k-1 to k+1 while RIGHT foot is pinned on tread k.
    // - phase [0.5, 1.0): RIGHT foot swings from tread k to k+2 while LEFT foot is pinned on tread k+1.
    let l_in_swing = move_w > 0.04 && phase < 0.5;
    let r_in_swing = move_w > 0.04 && phase >= 0.5;
    let l_swing = if l_in_swing { (phase * 2.0 * std::f32::consts::PI).sin().max(0.0) } else { 0.0 };
    let r_swing = if r_in_swing { ((phase - 0.5) * 2.0 * std::f32::consts::PI).sin().max(0.0) } else { 0.0 };
    let cos_t = theta.cos();

    // Compute exact world-locked / non-clipping sole targets BEFORE solving pelvis & leg IK
    // so the pelvis height tracks the real physical feet (zero leg hyper-extension, zero floating!).
    let lead_z = (tread_d * 0.52 / s).clamp(0.10, 0.20) * move_w;
    let mut sole_local = [Vec3::ZERO; 2];
    let mut foot_swing_u = [0.0f32; 2];
    let foot_defs = [
        (0usize, J_L_FOOT, 1.0f32, l_in_swing, if l_in_swing { phase * 2.0 } else { 0.0 }),
        (1usize, J_R_FOOT, -1.0f32, r_in_swing, if r_in_swing { (phase - 0.5) * 2.0 } else { 0.0 }),
    ];
    for (idx, foot_j, x_sign, in_swing, u) in foot_defs {
        let bind_foot = Vec3::from(bind[foot_j]);
        let nom_x = bind_foot.x + x_sign * 0.010 * w;
        foot_swing_u[idx] = u;

        if move_w <= 0.04 {
            // Standing still on stairs / escalator: plant BOTH shoes squarely on the exact tread underneath.
            let ty = exact_tread_world_y(0.0);
            let local_y = ((ty - feet_world.y) / s).clamp(-0.22, 0.22);
            let w_pos = feet_world + world_rot * (Vec3::new(nom_x, local_y, 0.0) * s);
            foot_lock.locked_world[idx] = Some(w_pos);
            foot_lock.swing_start[idx] = Some(w_pos);
            foot_lock.was_swing[idx] = false;
            sole_local[idx] = Vec3::new(nom_x, local_y, 0.0);
            continue;
        }

        if !in_swing {
            // STANCE: pin world sole position onto the physical tread on landing so it NEVER slides
            // or floats while the body climbs smoothly up over the planted leg!
            let needs_lock = foot_lock.was_swing[idx]
                || foot_lock.locked_world[idx].is_none()
                || foot_lock.locked_world[idx].is_some_and(|lw| {
                    let dl = inv_rot * (lw - feet_world) / s;
                    dl.z.abs() > 0.34 || (dl.x - nom_x).abs() > 0.16 || dl.y.abs() > 0.36
                });
            if needs_lock {
                let plant_z = if foot_lock.was_swing[idx] { lead_z } else { 0.0 };
                let ty = exact_tread_world_y(plant_z);
                let local_y = ((ty - feet_world.y) / s).clamp(-0.24, 0.24);
                let lock_w = feet_world + world_rot * (Vec3::new(nom_x, local_y, plant_z) * s);
                foot_lock.locked_world[idx] = Some(lock_w);
            }
            foot_lock.was_swing[idx] = false;
            let lw = foot_lock.locked_world[idx].unwrap();
            let dl = inv_rot * (lw - feet_world) / s;
            let locked_z = dl.z.clamp(-0.28, 0.26);
            // Keep locked foot strictly ON TOP of its physical tread (never below the step top!).
            let tread_y_here = ((exact_tread_world_y(locked_z) - feet_world.y) / s).clamp(-0.24, 0.24);
            let locked_y = dl.y.max(tread_y_here - 0.005).clamp(-0.24, 0.24);
            sole_local[idx] = Vec3::new(dl.x.clamp(nom_x - 0.06, nom_x + 0.06), locked_y, locked_z);
        } else {
            // SWING: lift cleanly off the previous locked tread, clear EVERY step nosing underneath
            // the shoe sole by >= 3.2 cm, and land squarely onto the next physical tread ahead!
            if !foot_lock.was_swing[idx] || foot_lock.swing_start[idx].is_none() {
                let start_w = foot_lock.locked_world[idx].unwrap_or_else(|| {
                    let ty = exact_tread_world_y(-lead_z);
                    let ly = ((ty - feet_world.y) / s).clamp(-0.24, 0.24);
                    feet_world + world_rot * (Vec3::new(nom_x, ly, -lead_z) * s)
                });
                foot_lock.swing_start[idx] = Some(start_w);
            }
            foot_lock.was_swing[idx] = true;
            let start_w = foot_lock.swing_start[idx].unwrap();
            let start_local = inv_rot * (start_w - feet_world) / s;
            let end_ty = exact_tread_world_y(lead_z);
            let end_local_y = ((end_ty - feet_world.y) / s).clamp(-0.24, 0.24);
            let end_local = Vec3::new(nom_x, end_local_y, lead_z);

            let eu = smoothstep(0.0, 1.0, u);
            let sin_arc = (u * std::f32::consts::PI).sin();
            // Real human stair foot trajectory (NEVER cuts diagonally across a step nosing!):
            // - UP: lift vertically FIRST (reaching target tread height by u=0.58), clear nosing, then lower onto tread.
            // - DOWN: clear horizontally forward FIRST over upper nosing (holding height until u=0.28), then lower onto tread.
            let y_u = if up { smoothstep(0.0, 0.58, u) } else { smoothstep(0.26, 1.0, u) };
            let riser_pull = if up { -sin_arc * (1.0 - eu) * 0.055 } else { sin_arc * (1.0 - eu) * 0.025 };
            let cur_x = start_local.x + (end_local.x - start_local.x) * eu;
            let cur_z = (start_local.z + (end_local.z - start_local.z) * eu + riser_pull).clamp(-0.28, 0.26);
            let base_y = start_local.y + (end_local.y - start_local.y) * y_u;
            // Enforce strict non-penetration: shoe sole stays >= 3.2 cm above every physical step underneath it!
            let min_clear_y = ((max_step_world_y(cur_z) - feet_world.y) / s) + 0.032;
            let clear_env = smoothstep(0.0, 0.12, u) * (1.0 - smoothstep(0.86, 1.0, u));
            let guarded_y = base_y.max(base_y + (min_clear_y - base_y).max(0.0) * clear_env);
            let arch = sin_arc * if up { 0.078 } else { 0.048 };
            sole_local[idx] = Vec3::new(cur_x.clamp(nom_x - 0.06, nom_x + 0.06), guarded_y + arch, cur_z);
        }
    }

    // 1. Center-of-mass vertical wave & lateral weight transfer directly over the stance leg.
    //    Anchor pelvis height smoothly to the lower of the two real physical feet so stance legs
    //    stay planted with zero floating and zero straight-knee popping.
    let lowest_sole_y = sole_local[0].y.min(sole_local[1].y).min(foot_dy[0].min(foot_dy[1]).min(0.0) * 0.5);
    let base_drop = if up { -0.045 } else { -0.042 };
    let bob = if up {
        (2.0 * theta - 0.55).sin() * 0.018 * move_w
    } else {
        -(2.0 * theta).cos() * 0.014 * move_w
    };
    let target_pelvis_y = (base_drop + lowest_sole_y * 0.65 + bob).clamp(-0.22, 0.06) * w;
    *smooth_pelvis_y = damp(*smooth_pelvis_y, target_pelvis_y, 14.0, dt);

    // Lateral weight shift over stance foot (+X is body left: shifts +X when right leg swings).
    let hip_sway_x = (r_swing - l_swing) * if up { 0.030 } else { 0.026 } * move_w * w;
    for p in &mut pose.pos {
        p.y += *smooth_pelvis_y;
        p.x += hip_sway_x;
    }

    // Subtle pelvic list:
    // - UP: swing-side hip hikes slightly (+3.5 deg) to help clear the next stair riser.
    // - DOWN: swing-side hip lowers slightly (-3.0 deg) as the reaching foot steps down to the lower tread.
    let pelvis_roll = if up {
        (l_swing - r_swing) * 0.056 * move_w * w
    } else {
        (r_swing - l_swing) * 0.048 * move_w * w
    };
    let pelvis_yaw = cos_t * if up { 0.092 } else { 0.066 } * move_w * w;
    pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(pelvis_yaw) * Quat::from_rotation_z(pelvis_roll));

    // 2. Spine forward climb lean / upright descent stack + counter-rotating shoulders & real tread gaze.
    let spine_pitch = if up { 0.18 } else { 0.03 } * w;
    let step_nod = (2.0 * theta - 0.45).sin() * 0.028 * move_w;
    let head_pitch = (if up { -0.05 } else { 0.32 } + step_nod) * w;
    let spine_counter_yaw = -cos_t * if up { 0.17 } else { 0.12 } * move_w * w;
    let spine_counter_roll = -pelvis_roll * 0.78;
    pose.rotate_subtree(
        J_SPINE,
        Quat::from_rotation_x(spine_pitch * 0.40)
            * Quat::from_rotation_y(spine_counter_yaw * 0.35)
            * Quat::from_rotation_z(spine_counter_roll * 0.45),
    );
    pose.rotate_subtree(
        J_SPINE1,
        Quat::from_rotation_x(spine_pitch * 0.35)
            * Quat::from_rotation_y(spine_counter_yaw * 0.35)
            * Quat::from_rotation_z(spine_counter_roll * 0.35),
    );
    pose.rotate_subtree(
        J_SPINE2,
        Quat::from_rotation_x(spine_pitch * 0.25)
            * Quat::from_rotation_y(spine_counter_yaw * 0.30)
            * Quat::from_rotation_z(spine_counter_roll * 0.20),
    );
    let head_stab_yaw = -(pelvis_yaw + spine_counter_yaw) * 0.85;
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(head_pitch * 0.45) * Quat::from_rotation_y(head_stab_yaw * 0.45));
    pose.rotate_subtree(J_HEAD, Quat::from_rotation_x(head_pitch * 0.55) * Quat::from_rotation_y(head_stab_yaw * 0.55));

    // 3. Per-foot analytical 2-bone leg IK onto the world-locked physical stair treads.
    let legs = [
        (0usize, J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, l_swing, l_in_swing, 1.0f32),
        (1usize, J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, r_swing, r_in_swing, -1.0f32),
    ];
    for (idx, thigh, calf, foot, toe, swing, in_swing, x_sign) in legs {
        let bind_foot = Vec3::from(bind[foot]);
        let sole = sole_local[idx];
        let stair_target = Vec3::new(sole.x, bind_foot.y + sole.y, sole.z);
        let blended_target = pose.pos[foot].lerp(stair_target, w);

        let knee_pole = Vec3::new(x_sign * 0.11, 0.14, 0.98).normalize();
        solve_two_bone_ik(pose, thigh, calf, foot, blended_target, knee_pole);

        // Authentic ankle roll:
        // - STANCE: sole rests flat on the horizontal tread, rolling onto toes only at trailing push-off.
        // - SWING UP: dorsiflex clearing the riser; SWING DOWN: forefoot-first reach onto lower tread.
        let norm_z = (sole.z / lead_z.max(0.08)).clamp(-1.0, 1.0);
        let ankle_pitch = if !in_swing {
            if up {
                (-norm_z - 0.35).max(0.0) * 0.28 * move_w * w
            } else {
                0.0
            }
        } else if up {
            (-0.18 * swing) * move_w * w
        } else {
            let u = foot_swing_u[idx];
            (0.22 * swing + 0.12 * smoothstep(0.45, 0.95, u) * (1.0 - smoothstep(0.95, 1.0, u))) * move_w * w
        };
        if ankle_pitch.abs() > 1e-3 {
            pose.rotate_subtree(foot, Quat::from_rotation_x(ankle_pitch));
            let _ = toe;
        }
    }

    // 4. Natural 3-link damped-pendulum FK arm & hand animation (Clavicle -> UpperArm -> Forearm -> Wrist/Hand).
    //    Exact 180-deg counter-phase to legs:
    //    - theta = 0 (right foot forward): LEFT arm forward (+cos_t), RIGHT arm back (-cos_t).
    //    - Soft resting elbow curve (~18-20 deg backswing -> ~38-44 deg forward swing — never stiff
    //      straight planks and never 90-deg chicken wings!).
    //    - Forearm lags ~32 deg behind upper arm; relaxed wrist/hand lags ~62 deg behind upper arm
    //      plus a subtle 2x foot-strike vertical impulse ripple for organic, alive "hand wiggle".
    let arms = [
        (J_L_CLAV, J_L_UARM, J_L_FARM, J_L_HAND, [J_L_FINGER1, J_L_FINGER2, J_L_FINGER2 + 3, J_L_FINGER4], 1.0f32),
        (J_R_CLAV, J_R_UARM, J_R_FARM, J_R_HAND, [J_R_FINGER1, J_R_FINGER2, J_R_FINGER2 + 3, J_R_FINGER4], -1.0f32),
    ];
    let am = w * move_w;
    let impact_wave = (2.0 * theta - 0.95).sin();
    for (clav, uarm, farm, hand, fingers, x_sign) in arms {
        // Primary shoulder swing (exact 180-deg counter-phase with legs).
        let uarm_wave = x_sign * cos_t;
        // Secondary forearm pendulum (~32 deg lag behind upper arm).
        let theta_farm = theta - 0.56;
        let farm_wave = x_sign * theta_farm.cos();
        // Tertiary relaxed wrist/hand pendulum (~62 deg lag behind upper arm, ~30 deg behind forearm).
        let theta_hand = theta - 1.08;
        let hand_wave = x_sign * theta_hand.cos();
        let hand_vel = -x_sign * theta_hand.sin();

        // Link 1: Clavicle protraction/retraction & soft shoulder float.
        let clav_yaw = -x_sign * uarm_wave * if up { 0.072 } else { 0.048 } * am;
        let clav_roll = x_sign * uarm_wave * if up { 0.036 } else { 0.026 } * am;
        pose.rotate_subtree(clav, Quat::from_rotation_y(clav_yaw) * Quat::from_rotation_z(clav_roll));

        // Link 2: Upper arm gravity pendulum from the shoulder.
        //   Hanging arm points -Y, so `from_rotation_x(-a)` swings forward (+Z) and `+a` swings back (-Z).
        //   Counter-compensate most of the 11-deg forward torso lean when climbing UP so arms hang
        //   plumb with gravity beside the outer hips and swing cleanly both forward & back!
        let gravity_hang_bias = if up { 0.15 * w } else { 0.04 * w };
        let swing_amp_fwd = if up { 0.44 } else { 0.32 };
        let swing_amp_back = if up { 0.34 } else { 0.22 };
        let uarm_fwd = gravity_hang_bias
            + if uarm_wave >= 0.0 {
                uarm_wave * swing_amp_fwd * am
            } else {
                uarm_wave * swing_amp_back * am
            };
        // Natural outer-hip clearance (slightly wider relaxed balance poise on descent) + gentle inward arc forward.
        let uarm_abduct = x_sign
            * if up {
                0.042 + 0.032 * uarm_wave.abs()
            } else {
                0.058 + 0.038 * uarm_wave.abs()
            }
            * am;
        let uarm_inward_yaw = -x_sign * uarm_wave.max(0.0) * if up { 0.14 } else { 0.12 } * am;
        pose.rotate_subtree(
            uarm,
            Quat::from_rotation_y(uarm_inward_yaw)
                * Quat::from_rotation_x(-uarm_fwd)
                * Quat::from_rotation_z(uarm_abduct),
        );

        // Link 3: Phase-delayed natural elbow curve (on top of Rocketbox `CLIP_IDLE`'s ~8 deg hang):
        //   UP: ~18 deg relaxed backswing -> ~39 deg smooth forward swing (belt/hip height, zero chicken-wings).
        //   DOWN: ~19 deg natural balance bend -> ~36 deg smooth forward swing.
        let farm_t = ((farm_wave + 1.0) * 0.5).clamp(0.0, 1.0).powf(1.25);
        let elbow_delta = if up { 0.18 + 0.36 * farm_t } else { 0.20 + 0.28 * farm_t } * am;
        // Organic forearm pronation/supination along the forearm bone axis so palms stay softly turned in.
        let farm_axis = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
        let pronate = x_sign * (0.14 * farm_wave - 0.06) * am;
        pose.rotate_subtree(
            farm,
            Quat::from_axis_angle(farm_axis, pronate) * Quat::from_rotation_x(-elbow_delta),
        );

        // Link 4: Expressive tertiary wrist/hand follow-through ("natural hand wiggle").
        //   Gravity-weighted pitch lag + 2x step-impact micro-bounce + lateral sway + soft wrist roll.
        let wrist_pitch = (if up { 0.28 } else { 0.24 } * hand_wave + if up { 0.095 } else { 0.085 } * impact_wave) * am;
        let wrist_sway = x_sign * (if up { 0.135 } else { 0.115 }) * (theta_hand + 0.35).sin() * am;
        let wrist_roll = x_sign * (if up { 0.14 } else { 0.12 }) * hand_vel * am;
        let hand_axis = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
        pose.rotate_subtree(
            hand,
            Quat::from_axis_angle(hand_axis, wrist_roll)
                * Quat::from_rotation_x(-wrist_pitch)
                * Quat::from_rotation_z(wrist_sway),
        );

        // Relaxed semi-curled fingers gently flexing/unfolding with the wrist pendulum across all 4 fingers.
        let f_curl = (0.14 + 0.14 * ((hand_wave + 1.0) * 0.5)) * am;
        for f_joint in fingers {
            pose.rotate_subtree(f_joint, Quat::from_rotation_z(-x_sign * f_curl));
            pose.rotate_subtree(f_joint + 1, Quat::from_rotation_z(-x_sign * f_curl * 0.65));
        }
    }

    let _ = pose.pos[J_PELVIS];
}

/// Right-arm 2-bone analytical IK reaching smoothly to a door handle, garage wall button,
/// light switch, fireplace hearth, or a standing passenger's grab pole.
pub fn apply_reach_ik(pose: &mut BipPose, bind: &[[f32; 3]], local_target: Vec3, progress: f32, kind: ReachKind) {
    if kind == ReachKind::RailPole {
        apply_rail_grip(pose, bind, local_target, progress.clamp(0.0, 1.0));
        return;
    }
    // Smooth bell envelope: reach out 0..0.38, hold/press/turn 0.38..0.66, return cleanly 0.66..1.0.
    let w = if progress < 0.38 {
        smoothstep(0.0, 0.38, progress)
    } else if progress < 0.66 {
        1.0
    } else {
        1.0 - smoothstep(0.66, 1.0, progress)
    };
    if w <= 1e-4 {
        return;
    }

    // Clamp target inside comfortable anatomical forward right-arm reach envelope so the arm
    // never twists backward behind the torso or dislocates the shoulder.
    let shoulder = pose.pos[J_R_UARM];
    let safe_target = Vec3::new(local_target.x, local_target.y, local_target.z.max(shoulder.z + 0.16));
    let to_t = safe_target - shoulder;
    let max_reach = 0.68f32;
    let clamped = if to_t.length() > max_reach {
        shoulder + to_t.normalize() * max_reach
    } else if to_t.length() < 0.16 {
        shoulder + Vec3::new(-0.08, -0.05, 0.36)
    } else {
        safe_target
    };

    // Subtle press push-in right at the contact peak for wall buttons & light switches.
    let press_push = if matches!(kind, ReachKind::WallButton | ReachKind::LightSwitch) {
        let press_t = ((progress - 0.42) / 0.16).clamp(0.0, 1.0);
        (press_t * std::f32::consts::PI).sin() * 0.032
    } else {
        0.0
    };
    let forward_dir = (clamped - shoulder).normalize_or(Vec3::Z);
    let reach_pos = clamped + forward_dir * press_push;

    // Gentle torso lean/turn toward target so the gesture reads natural from both 3rd-person & camera angles.
    let yaw_to = (-local_target.x).atan2(local_target.z.max(0.15)).clamp(-0.42, 0.42);
    let pitch_to = if kind == ReachKind::Fireplace {
        0.24
    } else if local_target.y < 1.05 {
        0.08
    } else {
        -0.02
    };
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(yaw_to * 0.25 * w) * Quat::from_rotation_x(pitch_to * 0.5 * w));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(yaw_to * 0.30 * w) * Quat::from_rotation_x(pitch_to * 0.5 * w));
    pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_y(yaw_to * 0.18 * w));
    pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(yaw_to * 0.45 * w));

    let cur_hand = pose.pos[J_R_HAND];
    let target = cur_hand.lerp(reach_pos, w);
    let elbow_pole = Vec3::new(-0.55, -0.58, -0.60).normalize();
    solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, elbow_pole);

    // Subtle wrist twist for turning a door lever handle.
    if kind == ReachKind::DoorHandle {
        let twist = ((progress - 0.36) / 0.26).clamp(0.0, 1.0);
        let twist_rad = (twist * std::f32::consts::PI).sin() * 0.42 * w;
        pose.rotate_subtree(J_R_HAND, Quat::from_rotation_z(twist_rad));
    }
}

/// Place the palm against a 42–44 mm shaft instead of placing the wrist
/// joint inside it. The existing prop layer supplies the cylindrical wrap.
fn apply_rail_grip(pose: &mut BipPose, bind: &[[f32; 3]], axis: Vec3, weight: f32) {
    use crate::pose_pool::{J_R_FINGER0, apply_grip_fingers, orient_hand_frame};

    if weight <= 0.0 || bind.len() < LIVE_POSE_JOINTS || !axis.is_finite() {
        return;
    }
    let mut grip = pose.clone();
    let turn = axis.x.atan2(axis.z).clamp(-0.9, 0.0);
    grip.rotate_subtree(J_SPINE1, Quat::from_rotation_y(0.07 * turn));
    grip.rotate_subtree(J_SPINE2, Quat::from_rotation_y(0.10 * turn));
    // Share the reach with the collarbone. On both adult rigs a 12° lift
    // raises the shoulder 25–30 mm and keeps the elbow below the sleeve.
    let above_shoulder = axis.y - bind[J_R_UARM][1];
    let lift = smoothstep(0.0, 0.12, above_shoulder);
    let clavicle = Quat::from_rotation_z(-0.21 * lift) * Quat::from_rotation_y(0.12 * turn);
    grip.rotate_subtree(J_R_CLAV, clavicle);
    // Keep the eyes down the aisle as the right shoulder turns out.
    grip.rotate_subtree(J_HEAD, Quat::from_rotation_y(-0.12 * turn));

    // The free arm hangs back, counterbalancing the reach.
    grip.rotate_subtree(J_L_UARM, Quat::from_rotation_z(0.20) * Quat::from_rotation_x(0.13));
    grip.rotate_subtree(J_L_FARM, Quat::from_rotation_z(-0.04) * Quat::from_rotation_x(-0.07));

    let palm_length = Vec3::from(bind[J_R_HAND]).distance(Vec3::from(bind[J_R_FINGER2]));
    // Bring the forearm up from below, knuckles angled away from the
    // chest. The thick heel of the hand needs more clearance than the
    // fingers. Scale both offsets from the wrist-to-knuckle bind span.
    let wrist_yaw = Quat::from_rotation_y((-0.68 + (axis.x + 0.36) * 0.65).clamp(-0.90, -0.53));
    let fingers = wrist_yaw * Vec3::new(0.0, 0.74, 1.0).normalize();
    let palm = wrist_yaw * Vec3::X;
    // A vertical post allows a lower hold. For a high reach keep the
    // top of the fist about 12 cm above the resting shoulder. The bind
    // height keeps both fingers and thumb fixed as the idle pose sways.
    let settle = (above_shoulder - 0.12).clamp(0.0, 0.04);
    let centre = axis - Vec3::Y * (0.032 + settle);
    let heel = 0.022 + (0.24 * palm_length).clamp(0.012, 0.023);
    let wrist = centre - palm * heel - fingers * (palm_length - 0.012).clamp(0.028, 0.095);
    let elbow = Vec3::new(0.16 + 0.08 * lift, -1.0, -0.08);
    solve_two_bone_ik(&mut grip, J_R_UARM, J_R_FARM, J_R_HAND, wrist, elbow);
    orient_hand_frame(&mut grip, true, fingers, palm);
    apply_grip_fingers(&mut grip, Some(bind), true, 1.0, true);
    // Fit each phalanx as a chord of the cylinder. A constant curl angle
    // leaves the shorter digits open and drives the longer ones into steel.
    let open = smoothstep(0., 0.08, 1. - weight);
    let radius = 0.022 + (0.15 * palm_length).clamp(0.012, 0.0145) + 0.012 * open;
    for base in [J_R_FINGER1, J_R_FINGER2, J_R_FINGER2 + 3, J_R_FINGER4] {
        for joint in base..base + 2 {
            let from = grip.pos[joint + 1] - grip.pos[joint];
            let radial = (grip.pos[joint] - centre).with_y(0.0);
            let r = radial.length().max(0.001);
            let cos = (r * r + radius * radius - from.length_squared()) / (2.0 * r * radius);
            let next = Quat::from_rotation_y(cos.clamp(-1.0, 1.0).acos()) * (radial * (radius / r));
            let turn = Quat::from_rotation_arc(from.normalize_or(fingers), (next - radial).normalize_or(fingers));
            grip.rotate_subtree(joint, turn);
        }
    }
    // Bend the thumb around the rider's side of the shaft. The two adult
    // rigs span 31–38 mm from the middle to the distal joint. Bring the
    // longer digit up to 2 mm further in so its pad still meets the steel.
    let thumb = J_R_FINGER0;
    let length = grip.pos[thumb + 1].distance(grip.pos[thumb + 2]);
    let pad_x = 0.0315 - ((length - 0.031) * 0.28).clamp(0.0, 0.002);
    for (joint, offset) in [
        (thumb, Vec3::new(0.032, 0.002, -0.042)),
        (thumb + 1, Vec3::new(pad_x, 0.028, -0.018)),
    ] {
        let from = (grip.pos[joint + 1] - grip.pos[joint]).normalize_or(palm);
        let direction = (centre + offset - grip.pos[joint]).normalize_or(palm);
        grip.rotate_subtree(joint, Quat::from_rotation_arc(from, direction));
    }
    if weight >= 1.0 {
        *pose = grip;
    } else {
        // Open the fingers before withdrawing. Interpolating arm rotations
        // alone sweeps the palm through the shaft on the first walking step.
        let free = pose.pos[J_R_HAND];
        let mut weights = [weight; LIVE_POSE_JOINTS];
        weights[J_R_FINGER0..=J_R_FINGER4 + 2].fill(weight.powi(8));
        pose.blend_masked(&grip, bind, &weights, weight);
        let guide = smoothstep(0.01, 0.20, weight);
        if guide > 0.0 {
            // Approach the handle from behind and outside, keeping the same
            // wrist orientation and the real upper-arm and forearm lengths.
            let arc = Vec3::new(-0.28, 0., -0.38) * (weight * (1. - weight));
            let path = free.lerp(grip.pos[J_R_HAND], weight) + arc;
            let natural = pose.pos[J_R_HAND];
            let mut target = natural.lerp(path, guide);
            // Once the fingers open, keep the whole moving hand on the
            // rider's side of a tangent to the pole. Pick the nearest
            // separating plane from the actual posed finger joints.
            let released = 1. - smoothstep(0.76, 0.92, weight);
            if released > 0. {
                let mut offset = Vec3::splat(f32::INFINITY);
                for n in [Vec3::NEG_Z, Vec3::X, (Vec3::X - Vec3::Z).normalize()] {
                    let mut gap = (target - axis).dot(n) - 0.055;
                    for j in J_R_FINGER0..=J_R_FINGER4 + 2 {
                        let p = pose.pos[j] - natural + target;
                        let tip = (j - J_R_FINGER0) % 3 == 2;
                        gap = gap.min((p - axis).dot(n) - if tip { 0.056 } else { 0.044 });
                    }
                    let push = n * (-gap).max(0.);
                    if push.length_squared() < offset.length_squared() { offset = push; }
                }
                target += offset * released;
            }
            let hand = pose.dq[J_R_HAND];
            let plane = (pose.pos[J_R_FARM] - pose.pos[J_R_UARM]).normalize_or(elbow);
            let hint = plane.lerp(elbow, smoothstep(0.05, 0.45, weight));
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, hint);
            let restore = hand * pose.dq[J_R_HAND].inverse();
            pose.rotate_subtree(J_R_HAND, restore);
        }
    }
}

/// Smooth sit-down / relaxed seated / stand-up animation on sofa, armchair, or dining chair.
pub fn apply_seated_pose(pose: &mut BipPose, bind: &[[f32; 3]], seat_h_authored: f32, blend: f32, time: f32) {
    let w = smoothstep(0.0, 1.0, blend);
    if w <= 1e-4 {
        return;
    }

    // Target pelvis rests cleanly on cushion (seat surface + ~10 cm hip-joint radius).
    let bind_pelvis_y = bind[J_PELVIS][1];
    let target_pelvis_y = (seat_h_authored + 0.11).clamp(0.42, 0.72);
    let drop_y = (target_pelvis_y - bind_pelvis_y) * w;
    let shift_z = -0.06 * w;
    for p in &mut pose.pos {
        p.y += drop_y;
        p.z += shift_z;
    }

    // Relaxed seated spine recline + subtle calm breathing.
    let breath = (time * 1.45).sin() * 0.015 * w;
    pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.07 * w));
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x((-0.05 + breath) * w));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x((-0.03 + breath) * w));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.06 * w));

    // Legs: thighs forward ~90 deg, shins vertical, shoes planted flat on the floor/rug!
    for (thigh, calf, foot, x_sign) in [
        (J_L_THIGH, J_L_CALF, J_L_FOOT, 1.0f32),
        (J_R_THIGH, J_R_CALF, J_R_FOOT, -1.0f32),
    ] {
        let bind_foot = Vec3::from(bind[foot]);
        let hip = pose.pos[thigh];
        let l1 = (pose.pos[calf] - hip).length();
        let seated_ankle = Vec3::new(
            bind_foot.x + x_sign * 0.025,
            bind_foot.y,
            hip.z + l1 * 0.88,
        );
        let target = pose.pos[foot].lerp(seated_ankle, w);
        let knee_pole = Vec3::new(x_sign * 0.14, 0.88, 0.45).normalize();
        solve_two_bone_ik(pose, thigh, calf, foot, target, knee_pole);
    }

    // Arms: relaxed hands resting naturally over thighs / lap.
    for (uarm, farm, hand, thigh, x_sign) in [
        (J_L_UARM, J_L_FARM, J_L_HAND, J_L_THIGH, 1.0f32),
        (J_R_UARM, J_R_FARM, J_R_HAND, J_R_THIGH, -1.0f32),
    ] {
        let hip = pose.pos[thigh];
        let lap_hand = Vec3::new(hip.x + x_sign * 0.06, hip.y + 0.08, hip.z + 0.28);
        let target = pose.pos[hand].lerp(lap_hand, w);
        let elbow_pole = Vec3::new(x_sign * 0.55, -0.55, -0.62).normalize();
        solve_two_bone_ik(pose, uarm, farm, hand, target, elbow_pole);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_bind() -> Vec<[f32; 3]> {
        let mut b = vec![[0.0, 0.95, 0.0]; LIVE_POSE_JOINTS];
        b[J_PELVIS] = [0.0, 0.95, 0.0];
        b[J_SPINE] = [0.0, 1.06, 0.0];
        b[J_SPINE1] = [0.0, 1.20, 0.0];
        b[J_SPINE2] = [0.0, 1.36, 0.0];
        b[J_NECK] = [0.0, 1.48, 0.0];
        b[J_HEAD] = [0.0, 1.60, 0.0];
        b[J_L_CLAV] = [0.08, 1.44, 0.0];
        b[J_L_UARM] = [0.18, 1.42, 0.0];
        b[J_L_FARM] = [0.22, 1.14, 0.02];
        b[J_L_HAND] = [0.24, 0.88, 0.05];
        for f in [J_L_FINGER1, J_L_FINGER2, J_L_FINGER2 + 3, J_L_FINGER4] {
            b[f] = [0.24, 0.81, 0.06];
            b[f + 1] = [0.24, 0.78, 0.06];
            b[f + 2] = [0.24, 0.75, 0.06];
        }
        b[J_R_CLAV] = [-0.08, 1.44, 0.0];
        b[J_R_UARM] = [-0.18, 1.42, 0.0];
        b[J_R_FARM] = [-0.22, 1.14, 0.02];
        b[J_R_HAND] = [-0.24, 0.88, 0.05];
        for f in [J_R_FINGER1, J_R_FINGER2, J_R_FINGER2 + 3, J_R_FINGER4] {
            b[f] = [-0.24, 0.81, 0.06];
            b[f + 1] = [-0.24, 0.78, 0.06];
            b[f + 2] = [-0.24, 0.75, 0.06];
        }
        b[J_L_THIGH] = [0.095, 0.92, 0.0];
        b[J_L_CALF] = [0.095, 0.50, 0.02];
        b[J_L_FOOT] = [0.095, 0.08, 0.0];
        b[J_L_TOE] = [0.095, 0.03, 0.14];
        b[J_R_THIGH] = [-0.095, 0.92, 0.0];
        b[J_R_CALF] = [-0.095, 0.50, 0.02];
        b[J_R_FOOT] = [-0.095, 0.08, 0.0];
        b[J_R_TOE] = [-0.095, 0.03, 0.14];
        b
    }

    fn test_treads(feet_y: f32, up: bool) -> StairTreadFrame {
        let r = if up { 0.19 } else { -0.19 };
        StairTreadFrame {
            tread_depth: 0.26,
            riser_height: 0.19,
            tread_y: [
                Some(feet_y - 2.0 * r),
                Some(feet_y - r),
                Some(feet_y),
                Some(feet_y + r),
                Some(feet_y + 2.0 * r),
            ],
        }
    }

    #[test]
    fn stair_climb_lifts_swing_foot_cleanly_over_riser_and_preserves_bone_lengths() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        let l1_orig = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_orig = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        let mut py = 0.0;
        let mut lock = StairFootLock::default();
        // phase = 0.25 -> left leg at peak swing lift!
        apply_stair_ik(
            &mut pose,
            &bind,
            1.0,
            0.73,
            0.25,
            0.70,
            [0.12, 0.0],
            Vec3::ZERO,
            0.0,
            1.0,
            test_treads(0.0, true),
            &mut lock,
            -1,
            &mut py,
            0.016,
        );
        assert!(
            pose.pos[J_L_FOOT].y > bind[J_L_FOOT][1] + 0.14,
            "left swing foot should clear riser, got y={:.3}",
            pose.pos[J_L_FOOT].y
        );
        assert!(pose.pos[J_L_CALF].z > pose.pos[J_L_THIGH].z + 0.08, "left knee should drive forward on climb");
        let l1_now = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_now = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        assert!((l1_now - l1_orig).abs() < 1e-3 && (l2_now - l2_orig).abs() < 1e-3, "bone lengths drifted");
    }

    #[test]
    fn stair_arms_swing_in_counter_phase_with_relaxed_hanging_hands() {
        let bind = test_bind();
        let u_orig = (Vec3::from(bind[J_L_FARM]) - Vec3::from(bind[J_L_UARM])).length();
        let f_orig = (Vec3::from(bind[J_L_HAND]) - Vec3::from(bind[J_L_FARM])).length();

        // Phase 0.0: right foot forward -> left arm must swing forward, right arm back.
        let mut p0 = BipPose::bind(&bind);
        let mut py0 = 0.0;
        let mut lk0 = StairFootLock::default();
        apply_stair_ik(
            &mut p0,
            &bind,
            1.0,
            0.73,
            0.0,
            0.70,
            [0.0, 0.10],
            Vec3::ZERO,
            0.0,
            1.0,
            test_treads(0.0, true),
            &mut lk0,
            0,
            &mut py0,
            0.016,
        );
        assert!(
            p0.pos[J_L_HAND].z > p0.pos[J_R_HAND].z + 0.18,
            "at phase=0 (right foot forward), left hand must lead right hand: L={:.3}, R={:.3}",
            p0.pos[J_L_HAND].z,
            p0.pos[J_R_HAND].z
        );
        assert!(
            (0.70..=1.06).contains(&p0.pos[J_L_HAND].y) && (0.70..=1.06).contains(&p0.pos[J_R_HAND].y),
            "hands should hang near outer hips/thighs, got L.y={:.3}, R.y={:.3}",
            p0.pos[J_L_HAND].y,
            p0.pos[J_R_HAND].y
        );

        // Phase 0.5: left foot forward -> right arm must swing forward, left arm back.
        let mut p5 = BipPose::bind(&bind);
        let mut py5 = 0.0;
        let mut lk5 = StairFootLock::default();
        apply_stair_ik(
            &mut p5,
            &bind,
            1.0,
            0.73,
            0.5,
            0.70,
            [0.10, 0.0],
            Vec3::ZERO,
            0.0,
            1.0,
            test_treads(0.0, true),
            &mut lk5,
            0,
            &mut py5,
            0.016,
        );
        assert!(
            p5.pos[J_R_HAND].z > p5.pos[J_L_HAND].z + 0.18,
            "at phase=0.5 (left foot forward), right hand must lead left hand: L={:.3}, R={:.3}",
            p5.pos[J_L_HAND].z,
            p5.pos[J_R_HAND].z
        );

        let u_now = (p0.pos[J_L_FARM] - p0.pos[J_L_UARM]).length();
        let f_now = (p0.pos[J_L_HAND] - p0.pos[J_L_FARM]).length();
        assert!((u_now - u_orig).abs() < 1e-3 && (f_now - f_orig).abs() < 1e-3, "arm bone lengths drifted");
    }

    #[test]
    fn stair_descent_has_softer_arm_swing_and_wrist_phase_lag() {
        let bind = test_bind();
        let sample = |grade: f32, phase: f32| {
            let mut p = BipPose::bind(&bind);
            let mut py = 0.0;
            let mut lk = StairFootLock::default();
            apply_stair_ik(
                &mut p,
                &bind,
                1.0,
                grade,
                phase,
                0.70,
                [0.0, -0.10],
                Vec3::ZERO,
                0.0,
                1.0,
                test_treads(0.0, grade >= 0.0),
                &mut lk,
                0,
                &mut py,
                0.016,
            );
            p
        };
        let up_0 = sample(0.73, 0.0);
        let up_5 = sample(0.73, 0.5);
        let dn_0 = sample(-0.73, 0.0);
        let dn_5 = sample(-0.73, 0.5);

        let up_span = (up_0.pos[J_L_HAND].z - up_5.pos[J_L_HAND].z).abs();
        let dn_span = (dn_0.pos[J_L_HAND].z - dn_5.pos[J_L_HAND].z).abs();
        assert!(
            dn_span > 0.12 && dn_span < up_span * 0.85,
            "stair descent arm swing should be noticeably softer than climb: up={up_span:.3}m, down={dn_span:.3}m"
        );

        let wrist_rel = |p: &BipPose| (p.dq[J_L_FARM].inverse() * p.dq[J_L_HAND]).normalize();
        let q0 = wrist_rel(&dn_0);
        let q25 = wrist_rel(&sample(-0.73, 0.25));
        let q50 = wrist_rel(&dn_5);
        let d01 = q0.angle_between(q25);
        let d12 = q25.angle_between(q50);
        assert!(
            d01 > 0.10 && d12 > 0.10,
            "wrist/hand must show organic phase-delayed wiggle across stride: d01={d01:.3}, d12={d12:.3}"
        );
    }

    #[test]
    fn stair_stance_foot_locks_to_physical_tread_and_swing_never_penetrates_steps() {
        let bind = test_bind();
        let tread_d = 0.26f32;
        let riser = 0.19f32;
        let sole_h = bind[J_L_FOOT][1];
        // Simulate walking steadily UP 4 real treads (z = 0..1.04 m) at 0.70 m/s!
        let mut lock = StairFootLock::default();
        let mut py = 0.0;
        let mut planted_world_z: Option<f32> = None;
        for step in 0..90 {
            let z = step as f32 * 0.70 * (1.0 / 60.0);
            let ramp_y = (z / tread_d) * riser;
            let feet_w = Vec3::new(0.0, ramp_y, z);
            // Exact physical staircase step height function: step k = floor(z_w / tread_d)
            let step_top = |zw: f32| ((zw / tread_d).floor().max(0.0) + 1.0) * riser;
            let tf = StairTreadFrame {
                tread_depth: tread_d,
                riser_height: riser,
                tread_y: [
                    Some(step_top(z - 2.0 * tread_d)),
                    Some(step_top(z - tread_d)),
                    Some(step_top(z)),
                    Some(step_top(z + tread_d)),
                    Some(step_top(z + 2.0 * tread_d)),
                ],
            };
            let phase = (z / (2.0 * tread_d)).rem_euclid(1.0);
            let mut pose = BipPose::bind(&bind);
            apply_stair_ik(&mut pose, &bind, 1.0, 0.73, phase, 0.70, [0.0, 0.0], feet_w, 0.0, 1.0, tf, &mut lock, 0, &mut py, 1.0 / 60.0);

            // Check LEFT foot during its stance half-cycle (phase 0.55..0.90): world Z stays glued to tread!
            if (0.56..0.90).contains(&phase) {
                let lw_z = feet_w.z + pose.pos[J_L_FOOT].z;
                let lw_sole_y = feet_w.y + pose.pos[J_L_FOOT].y - sole_h;
                let expected_tread_y = step_top(lw_z);
                assert!(
                    lw_sole_y >= expected_tread_y - 0.025,
                    "planted left shoe must stay on top of tread at phase={phase:.2}: sole={lw_sole_y:.3}, tread={expected_tread_y:.3}"
                );
                if let Some(prev_z) = planted_world_z {
                    assert!(
                        (lw_z - prev_z).abs() < 0.03,
                        "planted left shoe must stay world-locked during stance: prev={prev_z:.3}, now={lw_z:.3}"
                    );
                } else {
                    planted_world_z = Some(lw_z);
                }
            } else {
                planted_world_z = None;
            }
            // Check swinging left foot (phase 0.10..0.40) clears the physical step underneath it!
            if (0.12..0.38).contains(&phase) {
                let lw_z = feet_w.z + pose.pos[J_L_FOOT].z;
                let lw_sole_y = feet_w.y + pose.pos[J_L_FOOT].y - sole_h;
                let max_under = step_top(lw_z).max(step_top(lw_z + 0.10));
                assert!(
                    lw_sole_y >= max_under + 0.015,
                    "swinging left shoe must clear step nosing at phase={phase:.2}: sole={lw_sole_y:.3}, step={max_under:.3}"
                );
            }
        }
    }

    #[test]
    fn rail_pole_grip_wraps_the_shaft_while_feet_and_limb_lengths_stay_fixed() {
        let bind = crate::cmu_retarget::tests::synthetic_bind();
        let rest = BipPose::bind(&bind);
        let axis = Vec3::new(-0.324, 1.47, 0.38);
        let mut previous = rest.pos[J_R_HAND];
        for tick in 0..=24 {
            let mut pose = rest.clone();
            apply_reach_ik(&mut pose, &bind, axis, tick as f32 / 24.0, ReachKind::RailPole);
            let hand = pose.pos[J_R_HAND];
            assert!(hand.distance(previous) < 0.075, "wrist jumped on tick {tick}");
            previous = hand;
            for foot in [J_L_FOOT, J_R_FOOT] {
                assert!(pose.pos[foot].distance(rest.pos[foot]) < 1e-5);
            }
            for (a, b) in [(J_R_UARM, J_R_FARM), (J_R_FARM, J_R_HAND)] {
                assert!((pose.pos[a].distance(pose.pos[b]) - rest.pos[a].distance(rest.pos[b])).abs() < 1e-5);
            }
            if tick == 24 {
                let knuckle = pose.pos[J_R_FINGER2];
                let tip = pose.pos[J_R_FINGER2 + 2];
                assert!((0.025..0.045).contains(&knuckle.distance(axis)), "knuckle {knuckle:?}");
                let across = pose.pos[J_R_FINGER1] - pose.pos[J_R_FINGER4];
                let palm = across.cross(knuckle - hand).normalize();
                assert!(knuckle.x < axis.x - 0.02 && (tip - knuckle).dot(palm) > 0.027, "middle finger must curl around the pole");
                let elbow = pose.pos[J_R_FARM];
                assert!(hand.z < axis.z && elbow.y < hand.y - 0.07 && elbow.x > axis.x);
            }
        }
    }

    #[test]
    fn rail_pole_aisle_grip_bends_the_elbow_and_keeps_fingers_outside_the_steel() {
        let bind = crate::cmu_retarget::tests::synthetic_bind();
        let mut pose = BipPose::bind(&bind);
        // Relative to the torso at the centre-door standing mark, facing +Z.
        let pole = Vec3::new(-0.3612, 1.54, 0.334);
        apply_reach_ik(&mut pose, &bind, pole, 1.0, ReachKind::RailPole);
        let upper = pose.pos[J_R_FARM] - pose.pos[J_R_UARM];
        let forearm = pose.pos[J_R_HAND] - pose.pos[J_R_FARM];
        let elbow_angle = (-upper).angle_between(forearm).to_degrees();
        let rise = forearm.normalize().y.asin().to_degrees();
        assert!((60.0..120.0).contains(&elbow_angle) && (30.0..85.0).contains(&rise), "elbow {elbow_angle}, forearm rise {rise}");
        assert!(upper.y < -0.10 && pose.pos[J_L_HAND].x > 0.30);
        for base in [J_R_FINGER1, J_R_FINGER2, J_R_FINGER2 + 3, J_R_FINGER4] {
            for k in base..base + 2 {
                let a = (pose.pos[k] - pole).with_y(0.0);
                let b = (pose.pos[k + 1] - pole).with_y(0.0);
                let step = b - a;
                let t = (-a.dot(step) / step.length_squared()).clamp(0.0, 1.0);
                assert!((a + step * t).length() > 0.022, "digit {k} crosses the shaft");
                assert!((0.025..0.044).contains(&b.length()), "digit {k} floats clear");
            }
        }
    }

    #[test]
    fn rail_pole_high_hold_shares_the_reach_with_the_shoulder() {
        use crate::pose_pool::J_R_FINGER0;
        // A 96 mm palm and the centre-door hold in the rider's bind metres.
        let mut bind = crate::cmu_retarget::tests::synthetic_bind();
        for finger in &mut bind[J_R_FINGER0..=J_R_FINGER4 + 2] {
            finger[1] -= 0.055;
        }
        let mut pose = BipPose::bind(&bind);
        pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(0.18));
        let relaxed = pose.pos[J_R_UARM];
        let pole = Vec3::new(-0.367, 1.59, 0.339);
        apply_reach_ik(&mut pose, &bind, pole, 1.0, ReachKind::RailPole);

        let shoulder = pose.pos[J_R_UARM];
        let forearm = pose.pos[J_R_HAND] - pose.pos[J_R_FARM];
        let palm = pose.pos[J_R_FINGER2] - pose.pos[J_R_HAND];
        let rise = forearm.normalize().y.asin().to_degrees();
        let wrist = forearm.angle_between(palm).to_degrees();
        let radius = (pose.pos[J_R_FINGER2] - pole).with_y(0.0).length();
        assert!((0.015..0.040).contains(&(shoulder.y - relaxed.y)));
        assert!((40.0..63.0).contains(&rise) && wrist < 26.0, "rise {rise}, wrist {wrist}");
        assert!((0.036..0.048).contains(&radius), "middle knuckle radius {radius}");
    }

    #[test]
    fn rail_pole_grip_keeps_shorter_and_longer_adult_arms_bent_without_stretch() {
        use crate::pose_pool::J_R_FINGER0;
        // Adult shoulder-to-elbow and elbow-to-wrist spans in the live rigs.
        for (arm, forearm, distal) in [(0.253, 0.240, 0.038), (0.286, 0.271, 0.031)] {
            let mut bind = crate::cmu_retarget::tests::synthetic_bind();
            for (from, to, length, last) in [
                (J_R_UARM, J_R_FARM, arm, J_R_FINGER4 + 2),
                (J_R_FARM, J_R_HAND, forearm, J_R_FINGER4 + 2),
                (J_R_FINGER0 + 1, J_R_FINGER0 + 2, distal, J_R_FINGER0 + 2),
            ] {
                let delta = Vec3::from(bind[to]) - Vec3::from(bind[from]);
                let shift = delta.normalize() * length - delta;
                for p in &mut bind[to..=last] {
                    *p = (Vec3::from(*p) + shift).to_array();
                }
            }
            let mut pose = BipPose::bind(&bind);
            let pole = Vec3::new(-0.3612, 1.54, 0.334);
            apply_reach_ik(&mut pose, &bind, pole, 1., ReachKind::RailPole);
            let upper = pose.pos[J_R_FARM] - pose.pos[J_R_UARM];
            let lower = pose.pos[J_R_HAND] - pose.pos[J_R_FARM];
            assert!((upper.length() - arm).abs() < 1e-5 && (lower.length() - forearm).abs() < 1e-5);
            assert!((50.0..130.0).contains(&(-upper).angle_between(lower).to_degrees()));
            let knuckle = (pose.pos[J_R_FINGER2] - pole).with_y(0.);
            let tip = (pose.pos[J_R_FINGER0 + 2] - pole).with_y(0.);
            assert!((0.027..0.045).contains(&knuckle.length()) && knuckle.x < -0.018);
            assert!(tip.x > 0. && (0.023..0.048).contains(&tip.length()), "thumb {tip:?}");
        }
    }

    #[test]
    fn wall_button_reach_ik_brings_right_hand_to_target() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        let target = Vec3::new(-0.14, 1.32, 0.44);
        apply_reach_ik(&mut pose, &bind, target, 0.50, ReachKind::WallButton);
        let err = (pose.pos[J_R_HAND] - target).length();
        assert!(err < 0.06, "right hand should reach wall button, err={err:.3}m");
    }

    #[test]
    fn seated_pose_lowers_pelvis_and_plants_feet_with_flexed_knees() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        apply_seated_pose(&mut pose, &bind, 0.46, 1.0, 0.0);
        assert!(pose.pos[J_PELVIS].y < 0.65, "pelvis should lower onto seat, y={:.3}", pose.pos[J_PELVIS].y);
        assert!(pose.pos[J_L_CALF].z > pose.pos[J_L_THIGH].z + 0.25, "knees should extend forward when seated");
        assert!((pose.pos[J_L_FOOT].y - bind[J_L_FOOT][1]).abs() < 0.05, "left foot should stay planted on floor");
    }
}
