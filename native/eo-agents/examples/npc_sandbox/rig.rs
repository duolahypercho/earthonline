//! Canonical 55-joint `Bip01` bind skeleton, procedural CPU locomotion & reaction
//! pose synthesis, `FacialController` 67-morph evaluation, and per-frame
//! biomechanical telemetry extraction (`foot_slide_cm`, `ground_err_cm`,
//! `bone_drift_mm`, `max_joint_vel_deg_s`, `hyper_ext_count`, 3-tier gaze angles).

use eo_agents::morphs::{FacialController, FacialInput, FacialOutput, SpeechVisemeInput};
use eo_agents::npc_live_motion::{
    LiveMotionInput, LiveMotionState, step_npc_pose, synthesize_locomotion_base_pose,
};
use eo_agents::pose_pool::{
    BipPose, J_HEAD, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_TOE, J_L_UARM,
    J_LEYE, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FOOT, J_R_HAND, J_R_THIGH,
    J_R_TOE, J_R_UARM, J_REYE, J_SPINE, J_SPINE1, J_SPINE2, LIVE_POSE_JOINTS, apply_foot_slope_ik,
    apply_prop_upper_body_layer_with_bind, normalize_relaxed_hand,
};
use eo_sim::output::{
    AgentInstance, HeldPropKind, NpcBehaviorCue, NpcReactionKind, NpcRichState, SocialState,
};
use glam::{Quat, Vec3};
use serde::Serialize;

/// Static parent table mirroring `eo_agents::pose_pool::JOINT_PARENT`.
pub const JOINT_PARENT: [Option<usize>; LIVE_POSE_JOINTS] = [
    None,     // 0 Pelvis
    Some(0),  // 1 Spine
    Some(1),  // 2 Spine1
    Some(2),  // 3 Spine2
    Some(3),  // 4 Neck
    Some(4),  // 5 Head
    Some(5),  // 6 MJaw
    Some(5),  // 7 LEye
    Some(5),  // 8 REye
    Some(3),  // 9 L Clavicle
    Some(9),  // 10 L UpperArm
    Some(10), // 11 L Forearm
    Some(11), // 12 L Hand
    Some(12), // 13 L Finger0
    Some(13), // 14 L Finger01
    Some(14), // 15 L Finger02
    Some(12), // 16 L Finger1
    Some(16), // 17 L Finger11
    Some(17), // 18 L Finger12
    Some(12), // 19 L Finger2
    Some(19), // 20 L Finger21
    Some(20), // 21 L Finger22
    Some(12), // 22 L Finger3
    Some(22), // 23 L Finger31
    Some(23), // 24 L Finger32
    Some(12), // 25 L Finger4
    Some(25), // 26 L Finger41
    Some(26), // 27 L Finger42
    Some(3),  // 28 R Clavicle
    Some(28), // 29 R UpperArm
    Some(29), // 30 R Forearm
    Some(30), // 31 R Hand
    Some(31), // 32 R Finger0
    Some(32), // 33 R Finger01
    Some(33), // 34 R Finger02
    Some(31), // 35 R Finger1
    Some(35), // 36 R Finger11
    Some(36), // 37 R Finger12
    Some(31), // 38 R Finger2
    Some(38), // 39 R Finger21
    Some(39), // 40 R Finger22
    Some(31), // 41 R Finger3
    Some(41), // 42 R Finger31
    Some(42), // 43 R Finger32
    Some(31), // 44 R Finger4
    Some(44), // 45 R Finger41
    Some(45), // 46 R Finger42
    Some(0),  // 47 L Thigh
    Some(47), // 48 L Calf
    Some(48), // 49 L Foot
    Some(49), // 50 L Toe0
    Some(0),  // 51 R Thigh
    Some(51), // 52 R Calf
    Some(52), // 53 R Foot
    Some(53), // 54 R Toe0
];

/// Canonical 55-joint `Bip01` adult rest skeleton shared with `eo_agents::npc_live_motion`.
pub fn canonical_bip_bind() -> [[f32; 3]; LIVE_POSE_JOINTS] {
    eo_agents::npc_live_motion::canonical_bip_bind()
}

/// Persistent per-actor rig & biomechanical tracking state across 60 Hz steps.
#[derive(Clone, Debug)]
pub struct AgentRigState {
    pub facial: FacialController,
    pub live_motion: LiveMotionState,
    pub eye_yaw: f32,
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub shoulder_yaw: f32,
    pub breath_phase: f32,
    pub prev_pose: Option<BipPose>,
    pub prev_l_foot_world: Option<Vec3>,
    pub prev_r_foot_world: Option<Vec3>,
    pub prev_l_planted: bool,
    pub prev_r_planted: bool,
    pub l_lock_xz: Option<[f32; 2]>,
    pub r_lock_xz: Option<[f32; 2]>,
    /// Smooth 0..1 umbrella open/deploy factor (0.35 s staged open instead of instant pop-in).
    pub umbrella_open: f32,
    /// Previous world-space right hand position & smoothed bag swing offset for turn pendulum lag.
    pub prev_r_hand_world: Option<Vec3>,
    pub bag_swing_world: Vec3,
    pub initialized: bool,
}

impl Default for AgentRigState {
    fn default() -> Self {
        Self {
            facial: FacialController::default(),
            live_motion: LiveMotionState::default(),
            eye_yaw: 0.0,
            head_yaw: 0.0,
            head_pitch: 0.0,
            shoulder_yaw: 0.0,
            breath_phase: 0.0,
            prev_pose: None,
            prev_l_foot_world: None,
            prev_r_foot_world: None,
            prev_l_planted: false,
            prev_r_planted: false,
            l_lock_xz: None,
            r_lock_xz: None,
            umbrella_open: 0.0,
            prev_r_hand_world: None,
            bag_swing_world: Vec3::ZERO,
            initialized: false,
        }
    }
}

/// Per-frame biomechanical telemetry for one actor.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AgentStepTelemetry {
    pub max_foot_slide_cm: f32,
    pub max_ground_err_cm: f32,
    pub max_bone_drift_mm: f32,
    pub max_joint_vel_deg_s: f32,
    pub hyper_ext_count: u32,
    pub eye_yaw_deg: f32,
    pub head_yaw_deg: f32,
    pub shoulder_yaw_deg: f32,
    pub chest_lift_mm: f32,
    pub l_foot_planted: bool,
    pub r_foot_planted: bool,
    pub l_foot_slide_cm: f32,
    pub r_foot_slide_cm: f32,
    pub l_ground_err_cm: f32,
    pub r_ground_err_cm: f32,
}

/// Physical action choreography pose overlay for real-earth street interactions.
/// Mirrors `eo_agents::npc_live_motion::ActionChoreography` for Phase 2 drop-in wiring.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SandboxActionPose {
    #[default]
    None,
    ShoveRecoil { intensity: f32, phase: f32 },
    PushBack { phase: f32 },
    BrawlGuard { phase: f32 },
    BrawlWindup { phase: f32 },
    BrawlStrike { phase: f32 },
    HandsUpSurrender { tremble: f32 },
    CrouchTakeCover { phase: f32 },
    CarDoorStruggle { phase: f32 },
    CurbTumble { phase: f32 },
    Dial911Covert { phase: f32 },
    FilmPhone { phase: f32 },
    WallLeanRelaxed { phase: f32 },
    SmokePuffIdle { phase: f32 },
    UnhousedSitRest { phase: f32 },
    CartPush { phase: f32 },
}

/// Complete rendered snapshot of one character at a captured frame.
#[derive(Clone, Debug)]
pub struct RenderedActor {
    pub tag: String,
    pub citizen_id: u32,
    pub is_player: bool,
    pub color: [f32; 3],
    pub world_pos: Vec3,
    pub heading: f32,
    pub scale: f32,
    pub pose: BipPose,
    pub facial: FacialOutput,
    pub held_prop: HeldPropKind,
    pub umbrella_open: f32,
    pub bag_swing_world: Vec3,
    pub torso_fwd_world: Vec3,
    pub head_fwd_world: Vec3,
    pub eye_gaze_world: Vec3,
    pub telemetry: AgentStepTelemetry,
    pub reaction: NpcReactionKind,
    pub social_state: SocialState,
    pub is_smoking: bool,
    pub smoke_phase: f32,
    pub is_dialing_911: bool,
    pub dial_911_phase: f32,
    pub is_filming: bool,
    pub fear_level: f32,
}

/// Optional conversational lip-sync & listener overrides (used by S7 close-up scenario).
#[derive(Clone, Copy, Debug, Default)]
pub struct ConversationStepInput {
    pub speech_viseme: Option<SpeechVisemeInput>,
    pub listening_engagement: f32,
    pub listening_nod: f32,
    pub conversation_partner_world: Option<Vec3>,
    pub in_conversation: bool,
}

/// Evaluate the baseline 55-joint `BipPose` + `FacialController` (without `--npc-behavior`
/// or `--npc-live-motion` anticipation/posture layers).
#[allow(clippy::too_many_arguments)]
pub fn step_pose_baseline(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    step_pose_impl(state, bind, agent, rich, origin, time, dt, false, ground_fn)
}

/// Evaluate the production `eo_agents::npc_live_motion::step_npc_pose` +
/// `eo_agents::morphs::FacialController` pipeline directly on CPU.
#[allow(clippy::too_many_arguments)]
pub fn step_pose_live_motion(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    step_pose_live_motion_with_conv(state, bind, agent, rich, origin, time, dt, None, ground_fn)
}

/// Evaluate the production `eo_agents::npc_live_motion::step_npc_pose` +
/// `eo_agents::morphs::FacialController` pipeline with optional audio-synchronized
/// speech viseme & conversational listening cues.
#[allow(clippy::too_many_arguments)]
pub fn step_pose_live_motion_with_conv(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    conv: Option<ConversationStepInput>,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    step_pose_live_motion_with_action(
        state,
        bind,
        agent,
        rich,
        origin,
        time,
        dt,
        conv,
        SandboxActionPose::None,
        0.0,
        ground_fn,
    )
}

/// Evaluate the production `eo_agents::npc_live_motion::step_npc_pose` +
/// `eo_agents::morphs::FacialController` pipeline with an optional physical
/// `SandboxActionPose` choreography layer and fear/terror facial drive.
///
/// INTEGRATION HOOK (Phase 2 — anim-story-dev):
/// Once `ActionChoreography` and `FacialInput::fear_terror` merge into `eo-agents`,
/// map `SandboxActionPose` directly onto `LiveMotionInput::action` and `finp.fear_terror`.
#[allow(clippy::too_many_arguments)]
pub fn step_pose_live_motion_with_action(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    conv: Option<ConversationStepInput>,
    action: SandboxActionPose,
    fear_terror: f32,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    let dt = dt.clamp(1e-4, 0.1);
    let wx = origin[0] + f64::from(agent.pos[0]);
    let wz = origin[1] + f64::from(agent.pos[2]);
    let wy = ground_fn(wx, wz) as f32;
    let world_pos = Vec3::new(wx as f32, wy, wz as f32);
    let world_rot = Quat::from_rotation_y(agent.heading);
    let scale = 1.0f32;
    let speed = agent.speed.max(0.0);
    let gait_phase = (agent.anim / std::f32::consts::TAU).rem_euclid(1.0);

    // Local terrain slope pitch along heading direction.
    let (sx, sz) = (f64::from(agent.heading.sin()), f64::from(agent.heading.cos()));
    let y_ahead = ground_fn(wx + sx * 0.40, wz + sz * 0.40);
    let y_behind = ground_fn(wx - sx * 0.40, wz - sz * 0.40);
    let slope_pitch = ((y_ahead - y_behind) / 0.80).atan() as f32;

    let default_rich = NpcRichState::default();
    let rich_ref = rich.unwrap_or(&default_rich);
    let reaction = rich_ref.behavior.reaction;

    // 1. Base locomotion pose from `eo_agents::npc_live_motion::synthesize_locomotion_base_pose`.
    let mut base_pose = synthesize_locomotion_base_pose(
        bind,
        speed,
        gait_phase,
        slope_pitch,
        reaction,
        rich_ref,
        time as f32,
    );

    // Handheld prop upper-body mask + free hand normalization (same order as `LivePosePool`).
    let held = rich_ref.held_prop;
    if held != HeldPropKind::None && action == SandboxActionPose::None {
        apply_prop_upper_body_layer_with_bind(&mut base_pose, Some(bind), held, speed);
    }
    match held {
        HeldPropKind::None => {
            normalize_relaxed_hand(&mut base_pose, bind, false);
            normalize_relaxed_hand(&mut base_pose, bind, true);
        }
        HeldPropKind::ShoppingBasket => normalize_relaxed_hand(&mut base_pose, bind, true),
        HeldPropKind::ShoppingCart => {}
        _ => normalize_relaxed_hand(&mut base_pose, bind, false),
    }

    // Apply physical action choreography onto `base_pose` before `step_npc_pose` so
    // inertialization, velocity slew ceilings, anatomical joint clamps, and planted-foot
    // world-space locking all operate seamlessly on top!
    if action != SandboxActionPose::None {
        apply_sandbox_action_pose(&mut base_pose, bind, action, time as f32);
    }

    // When a dedicated action choreography owns upper-body arms, strip competing generic
    // VerbalSnap/ConfrontOrFlee/Film upper-body IK overrides inside `step_npc_pose` while
    // keeping gaze, attention, tension, exertion, and startle completely active.
    let rich_override: Option<NpcRichState> = if action != SandboxActionPose::None {
        let mut r = rich_ref.clone();
        r.behavior.reaction = NpcReactionKind::None;
        if matches!(
            r.social_state,
            SocialState::ArgueTalk | SocialState::ConfrontThief | SocialState::Greeting
        ) {
            r.social_state = SocialState::BystanderLook;
        }
        Some(r)
    } else {
        None
    };
    let effective_rich: Option<&NpcRichState> = rich_override.as_ref().or(rich);

    let speed_bucket = if speed < 0.15 {
        0u64
    } else if speed < 2.2 {
        1
    } else {
        2
    };
    let action_tag: u64 = match action {
        SandboxActionPose::None => 0,
        SandboxActionPose::ShoveRecoil { .. } => 1,
        SandboxActionPose::PushBack { .. } => 2,
        SandboxActionPose::BrawlGuard { .. } => 3,
        SandboxActionPose::BrawlWindup { .. } => 4,
        SandboxActionPose::BrawlStrike { .. } => 5,
        SandboxActionPose::HandsUpSurrender { .. } => 6,
        SandboxActionPose::CrouchTakeCover { .. } => 7,
        SandboxActionPose::CarDoorStruggle { .. } => 8,
        SandboxActionPose::CurbTumble { .. } => 9,
        SandboxActionPose::Dial911Covert { .. } => 10,
        SandboxActionPose::FilmPhone { .. } => 11,
        SandboxActionPose::WallLeanRelaxed { .. } => 12,
        SandboxActionPose::SmokePuffIdle { .. } => 13,
        SandboxActionPose::UnhousedSitRest { .. } => 14,
        SandboxActionPose::CartPush { .. } => 15,
    };
    let state_key = (action_tag << 32)
        | ((held as u64) << 24)
        | ((reaction as u64) << 16)
        | ((rich_ref.social_state as u64) << 8)
        | ((rich_ref.activity_hint as u64) << 2)
        | speed_bucket;

    let beh = rich_ref.behavior;
    let beh_partner = beh
        .conversation_partner_pos
        .iter()
        .all(|v| v.is_finite())
        .then(|| {
            Vec3::new(
                beh.conversation_partner_pos[0] as f32,
                beh.conversation_partner_pos[1] as f32,
                beh.conversation_partner_pos[2] as f32,
            )
        });
    let beh_listen_nod = if beh.listening_nod.is_finite() { beh.listening_nod.clamp(0.0, 1.0) } else { 0.0 };
    let beh_listen_eng = if beh_listen_nod > 0.02 || (!beh.is_speaking && beh_partner.is_some()) {
        0.88
    } else {
        0.0
    };
    let beh_emph = if beh.speaking_emphasis.is_finite() { beh.speaking_emphasis.clamp(0.0, 1.0) } else { 0.0 };
    let beh_speak_energy = if beh.is_speaking { 0.72 } else { 0.0 };
    let beh_sweat = if beh.sweat_exertion.is_finite() { beh.sweat_exertion.clamp(0.0, 1.0) } else { 0.0 };

    let conv_sv = conv.and_then(|c| c.speech_viseme);
    let inp = LiveMotionInput {
        citizen_key: u64::from(rich.map_or(agent.id, |r| r.citizen_id)),
        world_pos,
        world_rot,
        scale,
        speed,
        gait_phase,
        time,
        dt,
        region_origin: origin,
        state_key,
        rich: effective_rich,
        is_seated: false,
        in_car_transfer: false,
        flat_interior: false,
        speaking_emphasis: conv_sv.filter(|s| s.is_speaking).map_or(0.0, |s| s.stress_beat).max(beh_emph),
        speaking_energy: conv_sv.filter(|s| s.is_speaking).map_or(0.0, |s| s.vocal_energy).max(beh_speak_energy),
        listening_engagement: conv.map_or(0.0, |c| c.listening_engagement).max(beh_listen_eng),
        listening_nod: conv.map_or(0.0, |c| c.listening_nod).max(beh_listen_nod),
        conversation_partner_world: conv.and_then(|c| c.conversation_partner_world).or(beh_partner),
    };

    // 2. Production `eo_agents::npc_live_motion::step_npc_pose`!
    let (mut pose, nt) = step_npc_pose(&mut state.live_motion, &base_pose, bind, &inp, ground_fn);
    sanitize_pose(&mut pose, bind);
    update_prop_dynamics(state, &pose, world_pos, world_rot, scale, held, dt);

    // 3. Production 67-channel `FacialController` fed with `npc_live_motion` respiration/exertion/tension/startle.
    // Always compute shortest-path residual eye yaw strictly relative to head yaw (`<= 34 deg`) so eyes
    // lead head organically without ever diverging backward during rapid 180-deg body turns!
    let head_yaw_rad = if nt.head_yaw_deg.is_finite() { nt.head_yaw_deg.to_radians() } else { 0.0 };
    let eye_yaw_rad = if nt.eye_yaw_deg.is_finite() { nt.eye_yaw_deg.to_radians() } else { head_yaw_rad };
    let residual_eye_yaw = wrap_pi(eye_yaw_rad - head_yaw_rad).clamp(-34.0_f32.to_radians(), 34.0_f32.to_radians());
    let eye_local_target = if residual_eye_yaw.abs() > 0.01 {
        Some(Vec3::new(residual_eye_yaw.sin() * 2.0, 0.0, residual_eye_yaw.cos() * 2.0))
    } else {
        None
    };
    let mut finp = if let Some(r) = rich {
        FacialInput::from_rich(r, time, dt, eye_local_target, 13.5, 0.0)
    } else {
        FacialInput {
            citizen_id: u64::from(agent.id),
            time,
            dt,
            look_target_local: eye_local_target,
            ..Default::default()
        }
    };
    finp.head_yaw_rad = head_yaw_rad;
    finp.walking_speed = speed;
    finp.exertion = nt.exertion.max(beh_sweat);
    finp.tension = nt.tension;
    finp.startle = nt.startle_recoil.max(fear_terror * 0.72);
    finp.surprise = finp.surprise.max(fear_terror * 0.88);
    finp.stress = finp.stress.max(fear_terror * 0.92);
    finp.breath_inhale = nt.breath_inhale;
    finp.flush_drive = if fear_terror > 0.45 {
        (finp.flush_drive * (1.0 - fear_terror * 0.75)).max(0.0)
    } else {
        finp.flush_drive.max(finp.exertion * 0.42)
    };
    if beh.is_speaking || beh_partner.is_some() || beh_listen_nod > 0.02 {
        finp.in_conversation = true;
    }
    if !beh.is_speaking && (beh_listen_nod > 0.02 || beh_partner.is_some()) {
        finp.is_listening = true;
    }
    if let Some(c) = conv {
        finp.speech_viseme = c.speech_viseme;
        finp.in_conversation = finp.in_conversation || c.in_conversation;
        finp.is_listening = finp.is_listening || c.listening_engagement > 0.05;
    }
    let facial = state.facial.step(&finp);

    // 4. World 3-tier gaze vectors anchored strictly to `pose.dq[J_SPINE2]` and `pose.dq[J_HEAD]`
    //    with eye gaze strictly clamped within `+-34 deg` yaw / `+-25 deg` pitch of head forward.
    let torso_fwd_world = safe_unit(world_rot * (pose.dq[J_SPINE2] * Vec3::Z), world_rot * Vec3::Z);
    let head_fwd_world = safe_unit(world_rot * (pose.dq[J_HEAD] * Vec3::Z), torso_fwd_world);
    let eye_total_yaw = (residual_eye_yaw + facial.gaze_offset_yaw_pitch[0])
        .clamp(-34.0_f32.to_radians(), 34.0_f32.to_radians());
    let eye_pitch = (0.5 * (facial.eye_left_yaw_pitch[1] + facial.eye_right_yaw_pitch[1]))
        .clamp(-25.0_f32.to_radians(), 25.0_f32.to_radians());
    let eye_local_dir =
        (Quat::from_rotation_y(eye_total_yaw) * Quat::from_rotation_x(-eye_pitch) * Vec3::Z).normalize_or(Vec3::Z);
    let eye_gaze_world = safe_unit(world_rot * (pose.dq[J_HEAD] * eye_local_dir), head_fwd_world);

    // 5. Translate production `NpcPoseTelemetry` into `AgentStepTelemetry`.
    let l_ground = ((nt.l_foot_world[1] as f64 - ground_fn(nt.l_foot_world[0] as f64, nt.l_foot_world[2] as f64)).abs() * 100.0) as f32;
    let r_ground = ((nt.r_foot_world[1] as f64 - ground_fn(nt.r_foot_world[0] as f64, nt.r_foot_world[2] as f64)).abs() * 100.0) as f32;

    let telemetry = AgentStepTelemetry {
        max_foot_slide_cm: nt.planted_foot_slide_cm,
        max_ground_err_cm: nt.ground_err_cm,
        max_bone_drift_mm: nt.max_bone_drift_mm,
        max_joint_vel_deg_s: nt.max_joint_vel_deg_s,
        hyper_ext_count: nt.hyper_ext_count,
        eye_yaw_deg: nt.eye_yaw_deg,
        head_yaw_deg: nt.head_yaw_deg,
        shoulder_yaw_deg: nt.shoulder_yaw_deg,
        chest_lift_mm: nt.breath_chest_lift_mm,
        l_foot_planted: nt.l_contact,
        r_foot_planted: nt.r_contact,
        l_foot_slide_cm: if nt.l_contact { nt.planted_foot_slide_cm } else { 0.0 },
        r_foot_slide_cm: if nt.r_contact { nt.planted_foot_slide_cm } else { 0.0 },
        l_ground_err_cm: if nt.l_contact { l_ground } else { 0.0 },
        r_ground_err_cm: if nt.r_contact { r_ground } else { 0.0 },
    };

    (pose, facial, torso_fwd_world, head_fwd_world, eye_gaze_world, telemetry)
}

/// Evaluate the candidate 55-joint `BipPose` + `FacialController` (legacy fallback alias).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn step_pose_with_behavior_cues(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    step_pose_impl(state, bind, agent, rich, origin, time, dt, true, ground_fn)
}

#[allow(clippy::too_many_arguments)]
fn step_pose_impl(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    agent: &AgentInstance,
    rich: Option<&NpcRichState>,
    origin: [f64; 2],
    time: f64,
    dt: f32,
    use_behavior_cues: bool,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> (BipPose, FacialOutput, Vec3, Vec3, Vec3, AgentStepTelemetry) {
    let dt = dt.clamp(1e-4, 0.1);
    let wx = origin[0] + f64::from(agent.pos[0]);
    let wz = origin[1] + f64::from(agent.pos[2]);
    let wy = ground_fn(wx, wz) as f32;
    let world_pos = Vec3::new(wx as f32, wy, wz as f32);
    let world_rot = Quat::from_rotation_y(agent.heading);
    let scale = 1.0f32;
    let speed = agent.speed.max(0.0);
    let phase = agent.anim;

    let cue = if use_behavior_cues {
        rich.map(|r| r.behavior).unwrap_or_default()
    } else {
        NpcBehaviorCue::default()
    };

    // 1. Base 55-joint locomotion / standing cycle.
    let (mut pose, l_stance, r_stance) =
        synthesize_gait_pose(bind, speed, phase, time as f32, agent.id, rich, &cue);

    // 2. Continuous posture & breathing modifiers (driven by `NpcBehaviorCue` when active).
    let mut chest_lift_mm = 0.0f32;
    if use_behavior_cues {
        let resp_hz = 0.25 + 0.43 * cue.exertion.max(rich.map_or(0.0, |r| r.stress * 0.5)).clamp(0.0, 1.0);
        state.breath_phase = (state.breath_phase + dt * resp_hz * std::f32::consts::TAU) % std::f32::consts::TAU;
        let inhale = 0.5 + 0.5 * state.breath_phase.sin();
        let amp = 0.018 + 0.032 * cue.exertion.clamp(0.0, 1.0);
        pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-amp * inhale));
        pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(-amp * 0.6 * inhale));
        pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(amp * 0.8 * inhale));
        pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-amp * 0.8 * inhale));
        chest_lift_mm = (amp * inhale * 260.0).max(0.0);

        // Rain / fatigue forward hunch + protective forearm shield
        if cue.posture_hunch > 0.02 {
            let h = cue.posture_hunch.clamp(0.0, 1.0);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.14 * h));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.16 * h));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.12 * h));
            if rich.is_none_or(|r| r.held_prop == HeldPropKind::None) {
                pose.rotate_subtree(J_L_UARM, Quat::from_rotation_x(-0.55 * h) * Quat::from_rotation_z(-0.15 * h));
                pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-0.95 * h));
            }
        }
        // Muscle / shoulder tension
        if cue.tension > 0.02 {
            let t = cue.tension.clamp(0.0, 1.0);
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(0.10 * t));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-0.10 * t));
        }
        // Startle recoil
        if cue.startle > 0.02 {
            let s = cue.startle.clamp(0.0, 1.0);
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.16 * s));
            pose.rotate_subtree(J_L_UARM, Quat::from_rotation_x(-0.42 * s) * Quat::from_rotation_z(0.24 * s));
            pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.42 * s) * Quat::from_rotation_z(-0.24 * s));
            pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-0.75 * s));
            pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.75 * s));
        }
        // Lateral sidestep torso bank
        if cue.sidestep_bias.abs() > 0.02 {
            let b = cue.sidestep_bias.clamp(-1.0, 1.0);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_z(-0.14 * b));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-0.12 * b));
        }
        // Reaction upper-body gestures
        match cue.reaction {
            NpcReactionKind::PauseInspectOrFilm => {
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-1.15) * Quat::from_rotation_y(0.20));
                pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.95));
            }
            NpcReactionKind::WarmGreet => {
                let wave = (time as f32 * 7.5).sin() * 0.22;
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-1.35) * Quat::from_rotation_z(-0.45 + wave));
                pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.85));
            }
            NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee => {
                let jab = (time as f32 * 6.0).sin() * 0.18;
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.90 + jab) * Quat::from_rotation_z(-0.22));
                pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.65));
                pose.rotate_subtree(J_L_UARM, Quat::from_rotation_x(-0.45) * Quat::from_rotation_z(0.18));
                pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-0.60));
            }
            _ => {}
        }
    }

    // 3. Social upper-body gestures from baseline `SocialState` (greeting / argue / flee)
    if let Some(r) = rich {
        match r.social_state {
            SocialState::Greeting if !use_behavior_cues || cue.reaction == NpcReactionKind::None => {
                let wave = (time as f32 * 6.5).sin() * 0.18;
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-1.15) * Quat::from_rotation_z(-0.35 + wave));
                pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.85));
            }
            SocialState::ArgueTalk | SocialState::ConfrontThief
                if !use_behavior_cues || cue.reaction == NpcReactionKind::None =>
            {
                let g = (time as f32 * 5.5).sin() * 0.16;
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.85 + g) * Quat::from_rotation_z(-0.20));
                pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.65));
            }
            SocialState::PanicFlee => {
                pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.16));
            }
            _ => {}
        }
    }

    // 4. Handheld prop IK layering + free hand normalization (using real `eo_agents::pose_pool`!).
    let held = rich.map_or(HeldPropKind::None, |r| r.held_prop);
    if held != HeldPropKind::None {
        apply_prop_upper_body_layer_with_bind(&mut pose, Some(bind), held, speed);
    }
    match held {
        HeldPropKind::None => {
            normalize_relaxed_hand(&mut pose, bind, false);
            normalize_relaxed_hand(&mut pose, bind, true);
        }
        HeldPropKind::ShoppingBasket => normalize_relaxed_hand(&mut pose, bind, true),
        HeldPropKind::ShoppingCart => {}
        _ => normalize_relaxed_hand(&mut pose, bind, false),
    }

    // 5. Eyes -> Head -> Shoulders attention & gaze chain.
    let (want_yaw, want_pitch, target_local_opt) = compute_attention_angles(
        world_pos,
        world_rot,
        &pose,
        origin,
        rich,
        &cue,
        use_behavior_cues,
        time as f32,
    );

    if !state.initialized {
        state.eye_yaw = want_yaw;
        state.head_yaw = want_yaw;
        state.head_pitch = want_pitch;
        state.shoulder_yaw = want_yaw * 0.25;
        state.initialized = true;
    } else if use_behavior_cues {
        // Hierarchical anticipation chain: eyes fastest (0.07s) -> head (0.20s) -> shoulders (0.38s)
        let a_eye = 1.0 - (-dt / 0.07).exp();
        let a_head = 1.0 - (-dt / 0.20).exp();
        let a_shld = 1.0 - (-dt / 0.38).exp();
        state.eye_yaw += (want_yaw - state.eye_yaw) * a_eye;
        state.head_yaw += (want_yaw.clamp(-1.05, 1.05) - state.head_yaw) * a_head;
        state.head_pitch += (want_pitch.clamp(-0.42, 0.38) - state.head_pitch) * a_head;
        state.shoulder_yaw += ((want_yaw * 0.32).clamp(-0.38, 0.38) - state.shoulder_yaw) * a_shld;
    } else {
        // Baseline uniform head-only tracking (no shoulder anticipation, single lag)
        let a = 1.0 - (-dt / 0.24).exp();
        state.head_yaw += (want_yaw.clamp(-0.85, 0.85) - state.head_yaw) * a;
        state.head_pitch += (want_pitch.clamp(-0.32, 0.32) - state.head_pitch) * a;
        state.eye_yaw = state.head_yaw;
        state.shoulder_yaw = 0.0;
    }

    if state.shoulder_yaw.abs() > 1e-4 {
        pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(state.shoulder_yaw));
    }
    let rel_head_yaw = (state.head_yaw - state.shoulder_yaw).clamp(-1.10, 1.10);
    if rel_head_yaw.abs() > 1e-4 || state.head_pitch.abs() > 1e-4 {
        pose.rotate_subtree(J_NECK, Quat::from_rotation_y(rel_head_yaw * 0.40) * Quat::from_rotation_x(-state.head_pitch * 0.35));
        pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(rel_head_yaw * 0.60) * Quat::from_rotation_x(-state.head_pitch * 0.65));
    }

    // 6. 2-bone foot slope & ground-lock IK:
    //    - Baseline runs standard `eo_agents::pose_pool::apply_foot_slope_ik`.
    //    - Candidate additionally enforces exact world-space stance foot contact locking
    //      with smooth reach-bounded release so planted feet stay < 1.5 cm slide & ground error.
    if use_behavior_cues {
        apply_stance_foot_lock(&mut pose, bind, world_pos, world_rot, scale, l_stance, r_stance, state, ground_fn);
    } else {
        apply_foot_slope_ik(&mut pose, bind, world_pos, world_rot, scale, ground_fn);
    }

    // 8. Sanitize pose + prop swing/umbrella dynamics + real 67-channel `FacialController` evaluation.
    sanitize_pose(&mut pose, bind);
    update_prop_dynamics(state, &pose, world_pos, world_rot, scale, held, dt);
    let residual_eye_yaw = wrap_pi(state.eye_yaw - state.head_yaw).clamp(-34.0_f32.to_radians(), 34.0_f32.to_radians());
    let eye_local_target = target_local_opt.or_else(|| {
        if residual_eye_yaw.abs() > 0.01 {
            Some(Vec3::new(residual_eye_yaw.sin() * 2.0, 0.0, residual_eye_yaw.cos() * 2.0))
        } else {
            None
        }
    });
    let mut finp = if let Some(r) = rich {
        FacialInput::from_rich(r, time, dt, eye_local_target, 13.5, 0.0)
    } else {
        FacialInput {
            citizen_id: u64::from(agent.id),
            time,
            dt,
            look_target_local: eye_local_target,
            ..Default::default()
        }
    };
    finp.head_yaw_rad = state.head_yaw;
    finp.walking_speed = speed;
    if use_behavior_cues {
        if cue.startle > 0.2 {
            finp.surprise = finp.surprise.max(cue.startle);
        }
        if cue.tension > 0.35 {
            finp.stress = finp.stress.max(cue.tension);
        }
        if cue.exertion > 0.3 {
            finp.arousal = finp.arousal.max(cue.exertion * 0.8);
            finp.flush_drive = finp.flush_drive.max(cue.exertion * 0.45);
        }
    }
    let facial = state.facial.step(&finp);

    // 9. Exact 3-tier world gaze/heading vectors (strictly finite & eye clamped <= 34 deg of head).
    let torso_fwd_world = safe_unit(world_rot * (pose.dq[J_SPINE2] * Vec3::Z), world_rot * Vec3::Z);
    let head_fwd_world = safe_unit(world_rot * (pose.dq[J_HEAD] * Vec3::Z), torso_fwd_world);
    let eye_mid_yaw = (0.5 * (facial.eye_left_yaw_pitch[0] + facial.eye_right_yaw_pitch[0]) + residual_eye_yaw * 0.5)
        .clamp(-34.0_f32.to_radians(), 34.0_f32.to_radians());
    let eye_mid_pitch = (0.5 * (facial.eye_left_yaw_pitch[1] + facial.eye_right_yaw_pitch[1]))
        .clamp(-25.0_f32.to_radians(), 25.0_f32.to_radians());
    let eye_local_dir =
        (Quat::from_rotation_y(eye_mid_yaw) * Quat::from_rotation_x(-eye_mid_pitch) * Vec3::Z).normalize_or(Vec3::Z);
    let eye_gaze_world = safe_unit(world_rot * (pose.dq[J_HEAD] * eye_local_dir), head_fwd_world);

    // 10. Compute biomechanical telemetry.
    let telemetry = compute_telemetry(
        state,
        bind,
        &pose,
        world_pos,
        world_rot,
        scale,
        dt,
        l_stance,
        r_stance,
        chest_lift_mm,
        torso_fwd_world,
        head_fwd_world,
        eye_gaze_world,
        ground_fn,
    );

    (pose, facial, torso_fwd_world, head_fwd_world, eye_gaze_world, telemetry)
}

fn synthesize_gait_pose(
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    speed: f32,
    phase: f32,
    time: f32,
    seed_id: u32,
    rich: Option<&NpcRichState>,
    cue: &NpcBehaviorCue,
) -> (BipPose, bool, bool) {
    let mut pose = BipPose::bind(bind);
    let walk_w = ((speed - 0.08) / 0.45).clamp(0.0, 1.0);
    let run_w = ((speed - 2.3) / 2.2).clamp(0.0, 1.0);
    let idle_phase = time * 1.4 + (seed_id % 19) as f32 * 0.7;

    // Standing breathing / weight shift sway when idle
    if walk_w < 0.99 {
        let idle_w = 1.0 - walk_w;
        let sway = (idle_phase * 0.65).sin() * 0.014 * idle_w;
        pose.pos[J_PELVIS].x += sway;
        pose.solve_fk(bind);
        pose.rotate_subtree(J_SPINE, Quat::from_rotation_z(-sway * 1.2));
        // Relax arms slightly downward and forward at rest
        pose.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-0.08 * idle_w) * Quat::from_rotation_x(-0.05 * idle_w));
        pose.rotate_subtree(J_R_UARM, Quat::from_rotation_z(0.08 * idle_w) * Quat::from_rotation_x(-0.05 * idle_w));
        pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-0.18 * idle_w));
        pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-0.18 * idle_w));
    }

    let mut l_stance = true;
    let mut r_stance = true;

    if walk_w > 1e-3 {
        let lp = phase;
        let rp = phase + std::f32::consts::PI;

        let stride_amp = (0.30 + 0.24 * run_w) * walk_w;
        let knee_swing_amp = (0.72 + 0.45 * run_w) * walk_w;
        let arm_amp = (0.34 + 0.56 * run_w) * walk_w;

        // Pelvis vertical bounce & subtle twist — always re-solve FK so hip/spine bone lengths stay exact!
        // Lower pelvis ~4.8 cm while walking so stance knees stay naturally flexed and can comfortably
        // reach a full stride without horizontal foot-lock clamping.
        let bob = (2.0 * lp).cos().abs() * (0.016 + 0.020 * run_w) * walk_w;
        pose.pos[J_PELVIS].y -= (0.052 + 0.036 * run_w) * walk_w - bob;
        pose.solve_fk(bind);
        pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(lp.sin() * 0.065 * walk_w));
        pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-lp.sin() * 0.095 * walk_w));
        pose.rotate_subtree(J_SPINE, Quat::from_rotation_x((0.05 + 0.17 * run_w) * walk_w));

        // Left & right legs:
        //   cos(p) > 0 => sin(p) rising (-1 -> +1): leg swings FORWARD (+Z) with knee bent (SWING)
        //   cos(p) <= 0 => sin(p) falling (+1 -> -1): leg sweeps BACKWARD (-Z) planted (STANCE)
        let apply_leg = |pose: &mut BipPose, thigh: usize, calf: usize, foot: usize, p: f32| -> bool {
            let s = p.sin();
            let c = p.cos();
            let swing_lift = c.max(0.0); // peaks mid-swing as foot travels back -> front
            let thigh_x = -s * stride_amp; // negative X swings thigh forward (+Z)
            let knee_x = (0.08 * walk_w + swing_lift * knee_swing_amp + (-s).max(0.0) * 0.10 * run_w).clamp(0.04, 1.80);
            let ankle_x = (-0.10 * s * walk_w - swing_lift * 0.18 * walk_w).clamp(-0.32, 0.32);
            pose.rotate_subtree(thigh, Quat::from_rotation_x(thigh_x));
            pose.rotate_subtree(calf, Quat::from_rotation_x(knee_x));
            pose.rotate_subtree(foot, Quat::from_rotation_x(ankle_x));
            // Stance when foot is grounded sweeping front -> back
            c <= -0.05
        };

        l_stance = apply_leg(&mut pose, J_L_THIGH, J_L_CALF, J_L_FOOT, lp);
        r_stance = apply_leg(&mut pose, J_R_THIGH, J_R_CALF, J_R_FOOT, rp);

        // Contralateral arms
        let l_arm_x = lp.sin() * arm_amp;
        let r_arm_x = rp.sin() * arm_amp;
        let elbow_base = -0.22 * walk_w - 0.95 * run_w;
        pose.rotate_subtree(J_L_UARM, Quat::from_rotation_x(l_arm_x));
        pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(r_arm_x));
        pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x((elbow_base - lp.sin().max(0.0) * 0.28 * walk_w).clamp(-1.65, -0.05)));
        pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x((elbow_base - rp.sin().max(0.0) * 0.28 * walk_w).clamp(-1.65, -0.05)));
    }

    // Shift entire skeleton vertically so the lowest planted ankle sits flush at bind ankle height,
    // preserving exact bone lengths across all 55 joints.
    let min_ankle = pose.pos[J_L_FOOT].y.min(pose.pos[J_R_FOOT].y);
    let target_ankle = bind[J_L_FOOT][1];
    let shift_y = target_ankle - min_ankle;
    if shift_y.abs() > 1e-4 {
        for p in &mut pose.pos {
            p.y += shift_y;
        }
    }

    let _ = (rich, cue);
    (pose, l_stance, r_stance)
}

#[allow(clippy::too_many_arguments)]
fn compute_attention_angles(
    world_pos: Vec3,
    world_rot: Quat,
    pose: &BipPose,
    origin: [f64; 2],
    rich: Option<&NpcRichState>,
    cue: &NpcBehaviorCue,
    use_behavior_cues: bool,
    time: f32,
) -> (f32, f32, Option<Vec3>) {
    let eye_world = world_pos + world_rot * (0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]));
    let inv_rot = world_rot.inverse();

    // Priority 1: `cue.alert_target` when behavior cues are active
    let target_world = if use_behavior_cues && cue.alert_weight > 0.05 && cue.alert_target[0].is_finite() {
        Some((
            Vec3::new(
                origin[0] as f32 + cue.alert_target[0],
                world_pos.y + cue.alert_target[1].clamp(0.5, 2.2),
                origin[1] as f32 + cue.alert_target[2],
            ),
            cue.alert_weight.clamp(0.0, 1.0),
        ))
    } else if let Some(r) = rich {
        if r.look_at_weight > 0.05 && r.look_at[0].is_finite() && r.look_at[2].is_finite() {
            let ty = if r.look_at[1].is_finite() {
                world_pos.y + r.look_at[1].clamp(0.5, 2.2)
            } else {
                world_pos.y + 1.62
            };
            Some((
                Vec3::new(origin[0] as f32 + r.look_at[0], ty, origin[1] as f32 + r.look_at[2]),
                r.look_at_weight.clamp(0.0, 1.0),
            ))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((tgt, weight)) = target_world {
        let local_d = inv_rot * (tgt - eye_world);
        let horiz = local_d.x.hypot(local_d.z).max(0.05);
        let yaw = local_d.x.atan2(local_d.z).clamp(-1.35, 1.35) * weight;
        let pitch = local_d.y.atan2(horiz).clamp(-0.45, 0.40) * weight;
        return (yaw, pitch, Some(local_d));
    }

    // Glance-back shoulder check oscillation when tailed
    if use_behavior_cues && cue.glance_back > 0.10 {
        let pulse = (time * 2.1).sin();
        if pulse > 0.15 {
            let yaw = 1.15 * cue.glance_back.clamp(0.0, 1.0) * ((pulse - 0.15) / 0.85);
            return (yaw, -0.04, None);
        }
    }

    (0.0, 0.0, None)
}

#[allow(clippy::too_many_arguments)]
fn apply_stance_foot_lock(
    pose: &mut BipPose,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    world_pos: Vec3,
    world_rot: Quat,
    scale: f32,
    l_stance: bool,
    r_stance: bool,
    state: &mut AgentRigState,
    ground_fn: &impl Fn(f64, f64) -> f64,
) {
    let inv_rot = world_rot.inverse();
    let bind_ankle_y = bind[J_L_FOOT][1];
    let l1 = (Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length();
    let l2 = (Vec3::from(bind[J_L_FOOT]) - Vec3::from(bind[J_L_CALF])).length();
    let max_reach = (l1 + l2) * 0.985;

    // 1. Update world-space XZ locks for planted stance feet (smooth reach-clamped, zero mid-stance snaps).
    let mut targets_world: [Option<Vec3>; 2] = [None, None];
    let leg_specs = [
        (0usize, l_stance, J_L_THIGH, J_L_FOOT),
        (1usize, r_stance, J_R_THIGH, J_R_FOOT),
    ];
    for (idx, stance, thigh, foot) in leg_specs {
        let lock = if idx == 0 { &mut state.l_lock_xz } else { &mut state.r_lock_xz };
        let fw = world_pos + world_rot * (pose.pos[foot] * scale);
        if stance {
            let mut xz = match *lock {
                Some(prev) => prev,
                None => [fw.x, fw.z],
            };
            // Allow up to 6.5 cm natural stride crouch when computing horizontal reach envelope
            // so planted stance feet remain 100% locked across the entire stride with zero drag!
            let hip_w = world_pos + world_rot * (pose.pos[thigh] * scale);
            let gy_est = ground_fn(f64::from(xz[0]), f64::from(xz[1])) as f32 + bind_ankle_y * scale;
            let dy_crouch = ((hip_w.y - gy_est) - 0.065 * scale).max(0.55 * scale);
            let max_horiz = ((max_reach * scale).powi(2) - dy_crouch * dy_crouch).max(0.08).sqrt() * 0.96;
            let dx = xz[0] - hip_w.x;
            let dz = xz[1] - hip_w.z;
            let hdist = dx.hypot(dz);
            if hdist > max_horiz && hdist > 1e-4 {
                let s = max_horiz / hdist;
                xz[0] = hip_w.x + dx * s;
                xz[1] = hip_w.z + dz * s;
            }
            *lock = Some(xz);
            let gy = ground_fn(f64::from(xz[0]), f64::from(xz[1])) as f32 + bind_ankle_y * scale;
            targets_world[idx] = Some(Vec3::new(xz[0], gy, xz[1]));
        } else {
            *lock = None;
        }
    }

    // 2. Lower pelvis slightly if needed so every planted foot target sits strictly inside comfortable leg reach
    let mut pelvis_drop = 0.0f32;
    for &(idx, thigh) in &[(0usize, J_L_THIGH), (1usize, J_R_THIGH)] {
        if let Some(tw) = targets_world[idx] {
            let hip_w = world_pos + world_rot * (pose.pos[thigh] * scale);
            let d = (tw - hip_w).length() / scale;
            if d > max_reach {
                pelvis_drop = pelvis_drop.max(d - max_reach + 0.015);
            }
        }
    }
    if pelvis_drop > 1e-4 {
        for p in &mut pose.pos {
            p.y -= pelvis_drop;
        }
    }

    // 3. Solve exact 2-bone leg IK onto ground-locked targets and level each planted foot sole
    for (idx, thigh, calf, foot) in [
        (0usize, J_L_THIGH, J_L_CALF, J_L_FOOT),
        (1usize, J_R_THIGH, J_R_CALF, J_R_FOOT),
    ] {
        if let Some(tw) = targets_world[idx] {
            let tgt_local = (inv_rot * (tw - world_pos)) / scale;
            solve_leg_ik_local(pose, thigh, calf, foot, tgt_local);
            // Keep toe flat on ground plane rather than dipping below concrete
            let toe = if idx == 0 { J_L_TOE } else { J_R_TOE };
            let toe_off = Vec3::from(bind[toe]) - Vec3::from(bind[foot]);
            pose.dq[foot] = Quat::IDENTITY;
            pose.pos[toe] = pose.pos[foot] + toe_off;
            pose.dq[toe] = Quat::IDENTITY;
        }
    }
}

fn solve_leg_ik_local(pose: &mut BipPose, root: usize, mid: usize, end: usize, target: Vec3) {
    let p_r = pose.pos[root];
    let p_m = pose.pos[mid];
    let p_e = pose.pos[end];
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let d_vec = target - p_r;
    let dist = d_vec.length().clamp((l1 - l2).abs() + 0.01, (l1 + l2) * 0.992);
    let dn = d_vec.normalize_or(Vec3::NEG_Y);
    let pole_hint = (pose.dq[root] * Vec3::Z + Vec3::Z * 0.5).normalize_or(Vec3::Z);
    let bend = pole_hint - dn * pole_hint.dot(dn);
    let pole = bend.normalize_or(Vec3::Z);
    let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    let mid_want = p_r + dn * (l1 * ca) + pole * (l1 * sa);
    let end_want = p_r + dn * dist;

    let cur_u = (pose.pos[mid] - p_r).normalize_or(dn);
    let want_u = (mid_want - p_r).normalize_or(dn);
    pose.rotate_subtree(root, Quat::from_rotation_arc(cur_u, want_u));

    let cur_l = (pose.pos[end] - pose.pos[mid]).normalize_or(dn);
    let want_l = (end_want - pose.pos[mid]).normalize_or(dn);
    pose.rotate_subtree(mid, Quat::from_rotation_arc(cur_l, want_l));
}

#[allow(clippy::too_many_arguments)]
fn compute_telemetry(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    pose: &BipPose,
    world_pos: Vec3,
    world_rot: Quat,
    scale: f32,
    dt: f32,
    l_stance: bool,
    r_stance: bool,
    chest_lift_mm: f32,
    torso_fwd_world: Vec3,
    head_fwd_world: Vec3,
    eye_gaze_world: Vec3,
    ground_fn: &impl Fn(f64, f64) -> f64,
) -> AgentStepTelemetry {
    let l_foot_w = world_pos + world_rot * (pose.pos[J_L_FOOT] * scale);
    let r_foot_w = world_pos + world_rot * (pose.pos[J_R_FOOT] * scale);
    let bind_ankle_y = bind[J_L_FOOT][1] * scale;

    let l_gy = ground_fn(f64::from(l_foot_w.x), f64::from(l_foot_w.z)) as f32;
    let r_gy = ground_fn(f64::from(r_foot_w.x), f64::from(r_foot_w.z)) as f32;
    let l_ground_err_cm = if l_stance {
        ((l_foot_w.y - bind_ankle_y) - l_gy).abs() * 100.0
    } else {
        0.0
    };
    let r_ground_err_cm = if r_stance {
        ((r_foot_w.y - bind_ankle_y) - r_gy).abs() * 100.0
    } else {
        0.0
    };

    let l_slide_cm = if l_stance && state.prev_l_planted {
        state
            .prev_l_foot_world
            .map_or(0.0, |p| (l_foot_w.x - p.x).hypot(l_foot_w.z - p.z) * 100.0)
    } else {
        0.0
    };
    let r_slide_cm = if r_stance && state.prev_r_planted {
        state
            .prev_r_foot_world
            .map_or(0.0, |p| (r_foot_w.x - p.x).hypot(r_foot_w.z - p.z) * 100.0)
    } else {
        0.0
    };

    // Max bone length drift (mm) across major articulated segments
    let mut max_bone_drift_mm = 0.0f32;
    for k in 1..LIVE_POSE_JOINTS {
        if let Some(p) = JOINT_PARENT[k] {
            let rest_len = (Vec3::from(bind[k]) - Vec3::from(bind[p])).length();
            let cur_len = (pose.pos[k] - pose.pos[p]).length();
            let drift_mm = (cur_len - rest_len).abs() * 1000.0;
            if drift_mm > max_bone_drift_mm {
                max_bone_drift_mm = drift_mm;
            }
        }
    }

    // Max joint angular velocity (deg/s)
    let mut max_joint_vel_deg_s = 0.0f32;
    if let Some(prev) = &state.prev_pose {
        for k in 0..LIVE_POSE_JOINTS {
            let d = prev.dq[k].angle_between(pose.dq[k]).to_degrees() / dt;
            if d.is_finite() && d > max_joint_vel_deg_s {
                max_joint_vel_deg_s = d;
            }
        }
    }

    // Knee / elbow hyper-extension check (dot product check against forward/backward bend plane)
    let mut hyper_ext_count = 0u32;
    let check_knee = |thigh: usize, calf: usize, foot: usize| -> bool {
        let u = (pose.pos[calf] - pose.pos[thigh]).normalize_or(Vec3::NEG_Y);
        let l = (pose.pos[foot] - pose.pos[calf]).normalize_or(Vec3::NEG_Y);
        let fwd = (pose.dq[thigh] * Vec3::Z).normalize_or(Vec3::Z);
        // Knee hyper-extends if shin tilts forward ahead of thigh axis beyond tolerance
        (l - u).dot(fwd) > 0.14
    };
    if check_knee(J_L_THIGH, J_L_CALF, J_L_FOOT) {
        hyper_ext_count += 1;
    }
    if check_knee(J_R_THIGH, J_R_CALF, J_R_FOOT) {
        hyper_ext_count += 1;
    }

    let yaw_of = |v: Vec3| v.x.atan2(v.z).to_degrees();

    state.prev_pose = Some(pose.clone());
    state.prev_l_foot_world = Some(l_foot_w);
    state.prev_r_foot_world = Some(r_foot_w);
    state.prev_l_planted = l_stance;
    state.prev_r_planted = r_stance;

    AgentStepTelemetry {
        max_foot_slide_cm: l_slide_cm.max(r_slide_cm),
        max_ground_err_cm: l_ground_err_cm.max(r_ground_err_cm),
        max_bone_drift_mm,
        max_joint_vel_deg_s,
        hyper_ext_count,
        eye_yaw_deg: yaw_of(eye_gaze_world),
        head_yaw_deg: yaw_of(head_fwd_world),
        shoulder_yaw_deg: yaw_of(torso_fwd_world),
        chest_lift_mm,
        l_foot_planted: l_stance,
        r_foot_planted: r_stance,
        l_foot_slide_cm: l_slide_cm,
        r_foot_slide_cm: r_slide_cm,
        l_ground_err_cm,
        r_ground_err_cm,
    }
}

#[inline]
fn wrap_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

#[inline]
fn safe_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() && v.length_squared() > 1e-6 {
        v.normalize()
    } else if fallback.is_finite() && fallback.length_squared() > 1e-6 {
        fallback.normalize()
    } else {
        Vec3::Z
    }
}

/// Hard safety guard ensuring all 55 joints carry finite positions and unit quaternions.
fn sanitize_pose(pose: &mut BipPose, bind: &[[f32; 3]; LIVE_POSE_JOINTS]) {
    let mut bad = false;
    for k in 0..LIVE_POSE_JOINTS {
        if !pose.dq[k].is_finite() || pose.dq[k].length_squared() < 1e-6 {
            pose.dq[k] = Quat::IDENTITY;
            bad = true;
        } else {
            pose.dq[k] = pose.dq[k].normalize();
        }
        if !pose.pos[k].is_finite() {
            pose.pos[k] = Vec3::from(bind[k]);
            bad = true;
        }
    }
    if bad {
        pose.solve_fk(bind);
    }
}

/// Update staged 0.35 s umbrella deploy open factor & damped pendulum bag swing lag.
fn update_prop_dynamics(
    state: &mut AgentRigState,
    pose: &BipPose,
    world_pos: Vec3,
    world_rot: Quat,
    scale: f32,
    held: HeldPropKind,
    dt: f32,
) {
    let target_open = if held == HeldPropKind::Umbrella { 1.0 } else { 0.0 };
    let rate = dt / 0.35;
    if target_open > state.umbrella_open {
        state.umbrella_open = (state.umbrella_open + rate).min(1.0);
    } else {
        state.umbrella_open = (state.umbrella_open - rate * 1.4).max(0.0);
    }

    let r_hand_w = world_pos + world_rot * (pose.pos[J_R_HAND] * scale);
    if let Some(prev) = state.prev_r_hand_world {
        let vel = (r_hand_w - prev) / dt.max(1e-3);
        let horiz_lag = Vec3::new(-vel.x, 0.0, -vel.z) * 0.042;
        let clamped = if horiz_lag.length() > 0.13 {
            horiz_lag.normalize() * 0.13
        } else {
            horiz_lag
        };
        let a = 1.0 - (-dt / 0.16).exp();
        state.bag_swing_world = state.bag_swing_world.lerp(clamped, a);
    }
    state.prev_r_hand_world = Some(r_hand_w);
}

/// 2-bone analytical arm IK in body-local space with strict soft-elbow clamping
/// (`max_reach <= 0.965 * (l1 + l2)`) so elbows NEVER hyperextend.
fn solve_arm_ik_local(
    pose: &mut BipPose,
    root: usize,
    mid: usize,
    end: usize,
    target: Vec3,
    pole_hint: Vec3,
) {
    let p_r = pose.pos[root];
    let p_m = pose.pos[mid];
    let p_e = pose.pos[end];
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let d_vec = target - p_r;
    let dist = d_vec.length().clamp((l1 - l2).abs() + 0.03, (l1 + l2) * 0.962);
    let dn = d_vec.normalize_or(Vec3::NEG_Y);
    let pole_raw = pole_hint - dn * pole_hint.dot(dn);
    let pole = pole_raw.normalize_or(Vec3::NEG_Z);
    let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    let mid_want = p_r + dn * (l1 * ca) + pole * (l1 * sa);
    let end_want = p_r + dn * dist;

    let cur_u = (pose.pos[mid] - p_r).normalize_or(dn);
    let want_u = (mid_want - p_r).normalize_or(dn);
    pose.rotate_subtree(root, Quat::from_rotation_arc(cur_u, want_u));

    let cur_l = (pose.pos[end] - pose.pos[mid]).normalize_or(dn);
    let want_l = (end_want - pose.pos[mid]).normalize_or(dn);
    pose.rotate_subtree(mid, Quat::from_rotation_arc(cur_l, want_l));
}

/// Lower pelvis smoothly with grounded feet (`y = bind[J_L_FOOT][1]`) and natural knee flexion.
fn apply_grounded_crouch(
    pose: &mut BipPose,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    drop_y: f32,
    pelvis_shift_z: f32,
    stance_widen: f32,
    stagger_z: f32,
) {
    let ankle_y = bind[J_L_FOOT][1];
    let l_tgt = Vec3::new(bind[J_L_FOOT][0] + stance_widen, ankle_y, stagger_z);
    let r_tgt = Vec3::new(bind[J_R_FOOT][0] - stance_widen, ankle_y, -stagger_z);
    pose.pos[J_PELVIS].y = (bind[J_PELVIS][1] - drop_y).max(0.46);
    pose.pos[J_PELVIS].z += pelvis_shift_z;
    pose.solve_fk(bind);
    solve_leg_ik_local(pose, J_L_THIGH, J_L_CALF, J_L_FOOT, l_tgt);
    solve_leg_ik_local(pose, J_R_THIGH, J_R_CALF, J_R_FOOT, r_tgt);
    for (foot, toe) in [(J_L_FOOT, J_L_TOE), (J_R_FOOT, J_R_TOE)] {
        let toe_off = Vec3::from(bind[toe]) - Vec3::from(bind[foot]);
        pose.dq[foot] = Quat::IDENTITY;
        pose.pos[toe] = pose.pos[foot] + toe_off;
        pose.dq[toe] = Quat::IDENTITY;
    }
}

/// Apply real-earth physical choreography onto `base_pose` cleanly (exact bone lengths,
/// anatomical hinge angles, zero clipping) prior to `step_npc_pose`.
fn apply_sandbox_action_pose(
    pose: &mut BipPose,
    bind: &[[f32; 3]; LIVE_POSE_JOINTS],
    action: SandboxActionPose,
    time: f32,
) {
    match action {
        SandboxActionPose::None => {}
        SandboxActionPose::ShoveRecoil { intensity, phase } => {
            let w = intensity.clamp(0.0, 1.0) * (1.0 - (phase.clamp(0.0, 1.0) - 0.35).max(0.0) * 0.65);
            apply_grounded_crouch(pose, bind, 0.08 * w, -0.09 * w, 0.06 * w, 0.14 * w);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.18 * w));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.14 * w));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.16 * w));
            let chest = pose.pos[J_SPINE2];
            // Arms flung outward-forward for balance
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.42, -0.02, 0.24),
                Vec3::new(0.45, -0.75, -0.45),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(-0.42, -0.04, 0.22),
                Vec3::new(-0.45, -0.75, -0.45),
            );
        }
        SandboxActionPose::PushBack { phase } => {
            let thrust = (phase.clamp(0.0, 1.0) * std::f32::consts::PI).sin().max(0.35);
            apply_grounded_crouch(pose, bind, 0.07, 0.05 * thrust, 0.07, 0.18);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.16 * thrust));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.10 * thrust));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.14 * thrust));
            let chest = pose.pos[J_SPINE2];
            let reach = 0.26 + 0.19 * thrust;
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.17, 0.02, reach),
                Vec3::new(0.45, -0.65, -0.60),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(-0.17, 0.02, reach),
                Vec3::new(-0.45, -0.65, -0.60),
            );
        }
        SandboxActionPose::BrawlGuard { phase } => {
            let bob = (phase * std::f32::consts::TAU + time * 4.2).sin() * 0.025;
            apply_grounded_crouch(pose, bind, 0.08 + bob.abs(), 0.0, 0.09, 0.20);
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(-0.24));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.12) * Quat::from_rotation_y(-0.14));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_y(0.30) * Quat::from_rotation_x(-0.08));
            let head = pose.pos[J_HEAD];
            // Lead left fist forward at chin height, rear right fist guarding jaw
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.14, -0.06 + bob, 0.30),
                Vec3::new(0.32, -0.82, -0.45),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.16, -0.09 - bob, 0.19),
                Vec3::new(-0.35, -0.84, -0.42),
            );
        }
        SandboxActionPose::BrawlWindup { phase } => {
            let w = phase.clamp(0.2, 1.0);
            apply_grounded_crouch(pose, bind, 0.09, -0.03, 0.10, 0.22);
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(-0.32 * w));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-0.30 * w) * Quat::from_rotation_x(0.08));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-0.22 * w));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_y(0.62 * w));
            let head = pose.pos[J_HEAD];
            let chest = pose.pos[J_SPINE2];
            // Lead left hand measuring distance, right fist coiled back behind shoulder
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.16, -0.04, 0.34),
                Vec3::new(0.35, -0.78, -0.50),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(-0.30, 0.06, -0.06),
                Vec3::new(-0.52, -0.45, -0.72),
            );
        }
        SandboxActionPose::BrawlStrike { phase } => {
            let ext = (phase.clamp(0.15, 1.0) * std::f32::consts::PI).sin().max(0.55);
            apply_grounded_crouch(pose, bind, 0.08, 0.06 * ext, 0.10, 0.22);
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(0.16 * ext));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(0.28 * ext) * Quat::from_rotation_x(0.14 * ext));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_y(-0.36 * ext) * Quat::from_rotation_x(-0.10 * ext));
            let head = pose.pos[J_HEAD];
            // Crisp right punch extension (reach-clamped at 0.962 -> zero elbow hyperextension!) + tucked left guard
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.02, 0.03, 0.62 * ext),
                Vec3::new(-0.55, -0.58, -0.58),
            );
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.18, -0.10, 0.16),
                Vec3::new(0.30, -0.84, -0.45),
            );
        }
        SandboxActionPose::HandsUpSurrender { tremble } => {
            let t = tremble.clamp(0.0, 1.0);
            let jitter_x = (time * 72.0).sin() * 0.011 * t;
            let jitter_y = (time * 86.0).cos() * 0.009 * t;
            apply_grounded_crouch(pose, bind, 0.04, -0.03, 0.04, 0.04);
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.06));
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(0.08));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-0.08));
            let head = pose.pos[J_HEAD];
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.32 + jitter_x, 0.09 + jitter_y, 0.24),
                Vec3::new(0.55, -0.65, -0.50),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.32 - jitter_x, 0.08 - jitter_y, 0.24),
                Vec3::new(-0.55, -0.65, -0.50),
            );
        }
        SandboxActionPose::CrouchTakeCover { phase } => {
            let c = phase.clamp(0.35, 1.0);
            apply_grounded_crouch(pose, bind, 0.34 * c, -0.06 * c, 0.08, 0.10);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.24 * c));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.22 * c));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.18 * c));
            let head = pose.pos[J_HEAD];
            // Forearms raised defensively shielding temples/head
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.15, 0.06, 0.14),
                Vec3::new(0.45, -0.65, 0.55),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.15, 0.05, 0.14),
                Vec3::new(-0.45, -0.65, 0.55),
            );
        }
        SandboxActionPose::CarDoorStruggle { phase } => {
            let wrench = (phase * std::f32::consts::TAU).sin();
            apply_grounded_crouch(pose, bind, 0.09, 0.04, 0.09, 0.16);
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.20) * Quat::from_rotation_y(0.20 * wrench));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.12));
            let chest = pose.pos[J_SPINE2];
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.16, -0.10 + 0.05 * wrench, 0.42),
                Vec3::new(0.45, -0.70, -0.55),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(-0.12, -0.12 - 0.05 * wrench, 0.40),
                Vec3::new(-0.45, -0.70, -0.55),
            );
        }
        SandboxActionPose::CurbTumble { phase } => {
            let p = phase.clamp(0.0, 1.0);
            let dip = (1.0 - p * 0.45).clamp(0.45, 1.0);
            apply_grounded_crouch(pose, bind, 0.28 * dip, -0.08 * dip, 0.11, 0.20);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.20 * dip) * Quat::from_rotation_z(0.14 * dip));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.12 * dip));
            let chest = pose.pos[J_SPINE2];
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.42, -0.12, 0.24),
                Vec3::new(0.50, -0.60, -0.60),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(-0.40, -0.20, 0.16),
                Vec3::new(-0.50, -0.60, -0.60),
            );
        }
        SandboxActionPose::Dial911Covert { phase } => {
            let sway = (phase * std::f32::consts::TAU).sin() * 0.015;
            apply_grounded_crouch(pose, bind, 0.05, 0.0, 0.04, 0.06);
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(0.14) * Quat::from_rotation_x(0.06));
            let head = pose.pos[J_HEAD];
            let chest = pose.pos[J_SPINE2];
            // Right hand holds phone cleanly outside right ear (`x = -0.155`, zero ear/head clipping!)
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.155, -0.02 + sway, 0.055),
                Vec3::new(-0.62, -0.72, -0.32),
            );
            // Left arm tucked defensively near torso
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.14, -0.24, 0.16),
                Vec3::new(0.32, -0.82, -0.45),
            );
        }
        SandboxActionPose::FilmPhone { phase } => {
            let sway = (phase * std::f32::consts::TAU).sin() * 0.014;
            let head = pose.pos[J_HEAD];
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                head + Vec3::new(-0.09 + sway, -0.06, 0.36),
                Vec3::new(-0.48, -0.78, -0.38),
            );
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                head + Vec3::new(0.06 + sway, -0.11, 0.33),
                Vec3::new(0.45, -0.78, -0.42),
            );
        }
        SandboxActionPose::WallLeanRelaxed { phase } => {
            let shift = (phase * std::f32::consts::TAU).sin() * 0.018;
            apply_grounded_crouch(pose, bind, 0.04, -0.04, 0.05, 0.14);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.12) * Quat::from_rotation_z(0.04 + shift));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.09));
            let chest = pose.pos[J_SPINE2];
            // Casual loosely crossed arms across lower ribs
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(-0.08, -0.24, 0.19),
                Vec3::new(0.45, -0.76, -0.45),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                chest + Vec3::new(0.08, -0.27, 0.18),
                Vec3::new(-0.45, -0.76, -0.45),
            );
        }
        SandboxActionPose::SmokePuffIdle { phase } => {
            let p = phase.rem_euclid(1.0);
            // Smooth 4-stage lift-to-mouth -> inhale -> lower & exhale tilt -> rest
            let lift = if p < 0.22 {
                0.0
            } else if p < 0.44 {
                let u = (p - 0.22) / 0.22;
                u * u * (3.0 - 2.0 * u)
            } else if p < 0.58 {
                1.0
            } else if p < 0.80 {
                let u = 1.0 - (p - 0.58) / 0.22;
                u * u * (3.0 - 2.0 * u)
            } else {
                0.0
            };
            let exhale = if (0.58..0.88).contains(&p) {
                ((p - 0.58) / 0.30 * std::f32::consts::PI).sin()
            } else {
                0.0
            };
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.05 * lift - 0.04 * exhale));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.14 * exhale));
            let head = pose.pos[J_HEAD];
            let chest = pose.pos[J_SPINE2];
            // Keep right hand strictly clear of mouth/face (`z = +0.185, x = -0.115`) so cigarette never clips face!
            let rest_hand = chest + Vec3::new(-0.24, -0.22, 0.22);
            let puff_hand = head + Vec3::new(-0.115, -0.075, 0.185);
            let rh_tgt = rest_hand.lerp(puff_hand, lift);
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                rh_tgt,
                Vec3::new(-0.56, -0.72, -0.40),
            );
            // Left hand relaxed at hip/jacket pocket
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                chest + Vec3::new(0.22, -0.38, 0.12),
                Vec3::new(0.42, -0.78, -0.45),
            );
        }
        SandboxActionPose::UnhousedSitRest { phase } => {
            let breathe = (phase * std::f32::consts::TAU).sin() * 0.015;
            apply_grounded_crouch(pose, bind, 0.36, -0.08, 0.08, 0.05);
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.18 + breathe));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.12));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.18));
            let l_knee = pose.pos[J_L_CALF];
            let r_knee = pose.pos[J_R_CALF];
            // Forearms resting calmly near knees
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                l_knee + Vec3::new(0.04, 0.08, 0.08),
                Vec3::new(0.35, -0.60, -0.70),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                r_knee + Vec3::new(-0.04, 0.08, 0.08),
                Vec3::new(-0.35, -0.60, -0.70),
            );
        }
        SandboxActionPose::CartPush { phase } => {
            let sway = (phase * std::f32::consts::TAU).sin() * 0.012;
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.09));
            let pel = pose.pos[J_PELVIS];
            // Both hands gripping shopping cart handle bar cleanly at y ~ 0.94 m, z ~ +0.34 m
            solve_arm_ik_local(
                pose,
                J_L_UARM,
                J_L_FARM,
                J_L_HAND,
                Vec3::new(0.22, pel.y + 0.01 + sway, 0.34),
                Vec3::new(0.38, -0.78, -0.48),
            );
            solve_arm_ik_local(
                pose,
                J_R_UARM,
                J_R_FARM,
                J_R_HAND,
                Vec3::new(-0.22, pel.y + 0.01 - sway, 0.34),
                Vec3::new(-0.38, -0.78, -0.48),
            );
        }
    }
}
