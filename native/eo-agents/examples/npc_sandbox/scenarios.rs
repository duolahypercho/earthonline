//! The 6 deterministic 60 Hz evaluation scenarios (`S1`..`S6`), stepping real
//! `eo_sim::LifeSim` + real 55-joint `eo_agents::pose_pool::BipPose` + real
//! 67-channel `eo_agents::morphs::FacialController` on pure CPU.

use std::collections::{BTreeMap, HashMap};

use eo_agents::morphs::{
    AK_BROW_INNER_UP, AK_BROW_OUTER_UP_L, AK_BROW_OUTER_UP_R, AK_EYE_WIDE_L, AK_EYE_WIDE_R,
    AK_MOUTH_CLOSE, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER, SpeechVisemeInput, SpeechVisemeTimeline,
    VI_AA, VI_E, VI_FF, VI_I, VI_O, VI_PP, VI_SIL, VI_U,
};
use eo_agents::pose_pool::{J_HEAD, J_R_HAND};
use eo_data::places::PlaceKind;
use eo_sim::dialogue::{
    BargeInKind, DialogueActorInput, DialogueDirector,
};
use eo_sim::life::{
    AgeGroup, Citizen, CitizenLeg, CitizenProfile, Occupation, PedObstacle,
    RESIDENT_VEHICLE_ID_BASE, RESIDENT_WALKER_ID_BASE, ScheduleBlock, WealthTier,
};
use eo_sim::output::{
    AUDIO_EVENT_NONE, AVATAR_DEFAULT, AgentBuffer, AgentInstance, DialogueEvent, HeldPropKind,
    NpcReactionKind, NpcRichState, SocialState,
};
use eo_sim::social::{
    EmotionState, Personality, RelationKind, RelationshipEdge, RelationshipGraph,
    SocialDirective, SocialEncounterKind, SocialEncounterSnapshot,
};
use eo_sim::vehicles::Fleet;
use glam::Vec3;
use serde::Serialize;

use crate::render::{
    CITIZEN_PALETTE, Canvas, FrameScene, PLAYER_ACCENT, S6DashboardData, SceneCar, TopDownTrail,
    render_contact_sheet_1920x1080, render_s4_rain_sheet_1920x1080, render_s6_dashboard_1600x1000,
};
use crate::rig::{
    AgentRigState, AgentStepTelemetry, ConversationStepInput, RenderedActor, canonical_bip_bind,
};
use crate::world::{NORTH_SIDEWALK_Z, SOUTH_SIDEWALK_Z, SandboxWorld};
use crate::{
    configure_life_sim_candidate, player_wave_hook, step_agent_pose_candidate,
    update_player_kinematics_hook,
};

const DT: f64 = 1.0 / 60.0;
const PLAYER_PED_ID: u32 = 0x7FFF_0001;

/// Neutral, anonymized biomechanical & behavioral summary for any scenario run.
/// Strictly contains ZERO feature-flag names and ZERO "baseline"/"candidate" strings.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BiomechSummary {
    pub max_foot_slide_cm: f32,
    pub max_ground_err_cm: f32,
    pub max_bone_drift_mm: f32,
    pub max_joint_vel_deg_s: f32,
    pub hyper_ext_count: u32,
    pub mean_chest_lift_mm: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScenarioMetrics {
    pub scenario_id: u8,
    pub title: String,
    pub duration_s: f32,
    pub frames_captured: usize,
    pub biomech: BiomechSummary,
    pub metrics: BTreeMap<String, f32>,
    pub reaction_counts: BTreeMap<String, usize>,
}

/// Result of running one scenario for one variant (`candidate = false` or `true`).
pub struct ScenarioRunOutput {
    pub image: Canvas,
    pub telemetry: ScenarioMetrics,
}

/// Dispatch any scenario `1..=7` with a neutral title shown on the PNG header.
pub fn run_scenario(scenario_id: u8, candidate: bool, header_label: &str) -> ScenarioRunOutput {
    match scenario_id {
        1 => run_s1_sprint_anticipation(candidate, header_label),
        2 => run_s2_five_bystander_incident(candidate, header_label),
        3 => run_s3_memory_return(candidate, header_label),
        4 => run_s4_rain_shelter(candidate, header_label),
        5 => run_s5_tailing_turn(candidate, header_label),
        6 => run_s6_cohort_lab(candidate, header_label),
        7 => run_s7_spoken_conversation_barge_in(candidate, header_label),
        _ => panic!("unknown scenario id {scenario_id}"),
    }
}

/// Neutral scenario names used in PNG headers and blinded briefs.
pub fn scenario_short_name(id: u8) -> &'static str {
    match id {
        1 => "S1: Pre-Contact Sprint Anticipation",
        2 => "S2: 5-Bystander Street Incident",
        3 => "S3: Persistent Memory Return (2 Min Later)",
        4 => "S4: Rain Onset & Shelter Replan",
        5 => "S5: Tailing Vigilance & 180-Deg Turn",
        6 => "S6: 100-Citizen Causality & Cohort Lab",
        7 => "S7: Close-Up Spoken Conversation, Lip-Sync & Barge-In",
        _ => "Unknown Scenario",
    }
}

fn reaction_label(r: NpcReactionKind, s: SocialState) -> &'static str {
    match r {
        NpcReactionKind::WarmGreet => "WarmGreet",
        NpcReactionKind::BriefNod => "BriefNod",
        NpcReactionKind::IgnoreRushed => "IgnoreRushed",
        NpcReactionKind::WarySidestep => "WarySidestep",
        NpcReactionKind::CrossStreetAvoid => "CrossStreetAvoid",
        NpcReactionKind::VerbalSnap => "VerbalSnap",
        NpcReactionKind::PauseInspectOrFilm => "PauseInspectOrFilm",
        NpcReactionKind::ConfrontOrFlee => match s {
            SocialState::ConfrontThief
            | SocialState::ArgueTalk
            | SocialState::ArgueListen
            | SocialState::Glare => "Confront",
            _ => "PanicFlee",
        },
        NpcReactionKind::RainShelter => "RainShelter",
        NpcReactionKind::None => match s {
            SocialState::Greeting => "Greet",
            SocialState::ChatTalk | SocialState::ChatListen | SocialState::Laugh => "SocialChat",
            SocialState::Glare | SocialState::ColdAvoid => "GlareAvoid",
            SocialState::ArgueTalk | SocialState::ArgueListen => "Argue",
            SocialState::StormOff => "StormOff",
            SocialState::BystanderLook => "BystanderLook",
            SocialState::PanicFlee => "PanicFlee",
            SocialState::ConfrontThief => "Confront",
            SocialState::None => "NeutralRoutine",
        },
    }
}

fn reaction_color(label: &str) -> [u8; 3] {
    match label {
        "Confront" | "ConfrontOrFlee" | "ConfrontThief" | "Argue" => [232, 74, 70],
        "VerbalSnap" | "StormOff" | "GlareAvoid" => [242, 146, 54],
        "PanicFlee" => [242, 198, 52],
        "CrossStreetAvoid" => [226, 134, 214],
        "WarySidestep" => [72, 206, 224],
        "PauseInspectOrFilm" | "BystanderLook" => [156, 114, 236],
        "WarmGreet" | "BriefNod" | "Greet" | "SocialChat" => [74, 204, 118],
        "RainShelter" => [82, 152, 238],
        "IgnoreRushed" => [138, 152, 168],
        _ => [112, 126, 144],
    }
}

#[allow(clippy::too_many_arguments)]
fn make_citizen(
    world: &SandboxWorld,
    id: u32,
    pos: [f64; 2],
    yaw: f64,
    cruise_speed: f64,
    personality: Personality,
    held_prop: HeldPropKind,
    occupation: Occupation,
) -> Citizen {
    let home = world.home_places[(id as usize) % world.home_places.len()];
    let work = world.work_places[(id as usize) % world.work_places.len()];
    Citizen {
        id,
        walker_id: RESIDENT_WALKER_ID_BASE + id,
        home_place: home,
        work_place: work,
        favorite_supermarket: world.market_place,
        favorite_cafe: world.cafe_place,
        profile: CitizenProfile {
            wealth: WealthTier::MiddleClass,
            occupation,
            age_group: AgeGroup::Adult,
            household_id: id,
            parent_id: None,
            child_id: None,
            school_place: None,
            favorite_park: Some(world.park_place),
            has_dog: false,
        },
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: true,
        personality,
        cruise_speed,
        schedule: vec![
            ScheduleBlock {
                start_hour: 0.0,
                place_id: home,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
            ScheduleBlock {
                start_hour: 9.0,
                place_id: work,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
        ],
        active_block: 1,
        owned_car: None,
        leg: CitizenLeg::Walking {
            goal: pos,
            purpose: eo_sim::life::WalkPurpose::Stroll,
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        },
        materialized: true,
        pos,
        y: f64::NAN,
        yaw,
        speed: 0.0,
        gait: (id as f64) * 1.3,
        held_prop,
        last_social: SocialDirective::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    }
}

struct ActiveLipSync {
    utterance_id: u64,
    start_s: f64,
    cutoff_until_s: f64,
    cutoff_surprise: f32,
    cutoff_anger: f32,
    timeline: SpeechVisemeTimeline,
}

/// Converts real `eo_sim::output::DialogueEvent`s into live 60 Hz co-articulated
/// `SpeechVisemeInput` frames, handling lookahead start times and mid-sentence barge-in cuts.
#[derive(Default)]
struct DialogueLipSyncTracker {
    last_utterance_id: u64,
    active: HashMap<u32, ActiveLipSync>,
    events_seen: u32,
    barge_in_interrupts: u32,
    max_turn_index: u8,
}

impl DialogueLipSyncTracker {
    fn ingest(&mut self, events: &[DialogueEvent]) {
        for ev in events {
            if ev.utterance_id <= self.last_utterance_id {
                continue;
            }
            self.last_utterance_id = ev.utterance_id;
            if ev.lookahead_prebuffer {
                continue;
            }
            self.events_seen += 1;
            self.max_turn_index = self.max_turn_index.max(ev.turn_index);
            if ev.interrupt_speaker {
                self.barge_in_interrupts += 1;
            }
            let surprise = match ev.emotion_tag {
                "startled" | "panicked" => 0.90,
                "amused" => 0.18,
                _ => (ev.arousal * 0.28).clamp(0.0, 0.45),
            };
            // Match the lip-sync timeline length 1:1 to `DialogueEvent::est_duration_s`
            // so mouths close cleanly right when `eo-sim`'s speaker turn ends!
            let raw_tl = SpeechVisemeTimeline::from_text(
                &ev.text,
                ev.voice_profile.speaking_rate,
                ev.anger,
                ev.valence,
                surprise,
            );
            let target_dur = ev.est_duration_s.max(0.45);
            let rate = if raw_tl.duration_s() > 0.10 {
                (ev.voice_profile.speaking_rate * (raw_tl.duration_s() / target_dur)).clamp(0.65, 2.25)
            } else {
                ev.voice_profile.speaking_rate
            };
            let timeline = SpeechVisemeTimeline::from_text(
                &ev.text,
                rate,
                ev.anger,
                ev.valence,
                surprise,
            );
            // Mid-sentence barge-in gives a clean 60 ms shocked breath cutoff before the exclamation.
            let cutoff_s = if ev.interrupt_speaker { 0.06 } else { 0.0 };
            self.active.insert(
                ev.speaker_id,
                ActiveLipSync {
                    utterance_id: ev.utterance_id,
                    start_s: ev.started_at_s + cutoff_s,
                    cutoff_until_s: ev.started_at_s + cutoff_s,
                    cutoff_surprise: surprise,
                    cutoff_anger: ev.anger,
                    timeline,
                },
            );
        }
    }

    fn sample(&self, citizen_id: u32, now: f64) -> Option<SpeechVisemeInput> {
        let act = self.active.get(&citizen_id)?;
        let _ = act.utterance_id;
        if now < act.start_s {
            if now + 0.07 >= act.cutoff_until_s && act.cutoff_surprise > 0.5 {
                return Some(SpeechVisemeInput {
                    emotion_surprise: act.cutoff_surprise,
                    emotion_anger: act.cutoff_anger,
                    ..Default::default()
                });
            }
            return None;
        }
        let elapsed = (now - act.start_s) as f32;
        if act.timeline.is_finished(elapsed) {
            return None;
        }
        Some(act.timeline.sample(elapsed))
    }
}

struct RigBank {
    bind: [[f32; 3]; eo_agents::pose_pool::LIVE_POSE_JOINTS],
    states: HashMap<u32, AgentRigState>,
    dialogue: DialogueLipSyncTracker,
    biomech: BiomechSummary,
    chest_sum: f64,
    chest_samples: u64,
}

impl RigBank {
    fn new() -> Self {
        Self {
            bind: canonical_bip_bind(),
            states: HashMap::new(),
            dialogue: DialogueLipSyncTracker::default(),
            biomech: BiomechSummary::default(),
            chest_sum: 0.0,
            chest_samples: 0,
        }
    }

    fn record_biomech(&mut self, t: &AgentStepTelemetry) {
        self.biomech.max_foot_slide_cm = self.biomech.max_foot_slide_cm.max(t.max_foot_slide_cm);
        self.biomech.max_ground_err_cm = self.biomech.max_ground_err_cm.max(t.max_ground_err_cm);
        self.biomech.max_bone_drift_mm = self.biomech.max_bone_drift_mm.max(t.max_bone_drift_mm);
        self.biomech.max_joint_vel_deg_s = self.biomech.max_joint_vel_deg_s.max(t.max_joint_vel_deg_s);
        self.biomech.hyper_ext_count += t.hyper_ext_count;
        self.chest_sum += f64::from(t.chest_lift_mm);
        self.chest_samples += 1;
    }

    fn finish_biomech(&self) -> BiomechSummary {
        let mut b = self.biomech.clone();
        if self.chest_samples > 0 {
            b.mean_chest_lift_mm = (self.chest_sum / self.chest_samples as f64) as f32;
        }
        b
    }

    #[allow(clippy::too_many_arguments)]
    fn step_actors(
        &mut self,
        world: &SandboxWorld,
        buf: &AgentBuffer,
        candidate: bool,
        time: f64,
        dt: f32,
        player: Option<([f64; 3], f32, f32, f32)>, // (pos, yaw, speed, gait)
        tags: &HashMap<u32, (String, [f32; 3])>,
        record_stats: bool,
    ) -> Vec<RenderedActor> {
        let mut rich_by_walker: HashMap<u32, &NpcRichState> = HashMap::new();
        for r in &buf.npc_rich {
            if r.walker_id != eo_sim::output::ID_NONE {
                rich_by_walker.insert(r.walker_id, r);
            }
        }
        if candidate && !buf.npc_dialogue.is_empty() {
            self.dialogue.ingest(&buf.npc_dialogue);
        }
        let ground_fn = |x: f64, z: f64| world.ground_height_m(x, z);
        let mut out = Vec::with_capacity(buf.walkers.len() + 1);

        for w in &buf.walkers {
            let rich = rich_by_walker.get(&w.id).copied();
            let cid = rich.map_or(w.id, |r| r.citizen_id);
            let Some((tag, color)) = tags.get(&cid) else { continue };
            let st = self.states.entry(w.id).or_default();
            let (pose, facial, torso_fwd, head_fwd, eye_gaze, tel) = if candidate {
                let sv = self.dialogue.sample(cid, time);
                let beh = rich.map(|r| r.behavior).unwrap_or_default();
                let partner_world = beh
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
                let listening_nod = if beh.listening_nod.is_finite() {
                    beh.listening_nod.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let listening_engagement = if listening_nod > 0.02
                    || (!beh.is_speaking && sv.is_none() && partner_world.is_some())
                {
                    0.88
                } else {
                    0.0
                };
                let in_conversation = beh.is_speaking
                    || sv.is_some_and(|s| s.is_speaking)
                    || listening_engagement > 0.05
                    || partner_world.is_some();
                let conv = in_conversation.then_some(ConversationStepInput {
                    speech_viseme: sv,
                    listening_engagement,
                    listening_nod,
                    conversation_partner_world: partner_world,
                    in_conversation,
                });
                crate::rig::step_pose_live_motion_with_conv(
                    st,
                    &self.bind,
                    w,
                    rich,
                    buf.origin,
                    time,
                    dt,
                    conv,
                    &ground_fn,
                )
            } else {
                step_agent_pose_candidate(
                    st,
                    &self.bind,
                    w,
                    rich,
                    buf.origin,
                    time,
                    dt,
                    false,
                    &ground_fn,
                )
            };
            let umbrella_open = st.umbrella_open;
            let bag_swing_world = st.bag_swing_world;
            if record_stats {
                self.record_biomech(&tel);
            }
            let wx = (buf.origin[0] + f64::from(w.pos[0])) as f32;
            let wz = (buf.origin[1] + f64::from(w.pos[2])) as f32;
            let wy = ground_fn(f64::from(wx), f64::from(wz)) as f32;
            out.push(RenderedActor {
                tag: tag.clone(),
                citizen_id: cid,
                is_player: false,
                color: *color,
                world_pos: Vec3::new(wx, wy, wz),
                heading: w.heading,
                scale: 1.0,
                pose,
                facial,
                held_prop: rich.map_or(HeldPropKind::None, |r| r.held_prop),
                umbrella_open,
                bag_swing_world,
                torso_fwd_world: torso_fwd,
                head_fwd_world: head_fwd,
                eye_gaze_world: eye_gaze,
                telemetry: tel,
                reaction: rich.map_or(NpcReactionKind::None, |r| r.behavior.reaction),
                social_state: rich.map_or(SocialState::None, |r| r.social_state),
            });
        }

        if let Some((ppos, pyaw, pspeed, pgait)) = player {
            let p_inst = AgentInstance {
                pos: [(ppos[0] - buf.origin[0]) as f32, 0.0, (ppos[2] - buf.origin[1]) as f32],
                heading: pyaw,
                speed: pspeed,
                anim: pgait,
                kind: eo_sim::output::KIND_WALKER_BASE,
                flags: 0,
                id: PLAYER_PED_ID,
            };
            let st = self.states.entry(PLAYER_PED_ID).or_default();
            // Step the scripted subject using the same locomotion grounding pipeline as `candidate`
            // so SUBJ does not display spurious foot-skating rings on candidate panels!
            let (pose, facial, torso_fwd, head_fwd, eye_gaze, tel) = step_agent_pose_candidate(
                st,
                &self.bind,
                &p_inst,
                None,
                buf.origin,
                time,
                dt,
                candidate,
                &ground_fn,
            );
            let wy = ground_fn(ppos[0], ppos[2]) as f32;
            out.push(RenderedActor {
                tag: "SUBJ".into(),
                citizen_id: PLAYER_PED_ID,
                is_player: true,
                color: PLAYER_ACCENT,
                world_pos: Vec3::new(ppos[0] as f32, wy, ppos[2] as f32),
                heading: pyaw,
                scale: 1.02,
                pose,
                facial,
                held_prop: HeldPropKind::None,
                umbrella_open: 0.0,
                bag_swing_world: Vec3::ZERO,
                torso_fwd_world: torso_fwd,
                head_fwd_world: head_fwd,
                eye_gaze_world: eye_gaze,
                telemetry: tel,
                reaction: NpcReactionKind::None,
                social_state: SocialState::None,
            });
        }

        out
    }
}

// ------------------------------------------------------------------ S1: Pre-Contact Sprint Anticipation

fn run_s1_sprint_anticipation(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.015);
    let mut sim = world.make_life_sim(101);
    configure_life_sim_candidate(&mut sim, candidate);
    let fleet = Fleet::default();

    // 3 diverse pedestrians walking along north sidewalk (z ~ -5.2), framed cleanly across full 2.5 s
    let specs = [
        (0u32, [36.2, NORTH_SIDEWALK_Z + 0.15], std::f64::consts::FRAC_PI_2, 1.24,
            Personality { sociability: 0.65, patience: 0.80, volatility: 0.15, punctuality: 0.55 },
            HeldPropKind::CoffeeCup, "P1"),
        (1u32, [38.0, NORTH_SIDEWALK_Z - 0.55], std::f64::consts::FRAC_PI_2, 1.32,
            Personality { sociability: 0.35, patience: 0.25, volatility: 0.85, punctuality: 0.88 },
            HeldPropKind::Briefcase, "P2"),
        (2u32, [39.6, NORTH_SIDEWALK_Z + 0.55], std::f64::consts::FRAC_PI_2, 1.18,
            Personality { sociability: 0.85, patience: 0.65, volatility: 0.30, punctuality: 0.40 },
            HeldPropKind::Phone, "P3"),
    ];
    let mut tags = HashMap::new();
    let mut legend = Vec::new();
    for (i, &(cid, pos, yaw, spd, pers, prop, label)) in specs.iter().enumerate() {
        let cit = make_citizen(&world, cid, pos, yaw, spd, pers, prop, Occupation::OfficeWorker);
        sim.add_citizen(cit);
        sim.pin_citizen(cid);
        sim.dispatch_citizen_to(&world.network, cid, world.market_place);
        tags.insert(cid, (label.to_string(), CITIZEN_PALETTE[i]));
        legend.push((label.to_string(), CITIZEN_PALETTE[i]));
    }
    legend.push(("SUBJ".into(), PLAYER_ACCENT));

    // Scripted player sprints westward toward the 3 pedestrians and brakes 0.8 m short!
    let mut px = 45.2f64;
    let pz = NORTH_SIDEWALK_Z + 0.05;
    let mut pspeed = 5.4f64;
    let pyaw = -std::f64::consts::FRAC_PI_2;
    let mut pgait = 0.0f32;
    let mut rigs = RigBank::new();

    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut pre_contact_alert_frames = 0u32;
    let mut max_alert_weight = 0.0f32;
    let mut min_clearance = 99.0f32;
    let mut max_lateral_shift = 0.0f32;
    let mut eye_lead_sum = 0.0f32;
    let mut head_lead_sum = 0.0f32;
    let mut lead_samples = 0u32;
    let init_zs: [f64; 3] = [specs[0].1[1], specs[1].1[1], specs[2].1[1]];

    let total_steps = 151usize; // 2.50 s at 60 Hz
    for step in 0..total_steps {
        let t = step as f64 * DT;
        // Measure distance to nearest pedestrian ahead to brake cleanly ~0.8 m short
        let nearest_x = sim
            .citizens
            .iter()
            .map(|c| c.pos[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let stop_x = nearest_x + 0.82;
        if px <= stop_x + 1.4 {
            pspeed = (pspeed - 12.5 * DT).max(0.0);
        }
        px = (px - pspeed * DT).max(stop_x);
        pgait = (pgait + (pspeed as f32) * 3.1 * DT as f32) % std::f32::consts::TAU;

        let py = world.ground_height_m(px, pz);
        let ppos = [px, py, pz];
        let pvel = [-pspeed, 0.0, 0.0];
        update_player_kinematics_hook(&mut sim, candidate, ppos, pvel, pyaw);
        let p_obs = [PedObstacle {
            id: PLAYER_PED_ID,
            pos: [px, pz],
            vel: [-pspeed, 0.0],
            radius: 0.34,
            is_player: true,
        }];
        sim.step_with_world(&world.network, &fleet, [40.0, -5.0], 10.5, t, DT, &[], &p_obs, None);

        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let actors = rigs.step_actors(
            &world,
            &buf,
            candidate,
            t,
            DT as f32,
            Some((ppos, pyaw as f32, pspeed as f32, pgait)),
            &tags,
            step > 2,
        );

        for (ci, r) in buf.npc_rich.iter().enumerate() {
            if let Some(c) = sim.citizens.get(ci) {
                let d = (c.pos[0] - px).hypot(c.pos[1] - pz) as f32;
                min_clearance = min_clearance.min(d);
                if d > 0.44 && r.behavior.alert_weight > 0.30 {
                    pre_contact_alert_frames += 1;
                }
                if d > 0.44 {
                    max_alert_weight = max_alert_weight.max(r.behavior.alert_weight);
                }
                if ci < 3 {
                    let lat = (c.pos[1] - init_zs[ci]).abs() as f32;
                    max_lateral_shift = max_lateral_shift.max(lat);
                }
            }
        }
        for a in &actors {
            if !a.is_player {
                eye_lead_sum += (a.telemetry.eye_yaw_deg - a.telemetry.head_yaw_deg).abs();
                head_lead_sum += (a.telemetry.head_yaw_deg - a.telemetry.shoulder_yaw_deg).abs();
                lead_samples += 1;
            }
        }

        // Capture 10 frames at 0.25 s intervals (step = 0, 15, 30, ..., 135)
        if step % 15 == 0 && frames.len() < 10 {
            for a in &actors {
                if !a.is_player {
                    *reaction_counts
                        .entry(reaction_label(a.reaction, a.social_state).to_string())
                        .or_default() += 1;
                }
            }
            let min_x = sim.citizens.iter().map(|c| c.pos[0]).fold(px, f64::min) as f32;
            let max_x = sim.citizens.iter().map(|c| c.pos[0]).fold(px, f64::max) as f32;
            let cx = 0.5 * (min_x + max_x);
            let span = (max_x - min_x).clamp(5.0, 12.5);
            let cy = world.ground_height_m(f64::from(cx), NORTH_SIDEWALK_Z) as f32;
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: Vec3::new(cx + 0.25, cy + 3.25 + (span - 5.0).max(0.0) * 0.14, (NORTH_SIDEWALK_Z as f32) + span * 1.32 + 3.4),
                camera_target: Vec3::new(cx, cy + 0.95, NORTH_SIDEWALK_Z as f32),
                fov_y_deg: 46.0,
                rain_intensity: 0.0,
                actors,
                cars: Vec::new(),
            });
        }
    }

    let mut metrics = BTreeMap::new();
    metrics.insert("pre_contact_alert_frames".into(), pre_contact_alert_frames as f32);
    metrics.insert("max_pre_contact_alert_weight".into(), max_alert_weight);
    metrics.insert("min_player_clearance_m".into(), min_clearance);
    metrics.insert("max_sidestep_lateral_m".into(), max_lateral_shift);
    metrics.insert(
        "mean_eye_vs_head_delta_deg".into(),
        if lead_samples > 0 { eye_lead_sum / lead_samples as f32 } else { 0.0 },
    );
    metrics.insert(
        "mean_head_vs_torso_delta_deg".into(),
        if lead_samples > 0 { head_lead_sum / lead_samples as f32 } else { 0.0 },
    );

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 1,
            title: scenario_short_name(1).into(),
            duration_s: 2.5,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S2: 5-Bystander Street Incident

fn run_s2_five_bystander_incident(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let mut sim = world.make_life_sim(202);
    configure_life_sim_candidate(&mut sim, candidate);
    let fleet = Fleet::default();

    let car_id = RESIDENT_VEHICLE_ID_BASE + 10;
    let car_pos = [47.2, -2.55];
    let car_heading = std::f64::consts::FRAC_PI_2;

    // 5 diverse personalities in frame simultaneously around the curb bay
    let specs = [
        (0u32, [45.0, -4.5], 1.1, 1.30, Personality { sociability: 0.30, patience: 0.12, volatility: 0.92, punctuality: 0.45 }, HeldPropKind::None, "P1"),
        (1u32, [49.4, -4.6], -1.2, 1.34, Personality { sociability: 0.40, patience: 0.85, volatility: 0.08, punctuality: 0.60 }, HeldPropKind::GroceryBag, "P2"),
        (2u32, [44.2, -6.1], 0.8, 1.18, Personality { sociability: 0.92, patience: 0.65, volatility: 0.35, punctuality: 0.30 }, HeldPropKind::Phone, "P3"),
        (3u32, [50.8, -5.8], -1.4, 1.48, Personality { sociability: 0.22, patience: 0.40, volatility: 0.25, punctuality: 0.95 }, HeldPropKind::Briefcase, "P4"),
        (4u32, [47.3, -6.4], 0.0, 1.24, Personality { sociability: 0.72, patience: 0.55, volatility: 0.58, punctuality: 0.50 }, HeldPropKind::CoffeeCup, "P5"),
    ];
    let mut tags = HashMap::new();
    let mut legend = Vec::new();
    for (i, &(cid, pos, yaw, spd, pers, prop, label)) in specs.iter().enumerate() {
        let mut cit = make_citizen(&world, cid, pos, yaw, spd, pers, prop, Occupation::OfficeWorker);
        if cid == 0 {
            cit.owned_car = Some(SandboxWorld::make_curb_car(car_id, car_pos[0], car_pos[1], car_heading));
        }
        sim.add_citizen(cit);
        sim.pin_citizen(cid);
        let dest = if i % 2 == 0 { world.market_place } else { world.home_places[0] };
        sim.dispatch_citizen_to(&world.network, cid, dest);
        tags.insert(cid, (label.to_string(), CITIZEN_PALETTE[i]));
        legend.push((label.to_string(), CITIZEN_PALETTE[i]));
    }
    legend.push(("SUBJ".into(), PLAYER_ACCENT));

    let mut px = 45.6f64;
    let mut pz = -3.6f64;
    let mut pyaw = 0.0f64;
    let mut pgait = 0.0f32;
    let mut car_stolen = false;
    let mut rigs = RigBank::new();

    let mut frames = Vec::with_capacity(10);
    let mut peak_reactions: HashMap<u32, String> = HashMap::new();
    let mut gaze_spread_sum = 0.0f32;
    let mut gaze_spread_n = 0u32;

    let total_steps = 220usize; // ~3.65 s at 60 Hz
    for step in 0..total_steps {
        let t = step as f64 * DT;
        let pspeed = if step < 24 {
            3.2
        } else if step < 90 {
            1.4
        } else {
            0.3
        };
        if step < 24 {
            px += 0.025;
            pz += 0.015;
            pyaw = 0.6;
        } else if step == 24 {
            // Trigger aggressive incident: shove P1, honk loud horn, steal P1's parked sedan!
            let ppos = [px, world.ground_height_m(px, pz), pz];
            let p1_wid = RESIDENT_WALKER_ID_BASE;
            sim.bump_walker(p1_wid, ppos, 4.8, t);
            sim.player_honk(ppos, t);
            sim.steal_vehicle(car_id, ppos, t);
            car_stolen = true;
        } else {
            px += pspeed * DT * 0.55;
            pyaw = std::f64::consts::FRAC_PI_2;
        }
        pgait = (pgait + (pspeed as f32) * 3.0 * DT as f32) % std::f32::consts::TAU;

        let ppos = [px, world.ground_height_m(px, pz), pz];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [pspeed * 0.55, 0.0, 0.0], pyaw);
        let p_obs = [PedObstacle {
            id: PLAYER_PED_ID,
            pos: [px, pz],
            vel: [pspeed * 0.55, 0.0],
            radius: 0.35,
            is_player: true,
        }];
        sim.step_with_world(&world.network, &fleet, [47.2, -4.5], 11.0, t, DT, &[], &p_obs, None);

        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let actors = rigs.step_actors(
            &world,
            &buf,
            candidate,
            t,
            DT as f32,
            Some((ppos, pyaw as f32, pspeed as f32, pgait)),
            &tags,
            step > 2,
        );

        if step >= 24 {
            let mut yaws = Vec::new();
            for a in &actors {
                if !a.is_player {
                    let lbl = reaction_label(a.reaction, a.social_state).to_string();
                    if lbl != "NeutralRoutine" || !peak_reactions.contains_key(&a.citizen_id) {
                        peak_reactions.insert(a.citizen_id, lbl);
                    }
                    yaws.push(a.telemetry.head_yaw_deg);
                }
            }
            if yaws.len() >= 2 {
                let min_y = yaws.iter().copied().fold(f32::INFINITY, f32::min);
                let max_y = yaws.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                gaze_spread_sum += (max_y - min_y).min(180.0);
                gaze_spread_n += 1;
            }
        }

        // Capture 10 frames across 3.6 s (step = 0, 24, 48, ..., 216)
        if step % 24 == 0 && frames.len() < 10 {
            let mut cars = Vec::new();
            let car_x = if car_stolen {
                car_pos[0] as f32 + ((t - 0.4).max(0.0) as f32 * 2.2)
            } else {
                car_pos[0] as f32
            };
            cars.push(SceneCar {
                pos: Vec3::new(car_x, 0.0, car_pos[1] as f32),
                heading: car_heading as f32,
                len: 4.5,
                wid: 1.9,
                color: [0.30, 0.37, 0.48],
                door_open: if car_stolen && t < 1.2 { 0.8 } else { 0.0 },
                horn_ring: step == 24,
            });
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: Vec3::new(47.4, 4.4, 5.4),
                camera_target: Vec3::new(47.4, 1.0, -4.6),
                fov_y_deg: 46.0,
                rain_intensity: 0.0,
                actors,
                cars,
            });
        }
    }

    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    for lbl in peak_reactions.values() {
        *reaction_counts.entry(lbl.clone()).or_default() += 1;
    }
    let (distinct, entropy, max_share) = compute_entropy(&reaction_counts);

    let mut metrics = BTreeMap::new();
    metrics.insert("distinct_reactions".into(), distinct as f32);
    metrics.insert("shannon_entropy_bits".into(), entropy);
    metrics.insert("max_single_reaction_share_pct".into(), max_share);
    metrics.insert(
        "mean_head_gaze_spread_deg".into(),
        if gaze_spread_n > 0 { gaze_spread_sum / gaze_spread_n as f32 } else { 0.0 },
    );

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 2,
            title: scenario_short_name(2).into(),
            duration_s: 3.6,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S3: Persistent Memory Return (2 Min Later)

fn run_s3_memory_return(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let mut sim = world.make_life_sim(303);
    configure_life_sim_candidate(&mut sim, candidate);
    let fleet = Fleet::default();

    // Identical moderate personalities so the ONLY experimental difference between P1 and P2
    // is Phase 1 history: P1 was bumped aggressively; P2 was greeted warmly!
    let neutral_pers = Personality {
        sociability: 0.65,
        patience: 0.55,
        volatility: 0.55,
        punctuality: 0.50,
    };
    let c1 = make_citizen(&world, 0, [42.8, NORTH_SIDEWALK_Z], 0.0, 1.25, neutral_pers, HeldPropKind::Briefcase, Occupation::OfficeWorker);
    let c2 = make_citizen(&world, 1, [47.2, NORTH_SIDEWALK_Z], 0.0, 1.25, neutral_pers, HeldPropKind::CoffeeCup, Occupation::OfficeWorker);
    sim.add_citizen(c1);
    sim.add_citizen(c2);
    sim.pin_citizen(0);
    sim.pin_citizen(1);

    let mut tags = HashMap::new();
    tags.insert(0u32, ("P1".into(), CITIZEN_PALETTE[0]));
    tags.insert(1u32, ("P2".into(), CITIZEN_PALETTE[1]));
    let legend = vec![
        ("P1 (BUMPED @ T=1S)".into(), CITIZEN_PALETTE[0]),
        ("P2 (WAVED @ T=2.5S)".into(), CITIZEN_PALETTE[1]),
        ("SUBJ".into(), PLAYER_ACCENT),
    ];

    // Keep P1 & P2 actively walking/materialized outdoors on the north sidewalk (never entering Bay Market interior!)
    sim.enable_supermarket = false;
    sim.dispatch_citizen_to(&world.network, 0, world.home_places[1]);
    sim.dispatch_citizen_to(&world.network, 1, world.home_places[1]);
    if let Some(p1) = sim.citizens.get_mut(0) {
        p1.pos = [42.8, NORTH_SIDEWALK_Z - 0.1];
    }
    if let Some(p2) = sim.citizens.get_mut(1) {
        p2.pos = [47.2, NORTH_SIDEWALK_Z - 0.1];
    }

    // Phase 1 (0..4 s): bump P1 at t = 1.0 s, wave warmly to P2 at t = 2.5 s.
    for step in 0..240usize {
        let t = step as f64 * DT;
        // Anchor P1 & P2 near their sidewalk spots during Phase 1 interaction
        if let Some(p1) = sim.citizens.get_mut(0) {
            p1.pos = [42.8, NORTH_SIDEWALK_Z - 0.1];
        }
        if let Some(p2) = sim.citizens.get_mut(1) {
            p2.pos = [47.2, NORTH_SIDEWALK_Z - 0.1];
        }
        let px = if t < 1.5 { 43.3 } else { 47.4 };
        let pz = NORTH_SIDEWALK_Z + 0.45;
        let ppos = [px, world.ground_height_m(px, pz), pz];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [0.0, 0.0, 0.0], 0.0);
        if step == 60 {
            sim.bump_walker(RESIDENT_WALKER_ID_BASE, ppos, 4.7, t);
        }
        if step == 150 {
            player_wave_hook(&mut sim, candidate, 1, RESIDENT_WALKER_ID_BASE + 1, ppos, t);
        }
        sim.step_with_world(&world.network, &fleet, [45.0, NORTH_SIDEWALK_Z], 12.0, t, DT, &[], &[], None);
    }

    // Phase 2 (4..124 s = 120 simulated seconds): player walks 60 m away while LifeSim advances!
    let far_player = [105.0, world.ground_height_m(105.0, NORTH_SIDEWALK_Z), NORTH_SIDEWALK_Z];
    update_player_kinematics_hook(&mut sim, candidate, far_player, [0.0, 0.0, 0.0], 0.0);
    for k in 0..1200usize {
        let t = 4.0 + k as f64 * 0.1;
        sim.step_with_world(&world.network, &fleet, [45.0, NORTH_SIDEWALK_Z], 12.0 + t / 3600.0, t, 0.1, &[], &[], None);
    }

    // Re-place P1 and P2 cleanly outdoors on gentle sidewalk strolls at x = 43.2 and x = 46.8
    // so BOTH P1 (previously bumped) and P2 (previously warmly greeted) stay framed side-by-side
    // throughout the entire 4.5 s second encounter while preserving all emotions, relationship
    // graph edges, and episodic memories!
    let reset_leg = CitizenLeg::InsidePortal {
        place_id: world.home_places[0],
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.0,
    };
    if let Some(p1) = sim.citizens.get_mut(0) {
        p1.leg = reset_leg.clone();
        p1.pos = [43.2, NORTH_SIDEWALK_Z - 0.15];
        p1.yaw = std::f64::consts::FRAC_PI_2;
        p1.cruise_speed = 0.88;
        p1.materialized = true;
    }
    if let Some(p2) = sim.citizens.get_mut(1) {
        p2.leg = reset_leg;
        p2.pos = [46.8, NORTH_SIDEWALK_Z - 0.15];
        p2.yaw = std::f64::consts::FRAC_PI_2;
        p2.cruise_speed = 0.85;
        p2.materialized = true;
    }
    sim.dispatch_citizen_to(&world.network, 0, world.home_places[1]);
    sim.dispatch_citizen_to(&world.network, 1, world.home_places[0]);

    // Phase 3 (124.0..128.5 s): player returns walking at natural calm speed (1.45 m/s <= 2.2 m/s)
    // right past P2 (warmly greeted) then P1 (previously bumped)!
    let mut rigs = RigBank::new();
    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    let pz = NORTH_SIDEWALK_Z + 0.55;
    let pspeed = 1.45f64;
    let pyaw = -std::f64::consts::FRAC_PI_2;
    let mut pgait = 0.0f32;

    let mut p1_val_sum = 0.0f32;
    let mut p2_val_sum = 0.0f32;
    let mut p1_anger_max = 0.0f32;
    let mut p2_anger_max = 0.0f32;
    let mut p1_alert_max = 0.0f32;
    let mut p2_alert_max = 0.0f32;
    let mut p1_min_d = 99.0f32;
    let mut p2_min_d = 99.0f32;
    let mut samples = 0u32;

    for step in 0..271usize {
        let local_t = step as f64 * DT;
        let t = 124.0 + local_t;
        let px = (49.6 - pspeed * local_t).max(41.5);
        pgait = (pgait + (pspeed as f32) * 3.0 * DT as f32) % std::f32::consts::TAU;
        let ppos = [px, world.ground_height_m(px, pz), pz];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [-pspeed, 0.0, 0.0], pyaw);
        let p_obs = [PedObstacle {
            id: PLAYER_PED_ID,
            pos: [px, pz],
            vel: [-pspeed, 0.0],
            radius: 0.34,
            is_player: true,
        }];
        sim.step_with_world(&world.network, &fleet, [45.0, NORTH_SIDEWALK_Z], 12.035, t, DT, &[], &p_obs, None);

        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let actors = rigs.step_actors(
            &world,
            &buf,
            candidate,
            t,
            DT as f32,
            Some((ppos, pyaw as f32, pspeed as f32, pgait)),
            &tags,
            step > 2,
        );

        for r in &buf.npc_rich {
            if r.citizen_id == 0 {
                p1_val_sum += r.valence;
                p1_anger_max = p1_anger_max.max(r.anger);
                p1_alert_max = p1_alert_max.max(r.behavior.alert_weight);
                if let Some(c) = sim.citizens.first() {
                    p1_min_d = p1_min_d.min((c.pos[0] - px).hypot(c.pos[1] - pz) as f32);
                }
            } else if r.citizen_id == 1 {
                p2_val_sum += r.valence;
                p2_anger_max = p2_anger_max.max(r.anger);
                p2_alert_max = p2_alert_max.max(r.behavior.alert_weight);
                if let Some(c) = sim.citizens.get(1) {
                    p2_min_d = p2_min_d.min((c.pos[0] - px).hypot(c.pos[1] - pz) as f32);
                }
            }
        }
        samples += 1;

        // Capture 10 frames across 4.5 s return walk (0.50 s interval = every 30 steps)
        // Dynamically frame the bounding span of P1, P2, and SUBJ so zero panels ever lose the actors!
        if step % 30 == 0 && frames.len() < 10 {
            for a in &actors {
                if !a.is_player {
                    *reaction_counts
                        .entry(format!("{}:{}", a.tag, reaction_label(a.reaction, a.social_state)))
                        .or_default() += 1;
                }
            }
            let min_x = sim.citizens[0].pos[0].min(sim.citizens[1].pos[0]).min(px) as f32;
            let max_x = sim.citizens[0].pos[0].max(sim.citizens[1].pos[0]).max(px) as f32;
            let mid_x = 0.5 * (min_x + max_x);
            let span = (max_x - min_x).clamp(5.2, 13.5);
            let cam_z = (NORTH_SIDEWALK_Z as f32) + span * 1.15 + 3.0;
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: Vec3::new(mid_x + 0.15, 3.0 + (span - 5.0).max(0.0) * 0.16, cam_z),
                camera_target: Vec3::new(mid_x, 1.0, NORTH_SIDEWALK_Z as f32),
                fov_y_deg: 46.0,
                rain_intensity: 0.0,
                actors,
                cars: Vec::new(),
            });
        }
    }

    let n = samples.max(1) as f32;
    let p1_v = p1_val_sum / n;
    let p2_v = p2_val_sum / n;
    let mut metrics = BTreeMap::new();
    metrics.insert("p1_mean_valence_return".into(), p1_v);
    metrics.insert("p2_mean_valence_return".into(), p2_v);
    metrics.insert("valence_delta_p2_minus_p1".into(), p2_v - p1_v);
    metrics.insert("p1_max_anger_return".into(), p1_anger_max);
    metrics.insert("p2_max_anger_return".into(), p2_anger_max);
    metrics.insert("p1_max_alert_weight".into(), p1_alert_max);
    metrics.insert("p2_max_alert_weight".into(), p2_alert_max);
    metrics.insert("p1_min_clearance_m".into(), p1_min_d);
    metrics.insert("p2_min_clearance_m".into(), p2_min_d);

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 3,
            title: scenario_short_name(3).into(),
            duration_s: 128.5,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S4: Rain Onset + Shelter Replan & Posture

fn run_s4_rain_shelter(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let mut sim = world.make_life_sim(404);
    configure_life_sim_candidate(&mut sim, candidate);
    let fleet = Fleet::default();

    // 4 pedestrians walking on a clear sunny afternoon near Pocket Park & Sunset Corner Cafe
    let specs = [
        (0u32, [34.0, NORTH_SIDEWALK_Z], world.market_place, HeldPropKind::None, "P1"),
        (1u32, [40.5, NORTH_SIDEWALK_Z - 0.5], world.market_place, HeldPropKind::CoffeeCup, "P2"),
        (2u32, [36.5, SOUTH_SIDEWALK_Z], world.park_place, HeldPropKind::None, "P3"),
        (3u32, [49.5, SOUTH_SIDEWALK_Z - 0.3], world.park_place, HeldPropKind::GroceryBag, "P4"),
    ];
    let mut tags = HashMap::new();
    let mut legend = Vec::new();
    let mut trails: Vec<TopDownTrail> = Vec::new();

    for (i, &(cid, pos, dest, prop, label)) in specs.iter().enumerate() {
        let pers = Personality::for_citizen(cid + 20, 404);
        let cit = make_citizen(&world, cid, pos, std::f64::consts::FRAC_PI_2, 1.25, pers, prop, Occupation::OfficeWorker);
        sim.add_citizen(cit);
        sim.pin_citizen(cid);
        // 1 of 4 citizens (P3) carries an umbrella; P1, P2, P4 are caught without umbrellas -> shelter detours!
        sim.set_citizen_umbrella(cid, cid == 2);
        sim.dispatch_citizen_to(&world.network, cid, dest);
        tags.insert(cid, (label.to_string(), CITIZEN_PALETTE[i]));
        legend.push((label.to_string(), CITIZEN_PALETTE[i]));
        trails.push(TopDownTrail {
            tag: label.to_string(),
            color: CITIZEN_PALETTE[i],
            points_xz: Vec::new(),
        });
    }

    let mut rigs = RigBank::new();
    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut pre_rain_speed_sum = 0.0f32;
    let mut pre_rain_n = 0u32;
    let mut post_rain_speed_sum = 0.0f32;
    let mut post_rain_n = 0u32;
    let mut hunch_sum = 0.0f32;
    let mut shelter_reactions = 0u32;
    let mut umbrellas_max = 0usize;
    let mut max_rain_wetness = 0.0f32;

    let total_steps = 365usize; // ~6.08 s at 60 Hz; rain hits at t = 1.00 s (step = 60)
    for step in 0..total_steps {
        let t = step as f64 * DT;
        let raining = step >= 60;
        sim.rain_intensity = if raining { 0.95 } else { 0.0 };

        sim.step_with_world(&world.network, &fleet, [45.0, 0.0], 14.0, t, DT, &[], &[], None);
        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        for r in &buf.npc_rich {
            if r.behavior.rain_wetness.is_finite() {
                max_rain_wetness = max_rain_wetness.max(r.behavior.rain_wetness);
            }
        }
        let actors = rigs.step_actors(&world, &buf, candidate, t, DT as f32, None, &tags, step > 2);

        if step % 6 == 0 {
            for (i, c) in sim.citizens.iter().enumerate() {
                if let Some(tr) = trails.get_mut(i) {
                    tr.points_xz.push(([c.pos[0] as f32, c.pos[1] as f32], raining));
                }
            }
        }
        // Match umbrella telemetry strictly to actually rendered `actors` holding umbrellas
        let umb_now = actors.iter().filter(|a| a.held_prop == HeldPropKind::Umbrella).count();
        for (i, r) in buf.npc_rich.iter().enumerate() {
            if let Some(c) = sim.citizens.get(i) {
                if !raining {
                    pre_rain_speed_sum += c.speed as f32;
                    pre_rain_n += 1;
                } else {
                    post_rain_speed_sum += c.speed as f32;
                    post_rain_n += 1;
                    hunch_sum += r.behavior.posture_hunch;
                    if r.behavior.reaction == NpcReactionKind::RainShelter {
                        shelter_reactions += 1;
                    }
                }
            }
        }
        umbrellas_max = umbrellas_max.max(umb_now);

        // Capture 10 frames across 5.4 s (0.60 s interval = every 36 steps)
        if step % 36 == 0 && frames.len() < 10 {
            for a in &actors {
                *reaction_counts
                    .entry(reaction_label(a.reaction, a.social_state).to_string())
                    .or_default() += 1;
            }
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: Vec3::new(26.0, 5.8, 10.6),
                camera_target: Vec3::new(43.5, 0.9, -0.5),
                fov_y_deg: 46.0,
                rain_intensity: sim.rain_intensity,
                actors,
                cars: Vec::new(),
            });
        }
    }

    let mut metrics = BTreeMap::new();
    metrics.insert("mean_speed_pre_rain_mps".into(), pre_rain_speed_sum / pre_rain_n.max(1) as f32);
    metrics.insert("mean_speed_post_rain_mps".into(), post_rain_speed_sum / post_rain_n.max(1) as f32);
    metrics.insert("mean_posture_hunch_post_rain".into(), hunch_sum / post_rain_n.max(1) as f32);
    metrics.insert("rain_shelter_reaction_steps".into(), shelter_reactions as f32);
    metrics.insert("max_umbrellas_equipped".into(), umbrellas_max as f32);
    metrics.insert("max_rain_wetness".into(), max_rain_wetness);
    metrics.insert("dialogue_events_emitted".into(), rigs.dialogue.events_seen as f32);

    let image = render_s4_rain_sheet_1920x1080(&world, header_label, &frames, &trails, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 4,
            title: scenario_short_name(4).into(),
            duration_s: 6.0,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S5: Tailing Vigilance & Sharp 180-Deg Turn

fn run_s5_tailing_turn(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    // 5.5% San Francisco uphill grade + 15 cm raised curb!
    let world = SandboxWorld::build(0.055);
    let mut sim = world.make_life_sim(505);
    configure_life_sim_candidate(&mut sim, candidate);
    let fleet = Fleet::default();

    let pers = Personality {
        sociability: 0.45,
        patience: 0.45,
        volatility: 0.55,
        punctuality: 0.65,
    };
    let cit = make_citizen(
        &world,
        0,
        [24.0, NORTH_SIDEWALK_Z],
        std::f64::consts::FRAC_PI_2,
        1.32,
        pers,
        HeldPropKind::GroceryBag,
        Occupation::OfficeWorker,
    );
    sim.add_citizen(cit);
    sim.pin_citizen(0);
    sim.dispatch_citizen_to(&world.network, 0, world.market_place);

    let mut tags = HashMap::new();
    tags.insert(0u32, ("P1".into(), CITIZEN_PALETTE[0]));
    let legend = vec![
        ("P1 (TAILED WALKER)".into(), CITIZEN_PALETTE[0]),
        ("SUBJ (TAILING)".into(), PLAYER_ACCENT),
    ];

    let mut rigs = RigBank::new();
    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut peak_glance_back = 0.0f32;
    let mut min_yaw_deg = f32::INFINITY;
    let mut max_yaw_deg = f32::NEG_INFINITY;

    let mut px = 22.0f64;
    let mut pz = NORTH_SIDEWALK_Z + 0.10;
    let mut pgait = 0.0f32;

    // 12.25 s at 60 Hz = 735 steps:
    //   0.00..10.00 s: Player tails 1.9 m behind P1 looking straight at P1's back.
    //  10.00..12.25 s: Player darts around and steps across P1's path forcing sharp 180-deg turnaround!
    for step in 0..736usize {
        let t = step as f64 * DT;
        let wpos = sim.citizens[0].pos;
        let wspeed = sim.citizens[0].speed;

        let (target_x, target_z, p_yaw, p_spd) = if t < 10.0 {
            let tx = wpos[0] - 1.85;
            let tz = wpos[1] + 0.12;
            (tx, tz, std::f64::consts::FRAC_PI_2, wspeed.max(1.2))
        } else if t < 10.7 {
            // Dart past on the building/north side and step in front of P1 (never blocking camera!)
            let u = (t - 10.0) / 0.7;
            let tx = wpos[0] - 1.85 + u * 2.95;
            let tz = wpos[1] - 0.85 * (u * std::f64::consts::PI).sin();
            (tx, tz, -std::f64::consts::FRAC_PI_2, 4.4)
        } else {
            // Hold blocking position ahead of P1
            let tx = wpos[0] + 0.95;
            let tz = wpos[1];
            (tx, tz, -std::f64::consts::FRAC_PI_2, 0.2)
        };

        let dx = target_x - px;
        let dz = target_z - pz;
        let d = dx.hypot(dz);
        let max_step = (p_spd.max(1.5)) * DT;
        let (vx, vz) = if d > 1e-4 {
            let mv = d.min(max_step);
            px += dx / d * mv;
            pz += dz / d * mv;
            (dx / d * p_spd, dz / d * p_spd)
        } else {
            (0.0, 0.0)
        };
        pgait = (pgait + (p_spd as f32) * 3.0 * DT as f32) % std::f32::consts::TAU;

        // At t = 10.7 s, trigger sharp return detour back toward home so P1 executes a full 180-deg pivot!
        if step == 642 {
            sim.dispatch_citizen_to(&world.network, 0, world.home_places[0]);
        }

        let ppos = [px, world.ground_height_m(px, pz), pz];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [vx, 0.0, vz], p_yaw);
        let p_obs = [PedObstacle {
            id: PLAYER_PED_ID,
            pos: [px, pz],
            vel: [vx, vz],
            radius: 0.34,
            is_player: true,
        }];
        sim.step_with_world(&world.network, &fleet, wpos, 15.0, t, DT, &[], &p_obs, None);

        // Only evaluate full 55-joint rig + telemetry during the close-up window (`t >= 8.0 s`) to keep CPU blazing fast!
        if step >= 480 {
            let mut buf = AgentBuffer::default();
            sim.write_output(&mut buf, [0.0, 0.0]);
            let actors = rigs.step_actors(
                &world,
                &buf,
                candidate,
                t,
                DT as f32,
                Some((ppos, p_yaw as f32, p_spd as f32, pgait)),
                &tags,
                step >= 504,
            );

            if let Some(r) = buf.npc_rich.first() {
                peak_glance_back = peak_glance_back.max(r.behavior.glance_back);
            }
            if let Some(a) = actors.iter().find(|a| !a.is_player) {
                let ydeg = a.heading.to_degrees();
                min_yaw_deg = min_yaw_deg.min(ydeg);
                max_yaw_deg = max_yaw_deg.max(ydeg);
            }

            // Capture 10 close-up frames from t = 8.40 s to 12.00 s (0.40 s = 24 steps):
            // Frames 1..5 capture pre-cut tailing vigilance & over-shoulder glance-backs (`8.40..10.00 s`),
            // Frames 6..10 capture cut-off, sharp 180-deg slope pivot, and clean recovery (`10.40..12.00 s`).
            if step >= 504 && (step - 504) % 24 == 0 && frames.len() < 10 {
                if let Some(a) = actors.iter().find(|a| !a.is_player) {
                    *reaction_counts
                        .entry(reaction_label(a.reaction, a.social_state).to_string())
                        .or_default() += 1;
                    let p = a.world_pos;
                    frames.push(FrameScene {
                        time_s: t as f32,
                        camera_eye: Vec3::new(p.x - 1.25, p.y + 1.46, p.z + 2.85),
                        camera_target: Vec3::new(p.x + 0.08, p.y + 0.96, p.z),
                        fov_y_deg: 36.5,
                        rain_intensity: 0.0,
                        actors,
                        cars: Vec::new(),
                    });
                }
            }
        }
    }

    let yaw_span = if max_yaw_deg >= min_yaw_deg {
        (max_yaw_deg - min_yaw_deg).min(360.0)
    } else {
        0.0
    };
    let mut metrics = BTreeMap::new();
    metrics.insert("peak_glance_back".into(), peak_glance_back);
    metrics.insert("turn_yaw_span_deg".into(), yaw_span);

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 5,
            title: scenario_short_name(5).into(),
            duration_s: 12.25,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S6: 100-Citizen Causality & Anti-Clone Cohort Lab

fn run_s6_cohort_lab(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let fleet = Fleet::default();

    // 1. Volatility sweep (N = 100 split across 0.1, 0.5, 0.9)
    let eval_volatility = |vol: f32| -> f32 {
        let mut sim = world.make_life_sim(601);
        sim.enable_supermarket = false;
        configure_life_sim_candidate(&mut sim, candidate);
        let n = 34usize;
        for i in 0..n {
            let pers = Personality {
                sociability: 0.45,
                patience: 1.0 - vol * 0.7,
                volatility: vol,
                punctuality: 0.50,
            };
            let x = 22.0 + (i % 17) as f64 * 3.0;
            let z = if i < 17 { NORTH_SIDEWALK_Z } else { SOUTH_SIDEWALK_Z };
            let cit = make_citizen(&world, i as u32, [x, z], 0.0, 1.3, pers, HeldPropKind::None, Occupation::OfficeWorker);
            sim.add_citizen(cit);
            sim.pin_citizen(i as u32);
            let dest = if i % 2 == 0 { world.home_places[1] } else { world.home_places[0] };
            sim.dispatch_citizen_to(&world.network, i as u32, dest);
        }
        let ppos = [46.0, 0.15, NORTH_SIDEWALK_Z];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [0.0, 0.0, 0.0], 0.0);
        for i in 0..n {
            let cp = sim.citizens[i].pos;
            // Realistic moderate sidewalk shoulder bump (3.2 m/s) exercising trait-modulated escalation
            sim.bump_walker(RESIDENT_WALKER_ID_BASE + i as u32, [cp[0], 0.15, cp[1] + 0.5], 3.2, 0.2);
        }
        for s in 0..30 {
            let t = 0.2 + s as f64 * 0.05;
            sim.step_with_world(&world.network, &fleet, [46.0, 0.0], 12.0, t, 0.05, &[], &[], None);
        }
        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let escalated = buf
            .npc_rich
            .iter()
            .filter(|r| {
                matches!(
                    r.behavior.reaction,
                    NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee
                ) || matches!(r.social_state, SocialState::ArgueTalk | SocialState::ConfrontThief)
            })
            .count();
        escalated as f32 / n as f32
    };
    let vol_low = eval_volatility(0.10);
    let vol_mid = eval_volatility(0.50);
    let vol_high = eval_volatility(0.90);

    // 2. Memory A/B/C (50 warmly greeted vs 50 neutral strangers vs 50 bumped 120 s ago)
    #[derive(Clone, Copy)]
    enum MemCohort {
        Greeted,
        Stranger,
        Bumped,
    }
    let eval_memory = |mode: MemCohort| -> (f32, f32) {
        let mut sim = world.make_life_sim(602);
        sim.enable_supermarket = false;
        sim.enable_social = false;
        configure_life_sim_candidate(&mut sim, candidate);
        let n = 50usize;
        for i in 0..n {
            let pers = Personality::for_citizen(i as u32, 602);
            let x = 20.0 + (i % 25) as f64 * 2.2;
            let z = if i < 25 { NORTH_SIDEWALK_Z } else { SOUTH_SIDEWALK_Z };
            let cit = make_citizen(&world, i as u32, [x, z], 0.0, 1.25, pers, HeldPropKind::None, Occupation::OfficeWorker);
            sim.add_citizen(cit);
            sim.pin_citizen(i as u32);
            sim.dispatch_citizen_to(&world.network, i as u32, world.home_places[1]);
        }
        match mode {
            MemCohort::Greeted => {
                for i in 0..n {
                    let cp = sim.citizens[i].pos;
                    player_wave_hook(&mut sim, candidate, i as u32, RESIDENT_WALKER_ID_BASE + i as u32, [cp[0], 0.15, cp[1] + 0.8], 1.0);
                }
            }
            MemCohort::Bumped => {
                for i in 0..n {
                    let cp = sim.citizens[i].pos;
                    sim.bump_walker(RESIDENT_WALKER_ID_BASE + i as u32, [cp[0], 0.15, cp[1] + 0.5], 4.6, 1.0);
                }
            }
            MemCohort::Stranger => {}
        }
        // Advance 120 simulated seconds with player far away
        update_player_kinematics_hook(&mut sim, candidate, [140.0, 0.15, 0.0], [0.0, 0.0, 0.0], 0.0);
        for k in 0..120 {
            sim.step_with_world(&world.network, &fleet, [46.0, 0.0], 12.0, 2.0 + k as f64, 1.0, &[], &[], None);
        }
        // Place cohort back outdoors within visual recognition range (10 m around x=46, north curb)
        let reset_leg = CitizenLeg::InsidePortal {
            place_id: world.home_places[0],
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        };
        for i in 0..n {
            let x = 38.5 + (i % 10) as f64 * 1.4;
            let z = NORTH_SIDEWALK_Z - 0.35 + (i / 10) as f64 * 0.18;
            sim.citizens[i].leg = reset_leg.clone();
            sim.citizens[i].pos = [x, z];
            sim.citizens[i].materialized = true;
            sim.dispatch_citizen_to(&world.network, i as u32, world.home_places[1]);
        }
        // Return near cohort at calm normal walking speed (`1.15 m/s`), offset cleanly on curb edge
        update_player_kinematics_hook(&mut sim, candidate, [46.0, 0.15, NORTH_SIDEWALK_Z + 1.4], [-1.15, 0.0, 0.0], -1.57);
        for k in 0..15 {
            sim.step_with_world(&world.network, &fleet, [46.0, 0.0], 12.035, 122.0 + k as f64 * 0.1, 0.1, &[], &[], None);
        }
        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let wary_score: f32 = buf
            .npc_rich
            .iter()
            .map(|r| {
                let warm_credit = if matches!(r.behavior.reaction, NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod) {
                    0.35
                } else {
                    0.0
                };
                let reac_w = if matches!(
                    r.behavior.reaction,
                    NpcReactionKind::WarySidestep
                        | NpcReactionKind::CrossStreetAvoid
                        | NpcReactionKind::VerbalSnap
                        | NpcReactionKind::ConfrontOrFlee
                ) {
                    0.85
                } else {
                    0.0
                };
                (r.anger.max((-r.valence).max(0.0)).max(reac_w) - warm_credit).clamp(0.0, 1.0)
            })
            .sum();
        let mean_val = buf.npc_rich.iter().map(|r| r.valence).sum::<f32>() / n as f32;
        (wary_score / n as f32, mean_val)
    };
    let (mem_greeted, mem_greeted_val) = eval_memory(MemCohort::Greeted);
    let (mem_stranger, _) = eval_memory(MemCohort::Stranger);
    let (mem_bumped, _) = eval_memory(MemCohort::Bumped);

    // 3. Rain A/B (N = 100 clear vs heavy rain; 20% carry umbrellas, 80% seek shelter!)
    let eval_rain = |rain: f32| -> (f32, f32) {
        let mut sim = world.make_life_sim(603);
        configure_life_sim_candidate(&mut sim, candidate);
        sim.rain_intensity = rain;
        let n = 50usize;
        for i in 0..n {
            let pers = Personality::for_citizen(i as u32, 603);
            let x = 22.0 + (i % 25) as f64 * 2.2;
            let z = if i < 25 { NORTH_SIDEWALK_Z } else { SOUTH_SIDEWALK_Z };
            let cit = make_citizen(&world, i as u32, [x, z], 1.57, 1.25, pers, HeldPropKind::None, Occupation::OfficeWorker);
            sim.add_citizen(cit);
            sim.pin_citizen(i as u32);
            sim.set_citizen_umbrella(i as u32, i % 5 == 0);
            sim.dispatch_citizen_to(&world.network, i as u32, world.park_place);
        }
        for k in 0..25 {
            sim.step_with_world(&world.network, &fleet, [46.0, 0.0], 14.0, k as f64 * 0.1, 0.1, &[], &[], None);
        }
        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        let shelter_rate = buf
            .npc_rich
            .iter()
            .filter(|r| r.behavior.reaction == NpcReactionKind::RainShelter)
            .count() as f32
            / n as f32;
        let hunch = buf.npc_rich.iter().map(|r| r.behavior.posture_hunch).sum::<f32>() / n as f32;
        (shelter_rate, hunch)
    };
    let (rain_clear_rate, rain_clear_hunch) = eval_rain(0.0);
    let (rain_heavy_rate, rain_heavy_hunch) = eval_rain(1.0);

    // 4. Closing speed pre-contact A/B (1.2 m/s vs 5.5 m/s at d = 1.4 m > 0.44 m)
    let eval_closing = |spd: f64| -> f32 {
        let mut sim = world.make_life_sim(604);
        configure_life_sim_candidate(&mut sim, candidate);
        let n = 50usize;
        for i in 0..n {
            let pers = Personality::for_citizen(i as u32, 604);
            let cit = make_citizen(
                &world,
                i as u32,
                [40.0 + (i % 5) as f64 * 0.4, NORTH_SIDEWALK_Z + ((i / 5) as f64 - 5.0) * 0.15],
                std::f64::consts::FRAC_PI_2,
                1.25,
                pers,
                HeldPropKind::None,
                Occupation::OfficeWorker,
            );
            sim.add_citizen(cit);
            sim.pin_citizen(i as u32);
            sim.dispatch_citizen_to(&world.network, i as u32, world.market_place);
        }
        let mut px = 45.0f64;
        let mut peak_alert = vec![0.0f32; n];
        for k in 0..24 {
            let t = k as f64 * 0.05;
            px = (px - spd * 0.05).max(42.2);
            let ppos = [px, 0.15, NORTH_SIDEWALK_Z];
            update_player_kinematics_hook(&mut sim, candidate, ppos, [-spd, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
            let obs = [PedObstacle {
                id: PLAYER_PED_ID,
                pos: [px, NORTH_SIDEWALK_Z],
                vel: [-spd, 0.0],
                radius: 0.34,
                is_player: true,
            }];
            sim.step_with_world(&world.network, &fleet, [41.0, NORTH_SIDEWALK_Z], 11.0, t, 0.05, &[], &obs, None);
            let mut buf = AgentBuffer::default();
            sim.write_output(&mut buf, [0.0, 0.0]);
            for r in &buf.npc_rich {
                let idx = r.citizen_id as usize;
                if idx < n {
                    peak_alert[idx] = peak_alert[idx].max(r.behavior.alert_weight);
                }
            }
        }
        peak_alert.iter().sum::<f32>() / n as f32
    };
    let close_calm = eval_closing(1.2);
    let close_sprint = eval_closing(5.5);

    // 5. 50-Witness street incident diversity & entropy lab
    let mut wsim = world.make_life_sim(605);
    configure_life_sim_candidate(&mut wsim, candidate);
    let incident_xz = [48.0f32, -2.5f32];
    let car_id = RESIDENT_VEHICLE_ID_BASE + 99;
    let mut start_xz = Vec::with_capacity(50);

    for i in 0..50usize {
        let ang = (i as f64) * std::f64::consts::TAU / 50.0;
        let rad = 4.2 + (i % 5) as f64 * 2.2;
        let x = f64::from(incident_xz[0]) + ang.cos() * rad;
        let z = f64::from(incident_xz[1]) + ang.sin() * rad * 0.65;
        let yaw = (f64::from(incident_xz[0]) - x).atan2(f64::from(incident_xz[1]) - z);
        let pers = Personality::for_citizen(i as u32 + 100, 605);
        let mut cit = make_citizen(&world, i as u32, [x, z], yaw, 1.25, pers, HeldPropKind::None, Occupation::OfficeWorker);
        if i == 0 {
            cit.owned_car = Some(SandboxWorld::make_curb_car(car_id, f64::from(incident_xz[0]), f64::from(incident_xz[1]), 1.57));
        }
        wsim.add_citizen(cit);
        wsim.pin_citizen(i as u32);
        let dest = if i % 2 == 0 { world.market_place } else { world.home_places[0] };
        wsim.dispatch_citizen_to(&world.network, i as u32, dest);
        start_xz.push([x as f32, z as f32]);
    }
    let p_inc = [f64::from(incident_xz[0]), 0.15, f64::from(incident_xz[1])];
    update_player_kinematics_hook(&mut wsim, candidate, p_inc, [0.0, 0.0, 0.0], 0.0);
    wsim.steal_vehicle(car_id, p_inc, 0.2);
    wsim.player_honk(p_inc, 0.2);
    wsim.bump_walker(RESIDENT_WALKER_ID_BASE + 1, p_inc, 4.5, 0.25);

    for s in 0..45usize {
        let t = 0.25 + s as f64 * 0.05;
        wsim.step_with_world(&world.network, &fleet, [48.0, -2.5], 13.0, t, 0.05, &[], &[], None);
    }
    let mut wbuf = AgentBuffer::default();
    wsim.write_output(&mut wbuf, [0.0, 0.0]);

    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut witness_trails = Vec::with_capacity(50);
    for i in 0..50usize {
        let rich = wbuf.npc_rich.iter().find(|r| r.citizen_id == i as u32);
        let lbl = rich.map_or("NeutralRoutine", |r| reaction_label(r.behavior.reaction, r.social_state));
        *reaction_counts.entry(lbl.to_string()).or_default() += 1;
        let end = [wsim.citizens[i].pos[0] as f32, wsim.citizens[i].pos[1] as f32];
        witness_trails.push((start_xz[i], end, reaction_color(lbl)));
    }
    let (distinct, entropy, max_share) = compute_entropy(&reaction_counts);

    let mut bars_sorted: Vec<(String, usize, [u8; 3])> = reaction_counts
        .iter()
        .map(|(k, &v)| (k.clone(), v, reaction_color(k)))
        .collect();
    bars_sorted.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let dash = S6DashboardData {
        title: header_label.to_string(),
        witness_trails,
        incident_xz,
        reaction_counts: bars_sorted,
        shannon_entropy_bits: entropy,
        distinct_reactions: distinct,
        max_share_pct: max_share,
        ablations: vec![
            (
                "VOLATILITY SWEEP (N=100)".into(),
                "ESCALATION RATE [0..1]".into(),
                vec![
                    ("VOL 0.1".into(), vol_low, 1.0, [74, 184, 134]),
                    ("VOL 0.5".into(), vol_mid, 1.0, [238, 184, 62]),
                    ("VOL 0.9".into(), vol_high, 1.0, [232, 78, 72]),
                ],
            ),
            (
                "MEMORY RETURN (120S)".into(),
                "WARINESS / AVOID SCORE [0..1]".into(),
                vec![
                    ("GREETED".into(), mem_greeted, 1.0, [74, 204, 128]),
                    ("STRANGER".into(), mem_stranger, 1.0, [96, 166, 226]),
                    ("BUMPED".into(), mem_bumped, 1.0, [236, 114, 70]),
                ],
            ),
            (
                "RAIN ONSET A/B (N=100)".into(),
                "SHELTER RATE & HUNCH [0..1]".into(),
                vec![
                    ("DRY RATE".into(), rain_clear_rate, 1.0, [132, 162, 186]),
                    ("RAIN RATE".into(), rain_heavy_rate, 1.0, [72, 148, 236]),
                    ("DRY HUNCH".into(), rain_clear_hunch, 1.0, [118, 134, 150]),
                    ("RAIN HUNCH".into(), rain_heavy_hunch, 1.0, [148, 112, 232]),
                ],
            ),
            (
                "CLOSING SPEED PRE-CONTACT".into(),
                "MEAN ALERT WEIGHT @ 1.4M [0..1]".into(),
                vec![
                    ("1.2 M/S".into(), close_calm, 1.0, [82, 198, 142]),
                    ("5.5 M/S".into(), close_sprint, 1.0, [242, 152, 54]),
                ],
            ),
        ],
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("vol_low_escalation_rate".into(), vol_low);
    metrics.insert("vol_mid_escalation_rate".into(), vol_mid);
    metrics.insert("vol_high_escalation_rate".into(), vol_high);
    metrics.insert("memory_greeted_wariness".into(), mem_greeted);
    metrics.insert("memory_greeted_valence".into(), mem_greeted_val);
    metrics.insert("memory_stranger_wariness".into(), mem_stranger);
    metrics.insert("memory_bumped_wariness".into(), mem_bumped);
    metrics.insert("rain_clear_shelter_rate".into(), rain_clear_rate);
    metrics.insert("rain_heavy_shelter_rate".into(), rain_heavy_rate);
    metrics.insert("rain_heavy_mean_hunch".into(), rain_heavy_hunch);
    metrics.insert("closing_calm_alert_weight".into(), close_calm);
    metrics.insert("closing_sprint_alert_weight".into(), close_sprint);
    metrics.insert("witness_distinct_reactions".into(), distinct as f32);
    metrics.insert("witness_shannon_entropy_bits".into(), entropy);
    metrics.insert("witness_max_share_pct".into(), max_share);

    let image = render_s6_dashboard_1600x1000(&dash);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 6,
            title: scenario_short_name(6).into(),
            duration_s: 2.5,
            frames_captured: 1,
            biomech: BiomechSummary::default(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S7: Close-Up Spoken Conversation, Lip-Sync & Barge-In

fn run_s7_spoken_conversation_barge_in(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let bind = canonical_bip_bind();
    let ground_fn = |x: f64, z: f64| world.ground_height_m(x, z);

    // Two citizens standing in an open 3/4 conversational two-shot outside Sunset Corner Cafe
    // (`0.78 m` apart, angled 3/4 open toward the camera so BOTH faces, co-articulated mouths,
    // eyes, brows, and gesturing hands remain large, centered, and unobstructed across all 10 panels!).
    let p1_xz = [45.61f64, NORTH_SIDEWALK_Z + 0.04];
    let p2_xz = [46.39f64, NORTH_SIDEWALK_Z + 0.04];
    let p1_y = ground_fn(p1_xz[0], p1_xz[1]) as f32;
    let p2_y = ground_fn(p2_xz[0], p2_xz[1]) as f32;
    let p1_heading = 0.56f32;  // open 3/4 right-front stance toward P2 & camera
    let p2_heading = -0.56f32; // open 3/4 left-front stance toward P1 & camera

    // Slight forward-of-partner eye aim keeps both faces in an ultra-readable 35–48 deg
    // cinematic 3/4 portrait angle so BOTH eyes, brows, and full mouth visemes read clearly!
    let p1_look_tgt = [46.28f32, 1.60, (NORTH_SIDEWALK_Z + 0.42) as f32];
    let p2_look_tgt = [45.72f32, 1.60, (NORTH_SIDEWALK_Z + 0.42) as f32];

    // Real `eo_sim::dialogue::DialogueDirector` generating grounded multi-turn spoken lines,
    // `NpcBehaviorCue` conversational overlays (`is_speaking`, `speaking_emphasis`,
    // `listening_nod`, `conversation_partner_pos`), and real `BargeInKind::CloseSprint` cutoff!
    let mut director = DialogueDirector::new(707);
    let mut rel_graph = RelationshipGraph::new();
    rel_graph.set_edge(
        701,
        702,
        RelationshipEdge {
            affinity: 0.72,
            familiarity: 0.65,
            kind: RelationKind::Friend,
            grievance: 0.0,
            last_interaction_s: -120.0,
        },
    );
    let pers1 = Personality {
        sociability: 0.82,
        patience: 0.72,
        volatility: 0.34,
        punctuality: 0.48,
    };
    let pers2 = Personality {
        sociability: 0.86,
        patience: 0.68,
        volatility: 0.58,
        punctuality: 0.42,
    };
    let mut lip_tracker = DialogueLipSyncTracker::default();
    let mut barge_fired = false;

    let mut st_p1 = AgentRigState::default();
    let mut st_p2 = AgentRigState::default();
    let mut st_subj = AgentRigState::default();
    let mut rigs = RigBank::new();

    let legend = vec![
        ("P1 (SPEAKER A -> LISTENER)".into(), CITIZEN_PALETTE[0]),
        ("P2 (LISTENER -> SPEAKER B)".into(), CITIZEN_PALETTE[1]),
        ("SUBJ (BARGE-IN)".into(), PLAYER_ACCENT),
    ];

    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();

    // Quantitative lip-sync, conversational gesture, listener nod, and barge-in metrics
    let mut vis_peaks = [0.0f32; 15];
    let mut peak_mouth_close = 0.0f32;
    let mut peak_funnel_pucker = 0.0f32;
    let mut peak_stress_brow = 0.0f32;
    let mut p1_hand_min = Vec3::splat(f32::MAX);
    let mut p1_hand_max = Vec3::splat(f32::MIN);
    let mut p2_hand_min = Vec3::splat(f32::MAX);
    let mut p2_hand_max = Vec3::splat(f32::MIN);
    let mut p2_nod_pitch_min = f32::MAX;
    let mut p2_nod_pitch_max = f32::MIN;
    let mut barge_startle_peak = 0.0f32;
    let mut barge_eye_wide_peak = 0.0f32;

    let mut subj_x = 49.8f64;
    let subj_z = NORTH_SIDEWALK_Z + 1.18;
    let mut subj_gait = 0.0f32;

    // Step real `eo-sim::DialogueDirector` across Turn 0 (P1 speaks, P2 nods) -> Turn 1
    // (P2 replies, P1 nods) -> mid-sentence `BargeInKind::CloseSprint` on P2!
    // Capture 4 Turn-0 panels, 4 Turn-1 panels (dynamically locked to when Turn 1 starts!),
    // and 2 barge-in panels so both speakers' visemes, conversational gestures, and listener
    // nods read unmistakably across all 10 panels.
    let mut turn1_start_s: Option<f64> = None;
    let mut barge_t_s: f64 = 4.85;
    let mut turn0_captures_done = 0usize;
    let mut turn1_captures_done = 0usize;
    let mut barge_captures_done = 0usize;
    let turn0_capture_times = [0.25f64, 0.72, 1.20, 1.68];
    let mut total_sim_s = 6.2f32;

    eo_agents::npc_live_motion::set_enabled(candidate);
    for step in 0..420usize {
        let t = step as f64 * DT;
        if let Some(t1) = turn1_start_s {
            barge_t_s = t1 + 1.55;
        }
        let barge_active = t >= barge_t_s;
        let barge_dt = (t - barge_t_s).max(0.0) as f32;

        // Scripted SUBJ sprint past south curb edge triggering mid-sentence barge-in at `barge_t_s`,
        // braking cleanly to the left of P1 so neither citizen's face is occluded in panels 9–10!
        let subj_visible = t >= barge_t_s - 0.33;
        let subj_spd = if !subj_visible {
            0.0
        } else if t < barge_t_s + 0.44 {
            4.8
        } else {
            (4.8 - (t - (barge_t_s + 0.44)) * 12.5).max(0.0)
        };
        if subj_visible {
            subj_x = (subj_x - subj_spd * DT).max(44.55);
            subj_gait = (subj_gait + subj_spd as f32 * 3.1 * DT as f32) % std::f32::consts::TAU;
        }
        let subj_y = ground_fn(subj_x, subj_z) as f32;
        let subj_eye = Vec3::new(subj_x as f32, subj_y + 1.62, subj_z as f32);

        // Step real `eo-sim::DialogueDirector` with real `DialogueActorInput`s & encounter snapshot.
        let p1_speaking_prev = director.is_citizen_speaking(701, t);
        let p2_speaking_prev = director.is_citizen_speaking(702, t);
        let startle_env = if barge_active {
            (1.0 - barge_dt * 0.95).clamp(0.15, 1.0)
        } else {
            0.0
        };
        let da1 = DialogueActorInput {
            citizen_id: 701,
            pos: p1_xz,
            y: f64::from(p1_y),
            yaw: f64::from(p1_heading),
            speed: 0.0,
            cruise_speed: 1.25,
            personality: pers1,
            age_group: AgeGroup::Adult,
            occupation: Occupation::OfficeWorker,
            emotion: EmotionState {
                valence: if barge_active { -0.25 } else { 0.38 },
                arousal: if barge_active { 0.80 } else { 0.28 },
                anger: if barge_active { 0.20 } else { 0.0 },
                stress: if barge_active { 0.65 } else { 0.08 },
            },
            social_state: if barge_active {
                SocialState::BystanderLook
            } else if p1_speaking_prev || !p2_speaking_prev {
                SocialState::ChatTalk
            } else {
                SocialState::ChatListen
            },
            social_partner: 702,
            reaction: if barge_active { NpcReactionKind::WarySidestep } else { NpcReactionKind::None },
            exertion: if barge_active { 0.25 * startle_env } else { 0.04 },
            startle: 0.85 * startle_env,
            tension: if barge_active { 0.72 } else { 0.05 },
            closing_threat: if barge_active { 0.82 } else { 0.0 },
            tail_intensity: 0.0,
            outdoors: true,
            has_umbrella: false,
            is_sheltering: false,
            in_venue: false,
            waiting_at_kerb: false,
            crossing_street: false,
            has_active_dog: false,
            held_prop: HeldPropKind::None,
            current_place_kind: PlaceKind::Cafe,
            schedule_pressure: 0.15,
            strongest_player_memory: None,
            player_affinity: 0.0,
        };
        let da2 = DialogueActorInput {
            citizen_id: 702,
            pos: p2_xz,
            y: f64::from(p2_y),
            yaw: f64::from(p2_heading),
            speed: 0.0,
            cruise_speed: 1.22,
            personality: pers2,
            age_group: AgeGroup::Adult,
            occupation: Occupation::OfficeWorker,
            emotion: EmotionState {
                valence: if barge_active { -0.45 } else { 0.42 },
                arousal: if barge_active { 0.88 } else { 0.30 },
                anger: if barge_active { 0.55 } else { 0.0 },
                stress: if barge_active { 0.72 } else { 0.08 },
            },
            social_state: if barge_active {
                SocialState::ArgueTalk
            } else if p2_speaking_prev {
                SocialState::ChatTalk
            } else {
                SocialState::ChatListen
            },
            social_partner: 701,
            reaction: if barge_active { NpcReactionKind::VerbalSnap } else { NpcReactionKind::None },
            exertion: if barge_active { 0.30 * startle_env } else { 0.04 },
            startle: 0.92 * startle_env,
            tension: if barge_active { 0.82 } else { 0.05 },
            closing_threat: if barge_active { 0.88 } else { 0.0 },
            tail_intensity: 0.0,
            outdoors: true,
            has_umbrella: false,
            is_sheltering: false,
            in_venue: false,
            waiting_at_kerb: false,
            crossing_street: false,
            has_active_dog: false,
            held_prop: HeldPropKind::None,
            current_place_kind: PlaceKind::Cafe,
            schedule_pressure: 0.12,
            strongest_player_memory: None,
            player_affinity: 0.0,
        };

        if !barge_active {
            let enc = [SocialEncounterSnapshot {
                a: 701,
                b: 702,
                kind: SocialEncounterKind::FriendlyChat,
                elapsed_s: t,
                duration_s: 8.0,
                speaker_is_a: true,
                turn_remaining_s: 2.0,
                mid: [46.0, NORTH_SIDEWALK_Z + 0.04],
                mid_y: f64::from(p1_y),
            }];
            director.step(
                &[da1, da2],
                &enc,
                &[],
                &rel_graph,
                [46.0, f64::from(p1_y) + 1.5, NORTH_SIDEWALK_Z + 2.6],
                None,
                0.0,
                14.5,
                t,
                DT,
            );
        } else if !barge_fired {
            barge_fired = true;
            let _ = director.trigger_barge_in(
                &da2,
                BargeInKind::CloseSprint,
                [subj_x, f64::from(subj_y), subj_z],
                0.0,
                t,
            );
        }

        let recent_evs: Vec<DialogueEvent> = director.recent_events().cloned().collect();
        lip_tracker.ingest(&recent_evs);
        if turn1_start_s.is_none() && lip_tracker.max_turn_index >= 1 {
            turn1_start_s = Some(t);
            barge_t_s = t + 1.55;
        }

        let ov1 = director.cue_overlay_for(701, t);
        let ov2 = director.cue_overlay_for(702, t);
        let sv1 = lip_tracker.sample(701, t);
        let sv2 = lip_tracker.sample(702, t);

        // Build per-citizen NpcRichState populated with the real `NpcBehaviorCue` fields!
        let mut r1 = NpcRichState::default();
        r1.citizen_id = 701;
        r1.walker_id = RESIDENT_WALKER_ID_BASE + 701;
        let mut r2 = NpcRichState::default();
        r2.citizen_id = 702;
        r2.walker_id = RESIDENT_WALKER_ID_BASE + 702;

        let (conv1, conv2) = if !barge_active {
            let p1_talking = ov1.is_speaking || sv1.is_some_and(|s| s.is_speaking);
            let p2_talking = ov2.is_speaking || sv2.is_some_and(|s| s.is_speaking);

            r1.social_state = if p1_talking { SocialState::ChatTalk } else { SocialState::ChatListen };
            r1.valence = 0.36;
            r1.expression.speaking = if p1_talking {
                sv1.map_or(0.55 + 0.45 * ov1.speaking_emphasis, |s| s.vocal_energy.max(0.55))
            } else {
                0.0
            };
            r1.expression.smile = 0.28;
            r1.look_at = p1_look_tgt;
            r1.look_at_weight = 0.78;

            r2.social_state = if p2_talking { SocialState::ChatTalk } else { SocialState::ChatListen };
            r2.valence = 0.40;
            r2.expression.speaking = if p2_talking {
                sv2.map_or(0.55 + 0.45 * ov2.speaking_emphasis, |s| s.vocal_energy.max(0.55))
            } else {
                0.0
            };
            r2.expression.smile = 0.30;
            r2.look_at = p2_look_tgt;
            r2.look_at_weight = 0.78;

            if candidate {
                r1.behavior.is_speaking = ov1.is_speaking;
                r1.behavior.speaking_emphasis = ov1.speaking_emphasis;
                r1.behavior.listening_nod = ov1.listening_nod;
                r1.behavior.conversation_partner_pos = ov1.conversation_partner_pos;
                r1.behavior.rain_wetness = 0.0;
                r1.behavior.sweat_exertion = 0.04;

                r2.behavior.is_speaking = ov2.is_speaking;
                r2.behavior.speaking_emphasis = ov2.speaking_emphasis;
                r2.behavior.listening_nod = ov2.listening_nod;
                r2.behavior.conversation_partner_pos = ov2.conversation_partner_pos;
                r2.behavior.rain_wetness = 0.0;
                r2.behavior.sweat_exertion = 0.04;
            }

            (
                ConversationStepInput {
                    speech_viseme: sv1.or_else(|| Some(SpeechVisemeInput::default())),
                    listening_engagement: if !p1_talking { 0.90 } else { 0.0 },
                    listening_nod: ov1.listening_nod,
                    conversation_partner_world: ov1
                        .conversation_partner_pos
                        .iter()
                        .all(|v| v.is_finite())
                        .then(|| {
                            Vec3::new(
                                ov1.conversation_partner_pos[0] as f32,
                                ov1.conversation_partner_pos[1] as f32,
                                ov1.conversation_partner_pos[2] as f32,
                            )
                        }),
                    in_conversation: true,
                },
                ConversationStepInput {
                    speech_viseme: sv2.or_else(|| Some(SpeechVisemeInput::default())),
                    listening_engagement: if !p2_talking { 0.92 } else { 0.0 },
                    listening_nod: ov2.listening_nod,
                    conversation_partner_world: ov2
                        .conversation_partner_pos
                        .iter()
                        .all(|v| v.is_finite())
                        .then(|| {
                            Vec3::new(
                                ov2.conversation_partner_pos[0] as f32,
                                ov2.conversation_partner_pos[1] as f32,
                                ov2.conversation_partner_pos[2] as f32,
                            )
                        }),
                    in_conversation: true,
                },
            )
        } else {
            // Mid-sentence barge-in interruption! Both citizens break gaze & startle toward SUBJ.
            r1.social_state = SocialState::BystanderLook;
            r1.valence = -0.25;
            r1.arousal = 0.80;
            r1.stress = 0.65;
            r1.expression.surprise = (0.88 * startle_env).clamp(0.20, 0.95);
            if candidate {
                r1.behavior.reaction = NpcReactionKind::WarySidestep;
                r1.behavior.startle = 0.85 * startle_env;
                r1.behavior.tension = 0.72;
                r1.behavior.alert_target = [subj_x as f32, 1.62, subj_z as f32];
                r1.behavior.alert_weight = 1.0;
                r1.behavior.sweat_exertion = (0.24 * startle_env).clamp(0.0, 1.0);
            }
            r1.look_at = [subj_x as f32, 1.62, subj_z as f32];
            r1.look_at_weight = 1.0;

            r2.social_state = SocialState::ArgueTalk;
            r2.valence = -0.45;
            r2.anger = 0.55;
            r2.arousal = 0.88;
            r2.stress = 0.72;
            r2.expression.surprise = (0.92 * startle_env).clamp(0.25, 0.95);
            r2.expression.speaking = sv2.filter(|s| s.is_speaking).map_or(
                if ov2.is_speaking { 0.65 } else { 0.0 },
                |s| s.vocal_energy.max(0.65),
            );
            if candidate {
                r2.behavior.reaction = NpcReactionKind::VerbalSnap;
                r2.behavior.startle = 0.92 * startle_env;
                r2.behavior.tension = 0.82;
                r2.behavior.alert_target = [subj_x as f32, 1.62, subj_z as f32];
                r2.behavior.alert_weight = 1.0;
                r2.behavior.is_speaking = ov2.is_speaking;
                r2.behavior.speaking_emphasis = ov2.speaking_emphasis;
                r2.behavior.conversation_partner_pos = ov2.conversation_partner_pos;
                r2.behavior.sweat_exertion = (0.30 * startle_env).clamp(0.0, 1.0);
            }
            r2.look_at = [subj_x as f32, 1.62, subj_z as f32];
            r2.look_at_weight = 1.0;

            (
                ConversationStepInput {
                    speech_viseme: Some(SpeechVisemeInput {
                        emotion_surprise: 0.85 * startle_env,
                        ..Default::default()
                    }),
                    listening_engagement: 0.0,
                    listening_nod: 0.0,
                    conversation_partner_world: Some(subj_eye),
                    in_conversation: false,
                },
                ConversationStepInput {
                    speech_viseme: sv2.or_else(|| {
                        Some(SpeechVisemeInput {
                            emotion_surprise: 0.92 * startle_env,
                            emotion_anger: 0.35,
                            ..Default::default()
                        })
                    }),
                    listening_engagement: 0.0,
                    listening_nod: 0.0,
                    conversation_partner_world: Some(subj_eye),
                    in_conversation: false,
                },
            )
        };

        let a1 = AgentInstance {
            pos: [p1_xz[0] as f32, 0.0, p1_xz[1] as f32],
            heading: p1_heading,
            speed: 0.0,
            anim: 0.0,
            kind: eo_sim::output::KIND_WALKER_BASE,
            flags: 0,
            id: r1.walker_id,
        };
        let a2 = AgentInstance {
            pos: [p2_xz[0] as f32, 0.0, p2_xz[1] as f32],
            heading: p2_heading,
            speed: 0.0,
            anim: 0.0,
            kind: eo_sim::output::KIND_WALKER_BASE,
            flags: 0,
            id: r2.walker_id,
        };

        let (pose1, fac1, tf1, hf1, ef1, tel1) = if candidate {
            crate::rig::step_pose_live_motion_with_conv(&mut st_p1, &bind, &a1, Some(&r1), [0.0, 0.0], t, DT as f32, Some(conv1), &ground_fn)
        } else {
            crate::rig::step_pose_baseline(&mut st_p1, &bind, &a1, Some(&r1), [0.0, 0.0], t, DT as f32, &ground_fn)
        };
        let (pose2, fac2, tf2, hf2, ef2, tel2) = if candidate {
            crate::rig::step_pose_live_motion_with_conv(&mut st_p2, &bind, &a2, Some(&r2), [0.0, 0.0], t, DT as f32, Some(conv2), &ground_fn)
        } else {
            crate::rig::step_pose_baseline(&mut st_p2, &bind, &a2, Some(&r2), [0.0, 0.0], t, DT as f32, &ground_fn)
        };

        if step > 2 {
            rigs.record_biomech(&tel1);
            rigs.record_biomech(&tel2);
        }

        // Accumulate quantitative lip-sync, gesture, listener nod, and barge-in telemetry.
        for fac in [&fac1, &fac2] {
            for k in 0..15 {
                vis_peaks[k] = vis_peaks[k].max(fac.weights[k]);
            }
            peak_mouth_close = peak_mouth_close.max(fac.weights[AK_MOUTH_CLOSE]);
            peak_funnel_pucker = peak_funnel_pucker.max(fac.weights[AK_MOUTH_FUNNEL].max(fac.weights[AK_MOUTH_PUCKER]));
            if !barge_active {
                peak_stress_brow = peak_stress_brow.max(
                    fac.weights[AK_BROW_INNER_UP]
                        .max(fac.weights[AK_BROW_OUTER_UP_L])
                        .max(fac.weights[AK_BROW_OUTER_UP_R]),
                );
            }
        }
        if !barge_active && t >= 0.25 {
            if r1.social_state == SocialState::ChatTalk {
                p1_hand_min = p1_hand_min.min(pose1.pos[J_R_HAND]);
                p1_hand_max = p1_hand_max.max(pose1.pos[J_R_HAND]);
                let hf_loc = pose2.dq[J_HEAD] * Vec3::Z;
                let pitch_deg = hf_loc.y.atan2(hf_loc.x.hypot(hf_loc.z).max(0.05)).to_degrees();
                p2_nod_pitch_min = p2_nod_pitch_min.min(pitch_deg);
                p2_nod_pitch_max = p2_nod_pitch_max.max(pitch_deg);
            }
            if r2.social_state == SocialState::ChatTalk {
                p2_hand_min = p2_hand_min.min(pose2.pos[J_R_HAND]);
                p2_hand_max = p2_hand_max.max(pose2.pos[J_R_HAND]);
            }
        }
        if barge_active {
            barge_startle_peak = barge_startle_peak.max(st_p2.live_motion.last_telemetry().startle_recoil);
            barge_eye_wide_peak = barge_eye_wide_peak.max(
                fac1.weights[AK_EYE_WIDE_L]
                    .max(fac1.weights[AK_EYE_WIDE_R])
                    .max(fac2.weights[AK_EYE_WIDE_L])
                    .max(fac2.weights[AK_EYE_WIDE_R]),
            );
        }

        let mut actors = vec![
            RenderedActor {
                tag: "P1".into(),
                citizen_id: r1.citizen_id,
                is_player: false,
                color: CITIZEN_PALETTE[0],
                world_pos: Vec3::new(p1_xz[0] as f32, p1_y, p1_xz[1] as f32),
                heading: p1_heading,
                scale: 1.0,
                pose: pose1,
                facial: fac1,
                held_prop: HeldPropKind::None,
                umbrella_open: 0.0,
                bag_swing_world: Vec3::ZERO,
                torso_fwd_world: tf1,
                head_fwd_world: hf1,
                eye_gaze_world: ef1,
                telemetry: tel1,
                reaction: r1.behavior.reaction,
                social_state: r1.social_state,
            },
            RenderedActor {
                tag: "P2".into(),
                citizen_id: r2.citizen_id,
                is_player: false,
                color: CITIZEN_PALETTE[1],
                world_pos: Vec3::new(p2_xz[0] as f32, p2_y, p2_xz[1] as f32),
                heading: p2_heading,
                scale: 1.0,
                pose: pose2,
                facial: fac2,
                held_prop: HeldPropKind::None,
                umbrella_open: 0.0,
                bag_swing_world: Vec3::ZERO,
                torso_fwd_world: tf2,
                head_fwd_world: hf2,
                eye_gaze_world: ef2,
                telemetry: tel2,
                reaction: r2.behavior.reaction,
                social_state: r2.social_state,
            },
        ];

        if subj_visible {
            let p_inst = AgentInstance {
                pos: [subj_x as f32, 0.0, subj_z as f32],
                heading: -std::f32::consts::FRAC_PI_2,
                speed: subj_spd as f32,
                anim: subj_gait,
                kind: eo_sim::output::KIND_WALKER_BASE,
                flags: 0,
                id: PLAYER_PED_ID,
            };
            let (pose_s, fac_s, tf_s, hf_s, ef_s, tel_s) = step_agent_pose_candidate(
                &mut st_subj,
                &bind,
                &p_inst,
                None,
                [0.0, 0.0],
                t,
                DT as f32,
                candidate,
                &ground_fn,
            );
            actors.push(RenderedActor {
                tag: "SUBJ".into(),
                citizen_id: PLAYER_PED_ID,
                is_player: true,
                color: PLAYER_ACCENT,
                world_pos: Vec3::new(subj_x as f32, subj_y, subj_z as f32),
                heading: -std::f32::consts::FRAC_PI_2,
                scale: 1.02,
                pose: pose_s,
                facial: fac_s,
                held_prop: HeldPropKind::None,
                umbrella_open: 0.0,
                bag_swing_world: Vec3::ZERO,
                torso_fwd_world: tf_s,
                head_fwd_world: hf_s,
                eye_gaze_world: ef_s,
                telemetry: tel_s,
                reaction: NpcReactionKind::None,
                social_state: SocialState::None,
            });
        }

        let should_capture = if turn0_captures_done < 4
            && t >= turn0_capture_times[turn0_captures_done]
        {
            turn0_captures_done += 1;
            true
        } else if let Some(t1) = turn1_start_s {
            let t1_offsets = [0.22f64, 0.58, 0.96, 1.32];
            if turn1_captures_done < 4 && t >= t1 + t1_offsets[turn1_captures_done] {
                turn1_captures_done += 1;
                true
            } else if barge_captures_done < 2 && t >= barge_t_s + if barge_captures_done == 0 { 0.26 } else { 0.72 } {
                barge_captures_done += 1;
                true
            } else {
                false
            }
        } else {
            false
        };

        if should_capture && frames.len() < 10 {
            for a in &actors {
                if !a.is_player {
                    *reaction_counts
                        .entry(reaction_label(a.reaction, a.social_state).to_string())
                        .or_default() += 1;
                }
            }
            let (cam_eye, cam_tgt, fov) = if !barge_active {
                // Close-up conversational two-shot framing BOTH faces, mouths, eyes, brows,
                // and gesturing hands with comfortable left/right margins (`half_w = 0.68 m` vs actors at `+-0.39 m`)!
                (
                    Vec3::new(46.00, p1_y + 1.44, (NORTH_SIDEWALK_Z as f32) + 2.65),
                    Vec3::new(46.00, p1_y + 1.32, (NORTH_SIDEWALK_Z as f32) + 0.04),
                    37.0,
                )
            } else {
                // Smooth slight widen during barge-in so SUBJ + both startled faces & defensive arms read clearly!
                (
                    Vec3::new(45.75, p1_y + 1.54, (NORTH_SIDEWALK_Z as f32) + 3.65),
                    Vec3::new(45.70, p1_y + 1.24, (NORTH_SIDEWALK_Z as f32) + 0.30),
                    42.0,
                )
            };
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: cam_eye,
                camera_target: cam_tgt,
                fov_y_deg: fov,
                rain_intensity: 0.0,
                actors,
                cars: Vec::new(),
            });
            total_sim_s = t as f32;
        }
        if frames.len() >= 10 && t >= barge_t_s + 0.85 {
            total_sim_s = t as f32;
            break;
        }
    }
    eo_agents::npc_live_motion::set_enabled(false);

    let key_visemes = [VI_SIL, VI_PP, VI_FF, VI_AA, VI_E, VI_I, VI_O, VI_U];
    let distinct_visemes = key_visemes.iter().filter(|&&k| vis_peaks[k] > 0.25).count();
    let hand_span_p1 = if p1_hand_max.x >= p1_hand_min.x {
        (p1_hand_max - p1_hand_min).length()
    } else {
        0.0
    };
    let hand_span_p2 = if p2_hand_max.x >= p2_hand_min.x {
        (p2_hand_max - p2_hand_min).length()
    } else {
        0.0
    };
    let hand_span = hand_span_p1.max(hand_span_p2);
    let nod_span = if p2_nod_pitch_max >= p2_nod_pitch_min {
        (p2_nod_pitch_max - p2_nod_pitch_min).max(0.0)
    } else {
        0.0
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("active_viseme_classes_observed".into(), distinct_visemes as f32);
    metrics.insert("peak_vi_pp_closure".into(), vis_peaks[VI_PP]);
    metrics.insert("peak_vi_aa_open".into(), vis_peaks[VI_AA]);
    metrics.insert("peak_vi_o_round".into(), vis_peaks[VI_O]);
    metrics.insert("peak_vi_ff_labiodental".into(), vis_peaks[VI_FF]);
    metrics.insert("peak_mouth_close_arkit".into(), peak_mouth_close);
    metrics.insert("peak_mouth_funnel_pucker".into(), peak_funnel_pucker);
    metrics.insert("peak_stress_brow_lift".into(), peak_stress_brow);
    metrics.insert("speaker_hand_gesture_span_m".into(), hand_span);
    metrics.insert("speaker_b_hand_gesture_span_m".into(), hand_span_p2);
    metrics.insert("listener_head_nod_span_deg".into(), nod_span);
    metrics.insert("barge_in_interruption_startle".into(), barge_startle_peak);
    metrics.insert("barge_in_eye_wide_peak".into(), barge_eye_wide_peak);
    metrics.insert("dialogue_events_emitted".into(), lip_tracker.events_seen as f32);
    metrics.insert("dialogue_barge_in_interrupts".into(), lip_tracker.barge_in_interrupts as f32);
    metrics.insert("dialogue_max_turn_index".into(), lip_tracker.max_turn_index as f32);

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 7,
            title: scenario_short_name(7).into(),
            duration_s: total_sim_s,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

fn compute_entropy(counts: &BTreeMap<String, usize>) -> (usize, f32, f32) {
    let total: usize = counts.values().sum();
    if total == 0 {
        return (0, 0.0, 0.0);
    }
    let mut h = 0.0f32;
    let mut max_c = 0usize;
    let mut distinct = 0usize;
    for &c in counts.values() {
        if c > 0 {
            distinct += 1;
            max_c = max_c.max(c);
            let p = c as f32 / total as f32;
            h -= p * p.log2();
        }
    }
    (distinct, h, max_c as f32 * 100.0 / total as f32)
}
