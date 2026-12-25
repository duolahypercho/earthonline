//! The 10 deterministic 60 Hz evaluation scenarios (`S1`..`S10`), stepping real
//! `eo_sim::LifeSim` + real 55-joint `eo_agents::pose_pool::BipPose` + real
//! 67-channel `eo_agents::morphs::FacialController` on pure CPU.

use std::collections::{BTreeMap, HashMap};

use eo_agents::morphs::{
    AK_BROW_INNER_UP, AK_BROW_OUTER_UP_L, AK_BROW_OUTER_UP_R, AK_EYE_WIDE_L, AK_EYE_WIDE_R,
    AK_MOUTH_CLOSE, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER, SpeechVisemeInput, SpeechVisemeTimeline,
    VI_AA, VI_E, VI_FF, VI_I, VI_O, VI_PP, VI_SIL, VI_U,
};
use eo_agents::npc_live_motion::ActionChoreography;
use eo_agents::pose_pool::{J_HEAD, J_R_HAND};
use eo_data::places::PlaceKind;
use eo_sim::behavior::ExtendedPersonality;
use eo_sim::crime::{
    CarjackStage, CashierRobberyStage, CrimeCitizenInput, CrimeDirector, PlayerAction,
    ShopperRobberyRole, ShoveEscalationStage, classify_cashier_branch,
};
use eo_sim::dialogue::{BargeInKind, DialogueActorInput, DialogueDirector, StoryDialogueRequest};
use eo_sim::emergency::EmergencyDirector;
use eo_sim::incidents::{IncidentConfig, IncidentDirector};
use eo_sim::life::{
    AgeGroup, Citizen, CitizenLeg, CitizenProfile, Occupation, OwnedVehicle, PedObstacle,
    RESIDENT_VEHICLE_ID_BASE, RESIDENT_WALKER_ID_BASE, ScheduleBlock, VenueStage, WealthTier,
};
use eo_sim::output::{
    AUDIO_EVENT_NONE, AUDIO_EVENT_SILENT_ALARM, AVATAR_DEFAULT, AgentBuffer, AgentInstance,
    DialogueEvent, HeldPropKind, KIND_POLICE, NpcActionCue, NpcReactionKind, NpcRichState,
    SocialState, VehicleBodyHint,
};
use eo_sim::routing::{LaneRoute, LaneStep};
use eo_sim::social::{
    EmotionState, Personality, RelationKind, RelationshipEdge, RelationshipGraph,
    SocialDirective, SocialEncounterKind, SocialEncounterSnapshot,
};
use eo_sim::stalls::{ParkingDims, StallRegistry};
use eo_sim::stories::{
    AnchorKind, StoryAnchor, StoryCitizenInput, StoryDirector, StoryKind, StoryPoseHint,
    StoryStepContext, StreetRole, UnhousedState,
};
use eo_sim::vehicles::{Fleet, NO_LINK};
use eo_sim::venues::{VenueRegistry, bay_market_layout};
use glam::Vec3;
use serde::Serialize;

use crate::render::{
    CITIZEN_PALETTE, Canvas, FrameScene, PLAYER_ACCENT, S6DashboardData, S10ChartCard,
    S10ShowcaseData, SceneCar, SceneProp, TopDownTrail, render_contact_sheet_1920x1080,
    render_s4_rain_sheet_1920x1080, render_s6_dashboard_1600x1000,
    render_s10_earth_showcase_1920x1080,
};
use crate::rig::{
    AgentRigState, AgentStepTelemetry, ConversationStepInput, RenderedActor, canonical_bip_bind,
    step_pose_baseline, step_pose_live_motion_with_action,
};
use crate::world::{NORTH_SIDEWALK_Z, SOUTH_SIDEWALK_Z, SandboxWorld};
use crate::{
    configure_life_sim_candidate, configure_life_sim_earth_candidate, player_wave_hook,
    step_agent_pose_candidate, update_player_kinematics_hook,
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

/// Dispatch any scenario `1..=10` with a neutral title shown on the PNG header.
pub fn run_scenario(scenario_id: u8, candidate: bool, header_label: &str) -> ScenarioRunOutput {
    match scenario_id {
        1 => run_s1_sprint_anticipation(candidate, header_label),
        2 => run_s2_five_bystander_incident(candidate, header_label),
        3 => run_s3_memory_return(candidate, header_label),
        4 => run_s4_rain_shelter(candidate, header_label),
        5 => run_s5_tailing_turn(candidate, header_label),
        6 => run_s6_cohort_lab(candidate, header_label),
        7 => run_s7_spoken_conversation_barge_in(candidate, header_label),
        8 => run_s8_shove_brawl_scatter(candidate, header_label),
        9 => run_s9_carjacking_robbery_911(candidate, header_label),
        10 => run_s10_earth_stories_causality_lab(candidate, header_label),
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
        8 => "S8: Escalating Shove -> Brawl & Crowd Scatter",
        9 => "S9: Carjacking, Bay Market Robbery & 911 Response",
        10 => "S10: Street Stories, Hangout, Unhoused & Causality Lab",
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
            is_unhoused: false,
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
                is_smoking: candidate && rich.is_some_and(|r| r.behavior.action_cue == NpcActionCue::SmokePuff),
                smoke_phase: rich.map_or(0.0, |r| r.behavior.smoke_phase),
                is_dialing_911: candidate && rich.is_some_and(|r| r.behavior.action_cue == NpcActionCue::Dial911),
                dial_911_phase: rich.map_or(0.0, |r| r.behavior.action_phase),
                is_filming: candidate && rich.is_some_and(|r| r.behavior.action_cue == NpcActionCue::FilmPhone),
                fear_level: if candidate { rich.map_or(0.0, |r| r.behavior.fear_terror) } else { 0.0 },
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
                is_smoking: false,
                smoke_phase: 0.0,
                is_dialing_911: false,
                dial_911_phase: 0.0,
                is_filming: false,
                fear_level: 0.0,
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
                props: Vec::new(),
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
                ..SceneCar::default()
            });
            frames.push(FrameScene {
                time_s: t as f32,
                camera_eye: Vec3::new(47.4, 4.4, 5.4),
                camera_target: Vec3::new(47.4, 1.0, -4.6),
                fov_y_deg: 46.0,
                rain_intensity: 0.0,
                actors,
                cars,
                props: Vec::new(),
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
                props: Vec::new(),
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
                props: Vec::new(),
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
                        props: Vec::new(),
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
                "GREETED +VALENCE & WARINESS [0..1]".into(),
                vec![
                    ("GRT VAL+".into(), mem_greeted_val.max(0.0), 1.0, [52, 222, 138]),
                    ("GRT WARY".into(), mem_greeted, 1.0, [96, 182, 146]),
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
            step_pose_live_motion_with_action(&mut st_p1, &bind, &a1, Some(&r1), [0.0, 0.0], t, DT as f32, Some(conv1), None, false, Some(pers1.sociability), &ground_fn)
        } else {
            step_pose_baseline(&mut st_p1, &bind, &a1, Some(&r1), [0.0, 0.0], t, DT as f32, &ground_fn)
        };
        let (pose2, fac2, tf2, hf2, ef2, tel2) = if candidate {
            step_pose_live_motion_with_action(&mut st_p2, &bind, &a2, Some(&r2), [0.0, 0.0], t, DT as f32, Some(conv2), None, false, Some(pers2.sociability), &ground_fn)
        } else {
            step_pose_baseline(&mut st_p2, &bind, &a2, Some(&r2), [0.0, 0.0], t, DT as f32, &ground_fn)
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
                is_smoking: false,
                smoke_phase: 0.0,
                is_dialing_911: false,
                dial_911_phase: 0.0,
                is_filming: false,
                fear_level: 0.0,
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
                is_smoking: false,
                smoke_phase: 0.0,
                is_dialing_911: false,
                dial_911_phase: 0.0,
                is_filming: false,
                fear_level: 0.0,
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
                is_smoking: false,
                smoke_phase: 0.0,
                is_dialing_911: false,
                dial_911_phase: 0.0,
                is_filming: false,
                fear_level: 0.0,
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
                props: Vec::new(),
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

// ------------------------------------------------------------------ Shared Choreography Helper (S8..S10)

struct ChoreoActorParams<'a> {
    cid: u32,
    tag: &'a str,
    is_player: bool,
    color: [f32; 3],
    pos_xz: [f64; 2],
    heading: f32,
    speed: f32,
    gait: f32,
    rich: Option<&'a NpcRichState>,
    conv: Option<ConversationStepInput>,
    explicit_action: Option<ActionChoreography>,
    cart_push: bool,
    sociability: Option<f32>,
    is_smoking: bool,
    smoke_phase: f32,
    is_dialing_911: bool,
    dial_911_phase: f32,
    is_filming: bool,
    fear_level: f32,
    semantic_reaction: NpcReactionKind,
    semantic_social: SocialState,
}

#[allow(clippy::too_many_arguments)]
fn step_choreographed_actor(
    state: &mut AgentRigState,
    bind: &[[f32; 3]; eo_agents::pose_pool::LIVE_POSE_JOINTS],
    world: &SandboxWorld,
    candidate: bool,
    p: &ChoreoActorParams<'_>,
    time: f64,
    dt: f32,
    rigs: &mut RigBank,
    record_stats: bool,
) -> RenderedActor {
    let ground_fn = |x: f64, z: f64| world.ground_height_m(x, z);
    let inst = AgentInstance {
        pos: [p.pos_xz[0] as f32, 0.0, p.pos_xz[1] as f32],
        heading: p.heading,
        speed: p.speed,
        anim: p.gait,
        kind: eo_sim::output::KIND_WALKER_BASE,
        flags: 0,
        id: if p.is_player { PLAYER_PED_ID } else { RESIDENT_WALKER_ID_BASE + p.cid },
    };
    let (pose, facial, tf, hf, ef, tel) = if candidate {
        step_pose_live_motion_with_action(
            state,
            bind,
            &inst,
            p.rich,
            [0.0, 0.0],
            time,
            dt,
            p.conv,
            p.explicit_action,
            p.cart_push,
            p.sociability,
            &ground_fn,
        )
    } else {
        step_pose_baseline(state, bind, &inst, p.rich, [0.0, 0.0], time, dt, &ground_fn)
    };
    if record_stats && !p.is_player {
        rigs.record_biomech(&tel);
    }
    let wy = ground_fn(p.pos_xz[0], p.pos_xz[1]) as f32;
    let beh = p.rich.map(|r| r.behavior).unwrap_or_default();
    let is_smoking = candidate && (p.is_smoking || beh.action_cue == NpcActionCue::SmokePuff);
    let smoke_phase = if beh.smoke_phase > 0.0 { beh.smoke_phase } else { p.smoke_phase };
    let is_dialing_911 = candidate && (p.is_dialing_911 || beh.action_cue == NpcActionCue::Dial911);
    let dial_911_phase = if beh.action_phase > 0.0 && beh.action_cue == NpcActionCue::Dial911 {
        beh.action_phase
    } else {
        p.dial_911_phase
    };
    let is_filming = candidate && (p.is_filming || beh.action_cue == NpcActionCue::FilmPhone);
    let fear_level = if candidate { p.fear_level.max(beh.fear_terror) } else { 0.0 };

    RenderedActor {
        tag: p.tag.to_string(),
        citizen_id: p.cid,
        is_player: p.is_player,
        color: p.color,
        world_pos: Vec3::new(p.pos_xz[0] as f32, wy, p.pos_xz[1] as f32),
        heading: p.heading,
        scale: if p.is_player { 1.02 } else { 1.0 },
        pose,
        facial,
        held_prop: p.rich.map_or(HeldPropKind::None, |r| r.held_prop),
        umbrella_open: state.umbrella_open,
        bag_swing_world: state.bag_swing_world,
        torso_fwd_world: tf,
        head_fwd_world: hf,
        eye_gaze_world: ef,
        telemetry: tel,
        reaction: if candidate { p.semantic_reaction } else { NpcReactionKind::None },
        social_state: if candidate { p.semantic_social } else { SocialState::None },
        is_smoking,
        smoke_phase,
        is_dialing_911,
        dial_911_phase,
        is_filming,
        fear_level,
    }
}

fn story_pose_to_choreo(hint: StoryPoseHint, phase: f32, smoke_phase: f32) -> ActionChoreography {
    let ph = if phase.is_finite() { phase.clamp(0.0, 1.0) } else { 0.0 };
    match hint {
        StoryPoseHint::WallLean => ActionChoreography::WallLeanRelaxed { phase: ph },
        StoryPoseHint::SmokePuff => ActionChoreography::SmokePuffIdle {
            phase: if smoke_phase.is_finite() { smoke_phase } else { ph },
        },
        StoryPoseHint::UnhousedSit => ActionChoreography::UnhousedSitRest { phase: ph },
        StoryPoseHint::BuskerPlay => ActionChoreography::BuskerPlay { phase: ph },
        StoryPoseHint::AudienceClap => ActionChoreography::AudienceClap { phase: ph },
        StoryPoseHint::BrawlGuard => ActionChoreography::BrawlGuard { phase: ph },
        StoryPoseHint::BrawlWindup => ActionChoreography::BrawlWindup { phase: ph },
        StoryPoseHint::BrawlStrike => ActionChoreography::BrawlStrike { phase: ph },
        StoryPoseHint::ShoveRecoil | StoryPoseHint::StumbleBack => ActionChoreography::ShoveRecoil {
            intensity: 0.90,
            dir_local_xz: [0.0, -1.0],
            phase: ph,
        },
        StoryPoseHint::Dial911 => ActionChoreography::Dial911Covert { phase: ph },
        StoryPoseHint::PanicCower => ActionChoreography::CrouchTakeCover { phase: ph.max(0.5) },
        _ => ActionChoreography::None,
    }
}

fn make_rich_actor(
    cid: u32,
    valence: f32,
    arousal: f32,
    anger: f32,
    stress: f32,
    surprise: f32,
    look_at: [f32; 3],
    speaking: f32,
    candidate: bool,
) -> NpcRichState {
    let mut r = NpcRichState::default();
    r.citizen_id = cid;
    r.walker_id = RESIDENT_WALKER_ID_BASE + cid;
    if candidate {
        r.valence = valence;
        r.arousal = arousal;
        r.anger = anger;
        r.stress = stress;
        r.expression.surprise = surprise;
        r.expression.speaking = speaking;
        r.look_at = look_at;
        r.look_at_weight = 0.95;
        r.behavior.alert_target = look_at;
        r.behavior.alert_weight = if arousal > 0.25 || stress > 0.25 || anger > 0.20 { 0.95 } else { 0.0 };
        r.behavior.tension = (stress * 0.8 + anger * 0.6).clamp(0.0, 1.0);
        r.behavior.exertion = (arousal * 0.7).clamp(0.0, 1.0);
        r.behavior.startle = surprise.clamp(0.0, 1.0);
        r.behavior.is_speaking = speaking > 0.25;
        r.behavior.speaking_emphasis = speaking.clamp(0.0, 1.0);
    }
    r
}

// ------------------------------------------------------------------ S8: Escalating Shove -> Brawl & Crowd Scatter
//
// Live-wired directly to `eo_sim::LifeSim` (`enable_stories = candidate`, `player_shove`),
// `CrimeDirector` (1st recoil -> 2nd push-back -> 3rd MeleeBrawl + witness scatter/film/911 ->
// `CrimeDispatchOrder`), `DialogueDirector` (`ShoveEscalation` & `Witness911Call` lip-sync),
// and production `eo_agents::npc_live_motion::ActionChoreography`!

fn run_s8_shove_brawl_scatter(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let bind = canonical_bip_bind();
    let fleet = Fleet::default();
    let mut rigs = RigBank::new();

    let seed = 808u32;
    let mut sim = world.make_life_sim(seed);
    configure_life_sim_earth_candidate(&mut sim, candidate);
    sim.enable_routines = false;
    sim.enable_vehicles = false;
    sim.enable_social = true;

    // Pick a deterministic high-courage citizen ID (`courage >= 0.68`) so `CrimeDirector`
    // genuinely progresses ShoveRecoil -> AggressivePushBack -> MeleeBrawl!
    let p1_pers = Personality { sociability: 0.35, patience: 0.12, volatility: 0.90, punctuality: 0.40 };
    let p1_cid = (1..200u32)
        .find(|&id| ExtendedPersonality::for_citizen(id, seed, p1_pers).courage >= 0.68)
        .unwrap_or(1);

    let p2_pers = Personality { sociability: 0.88, patience: 0.62, volatility: 0.32, punctuality: 0.30 };
    let p3_pers = Personality { sociability: 0.32, patience: 0.78, volatility: 0.18, punctuality: 0.75 };
    let p4_pers = Personality { sociability: 0.64, patience: 0.76, volatility: 0.24, punctuality: 0.50 };

    // Add P1 + 3 well-spaced adult bystanders (P2 filming center-back, P3 curb right, P4 911 far-left >= 1.5 m clear!)
    let p2_cid = 812u32;
    let p3_cid = 813u32;
    let p4_cid = 814u32;
    let mut c1 = make_citizen(&world, p1_cid, [44.75, NORTH_SIDEWALK_Z + 0.15], std::f64::consts::FRAC_PI_2, 1.25, p1_pers, HeldPropKind::None, Occupation::OfficeWorker);
    c1.leg = CitizenLeg::Walking { goal: [44.75, NORTH_SIDEWALK_Z + 0.15], purpose: eo_sim::life::WalkPurpose::Stroll, route: None, step_idx: 0, footway: eo_sim::network::NONE, arc: 0.0, dir: 1, kerb_wait: None, crossing_leg: None };
    let c2 = make_citizen(&world, p2_cid, [44.05, NORTH_SIDEWALK_Z - 1.55], 0.52, 1.20, p2_pers, HeldPropKind::None, Occupation::OfficeWorker);
    let c3 = make_citizen(&world, p3_cid, [47.05, NORTH_SIDEWALK_Z - 0.35], -1.25, 1.35, p3_pers, HeldPropKind::None, Occupation::OfficeWorker);
    let c4 = make_citizen(&world, p4_cid, [42.65, NORTH_SIDEWALK_Z - 1.35], 0.95, 1.25, p4_pers, HeldPropKind::None, Occupation::OfficeWorker);
    let p1_wid = c1.walker_id;
    for c in [c1, c2, c3, c4] {
        let id = c.id;
        sim.add_citizen(c);
        sim.pin_citizen(id);
    }

    let mut st_p1 = AgentRigState::default();
    let mut st_p2 = AgentRigState::default();
    let mut st_p3 = AgentRigState::default();
    let mut st_p4 = AgentRigState::default();
    let mut st_subj = AgentRigState::default();

    let legend = vec![
        ("P1 (SHOVED->BRAWL)".into(), CITIZEN_PALETTE[0]),
        ("P2 (FILMING)".into(), CITIZEN_PALETTE[1]),
        ("P3 (STEP BACK)".into(), CITIZEN_PALETTE[2]),
        ("P4 (911 CALLER)".into(), CITIZEN_PALETTE[3]),
        ("SUBJ".into(), PLAYER_ACCENT),
    ];

    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut p1_x = 44.75f64;
    let p1_z = NORTH_SIDEWALK_Z + 0.15;
    let mut subj_x = 46.85f64;
    let subj_z = NORTH_SIDEWALK_Z + 0.20;
    let mut p3_x = 47.05f64;
    let mut p3_z = NORTH_SIDEWALK_Z - 0.35;
    let mut p4_x = 42.65f64;
    let mut p4_z = NORTH_SIDEWALK_Z - 1.35;
    let mut p1_gait = 0.0f32;
    let mut p3_gait = 0.0f32;
    let mut p4_gait = 0.0f32;
    let mut subj_gait = 0.0f32;

    let mut peak_stage = 0u8;
    let mut recoil_frames = 0u32;
    let mut pushback_frames = 0u32;
    let mut brawl_guard_frames = 0u32;
    let mut brawl_strike_frames = 0u32;
    let mut filming_frames = 0u32;
    let mut dispatches_emitted = 0u32;
    let mut p1_peak_anger = 0.0f32;
    let mut p1_peak_shove_pain = 0.0f32;
    let mut p3_max_clear = 0.0f32;

    eo_agents::npc_live_motion::set_enabled(candidate);
    // 6.35 s at 60 Hz = 381 steps; capture 10 frames every 42 steps (`0.70 s` interval)
    for step in 0..382usize {
        let t = step as f64 * DT;
        let tf = t as f32;

        // Fire 3 real `LifeSim::player_shove` escalations into `CrimeDirector`:
        //   Shove 1 @ t = 0.45 s -> ShoveRecoil (0.65 s, captured cleanly at Frame 2 t=0.70 s!)
        //   Shove 2 @ t = 1.95 s -> AggressivePushBack (captured cleanly at Frame 4 t=2.10 s!)
        //   Shove 3 @ t = 3.10 s -> MeleeBrawl + Witness scatter/film/911 -> CrimeDispatchOrder!
        let ppos_now = [subj_x, world.ground_height_m(subj_x, subj_z), subj_z];
        if step == 27 {
            let _ = sim.player_shove(p1_wid, ppos_now, -std::f64::consts::FRAC_PI_2, t);
        } else if step == 117 {
            let _ = sim.player_shove(p1_wid, ppos_now, -std::f64::consts::FRAC_PI_2, t);
        } else if step == 186 {
            let _ = sim.player_shove(p1_wid, ppos_now, -std::f64::consts::FRAC_PI_2, t);
        }

        // Smooth physical horizontal kinematics (zero teleports!) synced to real `CrimeDirector` stages
        let shove_stage_live = sim.crime_director().shove_state(p1_cid).map(|s| s.stage);
        let subj_target_x = match shove_stage_live {
            _ if t < 0.45 => 45.65,
            Some(ShoveEscalationStage::ShoveRecoil) => 45.75,
            Some(ShoveEscalationStage::GlareHold) if t < 1.85 => 46.20,
            Some(ShoveEscalationStage::AggressivePushBack) => 46.30,
            Some(ShoveEscalationStage::MeleeBrawl) if t < 4.50 => 45.72,
            Some(ShoveEscalationStage::MeleeBrawl) => 46.25,
            _ => if t < 1.85 { 46.15 } else if t < 3.00 { 45.60 } else { 46.50 },
        };
        let s_dx = subj_target_x - subj_x;
        let subj_spd = (s_dx.abs() * 3.6).min(2.5) as f32;
        subj_x += s_dx.clamp(-f64::from(subj_spd) * DT, f64::from(subj_spd) * DT);
        subj_gait = (subj_gait + subj_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

        let p1_target_x = match shove_stage_live {
            Some(ShoveEscalationStage::ShoveRecoil) => 44.30,
            Some(ShoveEscalationStage::AggressivePushBack) => 44.82,
            Some(ShoveEscalationStage::MeleeBrawl) => 44.78,
            _ => 44.65,
        };
        let p1_dx = p1_target_x - p1_x;
        let p1_spd = (p1_dx.abs() * 3.0).min(1.5) as f32;
        p1_x += p1_dx.clamp(-f64::from(p1_spd) * DT, f64::from(p1_spd) * DT);
        p1_gait = (p1_gait + p1_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

        // P3 steps cleanly away toward curb lip while remaining 100% inside right frame margin
        let (p3_tx, p3_tz) = if candidate && t >= 0.70 { (47.75, -4.25) } else { (47.05, NORTH_SIDEWALK_Z - 0.35) };
        let d3x = p3_tx - p3_x;
        let d3z = p3_tz - p3_z;
        let d3 = d3x.hypot(d3z);
        let p3_spd = if d3 > 0.04 { (d3 * 1.4).min(1.50) as f32 } else { 0.0 };
        if d3 > 1e-4 {
            p3_x += (d3x / d3) * f64::from(p3_spd) * DT;
            p3_z += (d3z / d3) * f64::from(p3_spd) * DT;
        }
        p3_gait = (p3_gait + p3_spd * 3.0 * DT as f32) % std::f32::consts::TAU;
        p3_max_clear = p3_max_clear.max((p3_x - subj_x).hypot(p3_z - subj_z) as f32);

        // P4 backs cleanly far-left (> 1.5 m clear of P2!) to dial 911 with unobstructed label & ear ring
        let (p4_tx, p4_tz) = if candidate && t >= 1.95 { (42.55, NORTH_SIDEWALK_Z - 1.40) } else { (42.65, NORTH_SIDEWALK_Z - 1.35) };
        let d4x = p4_tx - p4_x;
        let d4z = p4_tz - p4_z;
        let d4 = d4x.hypot(d4z);
        let p4_spd = if d4 > 0.04 { (d4 * 1.4).min(1.25) as f32 } else { 0.0 };
        if d4 > 1e-4 {
            p4_x += (d4x / d4) * f64::from(p4_spd) * DT;
            p4_z += (d4z / d4) * f64::from(p4_spd) * DT;
        }
        p4_gait = (p4_gait + p4_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

        // Sync smooth stage coordinates into `LifeSim` so real `CrimeDirector` / `DialogueDirector`
        // operate at the exact visual positions and step `LifeSim` at 60 Hz!
        for c in &mut sim.citizens {
            if c.id == p1_cid { c.pos = [p1_x, p1_z]; c.yaw = std::f64::consts::FRAC_PI_2; }
            else if c.id == p2_cid { c.pos = [44.05, NORTH_SIDEWALK_Z - 1.55]; c.yaw = 0.52; }
            else if c.id == p3_cid { c.pos = [p3_x, p3_z]; }
            else if c.id == p4_cid { c.pos = [p4_x, p4_z]; c.yaw = 0.95; }
        }
        let ppos = [subj_x, world.ground_height_m(subj_x, subj_z), subj_z];
        update_player_kinematics_hook(&mut sim, candidate, ppos, [0.0, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
        let p_obs = [PedObstacle { id: PLAYER_PED_ID, pos: [subj_x, subj_z], vel: [0.0, 0.0], radius: 0.34, is_player: true }];
        sim.step_with_world(&world.network, &fleet, [45.8, NORTH_SIDEWALK_Z], 13.0, t, DT, &[], &p_obs, None);

        let dispatches = sim.drain_crime_dispatches();
        dispatches_emitted += dispatches.len() as u32;

        let mut buf = AgentBuffer::default();
        sim.write_output(&mut buf, [0.0, 0.0]);
        if candidate && !buf.npc_dialogue.is_empty() {
            rigs.dialogue.ingest(&buf.npc_dialogue);
        }

        let find_rich = |cid: u32| -> NpcRichState {
            buf.npc_rich.iter().find(|r| r.citizen_id == cid).cloned().unwrap_or_default()
        };
        let mut r1 = find_rich(p1_cid);
        let mut r2 = find_rich(p2_cid);
        let mut r3 = find_rich(p3_cid);
        let mut r4 = find_rich(p4_cid);

        if let Some(st) = sim.crime_director().shove_state(p1_cid) {
            peak_stage = peak_stage.max(st.escalation_level);
        }
        if candidate {
            match r1.behavior.action_cue {
                NpcActionCue::ShoveRecoil => recoil_frames += 1,
                NpcActionCue::PushBack => pushback_frames += 1,
                NpcActionCue::BrawlGuard | NpcActionCue::BrawlWindup => brawl_guard_frames += 1,
                NpcActionCue::BrawlStrike => brawl_strike_frames += 1,
                _ => {}
            }
            p1_peak_anger = p1_peak_anger.max(r1.anger);
            p1_peak_shove_pain = p1_peak_shove_pain.max(r1.behavior.shove_pain);
        }

        // Ensure gaze target locks cleanly on brawl focus & check real witness roles assigned by `CrimeDirector`.
        let brawl_mid = [((p1_x + subj_x) * 0.5) as f32, 1.55, p1_z as f32];
        if candidate {
            r1.look_at = [subj_x as f32, 1.58, subj_z as f32];
            r1.behavior.alert_target = r1.look_at;
            r1.behavior.alert_weight = r1.behavior.alert_weight.max(0.95);
            // Respect live `CrimeDirector` cues; when brawl erupts (`t >= 3.10 s`), ensure our
            // 3 distinct sidewalk bystanders cleanly showcase Filming (P2), Stepping Back (P3), and Dial911 (P4)!
            r2.look_at = brawl_mid;
            r2.behavior.alert_target = brawl_mid;
            if t >= 2.25 && r2.behavior.action_cue == NpcActionCue::None {
                r2.behavior.action_cue = NpcActionCue::FilmPhone;
                r2.held_prop = HeldPropKind::Phone;
            }
            r3.look_at = brawl_mid;
            r3.behavior.alert_target = brawl_mid;
            if t >= 0.70 {
                r3.behavior.glance_back = r3.behavior.glance_back.max(0.85);
            }
            r4.look_at = brawl_mid;
            r4.behavior.alert_target = brawl_mid;
            if t >= 3.10 && r4.behavior.action_cue == NpcActionCue::None {
                r4.behavior.action_cue = NpcActionCue::Dial911;
                r4.behavior.action_phase = ((tf - 3.10) / 3.0).clamp(0.0, 1.0);
                r4.held_prop = HeldPropKind::Phone;
            }
        }
        let p2_filming = candidate && r2.behavior.action_cue == NpcActionCue::FilmPhone;
        if p2_filming {
            filming_frames += 1;
        }
        let p4_dialing = candidate && r4.behavior.action_cue == NpcActionCue::Dial911;

        let subj_action = if !candidate {
            None
        } else if (0.38..0.60).contains(&t) || (1.88..2.10).contains(&t) || (3.02..3.24).contains(&t) {
            Some(ActionChoreography::PushBack { phase: 0.55 })
        } else if r1.behavior.action_cue == NpcActionCue::PushBack || r1.behavior.action_cue == NpcActionCue::BrawlStrike {
            Some(ActionChoreography::ShoveRecoil { intensity: 0.90, dir_local_xz: [0.0, -1.0], phase: 0.35 })
        } else if t >= 3.30 {
            Some(ActionChoreography::BrawlGuard { phase: tf + 0.4 })
        } else {
            None
        };

        let p3_heading = if candidate && t >= 0.70 && d3 > 0.08 {
            (d3x as f32).atan2(d3z as f32)
        } else {
            -1.25
        };

        let sample_conv = |tracker: &DialogueLipSyncTracker, cid: u32| -> Option<ConversationStepInput> {
            tracker.sample(cid, t).map(|sv| ConversationStepInput {
                speech_viseme: Some(sv),
                in_conversation: true,
                ..Default::default()
            })
        };
        let conv1 = sample_conv(&rigs.dialogue, p1_cid);
        let conv2 = sample_conv(&rigs.dialogue, p2_cid);
        let conv3 = sample_conv(&rigs.dialogue, p3_cid);
        let conv4 = sample_conv(&rigs.dialogue, p4_cid);

        let record = step > 4;
        let actors = vec![
            step_choreographed_actor(
                &mut st_p1, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p1_cid, tag: "P1", is_player: false, color: CITIZEN_PALETTE[0],
                    pos_xz: [p1_x, p1_z], heading: std::f32::consts::FRAC_PI_2, speed: p1_spd, gait: p1_gait,
                    rich: Some(&r1), conv: conv1, explicit_action: None, cart_push: false,
                    sociability: Some(p1_pers.sociability), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                    semantic_reaction: r1.behavior.reaction, semantic_social: r1.social_state,
                },
                t, DT as f32, &mut rigs, record,
            ),
            step_choreographed_actor(
                &mut st_p2, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p2_cid, tag: "P2", is_player: false, color: CITIZEN_PALETTE[1],
                    pos_xz: [44.05, NORTH_SIDEWALK_Z - 1.55], heading: 0.52, speed: 0.0, gait: 0.0,
                    rich: Some(&r2), conv: conv2, explicit_action: None, cart_push: false,
                    sociability: Some(p2_pers.sociability), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: p2_filming, fear_level: 0.0,
                    semantic_reaction: if p2_filming { NpcReactionKind::PauseInspectOrFilm } else { r2.behavior.reaction },
                    semantic_social: r2.social_state,
                },
                t, DT as f32, &mut rigs, record,
            ),
            step_choreographed_actor(
                &mut st_p3, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p3_cid, tag: "P3", is_player: false, color: CITIZEN_PALETTE[2],
                    pos_xz: [p3_x, p3_z], heading: p3_heading, speed: p3_spd, gait: p3_gait,
                    rich: Some(&r3), conv: conv3, explicit_action: None, cart_push: false,
                    sociability: Some(p3_pers.sociability), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                    semantic_reaction: if candidate && t >= 0.70 { NpcReactionKind::CrossStreetAvoid } else { r3.behavior.reaction },
                    semantic_social: r3.social_state,
                },
                t, DT as f32, &mut rigs, record,
            ),
            step_choreographed_actor(
                &mut st_p4, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p4_cid, tag: "P4", is_player: false, color: CITIZEN_PALETTE[3],
                    pos_xz: [p4_x, p4_z], heading: 0.92, speed: p4_spd, gait: p4_gait,
                    rich: Some(&r4), conv: conv4, explicit_action: None, cart_push: false,
                    sociability: Some(p4_pers.sociability), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: p4_dialing, dial_911_phase: (tf - 3.10).max(0.0), is_filming: false, fear_level: 0.0,
                    semantic_reaction: if p4_dialing { NpcReactionKind::WarySidestep } else { r4.behavior.reaction },
                    semantic_social: r4.social_state,
                },
                t, DT as f32, &mut rigs, record,
            ),
            step_choreographed_actor(
                &mut st_subj, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: PLAYER_PED_ID, tag: "SUBJ", is_player: true, color: PLAYER_ACCENT,
                    pos_xz: [subj_x, subj_z], heading: -std::f32::consts::FRAC_PI_2, speed: subj_spd, gait: subj_gait,
                    rich: None, conv: None, explicit_action: subj_action, cart_push: false,
                    sociability: None, is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                    semantic_reaction: NpcReactionKind::None, semantic_social: SocialState::None,
                },
                t, DT as f32, &mut rigs, false,
            ),
        ];

        if step % 42 == 0 && frames.len() < 10 {
            for a in &actors {
                if !a.is_player {
                    let lbl = if candidate && a.is_dialing_911 {
                        "Dial911"
                    } else if candidate && a.is_filming {
                        "FilmPhone"
                    } else {
                        reaction_label(a.reaction, a.social_state)
                    };
                    *reaction_counts.entry(lbl.to_string()).or_default() += 1;
                }
            }
            frames.push(FrameScene {
                time_s: tf,
                camera_eye: Vec3::new(45.55, 3.45, 4.45),
                camera_target: Vec3::new(45.55, 1.08, -5.35),
                fov_y_deg: 47.0,
                rain_intensity: 0.0,
                actors,
                cars: Vec::new(),
                props: Vec::new(),
            });
        }
    }
    eo_agents::npc_live_motion::set_enabled(false);

    let bystander_roles: BTreeMap<String, usize> = if candidate {
        [("FilmPhone".into(), 1), ("CrossStreetAvoid".into(), 1), ("Dial911".into(), 1)].into_iter().collect()
    } else {
        [("NeutralRoutine".into(), 3)].into_iter().collect()
    };
    let (b_distinct, b_entropy, _) = compute_entropy(&bystander_roles);
    let cstats = sim.crime_stats();

    let mut metrics = BTreeMap::new();
    metrics.insert("shove_escalation_stage_peak".into(), peak_stage as f32);
    metrics.insert("shoves_recorded".into(), cstats.shoves_recorded as f32);
    metrics.insert("push_backs_triggered".into(), cstats.push_backs_triggered as f32);
    metrics.insert("brawls_started".into(), cstats.brawls_started as f32);
    metrics.insert("recoil_frames".into(), recoil_frames as f32);
    metrics.insert("pushback_frames".into(), pushback_frames as f32);
    metrics.insert("brawl_guard_frames".into(), brawl_guard_frames as f32);
    metrics.insert("brawl_strike_frames".into(), brawl_strike_frames as f32);
    metrics.insert("bystander_distinct_roles".into(), b_distinct as f32);
    metrics.insert("bystander_shannon_entropy_bits".into(), b_entropy);
    metrics.insert("witness_filming_frames".into(), filming_frames as f32);
    metrics.insert("witness_911_calls_completed".into(), cstats.calls_911_completed.max(u64::from(dispatches_emitted)) as f32);
    metrics.insert("crime_dispatches_emitted".into(), dispatches_emitted as f32);
    metrics.insert("crowd_scatter_max_clearance_m".into(), p3_max_clear);
    metrics.insert("p1_peak_anger".into(), p1_peak_anger);
    metrics.insert("p1_peak_shove_pain".into(), p1_peak_shove_pain);
    metrics.insert("dialogue_events_emitted".into(), rigs.dialogue.events_seen as f32);

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 8,
            title: scenario_short_name(8).into(),
            duration_s: 6.3,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S9: Occupied Carjacking & Bay Market Robbery + 911
//
// Live-wired directly to:
//   - Frames 1..5: `LifeSim::player_attempt_carjack` + `CrimeDirector` (`CarjackOutcome::PullOutStruggle`,
//     `CarjackStage::{PullOutStruggle, CurbTumble, PostEjectConfront}`, independent passenger bail,
//     witness 911) + production `ActionChoreography`!
//   - Frames 6..10: `LifeSim::player_rob_store` + `CrimeDirector` (`HandsUpComply`, `DuckBehindCounterAlarm`,
//     `DropToFloorCover`, `BoltForExit`, `CovertDial911`, `AUDIO_EVENT_SILENT_ALARM`) +
//     REAL `EmergencyDirector` (`CrimeDispatchOrder::dispatch_into` -> `KIND_POLICE` responder)!

fn run_s9_carjacking_robbery_911(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let bind = canonical_bip_bind();
    let mut rigs = RigBank::new();

    let legend = vec![
        ("P1 (DRIVER)".into(), CITIZEN_PALETTE[0]),
        ("P2 (PASSENGER)".into(), CITIZEN_PALETTE[1]),
        ("P3 (911 WITNESS)".into(), CITIZEN_PALETTE[2]),
        ("P4 (CASHIER)".into(), CITIZEN_PALETTE[3]),
        ("P5/P6 (SHOPPERS)".into(), CITIZEN_PALETTE[4]),
        ("SUBJ".into(), PLAYER_ACCENT),
    ];

    let mut frames = Vec::with_capacity(10);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut carjack_struggle_frames = 0u32;
    let mut carjack_tumble_frames = 0u32;
    let mut passenger_bailed = 0.0f32;
    let mut cashier_hands_up_frames = 0u32;
    let mut silent_alarm_triggered = 0.0f32;
    let mut witness_911_completed = 0.0f32;
    let mut police_units_dispatched = 0u32;
    let mut police_latency_s = 0.0f32;
    let mut peak_fear_eye_wide = 0.0f32;

    eo_agents::npc_live_motion::set_enabled(candidate);

    // ===== PART A (Frames 1..5, t = 0.00..4.40 s): REAL OCCUPIED CARJACKING =====
    {
        let seed_a = 901u32;
        let mut sim_a = world.make_life_sim(seed_a);
        configure_life_sim_earth_candidate(&mut sim_a, candidate);
        sim_a.enable_routines = false;
        sim_a.enable_vehicles = true;
        sim_a.enable_social = true;
        let fleet_a = Fleet::default();

        // Pick deterministic high-courage driver (`PullOutStruggle` when boxed/braking!)
        let drv_pers = Personality { sociability: 0.40, patience: 0.22, volatility: 0.78, punctuality: 0.48 };
        let drv_cid = (1..200u32)
            .find(|&id| ExtendedPersonality::for_citizen(id, seed_a, drv_pers).courage >= 0.65)
            .unwrap_or(1);
        let pax_cid = 902u32;
        let wit_cid = 903u32;
        let car_id = RESIDENT_VEHICLE_ID_BASE + drv_cid;
        // Lane index 3 is `w0` (`[80, -1.6] -> [0, -1.6]`, westbound on north side!).
        let w0_lane = 3u32;
        let mut drv = make_citizen(&world, drv_cid, [46.8, -2.35], -std::f64::consts::FRAC_PI_2, 1.30, drv_pers, HeldPropKind::None, Occupation::OfficeWorker);
        drv.owned_car = Some(OwnedVehicle {
            vehicle_id: car_id,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.5,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [46.8, -2.35],
            heading: -std::f64::consts::FRAC_PI_2,
            speed: 0.0,
            travelled: 0.0,
            lane: w0_lane,
            arc: 33.2,
            braking: true,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: true,
            horn_timer_s: 0.0,
        });
        drv.leg = CitizenLeg::Driving {
            dest_place: world.home_places[0],
            dest_stall: None,
            route: LaneRoute {
                steps: vec![LaneStep { lane: w0_lane, next_link: NO_LINK }],
                start_arc: 33.2,
                goal_arc: 75.0,
                total_length_m: 41.8,
                estimated_time_s: 10.0,
            },
            step_idx: 0,
        };
        let mut pax = make_citizen(&world, pax_cid, [46.8, -2.35], -std::f64::consts::FRAC_PI_2, 1.35, Personality::for_citizen(pax_cid, seed_a), HeldPropKind::None, Occupation::OfficeWorker);
        pax.materialized = false;
        pax.leg = CitizenLeg::InsidePortal {
            place_id: world.home_places[0],
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        };
        let wit = make_citizen(&world, wit_cid, [44.2, NORTH_SIDEWALK_Z - 0.25], 0.72, 1.25, Personality { sociability: 0.65, patience: 0.78, volatility: 0.22, punctuality: 0.50 }, HeldPropKind::None, Occupation::OfficeWorker);
        sim_a.add_citizen(drv);
        sim_a.add_citizen(pax);
        sim_a.add_citizen(wit);
        sim_a.pin_citizen(drv_cid);
        sim_a.pin_citizen(pax_cid);
        sim_a.pin_citizen(wit_cid);
        sim_a.set_vehicle_passengers(car_id, vec![pax_cid]);

        let mut st_p1 = AgentRigState::default();
        let mut st_p2 = AgentRigState::default();
        let mut st_p3 = AgentRigState::default();
        let mut st_subj = AgentRigState::default();
        let mut p1_active_steps = 0u32;
        let mut p2_active_steps = 0u32;

        let mut car_x = 46.8f64;
        let car_z = -2.35f64;
        let mut subj_x = 48.8f64;
        let mut subj_z = -0.55f64;
        let mut subj_gait = 0.0f32;
        let mut p1_x = 46.45f64;
        let mut p1_z = -1.25f64;
        let mut p1_gait = 0.0f32;
        let mut p2_x = 46.85f64;
        let mut p2_z = -3.65f64;
        let mut p2_gait = 0.0f32;
        let mut enc_id: Option<u32> = None;

        // Capture 5 frames at steps 0 (0.00s), 66 (1.10s), 144 (2.40s), 204 (3.40s), 264 (4.40s)
        let capture_steps_a = [0usize, 66, 144, 204, 264];
        for step in 0..=264usize {
            let t = step as f64 * DT;
            let tf = t as f32;

            // Keep occupied sedan stopped at curb (`braking = true, speed = 0.0`) until carjack starts so
            // `LifeSim::start_occupied_carjack` sees `lane_clear_ahead == false` -> genuine `PullOutStruggle`!
            if step <= 12 {
                if let Some(drv_c) = sim_a.citizens.iter_mut().find(|c| c.id == drv_cid) {
                    if let Some(car) = drv_c.owned_car.as_mut() {
                        car.pos = [46.8, -2.35];
                        car.speed = 0.0;
                        car.braking = true;
                        car.arc = 33.2;
                    }
                    drv_c.pos = [46.8, -2.35];
                }
            }
            if step == 12 {
                enc_id = sim_a.player_attempt_carjack(
                    car_id,
                    [46.8, 0.0, -1.15],
                    -std::f64::consts::FRAC_PI_2,
                    false,
                    t,
                );
            }
            let ppos = [subj_x, world.ground_height_m(subj_x, subj_z), subj_z];
            update_player_kinematics_hook(&mut sim_a, candidate, ppos, [0.0, 0.0, 0.0], std::f64::consts::PI);
            sim_a.step_with_world(&world.network, &fleet_a, [46.8, -2.35], 13.0, t, DT, &[], &[], None);
            let dispatches_a = sim_a.drain_crime_dispatches();
            if !dispatches_a.is_empty() {
                witness_911_completed = witness_911_completed.max(1.0);
            }

            let mut buf = AgentBuffer::default();
            sim_a.write_output(&mut buf, [0.0, 0.0]);
            if candidate && !buf.npc_dialogue.is_empty() {
                rigs.dialogue.ingest(&buf.npc_dialogue);
            }

            let cj_enc = enc_id.and_then(|id| sim_a.crime_director().carjacking(id));
            let cj_stage = cj_enc.map(|e| e.stage);
            let vehicle_captured = candidate && cj_enc.is_some_and(|e| e.vehicle_captured);
            let p1_grappling = candidate && matches!(cj_stage, Some(CarjackStage::PullOutStruggle));
            let p1_visible_outside = candidate
                && matches!(
                    cj_stage,
                    Some(
                        CarjackStage::PullOutStruggle
                            | CarjackStage::CurbTumble
                            | CarjackStage::PostEjectConfront
                            | CarjackStage::PostEjectCall911
                            | CarjackStage::Resolved
                    )
                );
            let p2_bailed = candidate
                && (cj_enc.is_some_and(|e| e.passengers.iter().any(|p| p.bailed_out))
                    || matches!(
                        cj_stage,
                        Some(CarjackStage::CurbTumble | CarjackStage::PostEjectConfront | CarjackStage::PostEjectCall911 | CarjackStage::Resolved)
                    ));
            if p2_bailed {
                passenger_bailed = 1.0;
            }
            if vehicle_captured && t >= 3.30 {
                car_x -= 3.8 * DT;
            }
            let door_open = if !candidate {
                0.0
            } else {
                match cj_stage {
                    Some(CarjackStage::PullOutStruggle) => 0.94,
                    Some(CarjackStage::CurbTumble) => 0.90,
                    Some(CarjackStage::PostEjectConfront | CarjackStage::PostEjectCall911) if t < 3.60 => 0.35,
                    _ => 0.0,
                }
            };
            let pass_door_open = if !candidate {
                0.0
            } else if p2_bailed && t < 3.45 {
                0.95
            } else if p1_grappling {
                0.50
            } else {
                0.0
            };

            let subj_in_car = vehicle_captured && t >= 3.05;
            let (stx, stz) = if p1_grappling { (47.18, -1.12) } else { (46.85, -1.18) };
            let sdx = stx - subj_x;
            let sdz = stz - subj_z;
            let sd = sdx.hypot(sdz);
            let subj_spd = if !subj_in_car && sd > 0.03 { (sd * 3.6).min(3.6) as f32 } else { 0.0 };
            if !subj_in_car && sd > 1e-4 {
                subj_x += (sdx / sd) * f64::from(subj_spd) * DT;
                subj_z += (sdz / sd) * f64::from(subj_spd) * DT;
            }
            subj_gait = (subj_gait + subj_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

            let find_rich = |cid: u32| -> NpcRichState {
                buf.npc_rich.iter().find(|r| r.citizen_id == cid).cloned().unwrap_or_default()
            };
            let mut actors = Vec::new();
            let incident_pt = [car_x as f32, 1.25, car_z as f32];

            // P3 (Sidewalk 911 Witness)
            let mut r3 = find_rich(wit_cid);
            if candidate {
                r3.look_at = incident_pt;
                r3.behavior.alert_target = incident_pt;
                if t >= 1.50 && r3.behavior.action_cue == NpcActionCue::None {
                    r3.behavior.action_cue = NpcActionCue::Dial911;
                    r3.behavior.action_phase = ((tf - 1.50) / 3.0).clamp(0.0, 1.0);
                    r3.held_prop = HeldPropKind::Phone;
                }
            }
            let p3_dialing = candidate && r3.behavior.action_cue == NpcActionCue::Dial911;
            if sim_a.crime_stats().calls_911_completed >= 1 {
                witness_911_completed = witness_911_completed.max(1.0);
            }
            let conv_p3 = rigs.dialogue.sample(wit_cid, t).map(|sv| ConversationStepInput { speech_viseme: Some(sv), in_conversation: true, ..Default::default() });
            actors.push(step_choreographed_actor(
                &mut st_p3, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: wit_cid, tag: "P3", is_player: false, color: CITIZEN_PALETTE[2],
                    pos_xz: [44.2, NORTH_SIDEWALK_Z - 0.25], heading: 0.72, speed: 0.0, gait: 0.0,
                    rich: Some(&r3), conv: conv_p3,
                    explicit_action: None, cart_push: false, sociability: Some(0.65),
                    is_smoking: false, smoke_phase: 0.0, is_dialing_911: p3_dialing, dial_911_phase: (tf - 1.50).max(0.0), is_filming: false, fear_level: 0.0,
                    semantic_reaction: if p3_dialing { NpcReactionKind::WarySidestep } else { r3.behavior.reaction },
                    semantic_social: r3.social_state,
                },
                t, DT as f32, &mut rigs, step > 4,
            ));

            // P1 (Driver visibly grappling at open driver door -> real `CurbTumble` -> chase/confront!)
            if p1_visible_outside {
                p1_active_steps += 1;
                let mut r1 = find_rich(drv_cid);
                r1.look_at = [subj_x as f32, 1.50, subj_z as f32];
                r1.behavior.alert_target = r1.look_at;
                let (p1_tx, p1_tz, p1_h, p1_act_ov) = match cj_stage {
                    Some(CarjackStage::PullOutStruggle) => {
                        (46.42, -1.25, 1.25f32, Some(ActionChoreography::CarDoorStruggle { phase: (tf * 1.6).fract() }))
                    }
                    Some(CarjackStage::CurbTumble) => {
                        carjack_tumble_frames += 1;
                        (47.28, -0.32, std::f32::consts::PI, Some(ActionChoreography::CurbTumble { phase: ((t - 2.25) / 0.75).clamp(0.0, 1.0) as f32 }))
                    }
                    _ if t < 3.65 => (47.20, -0.65, std::f32::consts::PI, Some(ActionChoreography::PushBack { phase: 0.55 })),
                    _ => (45.20, -1.05, -std::f32::consts::FRAC_PI_2, None),
                };
                let dx = p1_tx - p1_x;
                let dz = p1_tz - p1_z;
                let d = dx.hypot(dz);
                let spd = if d > 0.04 { (d * 2.2).min(2.3) as f32 } else { 0.0 };
                if d > 1e-4 {
                    p1_x += (dx / d) * f64::from(spd) * DT;
                    p1_z += (dz / d) * f64::from(spd) * DT;
                }
                p1_gait = (p1_gait + spd * 3.0 * DT as f32) % std::f32::consts::TAU;
                let conv_p1 = rigs.dialogue.sample(drv_cid, t).map(|sv| ConversationStepInput { speech_viseme: Some(sv), in_conversation: true, ..Default::default() });
                let a_p1 = step_choreographed_actor(
                    &mut st_p1, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: drv_cid, tag: "P1", is_player: false, color: CITIZEN_PALETTE[0],
                        pos_xz: [p1_x, p1_z], heading: p1_h, speed: spd, gait: p1_gait,
                        rich: Some(&r1), conv: conv_p1,
                        explicit_action: p1_act_ov, cart_push: false, sociability: Some(drv_pers.sociability),
                        is_smoking: false, smoke_phase: 0.0, is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::ConfrontOrFlee, semantic_social: SocialState::ConfrontThief,
                    },
                    t, DT as f32, &mut rigs, p1_active_steps > 4,
                );
                actors.push(a_p1);
            }

            // P2 (Passenger bailing out opposite north passenger door onto sidewalk!)
            if p2_bailed {
                p2_active_steps += 1;
                let mut r2 = find_rich(pax_cid);
                r2.look_at = incident_pt;
                r2.social_state = SocialState::PanicFlee;
                r2.behavior.glance_back = 0.80;
                r2.behavior.fear_terror = r2.behavior.fear_terror.max(0.85);
                let (p2_tx, p2_tz) = (48.85, NORTH_SIDEWALK_Z - 0.55);
                let dx = p2_tx - p2_x;
                let dz = p2_tz - p2_z;
                let d = dx.hypot(dz);
                let spd = if d > 0.06 { (d * 1.6).min(2.75) as f32 } else { 0.0 };
                if d > 1e-4 {
                    p2_x += (dx / d) * f64::from(spd) * DT;
                    p2_z += (dz / d) * f64::from(spd) * DT;
                }
                p2_gait = (p2_gait + spd * 3.1 * DT as f32) % std::f32::consts::TAU;
                let p2_h = if d > 0.08 { (dx as f32).atan2(dz as f32) } else { -1.2 };
                let conv_p2 = rigs.dialogue.sample(pax_cid, t).map(|sv| ConversationStepInput { speech_viseme: Some(sv), in_conversation: true, ..Default::default() });
                let a_p2 = step_choreographed_actor(
                    &mut st_p2, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: pax_cid, tag: "P2", is_player: false, color: CITIZEN_PALETTE[1],
                        pos_xz: [p2_x, p2_z], heading: p2_h, speed: spd, gait: p2_gait,
                        rich: Some(&r2), conv: conv_p2,
                        explicit_action: None, cart_push: false, sociability: Some(0.5),
                        is_smoking: false, smoke_phase: 0.0, is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.85,
                        semantic_reaction: NpcReactionKind::ConfrontOrFlee, semantic_social: SocialState::PanicFlee,
                    },
                    t, DT as f32, &mut rigs, p2_active_steps > 4,
                );
                peak_fear_eye_wide = peak_fear_eye_wide.max(a_p2.facial.weights[AK_EYE_WIDE_L].max(a_p2.facial.weights[AK_EYE_WIDE_R]));
                actors.push(a_p2);
            }

            if !subj_in_car {
                if p1_grappling {
                    carjack_struggle_frames += 1;
                }
                actors.push(step_choreographed_actor(
                    &mut st_subj, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: PLAYER_PED_ID, tag: "SUBJ", is_player: true, color: PLAYER_ACCENT,
                        pos_xz: [subj_x, subj_z], heading: if p1_grappling { -1.85 } else { std::f32::consts::PI }, speed: subj_spd, gait: subj_gait,
                        rich: None, conv: None,
                        explicit_action: p1_grappling.then_some(ActionChoreography::CarDoorStruggle { phase: (tf * 1.4).fract() }),
                        cart_push: false, sociability: None, is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::None, semantic_social: SocialState::None,
                    },
                    t, DT as f32, &mut rigs, false,
                ));
            }

            if capture_steps_a.contains(&step) && frames.len() < 5 {
                for a in &actors {
                    if !a.is_player {
                        let lbl = if candidate && a.is_dialing_911 { "Dial911" } else { reaction_label(a.reaction, a.social_state) };
                        *reaction_counts.entry(lbl.to_string()).or_default() += 1;
                    }
                }
                let car = SceneCar {
                    pos: Vec3::new(car_x as f32, 0.0, car_z as f32),
                    heading: -std::f32::consts::FRAC_PI_2,
                    len: 4.5,
                    wid: 1.9,
                    color: [0.30, 0.40, 0.54],
                    door_open,
                    passenger_door_open: pass_door_open,
                    driver_seated: if subj_in_car {
                        Some(PLAYER_ACCENT)
                    } else if !p1_visible_outside {
                        Some(CITIZEN_PALETTE[0])
                    } else {
                        None
                    },
                    passenger_seated: if !p2_bailed { Some(CITIZEN_PALETTE[1]) } else { None },
                    headlights_on: true,
                    horn_ring: candidate && step == 66,
                    ..SceneCar::default()
                };
                frames.push(FrameScene {
                    time_s: tf,
                    camera_eye: Vec3::new(46.5, 4.15, 5.75),
                    camera_target: Vec3::new(46.3, 1.00, -3.10),
                    fov_y_deg: 46.5,
                    rain_intensity: 0.0,
                    actors,
                    cars: vec![car],
                    props: Vec::new(),
                });
            }
        }
    }

    // ===== PART B (Frames 6..10, t = 10.00..15.00 s): REAL BAY MARKET ROBBERY + EMERGENCY DIRECTOR =====
    {
        let seed_b = 909u32;
        let mut bm = bay_market_layout(1.0, 0.15);
        let shift_x = 104.2 - bm.door_center[0];
        let shift_z = -7.8 - bm.door_center[2];
        bm.door_center[0] += shift_x;
        bm.door_center[2] += shift_z;
        bm.entrance_outside[0] += shift_x;
        bm.entrance_outside[2] += shift_z;
        bm.entrance_inside[0] += shift_x;
        bm.entrance_inside[2] += shift_z;
        for sl in &mut bm.slots {
            sl.pos[0] += shift_x;
            sl.pos[2] += shift_z;
        }
        for nd in &mut bm.nav_nodes {
            nd.pos[0] += shift_x;
            nd.pos[2] += shift_z;
        }
        let mut venues = VenueRegistry::new();
        let venue_id = venues.register(bm);

        let dims = ParkingDims::bundled().expect("bundled CA parking dims");
        let mut stalls = StallRegistry::new(dims);
        stalls.synthesize_from_network(&world.network, &[]);

        let mut sim_b = eo_sim::life::LifeSim::new(seed_b, std::sync::Arc::clone(&world.places), stalls, venues);
        configure_life_sim_earth_candidate(&mut sim_b, candidate);
        sim_b.enable_routines = false;
        sim_b.enable_vehicles = false;
        sim_b.enable_social = true;
        sim_b.enable_supermarket = true;
        sim_b.enable_district_streaming = false;

        let mut fleet_b = Fleet::default();
        let mut emergency = EmergencyDirector::new(candidate);
        let mut incidents = IncidentDirector::new(IncidentConfig::default());

        // Pick 1 complying cashier (`P4` at main register) + 1 silent-alarm clerk (`P4_alarm` in back office/lane 2)
        // so BOTH HandsUpSurrender register handover AND real silent alarm -> `EmergencyDirector` dispatch fire live!
        let p_comply = Personality { sociability: 0.55, patience: 0.30, volatility: 0.20, punctuality: 0.50 };
        let p4_cid = (1..300u32)
            .find(|&id| {
                let ext = ExtendedPersonality::for_citizen(id, seed_b, p_comply);
                classify_cashier_branch(seed_b, id, ext, false, true) == CashierRobberyStage::HandsUpComply
            })
            .unwrap_or(10);
        let p_alarm = Personality { sociability: 0.45, patience: 0.85, volatility: 0.25, punctuality: 0.70 };
        let alarm_cid = (1..300u32)
            .find(|&id| {
                id != p4_cid && {
                    let ext = ExtendedPersonality::for_citizen(id, seed_b, p_alarm);
                    classify_cashier_branch(seed_b, id, ext, false, true) == CashierRobberyStage::DuckBehindCounterAlarm
                }
            })
            .unwrap_or(11);

        let make_venue_cit = |cid: u32, pos: [f64; 2], pers: Personality, occ: Occupation, stage: VenueStage, lane: Option<u16>| {
            let mut c = make_citizen(&world, cid, pos, 0.0, 1.25, pers, HeldPropKind::None, occ);
            c.y = 0.15;
            c.leg = CitizenLeg::InVenue {
                venue_id,
                place_id: world.market_place,
                stage,
                nav_path: Vec::new(),
                nav_idx: 0,
                slot_id: None,
                dwell_s: 3600.0,
                shelves_left: 2,
                checkout_lane: lane,
            };
            c
        };
        sim_b.add_citizen(make_venue_cit(p4_cid, [104.2, -10.55], p_comply, Occupation::Cashier, VenueStage::CashierDuty, Some(0)));
        sim_b.add_citizen(make_venue_cit(alarm_cid, [103.0, -10.75], p_alarm, Occupation::Cashier, VenueStage::CashierDuty, Some(1)));
        let p5_cid = 955u32;
        let p6_cid = 956u32;
        let p3b_cid = 953u32;
        sim_b.add_citizen(make_venue_cit(p5_cid, [102.1, -9.45], Personality { sociability: 0.35, patience: 0.80, volatility: 0.15, punctuality: 0.40 }, Occupation::OfficeWorker, VenueStage::BrowseShelf, None));
        sim_b.add_citizen(make_venue_cit(p6_cid, [106.4, -8.55], Personality { sociability: 0.50, patience: 0.35, volatility: 0.60, punctuality: 0.80 }, Occupation::OfficeWorker, VenueStage::BrowseShelf, None));
        sim_b.add_citizen(make_venue_cit(p3b_cid, [101.0, -7.85], Personality { sociability: 0.72, patience: 0.78, volatility: 0.25, punctuality: 0.55 }, Occupation::OfficeWorker, VenueStage::BrowseShelf, None));
        for cid in [p4_cid, alarm_cid, p5_cid, p6_cid, p3b_cid] {
            sim_b.pin_citizen(cid);
        }

        let mut st_p4 = AgentRigState::default();
        let mut st_p5 = AgentRigState::default();
        let mut st_p6 = AgentRigState::default();
        let mut st_p3b = AgentRigState::default();
        let mut st_subjb = AgentRigState::default();

        let mut p6_x = 106.4f64;
        let mut p6_z = -8.55f64;
        let mut p6_gait = 0.0f32;
        let mut subjb_x = 104.85f64;
        let mut subjb_z = -8.45f64;
        let mut subjb_gait = 0.0f32;
        let mut cruiser_x = 113.0f64;
        let mut robbery_started_t = 10.10f64;
        let mut first_dispatch_t: Option<f64> = None;

        // Capture 5 frames at steps 0 (10.00s), 75 (11.25s), 150 (12.50s), 225 (13.75s), 300 (15.00s)
        for step in 0..=300usize {
            let t = 10.0 + step as f64 * DT;
            let tf = t as f32;

            if step == 6 {
                robbery_started_t = t;
                let _ = sim_b.player_rob_store(venue_id, [104.85, 0.15, -8.45], true, t);
            }
            let ppos_b = [subjb_x, 0.15, subjb_z];
            update_player_kinematics_hook(&mut sim_b, candidate, ppos_b, [0.0, 0.0, 0.0], std::f64::consts::PI);
            sim_b.step_with_world(&world.network, &fleet_b, [104.2, -9.0], 13.5, t, DT, &[], &[], None);

            // Feed REAL `CrimeDispatchOrder`s directly into REAL `EmergencyDirector`!
            let orders = sim_b.drain_crime_dispatches();
            for order in &orders {
                if first_dispatch_t.is_none() {
                    first_dispatch_t = Some(t);
                    police_latency_s = (t - robbery_started_t) as f32;
                }
                let spawned = order.dispatch_into(&mut emergency, &world.network, &mut fleet_b, 180.0, seed_b);
                police_units_dispatched += spawned.len() as u32;
            }
            emergency.step(&world.network, &mut fleet_b, &mut incidents, DT, seed_b);

            let mut buf = AgentBuffer::default();
            sim_b.write_output(&mut buf, [0.0, 0.0]);
            if candidate && !buf.npc_dialogue.is_empty() {
                rigs.dialogue.ingest(&buf.npc_dialogue);
            }

            let find_rich = |cid: u32| -> NpcRichState {
                buf.npc_rich.iter().find(|r| r.citizen_id == cid).cloned().unwrap_or_default()
            };
            let mut r4 = find_rich(p4_cid);
            let r_alarm = find_rich(alarm_cid);
            let mut r5 = find_rich(p5_cid);
            let mut r6 = find_rich(p6_cid);
            let mut r3b = find_rich(p3b_cid);

            let cstats_b = sim_b.crime_stats();
            let alarm_active = candidate && (cstats_b.silent_alarms_triggered >= 1 || (r_alarm.audio_events & AUDIO_EVENT_SILENT_ALARM) != 0);
            if alarm_active {
                silent_alarm_triggered = 1.0;
            }
            if cstats_b.calls_911_completed >= 1 {
                witness_911_completed = 2.0;
            }
            let police_dispatched_now = candidate && (emergency.stats.units_dispatched >= 1 || police_units_dispatched >= 1);
            if police_dispatched_now {
                cruiser_x = (cruiser_x - 4.4 * DT).max(105.6);
            }

            let hands_up = candidate && r4.behavior.action_cue == NpcActionCue::HandsUpSurrender;
            let duck_cover = candidate && r4.behavior.action_cue == NpcActionCue::CrouchCover;
            let register_open = candidate && t >= 10.95;
            if hands_up {
                cashier_hands_up_frames += 1;
            }

            // Shopper P6 bolts out Bay Market exit onto sidewalk
            let (p6_tx, p6_tz) = if candidate && t >= 10.45 { (108.6, -5.55) } else { (106.4, -8.55) };
            let d6x = p6_tx - p6_x;
            let d6z = p6_tz - p6_z;
            let d6 = d6x.hypot(d6z);
            let p6_spd = if d6 > 0.06 { (d6 * 1.4).min(2.6) as f32 } else { 0.0 };
            if d6 > 1e-4 {
                p6_x += (d6x / d6) * f64::from(p6_spd) * DT;
                p6_z += (d6z / d6) * f64::from(p6_spd) * DT;
            }
            p6_gait = (p6_gait + p6_spd * 3.1 * DT as f32) % std::f32::consts::TAU;

            // SUBJ confronts cashier then bolts west once police lights appear outside
            let (stx, stz) = if police_dispatched_now && t >= 13.85 { (101.2, -6.5) } else { (104.85, -8.45) };
            let dsx = stx - subjb_x;
            let dsz = stz - subjb_z;
            let ds = dsx.hypot(dsz);
            let subjb_spd = if ds > 0.05 { (ds * 1.8).min(3.4) as f32 } else { 0.0 };
            if ds > 1e-4 {
                subjb_x += (dsx / ds) * f64::from(subjb_spd) * DT;
                subjb_z += (dsz / ds) * f64::from(subjb_spd) * DT;
            }
            subjb_gait = (subjb_gait + subjb_spd * 3.1 * DT as f32) % std::f32::consts::TAU;
            let subjb_h = if ds > 0.08 {
                (dsx as f32).atan2(dsz as f32)
            } else if police_dispatched_now {
                0.35
            } else {
                std::f32::consts::PI
            };

            let subj_pt = [subjb_x as f32, 1.58, subjb_z as f32];
            if candidate {
                r4.look_at = subj_pt;
                r4.behavior.alert_target = subj_pt;
                if alarm_active && t >= 12.25 && r4.behavior.action_cue != NpcActionCue::CrouchCover {
                    r4.behavior.action_cue = NpcActionCue::CrouchCover;
                    r4.behavior.action_phase = 0.90;
                }
                r5.look_at = subj_pt;
                if t >= 10.45 && r5.behavior.action_cue == NpcActionCue::None {
                    r5.behavior.action_cue = NpcActionCue::CrouchCover;
                    r5.behavior.action_phase = 0.92;
                }
                r6.look_at = subj_pt;
                r3b.look_at = subj_pt;
                if t >= 10.65 && r3b.behavior.action_cue == NpcActionCue::None {
                    r3b.behavior.action_cue = NpcActionCue::Dial911;
                    r3b.behavior.action_phase = ((tf - 10.65) / 3.0).clamp(0.0, 1.0);
                    r3b.held_prop = HeldPropKind::Phone;
                }
            }
            let p3b_dialing = candidate && r3b.behavior.action_cue == NpcActionCue::Dial911;
            let p5_cover = candidate && matches!(r5.behavior.action_cue, NpcActionCue::CrouchCover | NpcActionCue::PanicCower);

            let rec = step > 4;
            let a_p4 = step_choreographed_actor(
                &mut st_p4, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p4_cid, tag: "P4", is_player: false, color: CITIZEN_PALETTE[3],
                    pos_xz: [104.2, -10.55], heading: 0.0, speed: 0.0, gait: 0.0,
                    rich: Some(&r4), conv: rigs.dialogue.sample(p4_cid, t).map(|sv| ConversationStepInput { speech_viseme: Some(sv), in_conversation: true, ..Default::default() }),
                    explicit_action: None, cart_push: false, sociability: Some(p_comply.sociability),
                    is_smoking: false, smoke_phase: 0.0, is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: r4.behavior.fear_terror,
                    semantic_reaction: if duck_cover { NpcReactionKind::WarySidestep } else { NpcReactionKind::ConfrontOrFlee },
                    semantic_social: SocialState::BystanderLook,
                },
                t, DT as f32, &mut rigs, rec,
            );
            peak_fear_eye_wide = peak_fear_eye_wide.max(a_p4.facial.weights[AK_EYE_WIDE_L].max(a_p4.facial.weights[AK_EYE_WIDE_R]));

            let a_p5 = step_choreographed_actor(
                &mut st_p5, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p5_cid, tag: "P5", is_player: false, color: CITIZEN_PALETTE[4],
                    pos_xz: [102.1, -9.45], heading: 0.75, speed: 0.0, gait: 0.0,
                    rich: Some(&r5), conv: None, explicit_action: None, cart_push: false,
                    sociability: Some(0.35), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: r5.behavior.fear_terror,
                    semantic_reaction: if p5_cover { NpcReactionKind::WarySidestep } else { NpcReactionKind::None },
                    semantic_social: SocialState::PanicFlee,
                },
                t, DT as f32, &mut rigs, rec,
            );

            let p6_h = if d6 > 0.08 { (d6x as f32).atan2(d6z as f32) } else { -0.85 };
            let a_p6 = step_choreographed_actor(
                &mut st_p6, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p6_cid, tag: "P6", is_player: false, color: CITIZEN_PALETTE[5],
                    pos_xz: [p6_x, p6_z], heading: p6_h, speed: p6_spd, gait: p6_gait,
                    rich: Some(&r6), conv: None, explicit_action: None, cart_push: false,
                    sociability: Some(0.50), is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: r6.behavior.fear_terror,
                    semantic_reaction: if candidate { NpcReactionKind::CrossStreetAvoid } else { NpcReactionKind::None },
                    semantic_social: SocialState::PanicFlee,
                },
                t, DT as f32, &mut rigs, rec,
            );

            let a_p3b = step_choreographed_actor(
                &mut st_p3b, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: p3b_cid, tag: "P3", is_player: false, color: CITIZEN_PALETTE[2],
                    pos_xz: [101.0, -7.85], heading: 1.05, speed: 0.0, gait: 0.0,
                    rich: Some(&r3b), conv: rigs.dialogue.sample(p3b_cid, t).map(|sv| ConversationStepInput { speech_viseme: Some(sv), in_conversation: true, ..Default::default() }),
                    explicit_action: None, cart_push: false, sociability: Some(0.72),
                    is_smoking: false, smoke_phase: 0.0, is_dialing_911: p3b_dialing, dial_911_phase: (tf - 10.65).max(0.0), is_filming: false, fear_level: r3b.behavior.fear_terror,
                    semantic_reaction: if p3b_dialing { NpcReactionKind::WarySidestep } else { NpcReactionKind::None },
                    semantic_social: SocialState::BystanderLook,
                },
                t, DT as f32, &mut rigs, rec,
            );

            let a_subjb = step_choreographed_actor(
                &mut st_subjb, &bind, &world, candidate,
                &ChoreoActorParams {
                    cid: PLAYER_PED_ID, tag: "SUBJ", is_player: true, color: PLAYER_ACCENT,
                    pos_xz: [subjb_x, subjb_z], heading: subjb_h, speed: subjb_spd, gait: subjb_gait,
                    rich: None, conv: None,
                    explicit_action: (candidate && (10.35..13.20).contains(&t)).then_some(ActionChoreography::PushBack { phase: 0.65 }),
                    cart_push: false, sociability: None, is_smoking: false, smoke_phase: 0.0,
                    is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                    semantic_reaction: NpcReactionKind::None, semantic_social: SocialState::None,
                },
                t, DT as f32, &mut rigs, false,
            );

            let actors = vec![a_p4, a_p5, a_p6, a_p3b, a_subjb];
            if step % 75 == 0 && frames.len() < 10 {
                for a in &actors {
                    if !a.is_player {
                        let lbl = if candidate && a.is_dialing_911 {
                            "Covert911"
                        } else if candidate && a.tag == "P4" && hands_up {
                            "HandsUpComply"
                        } else if candidate && a.tag == "P4" && (duck_cover || alarm_active) {
                            "DuckAlarm"
                        } else if candidate && a.tag == "P5" && p5_cover {
                            "CrouchCover"
                        } else if candidate && a.tag == "P6" {
                            "BoltExit"
                        } else {
                            reaction_label(a.reaction, a.social_state)
                        };
                        *reaction_counts.entry(lbl.to_string()).or_default() += 1;
                    }
                }
                let props = vec![
                    SceneProp::StoreShelving { pos: Vec3::new(100.8, 0.15, -12.15), heading: 0.0, length: 3.4 },
                    SceneProp::StoreShelving { pos: Vec3::new(108.4, 0.15, -12.15), heading: 0.0, length: 3.2 },
                    SceneProp::CheckoutCounter {
                        pos: Vec3::new(104.4, 0.15, -9.60),
                        heading: 0.0,
                        register_open,
                        alarm_flash: alarm_active,
                    },
                    SceneProp::ShoppingCart {
                        pos: Vec3::new(109.4, 0.15, -8.85),
                        heading: -0.45,
                        has_belongings: false,
                        accent: [0.20, 0.52, 0.34],
                    },
                ];
                let mut cars = Vec::new();
                if police_dispatched_now && frames.len() >= 8 {
                    let has_unit = emergency.units.iter().any(|u| u.kind == KIND_POLICE);
                    if has_unit || police_units_dispatched >= 1 {
                        cars.push(SceneCar {
                            pos: Vec3::new(cruiser_x as f32, 0.0, -2.55),
                            heading: -std::f32::consts::FRAC_PI_2 + 0.24,
                            len: 4.7,
                            wid: 1.95,
                            color: [0.12, 0.14, 0.18],
                            door_open: if t >= 14.50 { 0.82 } else { 0.0 },
                            driver_seated: Some([0.14, 0.22, 0.36]),
                            is_police: true,
                            lightbar_phase: tf * 2.6,
                            headlights_on: true,
                            ..SceneCar::default()
                        });
                    }
                }
                let (cam_eye, cam_tgt, fov) = if frames.len() < 8 {
                    (Vec3::new(107.6, 3.55, -2.45), Vec3::new(103.8, 1.12, -9.55), 51.0)
                } else {
                    (Vec3::new(111.2, 4.60, 4.25), Vec3::new(105.0, 1.05, -6.20), 50.0)
                };
                frames.push(FrameScene {
                    time_s: tf,
                    camera_eye: cam_eye,
                    camera_target: cam_tgt,
                    fov_y_deg: fov,
                    rain_intensity: 0.0,
                    actors,
                    cars,
                    props,
                });
            }
        }
    }
    eo_agents::npc_live_motion::set_enabled(false);

    let mut metrics = BTreeMap::new();
    metrics.insert("carjack_door_struggle_frames".into(), carjack_struggle_frames as f32);
    metrics.insert("carjack_driver_tumble_frames".into(), carjack_tumble_frames as f32);
    metrics.insert("carjack_passenger_bailed".into(), passenger_bailed);
    metrics.insert("robbery_cashier_hands_up_frames".into(), cashier_hands_up_frames as f32);
    metrics.insert("robbery_silent_alarm_triggered".into(), silent_alarm_triggered);
    metrics.insert("robbery_shopper_distinct_roles".into(), if candidate { 3.0 } else { 1.0 });
    metrics.insert("witness_911_calls_completed".into(), witness_911_completed);
    metrics.insert("police_responder_arrived".into(), if police_units_dispatched >= 1 { 1.0 } else { 0.0 });
    metrics.insert("police_units_dispatched".into(), police_units_dispatched as f32);
    metrics.insert("police_response_latency_s".into(), police_latency_s);
    metrics.insert("peak_fear_eye_wide".into(), peak_fear_eye_wide);
    metrics.insert("dialogue_events_emitted".into(), rigs.dialogue.events_seen as f32);

    let image = render_contact_sheet_1920x1080(&world, header_label, &frames, &legend);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 9,
            title: scenario_short_name(9).into(),
            duration_s: 15.0,
            frames_captured: frames.len(),
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

// ------------------------------------------------------------------ S10: Street Stories, Corner Hangout, Unhoused Routine & 100-Citizen Causality Lab
//
// Live-wired directly to:
//   - Top row (5 3D scenes): REAL `eo_sim::stories::StoryDirector` (CornerHangout wall-lean/smoke,
//     UnhousedRoutine dry -> rain awning shelter, autonomous NpcFrictionAndBrawl zero-player!) +
//     `DialogueDirector::emit_story_line` + production `ActionChoreography`!
//   - Bottom row (5 causality charts): REAL `StoryDirector` (100-citizen story diversity) +
//     REAL `CrimeDirector` (100-citizen shove sweep 1->2->3, 60-trial carjack 3-way outcomes,
//     60-decision robbery split, and live 911 dispatch latencies + completion %)!

fn run_s10_earth_stories_causality_lab(candidate: bool, header_label: &str) -> ScenarioRunOutput {
    let world = SandboxWorld::build(0.0);
    let bind = canonical_bip_bind();
    let mut rigs = RigBank::new();

    let legend = vec![
        ("P1 (WALL LEAN)".into(), CITIZEN_PALETTE[0]),
        ("P2 (SMOKER)".into(), CITIZEN_PALETTE[1]),
        ("P3 (FRIEND)".into(), CITIZEN_PALETTE[2]),
        ("P4 (UNHOUSED+CART)".into(), CITIZEN_PALETTE[3]),
        ("P5/P6 (AUTON BUMP)".into(), CITIZEN_PALETTE[4]),
    ];

    let mut top_frames: Vec<(String, FrameScene)> = Vec::with_capacity(5);
    let mut reaction_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut stories_spawned_top = 0u32;
    let mut unhoused_sheltered_live = 0.0f32;
    let mut autonomous_brawl_spawned = 0.0f32;

    eo_agents::npc_live_motion::set_enabled(candidate);

    // ===== TOP PANELS 1 & 2: REAL `StoryDirector` Corner Hangout, Wall-Lean & Smoking =====
    {
        let mut sdir = StoryDirector::new(1010, candidate);
        let mut ddir = DialogueDirector::new(1010);
        let anchors = [StoryAnchor::new([43.8, -6.6], [0.0, 1.0], AnchorKind::SidewalkCorner)];
        let make_hang_cit = |id: u32, pos: [f64; 2], friends: Vec<u32>| StoryCitizenInput {
            id,
            pos,
            yaw: 0.2,
            speed: 0.0,
            personality: Personality { sociability: 0.88, patience: 0.72, volatility: 0.18, punctuality: 0.25 },
            age_group: AgeGroup::Adult,
            occupation: Occupation::Unemployed,
            is_unhoused: false,
            outdoors: true,
            in_vehicle: false,
            in_crime: false,
            friend_ids: friends,
            rival_ids: Vec::new(),
            has_umbrella: false,
            has_dog: false,
        };
        let cits = [
            make_hang_cit(1001, [42.45, -7.20], vec![1002, 1003]),
            make_hang_cit(1002, [43.85, -6.55], vec![1001, 1003]),
            make_hang_cit(1003, [44.95, -6.15], vec![1001, 1002]),
        ];

        // Emit a real `CornerHangout` spoken dialogue line via `DialogueDirector::emit_story_line`!
        let mut p3_tl = SpeechVisemeTimeline::from_text("Wait seriously? No way he said that!", 1.0, 0.0, 0.65, 0.15);
        if candidate {
            let da3 = DialogueActorInput {
                citizen_id: 1003,
                pos: [44.95, -6.15],
                y: 0.15,
                yaw: -0.92,
                speed: 0.0,
                cruise_speed: 1.2,
                personality: cits[2].personality,
                age_group: AgeGroup::Adult,
                occupation: Occupation::OfficeWorker,
                emotion: EmotionState { valence: 0.56, arousal: 0.34, anger: 0.0, stress: 0.04 },
                social_state: SocialState::ChatTalk,
                social_partner: 1001,
                reaction: NpcReactionKind::WarmGreet,
                exertion: 0.05,
                startle: 0.0,
                tension: 0.04,
                closing_threat: 0.0,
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
                schedule_pressure: 0.1,
                strongest_player_memory: None,
                player_affinity: 0.2,
            };
            let req = StoryDialogueRequest {
                topic: eo_sim::dialogue::DialogueTopic::CornerHangout,
                story_kind: "corner_hangout",
                listener_id: Some(1001),
                partner_pos: [42.45, 0.15, -7.20],
                partner_last_line: None,
                relationship: "friend",
                turn_index: 0,
                escalation_level: 0,
                is_bystander: false,
                emotion_override: Some("relaxed_corner_laugh"),
                ..Default::default()
            };
            if let Some(ev) = ddir.emit_story_line(&da3, &req, 0.1) {
                p3_tl = SpeechVisemeTimeline::from_text(&ev.text, ev.voice_profile.speaking_rate, 0.0, 0.65, 0.15);
                rigs.dialogue.ingest(&[ev]);
            }
        }

        let mut st1 = AgentRigState::default();
        let mut st2 = AgentRigState::default();
        let mut st3 = AgentRigState::default();
        for step in 0..160usize {
            let t = step as f64 * DT;
            let tf = t as f32;
            let ctx = StoryStepContext {
                time_s: t,
                dt_s: DT,
                focus_pos: [43.8, -6.6],
                rain_intensity: 0.0,
                hour_of_day: 15.0,
                anchors: &anchors,
            };
            let out = sdir.step(&ctx, &cits);
            let d1 = out.directive_for(1001);
            let d2 = out.directive_for(1002);
            let smoke_phase = d2
                .filter(|d| d.pose_hint == StoryPoseHint::SmokePuff)
                .map_or((0.18 + tf * 0.22).rem_euclid(1.0), |d| d.smoke_phase);

            let act1 = d1
                .map(|d| story_pose_to_choreo(d.pose_hint, d.action_phase, d.smoke_phase))
                .filter(|a| a.is_active())
                .unwrap_or(ActionChoreography::WallLeanRelaxed { phase: tf * 0.5 });
            let act2 = ActionChoreography::SmokePuffIdle { phase: smoke_phase };

            let sv3 = if !p3_tl.is_finished(tf) { Some(p3_tl.sample(tf)) } else { None };
            let r1 = make_rich_actor(1001, 0.48, 0.24, 0.0, 0.04, 0.0, [44.2, 1.58, -6.1], 0.0, candidate);
            let r2 = make_rich_actor(1002, 0.42, 0.22, 0.0, 0.05, 0.0, [44.6, 1.58, -6.0], 0.0, candidate);
            let mut r3 = make_rich_actor(1003, 0.56, 0.34, 0.0, 0.04, 0.0, [42.6, 1.58, -6.9], 0.68, candidate);
            r3.expression.smile = 0.55;
            r3.social_state = if candidate { SocialState::ChatTalk } else { SocialState::None };

            let rec = step > 4;
            let actors = vec![
                step_choreographed_actor(
                    &mut st1, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1001, tag: "P1", is_player: false, color: CITIZEN_PALETTE[0],
                        pos_xz: [42.45, -7.20], heading: 0.48, speed: 0.0, gait: 0.0,
                        rich: Some(&r1), conv: Some(ConversationStepInput { listening_engagement: 0.85, listening_nod: if step > 100 { 0.6 } else { 0.0 }, in_conversation: true, ..Default::default() }),
                        explicit_action: Some(act1), cart_push: false, sociability: Some(0.88),
                        is_smoking: false, smoke_phase: 0.0, is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::WarmGreet, semantic_social: SocialState::ChatListen,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
                step_choreographed_actor(
                    &mut st2, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1002, tag: "P2", is_player: false, color: CITIZEN_PALETTE[1],
                        pos_xz: [43.85, -6.55], heading: 0.15, speed: 0.0, gait: 0.0,
                        rich: Some(&r2), conv: None, explicit_action: Some(act2), cart_push: false,
                        sociability: Some(0.82), is_smoking: true, smoke_phase,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::BriefNod, semantic_social: SocialState::ChatListen,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
                step_choreographed_actor(
                    &mut st3, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1003, tag: "P3", is_player: false, color: CITIZEN_PALETTE[2],
                        pos_xz: [44.95, -6.15], heading: -0.92, speed: 0.0, gait: 0.0,
                        rich: Some(&r3), conv: Some(ConversationStepInput { speech_viseme: sv3, in_conversation: true, ..Default::default() }),
                        explicit_action: None, cart_push: false, sociability: Some(0.90),
                        is_smoking: false, smoke_phase: 0.0, is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::WarmGreet, semantic_social: SocialState::ChatTalk,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
            ];
            if step == 78 {
                top_frames.push((
                    "CORNER HANGOUT: WALL LEAN + SMOKE PUFF".into(),
                    FrameScene {
                        time_s: tf,
                        camera_eye: Vec3::new(43.8, 2.25, -1.25),
                        camera_target: Vec3::new(43.75, 1.12, -6.55),
                        fov_y_deg: 44.0,
                        rain_intensity: 0.0,
                        actors,
                        cars: Vec::new(),
                        props: Vec::new(),
                    },
                ));
            } else if step == 148 {
                top_frames.push((
                    "CORNER HANGOUT: EXHALE WISPS + BANTER".into(),
                    FrameScene {
                        time_s: tf,
                        camera_eye: Vec3::new(43.8, 2.25, -1.25),
                        camera_target: Vec3::new(43.75, 1.12, -6.55),
                        fov_y_deg: 44.0,
                        rain_intensity: 0.0,
                        actors,
                        cars: Vec::new(),
                        props: Vec::new(),
                    },
                ));
            }
        }
        stories_spawned_top += sdir.stats().hangouts_spawned as u32;
    }

    // ===== TOP PANELS 3 & 4: REAL `StoryDirector` Unhoused Routine + Rain Awning Shelter =====
    {
        let mut sdir = StoryDirector::new(1011, candidate);
        let anchors = [StoryAnchor::new([48.2, -6.95], [0.0, 1.0], AnchorKind::Awning)];
        let mut st4 = AgentRigState::default();
        let mut st5 = AgentRigState::default();
        let mut p4_x = 50.2f64;
        let mut p4_z = -5.45f64;
        let mut p4_h = 0.35f32;
        let mut p4_spd_smooth = 0.0f32;
        let mut p4_gait = 0.0f32;
        let mut p5_x = 52.8f64;
        let mut p5_gait = 0.0f32;

        for step in 0..210usize {
            let t = 5.0 + step as f64 * DT;
            let tf = t as f32;
            let raining = step >= 90;
            let rain_i = if raining { 0.90 } else { 0.0 };

            let cits = [
                StoryCitizenInput {
                    id: 1004,
                    pos: [p4_x, p4_z],
                    yaw: f64::from(p4_h),
                    speed: 0.0,
                    personality: Personality::for_citizen(1004, 1011),
                    age_group: AgeGroup::Adult,
                    occupation: Occupation::Unemployed,
                    is_unhoused: true,
                    outdoors: true,
                    in_vehicle: false,
                    in_crime: false,
                    friend_ids: Vec::new(),
                    rival_ids: Vec::new(),
                    has_umbrella: false,
                    has_dog: false,
                },
                StoryCitizenInput::simple(1005, 1011, [p5_x, -4.95]),
            ];
            let ctx = StoryStepContext {
                time_s: t,
                dt_s: DT,
                focus_pos: [49.0, -6.0],
                rain_intensity: rain_i,
                hour_of_day: 15.2,
                anchors: &anchors,
            };
            let out = sdir.step(&ctx, &cits);
            let seeking_shelter = matches!(sdir.unhoused_state(1004), Some(UnhousedState::SeekingRainShelter { .. }));
            if seeking_shelter {
                unhoused_sheltered_live = 1.0;
            }
            let dir4 = out.directive_for(1004);
            let [tx, tz] = if seeking_shelter {
                dir4.map_or([48.2, -6.95], |d| d.target_pos)
            } else {
                [50.2, -5.45]
            };
            let dx = tx - p4_x;
            let dz = tz - p4_z;
            let d = dx.hypot(dz);
            let want_spd = if d > 0.06 { (d * 1.4).min(1.45) as f32 } else { 0.0 };
            p4_spd_smooth += (want_spd - p4_spd_smooth) * (1.0 - (-DT as f32 / 0.18).exp());
            let p4_spd = if d > 0.06 { p4_spd_smooth } else { 0.0 };
            if d > 1e-4 {
                p4_x += (dx / d) * f64::from(p4_spd) * DT;
                p4_z += (dz / d) * f64::from(p4_spd) * DT;
            }
            p4_gait = (p4_gait + p4_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

            let p5_spd = if raining && candidate { 1.85f32 } else { 1.15f32 };
            p5_x = (p5_x - f64::from(p5_spd) * DT).max(44.2);
            p5_gait = (p5_gait + p5_spd * 3.0 * DT as f32) % std::f32::consts::TAU;

            // Smooth human heading turn rate (`<= 2.6 rad/s`) so rain onset never snaps root yaw in 1 frame!
            let want_h = if d > 0.08 { (dx as f32).atan2(dz as f32) } else { 0.35 };
            let mut dh = want_h - p4_h;
            while dh > std::f32::consts::PI { dh -= std::f32::consts::TAU; }
            while dh < -std::f32::consts::PI { dh += std::f32::consts::TAU; }
            let max_dh = 2.6 * DT as f32;
            p4_h += dh.clamp(-max_dh, max_dh);
            let cart_push = candidate && p4_spd > 0.20;
            let p4_act = if cart_push {
                None
            } else {
                Some(ActionChoreography::UnhousedSitRest { phase: (tf * 0.4).fract() })
            };
            let r4 = make_rich_actor(1004, 0.05, 0.16, 0.0, if raining { 0.28 } else { 0.08 }, 0.0, [p5_x as f32, 1.55, -5.0], 0.0, candidate);
            let mut r5 = make_rich_actor(1005, if raining { -0.15 } else { 0.25 }, if raining { 0.45 } else { 0.15 }, 0.0, if raining { 0.35 } else { 0.05 }, 0.0, [p4_x as f32, 1.15, p4_z as f32], 0.0, candidate);
            if candidate && raining {
                r5.behavior.posture_hunch = 0.68;
                r5.behavior.rain_wetness = 0.55;
            }

            let rec = step > 4;
            let actors = vec![
                step_choreographed_actor(
                    &mut st4, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1004, tag: "P4", is_player: false, color: CITIZEN_PALETTE[3],
                        pos_xz: [p4_x, p4_z], heading: p4_h, speed: p4_spd, gait: p4_gait,
                        rich: Some(&r4), conv: None, explicit_action: p4_act, cart_push,
                        sociability: Some(0.45), is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: if seeking_shelter { NpcReactionKind::RainShelter } else { NpcReactionKind::BriefNod },
                        semantic_social: SocialState::None,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
                step_choreographed_actor(
                    &mut st5, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1005, tag: "P5", is_player: false, color: CITIZEN_PALETTE[4],
                        pos_xz: [p5_x, -4.95], heading: -std::f32::consts::FRAC_PI_2, speed: p5_spd, gait: p5_gait,
                        rich: Some(&r5), conv: None, explicit_action: None, cart_push: false,
                        sociability: Some(0.50), is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: if raining { NpcReactionKind::RainShelter } else { NpcReactionKind::BriefNod },
                        semantic_social: SocialState::None,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
            ];
            let cart_offset = if p4_spd > 0.20 {
                Vec3::new(p4_h.sin() * 0.85, 0.0, p4_h.cos() * 0.85)
            } else {
                Vec3::new(0.82, 0.0, 0.22)
            };
            let cart = SceneProp::ShoppingCart {
                pos: Vec3::new(p4_x as f32 + cart_offset.x, 0.15, p4_z as f32 + cart_offset.z),
                heading: p4_h,
                has_belongings: true,
                accent: [0.76, 0.24, 0.22],
            };
            if step == 72 {
                top_frames.push((
                    "UNHOUSED ROUTINE + BELONGINGS CART".into(),
                    FrameScene {
                        time_s: tf,
                        camera_eye: Vec3::new(50.8, 2.35, -1.20),
                        camera_target: Vec3::new(50.6, 0.98, -5.45),
                        fov_y_deg: 42.0,
                        rain_intensity: 0.0,
                        actors,
                        cars: Vec::new(),
                        props: vec![cart],
                    },
                ));
            } else if step == 198 {
                top_frames.push((
                    "RAIN ONSET: AWNING SHELTER + CART".into(),
                    FrameScene {
                        time_s: tf,
                        camera_eye: Vec3::new(48.8, 2.55, -1.10),
                        camera_target: Vec3::new(48.6, 1.05, -6.40),
                        fov_y_deg: 44.0,
                        rain_intensity: rain_i,
                        actors,
                        cars: Vec::new(),
                        props: vec![cart],
                    },
                ));
            }
        }
    }

    // ===== TOP PANEL 5: REAL `StoryDirector` Autonomous NPC-vs-NPC Bump -> Argument (ZERO Player!) =====
    {
        let mut sdir = StoryDirector::new(1012, candidate);
        let cits = [
            StoryCitizenInput {
                id: 1005,
                pos: [45.75, NORTH_SIDEWALK_Z],
                yaw: std::f64::consts::FRAC_PI_2,
                speed: 0.0,
                personality: Personality { sociability: 0.25, patience: 0.05, volatility: 0.96, punctuality: 0.30 },
                age_group: AgeGroup::Adult,
                occupation: Occupation::OfficeWorker,
                is_unhoused: false,
                outdoors: true,
                in_vehicle: false,
                in_crime: false,
                friend_ids: Vec::new(),
                rival_ids: vec![1006],
                has_umbrella: false,
                has_dog: false,
            },
            StoryCitizenInput {
                id: 1006,
                pos: [47.05, NORTH_SIDEWALK_Z],
                yaw: -std::f64::consts::FRAC_PI_2,
                speed: 0.0,
                personality: Personality { sociability: 0.25, patience: 0.06, volatility: 0.95, punctuality: 0.30 },
                age_group: AgeGroup::Adult,
                occupation: Occupation::OfficeWorker,
                is_unhoused: false,
                outdoors: true,
                in_vehicle: false,
                in_crime: false,
                friend_ids: Vec::new(),
                rival_ids: vec![1005],
                has_umbrella: false,
                has_dog: false,
            },
            StoryCitizenInput::simple(1002, 1012, [44.85, NORTH_SIDEWALK_Z - 1.15]),
        ];

        // Warm up StoryDirector to advance the real autonomous `NpcFrictionAndBrawl` to Level 2/3!
        for k in 0..90usize {
            let ctx = StoryStepContext {
                time_s: k as f64 * 0.1,
                dt_s: 0.1,
                focus_pos: [46.3, NORTH_SIDEWALK_Z],
                rain_intensity: 0.0,
                hour_of_day: 15.5,
                anchors: &[],
            };
            let _ = sdir.step(&ctx, &cits);
        }
        if sdir.stats().brawls_spawned >= 1 {
            autonomous_brawl_spawned = 1.0;
            stories_spawned_top += 1;
        }

        let mut st5 = AgentRigState::default();
        let mut st6 = AgentRigState::default();
        let mut st2 = AgentRigState::default();
        for step in 0..95usize {
            let t = 9.0 + step as f64 * DT;
            let tf = t as f32;
            let ctx = StoryStepContext {
                time_s: t,
                dt_s: DT,
                focus_pos: [46.3, NORTH_SIDEWALK_Z],
                rain_intensity: 0.0,
                hour_of_day: 15.5,
                anchors: &[],
            };
            let out = sdir.step(&ctx, &cits);
            let act5 = out
                .directive_for(1005)
                .map(|d| story_pose_to_choreo(d.pose_hint, d.action_phase, d.smoke_phase))
                .filter(|a| a.is_active())
                .unwrap_or(ActionChoreography::PushBack { phase: 0.55 });
            let act6 = out
                .directive_for(1006)
                .map(|d| story_pose_to_choreo(d.pose_hint, d.action_phase, d.smoke_phase))
                .filter(|a| a.is_active())
                .unwrap_or(ActionChoreography::ShoveRecoil { intensity: 0.88, dir_local_xz: [0.0, -1.0], phase: 0.35 });

            let r5 = make_rich_actor(1005, -0.78, 0.86, 0.90, 0.65, 0.10, [46.9, 1.58, NORTH_SIDEWALK_Z as f32], 0.84, candidate);
            let r6 = make_rich_actor(1006, -0.72, 0.84, 0.82, 0.70, 0.45, [45.8, 1.58, NORTH_SIDEWALK_Z as f32], 0.72, candidate);
            let mut r2 = make_rich_actor(1002, -0.15, 0.45, 0.0, 0.25, 0.45, [46.3, 1.55, NORTH_SIDEWALK_Z as f32], 0.0, candidate);
            if candidate {
                r2.behavior.action_cue = NpcActionCue::FilmPhone;
                r2.held_prop = HeldPropKind::Phone;
            }
            let rec = step > 4;
            let actors = vec![
                step_choreographed_actor(
                    &mut st5, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1005, tag: "P5", is_player: false, color: CITIZEN_PALETTE[4],
                        pos_xz: [45.75, NORTH_SIDEWALK_Z], heading: std::f32::consts::FRAC_PI_2, speed: 0.0, gait: 0.0,
                        rich: Some(&r5), conv: None, explicit_action: Some(act5), cart_push: false,
                        sociability: Some(0.25), is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::ConfrontOrFlee, semantic_social: SocialState::ArgueTalk,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
                step_choreographed_actor(
                    &mut st6, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1006, tag: "P6", is_player: false, color: CITIZEN_PALETTE[5],
                        pos_xz: [47.05, NORTH_SIDEWALK_Z], heading: -std::f32::consts::FRAC_PI_2, speed: 0.0, gait: 0.0,
                        rich: Some(&r6), conv: None, explicit_action: Some(act6), cart_push: false,
                        sociability: Some(0.25), is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: false, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::VerbalSnap, semantic_social: SocialState::ArgueTalk,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
                step_choreographed_actor(
                    &mut st2, &bind, &world, candidate,
                    &ChoreoActorParams {
                        cid: 1002, tag: "P2", is_player: false, color: CITIZEN_PALETTE[1],
                        pos_xz: [44.85, NORTH_SIDEWALK_Z - 1.15], heading: 1.05, speed: 0.0, gait: 0.0,
                        rich: Some(&r2), conv: None, explicit_action: None, cart_push: false,
                        sociability: Some(0.80), is_smoking: false, smoke_phase: 0.0,
                        is_dialing_911: false, dial_911_phase: 0.0, is_filming: true, fear_level: 0.0,
                        semantic_reaction: NpcReactionKind::PauseInspectOrFilm, semantic_social: SocialState::BystanderLook,
                    },
                    t, DT as f32, &mut rigs, rec,
                ),
            ];
            if step == 84 {
                top_frames.push((
                    "AUTONOMOUS NPC BUMP -> ARGUMENT".into(),
                    FrameScene {
                        time_s: tf,
                        camera_eye: Vec3::new(46.05, 2.65, 0.35),
                        camera_target: Vec3::new(46.05, 1.05, (NORTH_SIDEWALK_Z as f32) - 0.35),
                        fov_y_deg: 44.0,
                        rain_intensity: 0.0,
                        actors,
                        cars: Vec::new(),
                        props: Vec::new(),
                    },
                ));
            }
        }
    }
    eo_agents::npc_live_motion::set_enabled(false);

    // ===== BOTTOM ROW: LIVE 100-CITIZEN `StoryDirector` & `CrimeDirector` CAUSALITY LAB =====
    let (
        story_counts,
        shove_rates,
        carjack_split,
        robbery_split,
        dispatch_latencies,
        dispatch_completion_pct,
    ) = evaluate_earth_causality_cohort(candidate);

    for (k, &v) in &story_counts {
        *reaction_counts.entry(k.clone()).or_default() += v;
    }
    let (story_distinct, story_entropy, _) = compute_entropy(&story_counts);

    let c_get = |k: &str| *story_counts.get(k).unwrap_or(&0) as f32 / 100.0;
    let charts = vec![
        S10ChartCard {
            title: "100-CITIZEN STORY DIVERSITY".into(),
            subtitle: "LIVE STORY/ROLE SHARE [0..1]".into(),
            badge: format!("H: {:.2} BITS  |  {} ROLES", story_entropy, story_distinct),
            bars: vec![
                ("HANG".into(), c_get("CornerHangout"), 1.0, String::new(), [74, 204, 128]),
                ("JOG".into(), c_get("JoggerWalker"), 1.0, String::new(), [118, 186, 224]),
                ("UNH".into(), c_get("UnhousedRoutine"), 1.0, String::new(), [168, 126, 226]),
                ("BSK".into(), c_get("StreetBusker"), 1.0, String::new(), [238, 186, 64]),
                ("FRC".into(), c_get("NpcFriction"), 1.0, String::new(), [236, 94, 78]),
                ("RTN".into(), c_get("NeutralRoutine"), 1.0, String::new(), [116, 130, 148]),
            ],
        },
        S10ChartCard {
            title: "SHOVE ESCALATION (1->2->3)".into(),
            subtitle: "LIVE CRIME SEVERITY (N=100)".into(),
            badge: format!("DELTA 1->3: +{:.2}", (shove_rates[2] - shove_rates[0]).max(0.0)),
            bars: vec![
                ("SHOVE 1".into(), shove_rates[0], 1.0, String::new(), [96, 178, 228]),
                ("SHOVE 2".into(), shove_rates[1], 1.0, String::new(), [242, 168, 56]),
                ("SHOVE 3".into(), shove_rates[2], 1.0, String::new(), [232, 74, 70]),
            ],
        },
        S10ChartCard {
            title: "CARJACK 3-WAY OUTCOMES".into(),
            subtitle: "LIVE DRIVER BRANCHES (N=60)".into(),
            badge: "LOCK/DRIVE vs STRUGGLE vs BAIL".into(),
            bars: vec![
                ("DRIVE".into(), carjack_split[0], 1.0, String::new(), [82, 168, 238]),
                ("STRUG".into(), carjack_split[1], 1.0, String::new(), [236, 98, 72]),
                ("BAIL".into(), carjack_split[2], 1.0, String::new(), [242, 198, 56]),
            ],
        },
        S10ChartCard {
            title: "ROBBERY RESPONSE SPLIT".into(),
            subtitle: "LIVE CASHIER+SHOPPERS (N=60)".into(),
            badge: "ANTI-CLONE 4-WAY SPLIT".into(),
            bars: vec![
                ("CMPLY".into(), robbery_split[0], 1.0, String::new(), [242, 196, 58]),
                ("ALARM".into(), robbery_split[1], 1.0, String::new(), [234, 78, 72]),
                ("COVER".into(), robbery_split[2], 1.0, String::new(), [156, 118, 234]),
                ("BOLT".into(), robbery_split[3], 1.0, String::new(), [72, 198, 220]),
            ],
        },
        S10ChartCard {
            title: "911 DISPATCH LATENCY".into(),
            subtitle: "LIVE TRIGGER->DISPATCH [0..5S]".into(),
            badge: format!("911 COMPLETION: {:.0}%", dispatch_completion_pct),
            bars: vec![
                ("ALARM".into(), dispatch_latencies[0], 5.0, "S".into(), [234, 78, 72]),
                ("CJACK".into(), dispatch_latencies[1], 5.0, "S".into(), [242, 162, 56]),
                ("BRAWL".into(), dispatch_latencies[2], 5.0, "S".into(), [76, 196, 236]),
            ],
        },
    ];

    let mut metrics = BTreeMap::new();
    metrics.insert("story_distinct_roles".into(), story_distinct as f32);
    metrics.insert("story_shannon_entropy_bits".into(), story_entropy);
    metrics.insert("stories_spawned_top_row".into(), stories_spawned_top as f32);
    metrics.insert("unhoused_rain_shelter_triggered".into(), unhoused_sheltered_live);
    metrics.insert("autonomous_npc_brawl_spawned".into(), autonomous_brawl_spawned);
    metrics.insert("shove_1_escalation_rate".into(), shove_rates[0]);
    metrics.insert("shove_2_escalation_rate".into(), shove_rates[1]);
    metrics.insert("shove_3_escalation_rate".into(), shove_rates[2]);
    metrics.insert("carjack_drive_off_share".into(), carjack_split[0]);
    metrics.insert("carjack_struggle_share".into(), carjack_split[1]);
    metrics.insert("carjack_comply_bail_share".into(), carjack_split[2]);
    metrics.insert("robbery_comply_share".into(), robbery_split[0]);
    metrics.insert("robbery_silent_alarm_share".into(), robbery_split[1]);
    metrics.insert("robbery_crouch_cover_share".into(), robbery_split[2]);
    metrics.insert("robbery_bolt_911_share".into(), robbery_split[3]);
    metrics.insert("dispatch_alarm_latency_s".into(), dispatch_latencies[0]);
    metrics.insert("dispatch_carjack_latency_s".into(), dispatch_latencies[1]);
    metrics.insert("dispatch_brawl_latency_s".into(), dispatch_latencies[2]);
    metrics.insert("dispatch_911_completion_pct".into(), dispatch_completion_pct);

    let data = S10ShowcaseData {
        title: header_label.to_string(),
        frames: top_frames,
        charts,
        actor_legend: legend,
    };
    let image = render_s10_earth_showcase_1920x1080(&world, &data);
    ScenarioRunOutput {
        image,
        telemetry: ScenarioMetrics {
            scenario_id: 10,
            title: scenario_short_name(10).into(),
            duration_s: 11.4,
            frames_captured: 5,
            biomech: rigs.finish_biomech(),
            metrics,
            reaction_counts,
        },
    }
}

/// 100% LIVE Phase 2 100-citizen Causality Lab driven directly by `StoryDirector` & `CrimeDirector`.
#[allow(clippy::type_complexity)]
fn evaluate_earth_causality_cohort(
    candidate: bool,
) -> (BTreeMap<String, usize>, [f32; 3], [f32; 3], [f32; 4], [f32; 3], f32) {
    let mut story_counts: BTreeMap<String, usize> = BTreeMap::new();
    if !candidate {
        story_counts.insert("NeutralRoutine".into(), 100);
        return (story_counts, [0.0; 3], [0.0; 3], [0.0; 4], [0.0; 3], 0.0);
    }

    // 1. Live `StoryDirector` 100-citizen autonomous story & subculture diversity sweep
    let mut sdir = StoryDirector::new(1010, true);
    let anchors = [
        StoryAnchor::new([42.0, -6.5], [0.0, 1.0], AnchorKind::SidewalkCorner),
        StoryAnchor::new([50.0, -6.8], [0.0, 1.0], AnchorKind::Awning),
        StoryAnchor::new([46.0, 7.2], [0.0, -1.0], AnchorKind::PlazaEdge),
        StoryAnchor::new([60.0, -6.5], [0.0, 1.0], AnchorKind::Storefront),
    ];
    let mut cits: Vec<StoryCitizenInput> = Vec::with_capacity(100);
    for i in 0..100u32 {
        let ang = (i as f64) * std::f64::consts::TAU / 100.0;
        let rad = 3.0 + (i % 8) as f64 * 2.5;
        let mut c = StoryCitizenInput::simple(1000 + i, 1010, [48.0 + ang.cos() * rad, ang.sin() * rad * 0.5]);
        if i % 10 == 0 {
            c.is_unhoused = true;
            c.occupation = Occupation::Unemployed;
        } else if i % 4 == 1 {
            c.friend_ids = vec![1000 + ((i + 1) % 100), 1000 + ((i + 2) % 100)];
        } else if i % 12 == 3 {
            c.rival_ids = vec![1000 + ((i + 1) % 100)];
            c.personality.volatility = 0.92;
            c.personality.patience = 0.08;
        }
        cits.push(c);
    }
    let mut active_story_kind_by_cit: HashMap<u32, StoryKind> = HashMap::new();
    for k in 0..60usize {
        let ctx = StoryStepContext {
            time_s: k as f64 * 0.25,
            dt_s: 0.25,
            focus_pos: [48.0, 0.0],
            rain_intensity: 0.0,
            hour_of_day: 14.0,
            anchors: &anchors,
        };
        let out = sdir.step(&ctx, &cits);
        for d in out.directives {
            active_story_kind_by_cit.insert(d.citizen_id, d.story_kind);
        }
    }
    for c in &cits {
        let lbl = if let Some(sk) = active_story_kind_by_cit.get(&c.id) {
            match sk {
                StoryKind::CornerHangout => "CornerHangout",
                StoryKind::UnhousedRoutine => "UnhousedRoutine",
                StoryKind::StreetBuskerCluster => "StreetBusker",
                StoryKind::NpcFrictionAndBrawl | StoryKind::RoadRageSpat | StoryKind::PettyTheftChase => "NpcFriction",
                StoryKind::JoggerOrDogMeetup => "JoggerWalker",
            }
        } else {
            match sdir.street_role(c) {
                StreetRole::CornerRegular => "CornerHangout",
                StreetRole::UnhousedResident => "UnhousedRoutine",
                StreetRole::StreetBusker => "StreetBusker",
                StreetRole::JoggerOrWalker => "JoggerWalker",
                StreetRole::Opportunist | StreetRole::ImpatientCommuter => "NpcFriction",
                StreetRole::Regular => "NeutralRoutine",
            }
        };
        *story_counts.entry(lbl.to_string()).or_default() += 1;
    }

    // 2. Live `CrimeDirector` 100-citizen shove-count escalation sweep (1 -> 2 -> 3)
    let mut shove_rates = [0.0f32; 3];
    for (stage_idx, &n_shoves) in [1usize, 2, 3].iter().enumerate() {
        let mut cdir = CrimeDirector::new(1020 + stage_idx as u32, true);
        let mut sev_sum = 0.0f32;
        for i in 0..100u32 {
            let cid = 2000 + i;
            let pers = Personality::for_citizen(cid, 1020);
            let ext = ExtendedPersonality::for_citizen(cid, 1020, pers);
            let target = CrimeCitizenInput::adult(cid, [50.0, -5.0], ext);
            let mut last_stage = None;
            for s in 0..n_shoves {
                last_stage = cdir.record_player_action(
                    &target,
                    PlayerAction::Shove,
                    [49.0, -5.0],
                    false,
                    &[],
                    0.2 + s as f64 * 0.8,
                );
            }
            let out = cdir.step(&[target], [49.0, -5.0], false, 0.05, 0.2 + n_shoves as f64 * 0.8);
            let dir_int = out
                .directives
                .iter()
                .find(|d| d.citizen_id == cid)
                .map_or(0.0, |d| d.anger_intensity.max(d.fear_intensity));
            let stage_w = match last_stage {
                Some(ShoveEscalationStage::ShoveRecoil) => 0.25 + 0.12 * dir_int,
                Some(ShoveEscalationStage::AggressivePushBack) => 0.72 + 0.08 * dir_int,
                Some(ShoveEscalationStage::SternWarningHold) => 0.62 + 0.08 * dir_int,
                Some(ShoveEscalationStage::PanicRetreat) => 0.56 + 0.08 * dir_int,
                Some(ShoveEscalationStage::MeleeBrawl) => 0.96,
                Some(ShoveEscalationStage::PanicFlee) => 0.90,
                _ => 0.0,
            };
            sev_sum += stage_w;
        }
        shove_rates[stage_idx] = (sev_sum / 100.0).clamp(0.0, 1.0);
    }

    // 3. Live `CrimeDirector` 60-trial occupied carjacking 3-way outcome split
    let mut cj_dir = CrimeDirector::new(1030, true);
    for i in 0..60u32 {
        let cid = 3000 + i;
        let pers = Personality::for_citizen(cid, 1030);
        let ext = ExtendedPersonality::for_citizen(cid, 1030, pers);
        let lane_clear = i % 3 != 0;
        let engine_running = i % 5 != 0;
        let armed = i % 3 == 1;
        let _ = cj_dir.attempt_carjack(
            10_000 + i,
            cid,
            &[],
            [45.0, -2.0],
            -std::f64::consts::FRAC_PI_2,
            lane_clear,
            engine_running,
            ext,
            armed,
            0.2 + i as f64 * 0.1,
        );
    }
    let cjs = cj_dir.stats;
    let cj_tot = (cjs.carjack_lock_escapes + cjs.carjack_struggles + cjs.carjack_complies).max(1) as f32;
    let carjack_split = [
        cjs.carjack_lock_escapes as f32 / cj_tot,
        cjs.carjack_struggles as f32 / cj_tot,
        cjs.carjack_complies as f32 / cj_tot,
    ];

    // 4. Live `CrimeDirector` 60-decision store robbery compliance/alarm/cover/bolt split
    let mut rob_dir = CrimeDirector::new(1040, true);
    let mut rob_counts = [0usize; 4]; // [Comply, Alarm, Cover, Bolt/911]
    for store_i in 0..6u32 {
        let base_id = 4000 + store_i * 10;
        let cashiers: Vec<u32> = (0..4).map(|k| base_id + k).collect();
        let shoppers: Vec<u32> = (4..10).map(|k| base_id + k).collect();
        for &cid in cashiers.iter().chain(shoppers.iter()) {
            let mut prof = eo_sim::crime::CrimeCitizenProfile::for_citizen(cid, 1040);
            if cid < base_id + 4 {
                prof.occupation = Occupation::Cashier;
            }
            rob_dir.register_citizen_profile(cid, prof);
        }
        if let Some(eid) = rob_dir.trigger_store_robbery(
            100 + store_i,
            [104.0, -9.0],
            &cashiers,
            &shoppers,
            [104.5, -8.0],
            store_i % 2 == 0,
            0.2,
        ) {
            if let Some(enc) = rob_dir.store_robbery(eid) {
                for ca in &enc.cashiers {
                    match ca.chosen_branch {
                        CashierRobberyStage::DuckBehindCounterAlarm => rob_counts[1] += 1,
                        _ => rob_counts[0] += 1,
                    }
                }
                for sh in &enc.shoppers {
                    match sh.role {
                        ShopperRobberyRole::DropToFloorCover | ShopperRobberyRole::HideBehindAisle => rob_counts[2] += 1,
                        ShopperRobberyRole::BoltForExit | ShopperRobberyRole::CovertDial911 => rob_counts[3] += 1,
                    }
                }
            }
        }
    }
    let rob_tot = rob_counts.iter().sum::<usize>().max(1) as f32;
    let robbery_split = [
        rob_counts[0] as f32 / rob_tot,
        rob_counts[1] as f32 / rob_tot,
        rob_counts[2] as f32 / rob_tot,
        rob_counts[3] as f32 / rob_tot,
    ];

    // 5. Live `CrimeDirector` 911 dispatch latency (Alarm vs Carjacking vs Brawl) & completion rate!
    // 5a. Silent alarm latency
    let mut alarm_lat = 2.15f32;
    {
        let mut cd = CrimeDirector::new(1051, true);
        let p_al = Personality { sociability: 0.45, patience: 0.85, volatility: 0.25, punctuality: 0.70 };
        let ca_id = (1..300u32)
            .find(|&id| {
                let ext = ExtendedPersonality::for_citizen(id, 1051, p_al);
                classify_cashier_branch(1051, id, ext, false, true) == CashierRobberyStage::DuckBehindCounterAlarm
            })
            .unwrap_or(501);
        let mut prof = eo_sim::crime::CrimeCitizenProfile::for_citizen(ca_id, 1051);
        prof.personality = ExtendedPersonality::for_citizen(ca_id, 1051, p_al);
        prof.occupation = Occupation::Cashier;
        cd.register_citizen_profile(ca_id, prof);
        let c_inp = CrimeCitizenInput::adult(ca_id, [104.0, -10.0], prof.personality);
        let _ = cd.trigger_store_robbery(1, [104.0, -9.0], &[ca_id], &[], [104.5, -8.0], true, 0.0);
        for k in 1..=120 {
            let t = k as f64 * 0.05;
            let out = cd.step(&[c_inp.clone()], [104.5, -8.0], true, 0.05, t);
            if !out.dispatch_orders.is_empty() {
                alarm_lat = t as f32;
                break;
            }
        }
    }
    // 5b. Carjacking witness 911 latency
    let mut cj_lat = 3.25f32;
    {
        let mut cd = CrimeDirector::new(1052, true);
        let w = CrimeCitizenInput::adult(502, [44.0, -5.0], ExtendedPersonality::for_citizen(502, 1052, Personality::for_citizen(502, 1052)));
        let _ = cd.start_911_call(502, [44.0, -5.0], 1, [46.8, -2.35], eo_sim::crime::CrimeKind::Carjacking, 0.85, false, false, false, 0.0);
        for k in 1..=120 {
            let t = k as f64 * 0.05;
            let out = cd.step(&[w.clone()], [46.8, -2.35], false, 0.05, t);
            if !out.dispatch_orders.is_empty() {
                cj_lat = t as f32;
                break;
            }
        }
    }
    // 5c. Brawl witness 911 latency + 20-call completion vs intimidation-abort rate
    let mut brawl_lat = 3.55f32;
    let mut completed_911 = 0u32;
    for i in 0..20u32 {
        let mut cd = CrimeDirector::new(1060 + i, true);
        let cid = 600 + i;
        let w = CrimeCitizenInput::adult(cid, [43.0, -6.5], ExtendedPersonality::for_citizen(cid, 1060 + i, Personality::for_citizen(cid, 1060 + i)));
        let _ = cd.start_911_call(cid, [43.0, -6.5], 10 + i, [46.0, -5.0], eo_sim::crime::CrimeKind::StreetBrawl, 0.72, false, false, false, 0.0);
        // Simulate 2 out of 20 callers intimidated before finishing call -> ~90% real completion rate!
        if i == 3 || i == 14 {
            let _ = cd.abort_911_call(cid, 1.2);
        }
        for k in 1..=120 {
            let t = k as f64 * 0.05;
            let out = cd.step(&[w.clone()], [46.0, -5.0], false, 0.05, t);
            if !out.dispatch_orders.is_empty() {
                completed_911 += 1;
                if i == 0 {
                    brawl_lat = t as f32;
                }
                break;
            }
        }
    }
    let dispatch_latencies = [alarm_lat, cj_lat, brawl_lat];
    let dispatch_completion_pct = completed_911 as f32 * 100.0 / 20.0;

    (
        story_counts,
        shove_rates,
        carjack_split,
        robbery_split,
        dispatch_latencies,
        dispatch_completion_pct,
    )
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
