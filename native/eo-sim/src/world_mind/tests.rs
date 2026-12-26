//! Autonomous scenarios for exercising the worker without a city or a running game.
//! This miniature world, its cast and its movement rules exist only in tests.
use super::*;
use crate::behavior::PLAYER_ACTOR_ID;
use crate::crime::{CrimeDispatchOrder, CrimeKind};
use crate::dialogue::{
    DialogueEvent, DialogueTopic, NpcVoiceProfile, PRIORITY_AMBIENT_CHAT, PRIORITY_ARGUMENT,
    PRIORITY_BARGE_IN, PRIORITY_EMERGENCY, PRIORITY_GREETING,
};
use crate::geom::{self, normalize_angle};
use crate::life::{AgeGroup, Occupation};
use crate::output::{HeldPropKind, NpcActionCue, SocialState};
use crate::rng::Key;
use crate::social::Personality;
use std::collections::{BTreeMap, VecDeque};
/// Visual witness radius for physical acts and street events, metres.
pub const WITNESS_PHYSICAL_RADIUS_M: f64 = 18.0;
/// Hearing radius for active emergency vehicle sirens, metres.
pub const SIREN_HEAR_RADIUS_M: f64 = 55.0;
/// Maximum retained episodic memories per citizen (bounded long-run memory).
pub const MAX_MEMORIES_PER_CITIZEN: usize = 64;
/// Maximum retained decision log entries inside `WorldMind`.
pub const MAX_DECISION_LOGS: usize = 512;

// ---------------------------------------------------------------------------
// Core Cognitive State, Needs, Episodic Memory & Relationships
// ---------------------------------------------------------------------------

/// Continuous physiological, social, and economic drives for a citizen mind.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CitizenNeeds {
    /// Hunger drive `[0, 1]` (0 = full, 1 = hungry).
    pub hunger: f32,
    /// Physical fatigue `[0, 1]` (0 = rested, 1 = exhausted).
    pub fatigue: f32,
    /// Social fulfillment `[0, 1]` (0 = lonely/craving company, 1 = socially satisfied).
    pub social: f32,
    /// Acute stress `[0, 1]` (0 = calm, 1 = overwhelmed).
    pub stress: f32,
    /// Curiosity / novelty drive `[0, 1]`.
    pub curiosity: f32,
    /// Pocket cash in USD (`>= 0`).
    pub cash_dollars: f32,
}

impl Default for CitizenNeeds {
    fn default() -> Self {
        Self {
            hunger: 0.28,
            fatigue: 0.22,
            social: 0.55,
            stress: 0.18,
            curiosity: 0.50,
            cash_dollars: 45.0,
        }
    }
}

/// One episodic memory stored in a citizen's memory stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub sim_time_s: f64,
    pub summary: String,
    pub importance: f32,
    pub actors: Vec<u32>,
    pub location: String,
}

/// Dynamic relationship note held by one citizen toward another citizen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationshipNote {
    /// Trust / affinity in `[-1.0, 1.0]`.
    pub trust: f32,
    /// Familiarity in `[0.0, 1.0]`.
    pub familiarity: f32,
    /// Latest concise subjective note about the other person.
    pub last_note: String,
}

impl Default for RelationshipNote {
    fn default() -> Self {
        Self {
            trust: 0.0,
            familiarity: 0.0,
            last_note: String::new(),
        }
    }
}

/// One queued execution step inside `CitizenMind::active_plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindStep {
    pub action: MindAction,
    #[serde(default)]
    pub elapsed_s: f32,
    #[serde(default)]
    pub started: bool,
}

impl MindStep {
    pub fn new(action: MindAction) -> Self {
        Self {
            action,
            elapsed_s: 0.0,
            started: false,
        }
    }
}

// ---------------------------------------------------------------------------
// World Landmarks, Emergent Events, Speech & Emergency Outputs
// ---------------------------------------------------------------------------

/// Named place/landmark perceived by citizens for open-ended navigation and shelter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldPlace {
    pub name: String,
    pub kind: String,
    pub x: f64,
    pub z: f64,
    pub is_sheltered: bool,
}

/// Dynamic world event emitted during 60 Hz simulation for gossip, perception, and UI telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WorldEvent {
    Speech {
        sim_time_s: f64,
        speaker_id: u32,
        speaker_name: String,
        target_id: Option<u32>,
        pos: [f64; 2],
        line: String,
        emotion: String,
        volume: SpeakVolume,
    },
    Physical {
        sim_time_s: f64,
        actor_id: u32,
        actor_name: String,
        target_id: u32,
        target_name: String,
        pos: [f64; 2],
        kind: PhysicalActKind,
    },
    EmergencyCall {
        sim_time_s: f64,
        caller_id: u32,
        caller_name: String,
        pos: [f64; 2],
        reason: String,
        covert_whisper: bool,
    },
    EmergencySiren {
        sim_time_s: f64,
        pos: [f64; 2],
        kind: String,
    },
    WeatherShift {
        sim_time_s: f64,
        rain_intensity: f32,
    },
    Custom {
        sim_time_s: f64,
        pos: [f64; 2],
        radius_m: f64,
        summary: String,
        importance: f32,
    },
}

/// Spoken utterance produced directly by a citizen's `WorldMind` decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldMindSpeech {
    pub utterance_id: u64,
    pub sim_time_s: f64,
    pub speaker_id: u32,
    pub speaker_name: String,
    pub target_id: Option<u32>,
    pub pos: [f64; 2],
    pub facing_yaw: f32,
    pub line: String,
    pub emotion: String,
    pub volume: SpeakVolume,
    pub est_duration_s: f32,
    pub is_emergency_911: bool,
    pub covert_whisper: bool,
    pub llm_live: bool,
}

impl WorldMindSpeech {
    /// Convert into an `eo-sim` [`DialogueEvent`] marked `pre_authored_by_llm = true`
    /// (with empty `slm_context_json` so `eo-audio` / `eo-app` never double-rewrite it).
    pub fn to_dialogue_event(
        &self,
        utterance_id: u64,
        voice_profile: NpcVoiceProfile,
        anger: f32,
        fear: f32,
        warmth: f32,
    ) -> DialogueEvent {
        let emotion_tag = map_emotion_to_static_tag(
            &self.emotion,
            self.is_emergency_911,
            self.covert_whisper,
            self.volume,
        );
        let priority = if self.is_emergency_911 {
            PRIORITY_EMERGENCY
        } else if self.volume == SpeakVolume::Shout || anger >= 0.65 {
            PRIORITY_ARGUMENT
        } else if fear >= 0.60 {
            PRIORITY_BARGE_IN
        } else if warmth >= 0.55 {
            PRIORITY_GREETING
        } else {
            PRIORITY_AMBIENT_CHAT
        };
        let topic = if self.is_emergency_911 {
            DialogueTopic::Witness911Call
        } else if anger >= 0.60 || self.volume == SpeakVolume::Shout {
            DialogueTopic::HostileArgument
        } else if warmth >= 0.55 {
            DialogueTopic::FriendlyGreeting
        } else {
            DialogueTopic::SmallTalk
        };
        let arousal = (anger.max(fear) * 0.85
            + match self.volume {
                SpeakVolume::Shout => 0.35,
                SpeakVolume::Normal => 0.15,
                SpeakVolume::Whisper => 0.05,
            })
        .clamp(0.10, 1.0);
        let valence = (warmth - anger * 0.85 - fear * 0.70).clamp(-1.0, 1.0);
        DialogueEvent {
            utterance_id,
            speaker_id: self.speaker_id,
            listener_id: self.target_id,
            world_pos: [self.pos[0], 1.56, self.pos[1]],
            speaker_yaw: self.facing_yaw,
            voice_profile,
            text: self.line.clone(),
            emotion_tag,
            arousal,
            anger: anger.clamp(0.0, 1.0),
            valence,
            exertion: (fear * 0.5 + anger * 0.3).clamp(0.0, 1.0),
            priority,
            lookahead_prebuffer: false,
            interrupt_speaker: self.is_emergency_911
                || self.volume == SpeakVolume::Shout
                || anger >= 0.70
                || fear >= 0.70,
            started_at_s: self.sim_time_s,
            est_duration_s: self.est_duration_s,
            turn_index: 0,
            topic,
            slm_context_json: String::new(),
            pre_authored_by_llm: true,
            exchange: false,
        }
    }
}

/// Emergency 911 dispatch order emitted when a citizen's LLM mind invokes `CallEmergency`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldMindEmergency {
    pub call_id: u32,
    pub sim_time_s: f64,
    pub caller_id: u32,
    pub caller_name: String,
    pub pos: [f64; 2],
    pub reason: String,
    pub covert_whisper: bool,
}

impl WorldMindEmergency {
    /// Convert directly into `CrimeDispatchOrder` consumable by `EmergencyDirector`.
    pub fn to_crime_dispatch_order(&self) -> CrimeDispatchOrder {
        let lower = self.reason.to_ascii_lowercase();
        let (crime_kind, units, ems) = if lower.contains("rob") || lower.contains("store") {
            (CrimeKind::StoreRobbery, 2, false)
        } else if lower.contains("car") || lower.contains("jack") || lower.contains("stolen") {
            (CrimeKind::Carjacking, 2, false)
        } else if lower.contains("weapon") || lower.contains("gun") || lower.contains("knife") {
            (CrimeKind::ArmedThreat, 3, true)
        } else if lower.contains("fight")
            || lower.contains("brawl")
            || lower.contains("hurt")
            || lower.contains("injur")
            || lower.contains("hit")
            || lower.contains("punch")
        {
            (CrimeKind::StreetBrawl, 2, true)
        } else {
            (CrimeKind::AssaultShove, 1, false)
        };
        CrimeDispatchOrder {
            incident_id: 0x0200_0000 | (self.call_id & 0x00FF_FFFF),
            incident_pos: self.pos,
            crime_kind,
            severity: if ems { 0.88 } else { 0.72 },
            police_units_needed: units,
            ems_needed: ems,
            suspect_desc: format!("911 from {}: {}", self.caller_name, self.reason),
            reported_at_s: self.sim_time_s,
        }
    }
}

/// Transparent telemetry record for every cognitive decision (usable by HUD/video overlays).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindDecisionLog {
    pub sim_time_s: f64,
    pub citizen_id: u32,
    pub citizen_name: String,
    pub trigger: String,
    pub urgency: Urgency,
    pub llm_live: bool,
    pub llm_ms: f64,
    pub thought: String,
    pub new_goal: String,
    pub memory_note: String,
    pub emotion: String,
    pub steps: Vec<MindAction>,
    pub spoken_line: Option<String>,
    pub error: Option<String>,
}

/// Aggregate counters and live latency metrics for `WorldMind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorldMindStats {
    pub jobs_submitted: u64,
    pub decisions_applied: u64,
    pub live_llm_decisions: u64,
    pub fallback_decisions: u64,
    pub llm_errors: u64,
    pub parse_failures: u64,
    pub think_tag_leaks: u64,
    pub avg_llm_ms: f64,
    pub max_llm_ms: f64,
    pub speeches_emitted: u64,
    pub physical_acts_executed: u64,
    pub emergency_calls_emitted: u64,
    pub gossip_memories_propagated: u64,
    pub urgent_interrupts_triggered: u64,
    pub step_count: u64,
}

// ---------------------------------------------------------------------------
// Dynamic Citizen Cognitive State (`CitizenMind`)
// ---------------------------------------------------------------------------

/// Complete cognitive, emotional, episodic, relational, and physical state of one citizen.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CitizenMind {
    pub citizen_id: u32,
    pub name: String,
    pub age: u8,
    pub occupation: String,
    pub persona_voice: String,
    pub traits: String,
    pub home_pos: [f64; 2],
    pub pos: [f64; 2],
    pub vel: [f64; 2],
    pub facing_yaw: f32,
    pub needs: CitizenNeeds,
    pub current_goal: String,
    pub current_thought: String,
    pub mood: String,
    pub anger: f32,
    pub fear: f32,
    pub warmth: f32,
    pub memories: Vec<MemoryEntry>,
    pub relationships: BTreeMap<u32, RelationshipNote>,
    pub active_plan: VecDeque<MindStep>,

    // ---- Physical & presentation side-state driven at 60 Hz ----
    pub voice_profile: NpcVoiceProfile,
    #[serde(skip)]
    pub active_action_cue: NpcActionCue,
    pub active_action_phase: f32,
    pub active_action_dir_xz: [f32; 2],
    #[serde(skip)]
    pub active_held_prop: HeldPropKind,
    #[serde(skip)]
    pub active_social_state: SocialState,
    pub active_look_at: Option<[f64; 2]>,
    pub active_speech_until_s: f64,
    pub active_speech_line: Option<String>,
    pub active_speech_emotion: String,
    pub active_speech_target: Option<u32>,
    pub recoil_until_s: f64,
    pub gait: f64,

    // ---- Cognitive scheduling ----
    pub last_think_time_s: f64,
    pub next_routine_think_s: f64,
    pub in_flight: bool,
    pub total_decisions: u32,
    pub live_llm_decisions: u32,
    pub pending_interrupt_reason: Option<String>,
    pub pending_interrupt_urgency: Option<Urgency>,
}

impl CitizenMind {
    /// Construct a new citizen mind with deterministic voice identity and balanced starting needs.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        citizen_id: u32,
        name: impl Into<String>,
        age: u8,
        occupation: impl Into<String>,
        persona_voice: impl Into<String>,
        traits: impl Into<String>,
        home_pos: [f64; 2],
        seed: u32,
    ) -> Self {
        let name = name.into();
        let occupation = occupation.into();
        let persona_voice = persona_voice.into();
        let traits = traits.into();
        let pers = Personality::for_citizen(citizen_id, seed);
        let age_group = if age < 14 {
            AgeGroup::Child
        } else {
            AgeGroup::Adult
        };
        let occ_enum = parse_occupation_hint(&occupation);
        let mut voice_profile =
            NpcVoiceProfile::for_citizen(citizen_id, seed, age_group, occ_enum, pers);
        if !persona_voice.trim().is_empty() {
            voice_profile.timbre_descriptor = persona_voice.clone();
        }
        Self {
            citizen_id,
            name,
            age,
            occupation,
            persona_voice,
            traits,
            home_pos,
            pos: home_pos,
            vel: [0.0, 0.0],
            facing_yaw: 0.0,
            needs: CitizenNeeds::default(),
            current_goal: "take in the neighborhood and decide what to do next".to_string(),
            current_thought: String::new(),
            mood: "calm".to_string(),
            anger: 0.05,
            fear: 0.05,
            warmth: 0.45,
            memories: Vec::new(),
            relationships: BTreeMap::new(),
            active_plan: VecDeque::new(),
            voice_profile,
            active_action_cue: NpcActionCue::None,
            active_action_phase: 0.0,
            active_action_dir_xz: [0.0, 0.0],
            active_held_prop: HeldPropKind::None,
            active_social_state: SocialState::None,
            active_look_at: None,
            active_speech_until_s: f64::NEG_INFINITY,
            active_speech_line: None,
            active_speech_emotion: "calm".to_string(),
            active_speech_target: None,
            recoil_until_s: f64::NEG_INFINITY,
            gait: 0.0,
            last_think_time_s: f64::NEG_INFINITY,
            next_routine_think_s: 0.0,
            in_flight: false,
            total_decisions: 0,
            live_llm_decisions: 0,
            pending_interrupt_reason: None,
            pending_interrupt_urgency: None,
        }
    }

    /// Append an episodic memory, pruning the lowest salience entry if over capacity.
    pub fn add_memory(&mut self, entry: MemoryEntry) {
        if entry.summary.trim().is_empty() {
            return;
        }
        self.memories.push(entry);
        if self.memories.len() > MAX_MEMORIES_PER_CITIZEN {
            let now = self.memories.last().map_or(0.0, |m| m.sim_time_s);
            if let Some((drop_idx, _)) =
                self.memories.iter().enumerate().min_by(|(_, a), (_, b)| {
                    let sa = memory_retention_score(a, now);
                    let sb = memory_retention_score(b, now);
                    sa.total_cmp(&sb)
                })
            {
                self.memories.remove(drop_idx);
            }
        }
    }

    /// Retrieve top-`top_k` episodic memories scored by `recency * importance * relevance`.
    pub fn retrieve_memories(
        &self,
        now: f64,
        context_actors: &[u32],
        location: &str,
        top_k: usize,
    ) -> Vec<&MemoryEntry> {
        if self.memories.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let loc_lower = location.to_ascii_lowercase();
        let mut scored: Vec<(f32, usize, &MemoryEntry)> = self
            .memories
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let age_s = (now - m.sim_time_s).max(0.0);
                // Exponential recency decay (~3 min half-life) with non-zero long-term floor.
                let recency = (0.15 + 0.85 * (-age_s / 180.0).exp()) as f32;
                let importance = 0.10 + 0.90 * m.importance.clamp(0.0, 1.0);
                let actor_hits = if context_actors.is_empty() {
                    0.0_f32
                } else {
                    let hits = m
                        .actors
                        .iter()
                        .filter(|a| context_actors.contains(a))
                        .count();
                    (hits as f32 / context_actors.len().min(2) as f32).min(1.0)
                };
                let loc_match = if !loc_lower.is_empty() && !m.location.is_empty() {
                    let ml = m.location.to_ascii_lowercase();
                    if ml == loc_lower || ml.contains(&loc_lower) || loc_lower.contains(&ml) {
                        1.0_f32
                    } else {
                        0.0_f32
                    }
                } else {
                    0.0_f32
                };
                let relevance = 0.25 + 0.50 * actor_hits + 0.25 * loc_match;
                let score = recency * importance * relevance;
                (score, idx, m)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        scored.into_iter().take(top_k).map(|(_, _, m)| m).collect()
    }

    /// Update trust, familiarity, and subjective relationship note for `other_id`.
    pub fn update_relationship(
        &mut self,
        other_id: u32,
        trust_delta: f32,
        familiarity_delta: f32,
        note: impl Into<String>,
    ) {
        if other_id == self.citizen_id {
            return;
        }
        let note = note.into();
        let entry = self.relationships.entry(other_id).or_default();
        entry.trust = (entry.trust + trust_delta).clamp(-1.0, 1.0);
        entry.familiarity = (entry.familiarity + familiarity_delta).clamp(0.0, 1.0);
        if !note.trim().is_empty() {
            entry.last_note = truncate_chars(&note, 96);
        }
    }

    /// Schedule a cognitive interrupt (elevates urgency if higher than any pending interrupt).
    pub fn queue_interrupt(&mut self, urgency: Urgency, reason: impl Into<String>) {
        let should_replace = self
            .pending_interrupt_urgency
            .is_none_or(|existing| urgency >= existing);
        if should_replace {
            self.pending_interrupt_urgency = Some(urgency);
            self.pending_interrupt_reason = Some(reason.into());
        }
    }

    /// Current horizontal speed in m/s.
    #[inline]
    pub fn speed_mps(&self) -> f64 {
        geom::hypot(self.vel[0], self.vel[1])
    }

    /// Short human-readable summary of what this citizen is currently doing (for nearby perception).
    pub fn current_activity_summary(&self, sim_time: f64) -> String {
        if let Some(line) = &self.active_speech_line {
            if sim_time < self.active_speech_until_s {
                return format!("saying \"{}\"", truncate_chars(line, 48));
            }
        }
        match self.active_plan.front().map(|s| &s.action) {
            Some(MindAction::WalkTo { place, pace, .. }) => {
                format!("{:?}ing to {}", pace, place).to_ascii_lowercase()
            }
            Some(MindAction::ApproachCitizen { target_id, .. }) => {
                format!("approaching citizen #{target_id}")
            }
            Some(MindAction::Speak { line, .. }) => {
                format!("speaking \"{}\"", truncate_chars(line, 42))
            }
            Some(MindAction::Pose { posture, .. }) => {
                format!("pose:{posture:?}").to_ascii_lowercase()
            }
            Some(MindAction::PhysicalAct { kind, target_id }) => {
                format!("{} toward #{target_id}", kind.as_str())
            }
            Some(MindAction::CallEmergency { .. }) => "calling 911 on phone".to_string(),
            Some(MindAction::Reflect { .. }) => "pausing thoughtfully".to_string(),
            None => format!("idle ({})", self.mood),
        }
    }
}

#[inline]
fn memory_retention_score(m: &MemoryEntry, now: f64) -> f32 {
    let age_s = (now - m.sim_time_s).max(0.0);
    let recency = (0.10 + 0.90 * (-age_s / 300.0).exp()) as f32;
    recency * (0.15 + 0.85 * m.importance.clamp(0.0, 1.0))
}

fn estimate_speech_duration_s(line: &str, speaking_rate: f32) -> f32 {
    let words = line.split_whitespace().count().max(1) as f32;
    let rate = speaking_rate.clamp(0.75, 1.35);
    ((words / (2.55 * rate)) + 0.45).clamp(1.2, 6.5)
}

fn parse_occupation_hint(occ: &str) -> Occupation {
    let l = occ.to_ascii_lowercase();
    if l.contains("cashier") || l.contains("clerk") || l.contains("grocer") {
        Occupation::Cashier
    } else if l.contains("barista")
        || l.contains("chef")
        || l.contains("baker")
        || l.contains("cook")
    {
        Occupation::BaristaChef
    } else if l.contains("courier") || l.contains("driver") || l.contains("delivery") {
        Occupation::DeliveryDriver
    } else if l.contains("student") || l.contains("intern") {
        Occupation::Student
    } else if l.contains("retir") {
        Occupation::Retiree
    } else if l.contains("exec") || l.contains("founder") || l.contains("director") {
        Occupation::Executive
    } else if l.contains("night") || l.contains("security") || l.contains("nurse") {
        Occupation::NightShiftWorker
    } else if l.contains("musician") || l.contains("artist") || l.contains("unemploy") {
        Occupation::Unemployed
    } else {
        Occupation::OfficeWorker
    }
}

// ---------------------------------------------------------------------------
// WorldMind: Autonomous Multi-Citizen Coordinator & 60 Hz Physical Executor
// ---------------------------------------------------------------------------

/// Active siren perception entry with expiration time.
#[derive(Clone, Debug)]
struct ActiveSiren {
    pos: [f64; 2],
    kind: String,
    expires_at_s: f64,
}

/// Autonomous LLM World-Brain governing open-ended citizen perception, memory,
/// gossip propagation, async CPU LLM cognition, and 60 Hz physical execution.
pub struct WorldMind {
    pub config: WorldMindConfig,
    /// Optional human player position (`None` by default for 100% zero-player autonomy).
    pub player_pos: Option<[f64; 2]>,
    citizens: Vec<CitizenMind>,
    worker: Option<WorldMindWorker>,
    last_rain: f32,
    next_utterance_id: u64,
    next_call_id: u32,
    active_sirens: Vec<ActiveSiren>,
    out_speeches: Vec<WorldMindSpeech>,
    out_dialogue_events: Vec<DialogueEvent>,
    out_emergencies: Vec<WorldMindEmergency>,
    out_events: Vec<WorldEvent>,
    decision_logs: Vec<MindDecisionLog>,
    stats: WorldMindStats,
    total_live_llm_ms: f64,
}

impl WorldMind {
    /// Create a new `WorldMind`. Spawns `config.worker_threads` HTTP threads only when
    /// `config.endpoint_url` is `Some(...)`; spawns zero threads when `None`.
    pub fn new(config: WorldMindConfig) -> Self {
        let worker = if config.endpoint_url.is_some() {
            WorldMindWorker::new(&config).ok()
        } else {
            None
        };
        Self {
            config,
            player_pos: None,
            citizens: Vec::new(),
            worker,
            last_rain: 0.0,
            next_utterance_id: 1,
            next_call_id: 1,
            active_sirens: Vec::new(),
            out_speeches: Vec::new(),
            out_dialogue_events: Vec::new(),
            out_emergencies: Vec::new(),
            out_events: Vec::new(),
            decision_logs: Vec::new(),
            stats: WorldMindStats::default(),
            total_live_llm_ms: 0.0,
        }
    }

    /// True if a live HTTP worker pool is active.
    pub fn has_live_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// Number of citizens currently awaiting an in-flight async LLM response.
    pub fn in_flight_count(&self) -> usize {
        self.citizens.iter().filter(|c| c.in_flight).count()
    }

    /// Add or replace a citizen mind.
    pub fn add_citizen(&mut self, mut mind: CitizenMind) {
        // Stagger initial routine think slightly so citizens don't all hit slot 0 identically
        // on tick 0, while still filling all 4 parallel slots immediately!
        let stagger = (self.citizens.len() as f64) * 0.05;
        if mind.next_routine_think_s <= 0.0 {
            mind.next_routine_think_s = stagger;
        }
        if let Some(slot) = self
            .citizens
            .iter_mut()
            .find(|c| c.citizen_id == mind.citizen_id)
        {
            *slot = mind;
        } else {
            self.citizens.push(mind);
        }
    }

    pub fn citizens(&self) -> &[CitizenMind] {
        &self.citizens
    }

    pub fn citizens_mut(&mut self) -> &mut [CitizenMind] {
        &mut self.citizens
    }

    pub fn citizen(&self, citizen_id: u32) -> Option<&CitizenMind> {
        self.citizens.iter().find(|c| c.citizen_id == citizen_id)
    }

    pub fn citizen_mut(&mut self, citizen_id: u32) -> Option<&mut CitizenMind> {
        self.citizens
            .iter_mut()
            .find(|c| c.citizen_id == citizen_id)
    }

    /// Set optional human player world XZ position (`None` for zero-player autonomous mode).
    pub fn set_player_pos(&mut self, pos: Option<[f64; 2]>) {
        self.player_pos = pos;
    }

    /// Update time-of-day hour (`0..24`) included in citizen perceptions.
    pub fn set_time_of_day_hour(&mut self, hour: f64) {
        self.config.time_of_day_hour = hour.rem_euclid(24.0);
    }

    /// Register an active emergency siren at `pos` so nearby citizens perceive and react to it.
    pub fn notify_emergency_siren(&mut self, sim_time: f64, pos: [f64; 2], kind: &str) {
        let already_near = self.active_sirens.iter().any(|s| {
            s.expires_at_s > sim_time && geom::hypot(s.pos[0] - pos[0], s.pos[1] - pos[1]) < 12.0
        });
        self.active_sirens.push(ActiveSiren {
            pos,
            kind: kind.to_string(),
            expires_at_s: sim_time + 4.0,
        });
        if !already_near {
            self.out_events.push(WorldEvent::EmergencySiren {
                sim_time_s: sim_time,
                pos,
                kind: kind.to_string(),
            });
            for c in &mut self.citizens {
                if geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[1]) <= SIREN_HEAR_RADIUS_M {
                    c.add_memory(MemoryEntry {
                        sim_time_s: sim_time,
                        summary: format!("Heard loud {kind} emergency sirens approaching nearby"),
                        importance: 0.80,
                        actors: Vec::new(),
                        location: "street".to_string(),
                    });
                    c.needs.stress = (c.needs.stress + 0.14).min(1.0);
                    c.queue_interrupt(Urgency::Immediate, format!("heard {kind} emergency siren"));
                    self.stats.urgent_interrupts_triggered += 1;
                }
            }
        }
    }

    /// Inject a custom external world event (e.g., street performance, rain squall, commotion).
    pub fn push_world_event(&mut self, event: WorldEvent) {
        if let WorldEvent::Custom {
            sim_time_s,
            pos,
            radius_m,
            ref summary,
            importance,
        } = event
        {
            for c in &mut self.citizens {
                if geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[1]) <= radius_m {
                    c.add_memory(MemoryEntry {
                        sim_time_s,
                        summary: summary.clone(),
                        importance: importance.clamp(0.1, 1.0),
                        actors: Vec::new(),
                        location: "nearby".to_string(),
                    });
                    let urg = if importance >= 0.75 {
                        Urgency::Immediate
                    } else {
                        Urgency::Reactive
                    };
                    c.queue_interrupt(urg, summary.clone());
                    self.stats.urgent_interrupts_triggered += 1;
                }
            }
        }
        self.out_events.push(event);
    }

    /// Explicitly request a cognitive interrupt for a specific citizen.
    pub fn trigger_interrupt(
        &mut self,
        citizen_id: u32,
        urgency: Urgency,
        reason: impl Into<String>,
    ) {
        if let Some(c) = self.citizen_mut(citizen_id) {
            c.queue_interrupt(urgency, reason);
            self.stats.urgent_interrupts_triggered += 1;
        }
    }

    /// Drain newly emitted [`WorldMindSpeech`] items.
    pub fn drain_speeches(&mut self) -> Vec<WorldMindSpeech> {
        std::mem::take(&mut self.out_speeches)
    }

    /// Drain newly emitted [`DialogueEvent`] items (all marked `pre_authored_by_llm = true`).
    pub fn drain_dialogue_events(&mut self) -> Vec<DialogueEvent> {
        std::mem::take(&mut self.out_dialogue_events)
    }

    /// Drain newly emitted [`WorldMindEmergency`] 911 calls for `EmergencyDirector`.
    pub fn drain_emergencies(&mut self) -> Vec<WorldMindEmergency> {
        std::mem::take(&mut self.out_emergencies)
    }

    /// Drain newly emitted [`WorldEvent`] records.
    pub fn drain_events(&mut self) -> Vec<WorldEvent> {
        std::mem::take(&mut self.out_events)
    }

    /// Read-only view of all recorded cognitive decisions (up to `MAX_DECISION_LOGS`).
    pub fn decision_logs(&self) -> &[MindDecisionLog] {
        &self.decision_logs
    }

    /// Aggregate counters & live latency telemetry.
    pub fn stats(&self) -> WorldMindStats {
        self.stats
    }

    /// Build a live prompt snapshot for `citizen_id` (also useful for diagnostics / live smoke tests).
    pub fn build_prompt_for(
        &self,
        citizen_id: u32,
        sim_time: f64,
        weather_rain: f32,
        world_places: &[WorldPlace],
        urgency: Urgency,
        trigger: &str,
    ) -> Option<MindPromptPayload> {
        let c = self.citizen(citizen_id)?;
        let nearest_place = nearest_place_name(c.pos, world_places);

        // Nearby citizens (closest 6 within 35 m).
        let mut nearby_cits: Vec<(f64, &CitizenMind)> = self
            .citizens
            .iter()
            .filter(|o| o.citizen_id != citizen_id)
            .map(|o| (geom::hypot(o.pos[0] - c.pos[0], o.pos[1] - c.pos[1]), o))
            .filter(|(d, _)| *d <= 35.0)
            .collect();
        nearby_cits.sort_by(|a, b| a.0.total_cmp(&b.0));
        nearby_cits.truncate(6);

        let context_actors: Vec<u32> = nearby_cits.iter().map(|(_, o)| o.citizen_id).collect();
        let top_memories = c.retrieve_memories(sim_time, &context_actors, &nearest_place, 6);

        // Nearby places (closest 6).
        let mut nearby_places: Vec<(f64, &WorldPlace)> = world_places
            .iter()
            .map(|p| (geom::hypot(p.x - c.pos[0], p.z - c.pos[1]), p))
            .collect();
        nearby_places.sort_by(|a, b| a.0.total_cmp(&b.0));
        nearby_places.truncate(6);

        let weather_desc = if weather_rain >= 0.55 {
            format!("heavy rain ({weather_rain:.2})")
        } else if weather_rain >= 0.20 {
            format!("light rain ({weather_rain:.2})")
        } else {
            "clear".to_string()
        };

        let hour_i = self.config.time_of_day_hour.floor() as u32 % 24;
        let min_i = ((self.config.time_of_day_hour.fract() * 60.0).floor() as u32) % 60;

        let mut user = String::with_capacity(1024);
        user.push_str(&format!(
            "YOU: id={} {} (age {}, {}, traits: {})\n",
            c.citizen_id, c.name, c.age, c.occupation, c.traits
        ));
        user.push_str(&format!(
            "STATE: pos=({:.1},{:.1}) near={} time={:02}:{:02} weather={} mood={} anger={:.2} fear={:.2} warmth={:.2}\n",
            c.pos[0], c.pos[1], nearest_place, hour_i, min_i, weather_desc, c.mood, c.anger, c.fear, c.warmth
        ));
        user.push_str(&format!(
            "NEEDS: hunger={:.2} fatigue={:.2} social={:.2} stress={:.2} curiosity={:.2} cash=${:.0}\n",
            c.needs.hunger, c.needs.fatigue, c.needs.social, c.needs.stress, c.needs.curiosity, c.needs.cash_dollars
        ));
        user.push_str(&format!(
            "GOAL: {} | TRIGGER({}): {}\n",
            c.current_goal,
            urgency.as_str(),
            trigger
        ));

        // Active emergency sirens within hearing.
        let sirens: Vec<&ActiveSiren> = self
            .active_sirens
            .iter()
            .filter(|s| {
                s.expires_at_s > sim_time
                    && geom::hypot(s.pos[0] - c.pos[0], s.pos[1] - c.pos[1]) <= SIREN_HEAR_RADIUS_M
            })
            .collect();
        if !sirens.is_empty() {
            user.push_str(&format!(
                "SIRENS: {} nearby, including {}\n",
                sirens.len(),
                sirens[0].kind
            ));
        }

        user.push_str("NEARBY CITIZENS:\n");
        if nearby_cits.is_empty() && self.player_pos.is_none() {
            user.push_str("- none visible\n");
        } else {
            for (d, o) in &nearby_cits {
                let rel_note = c.relationships.get(&o.citizen_id).map_or_else(
                    || "stranger".to_string(),
                    |r| {
                        if r.last_note.is_empty() {
                            format!("trust={:+.2} fam={:.2}", r.trust, r.familiarity)
                        } else {
                            format!(
                                "trust={:+.2} fam={:.2} ({})",
                                r.trust, r.familiarity, r.last_note
                            )
                        }
                    },
                );
                user.push_str(&format!(
                    "- id={} {} ({}, {:.1}m away, mood={}, doing: {}, rel: {})\n",
                    o.citizen_id,
                    o.name,
                    o.occupation,
                    d,
                    o.mood,
                    o.current_activity_summary(sim_time),
                    rel_note
                ));
            }
            if let Some(pp) = self.player_pos {
                let pd = geom::hypot(pp[0] - c.pos[0], pp[1] - c.pos[1]);
                if pd <= 28.0 {
                    user.push_str(&format!(
                        "- id={} passerby ({:.1}m away, watching street)\n",
                        PLAYER_ACTOR_ID, pd
                    ));
                }
            }
        }

        user.push_str("NEARBY PLACES:\n");
        if nearby_places.is_empty() {
            user.push_str(&format!(
                "- Home (home, x={:.1}, z={:.1}, shelter=true)\n",
                c.home_pos[0], c.home_pos[1]
            ));
        } else {
            for (d, p) in &nearby_places {
                user.push_str(&format!(
                    "- {} ({}, x={:.1}, z={:.1}, {:.0}m, shelter={})\n",
                    p.name, p.kind, p.x, p.z, d, p.is_sheltered
                ));
            }
        }

        user.push_str("MEMORIES:\n");
        if top_memories.is_empty() {
            user.push_str("- none yet\n");
        } else {
            for m in top_memories {
                let ago = (sim_time - m.sim_time_s).max(0.0);
                user.push_str(&format!(
                    "- [{:.0}s ago @ {}] {}\n",
                    ago, m.location, m.summary
                ));
            }
        }
        user.push_str("Next action? /no_think");

        Some(MindPromptPayload {
            choices: None,
            citizen_id: c.citizen_id,
            citizen_name: c.name.clone(),
            submitted_at_sim_s: sim_time,
            urgency,
            trigger: trigger.to_string(),
            system_prompt: WORLD_MIND_SYSTEM_PROMPT.to_string(),
            user_prompt: user,
        })
    }

    /// Synchronously query the configured live LLM for one prompt (diagnostics / live tests).
    pub fn query_decision_sync(
        &self,
        payload: &MindPromptPayload,
    ) -> Result<(MindDecision, f64, bool)> {
        let worker = self
            .worker
            .as_ref()
            .ok_or_else(|| anyhow!("WorldMind has no live HTTP worker configured"))?;
        worker.query_sync(payload)
    }

    /// Advance the autonomous world brain by one 60 Hz step (strictly non-blocking, `< 0.15 ms`).
    pub fn step(&mut self, dt: f64, sim_time: f64, weather_rain: f32, world_places: &[WorldPlace]) {
        self.stats.step_count += 1;
        let rain = weather_rain.clamp(0.0, 1.0);
        self.active_sirens.retain(|s| s.expires_at_s > sim_time);

        // 1. Drain completed async LLM results without ever blocking.
        self.drain_worker_results(sim_time, world_places);

        // 2. Detect weather transitions (dry <-> rainy) and wake outdoor citizens organically.
        let was_rainy = self.last_rain >= 0.25;
        let is_rainy = rain >= 0.25;
        if was_rainy != is_rainy {
            self.out_events.push(WorldEvent::WeatherShift {
                sim_time_s: sim_time,
                rain_intensity: rain,
            });
            let msg = if is_rainy {
                "Rain started falling across the street"
            } else {
                "The rain cleared up over the block"
            };
            for c in &mut self.citizens {
                c.add_memory(MemoryEntry {
                    sim_time_s: sim_time,
                    summary: msg.to_string(),
                    importance: 0.55,
                    actors: Vec::new(),
                    location: nearest_place_name(c.pos, world_places),
                });
                if is_rainy {
                    c.needs.stress = (c.needs.stress + 0.10).min(1.0);
                }
                c.queue_interrupt(Urgency::Reactive, msg.to_string());
                self.stats.urgent_interrupts_triggered += 1;
            }
        }
        self.last_rain = rain;

        // 3. Advance needs, emotional decay, and 60 Hz physical execution of every citizen's active step.
        self.step_citizens_physics(dt, sim_time, rain, world_places);

        // 4. Schedule cognitive jobs for citizens with interrupts or finished plans.
        self.schedule_cognition(sim_time, rain, world_places);
    }

    fn drain_worker_results(&mut self, sim_time: f64, world_places: &[WorldPlace]) {
        let results = match &self.worker {
            Some(w) => w.drain_results(),
            None => Vec::new(),
        };
        for res in results {
            if res.trace.had_think_tags {
                self.stats.think_tag_leaks += 1;
            }
            if res.parse_failed {
                self.stats.parse_failures += 1;
            }
            debug_assert_eq!(res.trace.llm_live, res.decision.is_some());
            if let Some(decision) = res.decision {
                self.stats.live_llm_decisions += 1;
                self.total_live_llm_ms += res.llm_ms;
                self.stats.avg_llm_ms =
                    self.total_live_llm_ms / (self.stats.live_llm_decisions.max(1) as f64);
                self.stats.max_llm_ms = self.stats.max_llm_ms.max(res.llm_ms);
                self.apply_decision(
                    res.citizen_id,
                    decision,
                    sim_time,
                    &res.trace.trigger,
                    res.trace.urgency,
                    true,
                    res.llm_ms,
                    None,
                    world_places,
                );
            } else {
                self.stats.llm_errors += 1;
                if let Some(c) = self.citizen_mut(res.citizen_id) {
                    c.in_flight = false;
                    c.last_think_time_s = sim_time;
                    c.next_routine_think_s = sim_time + 1.5;
                }
                if self.config.require_live_llm {
                    self.push_log(MindDecisionLog {
                        sim_time_s: sim_time,
                        citizen_id: res.citizen_id,
                        citizen_name: res.trace.citizen_name,
                        trigger: res.trace.trigger,
                        urgency: res.trace.urgency,
                        llm_live: false,
                        llm_ms: res.llm_ms,
                        thought: String::new(),
                        new_goal: String::new(),
                        memory_note: String::new(),
                        emotion: "calm".to_string(),
                        steps: Vec::new(),
                        spoken_line: None,
                        error: res.trace.error,
                    });
                } else {
                    let fb = self.offline_fallback_decision(
                        res.citizen_id,
                        sim_time,
                        self.last_rain,
                        world_places,
                    );
                    self.stats.fallback_decisions += 1;
                    self.apply_decision(
                        res.citizen_id,
                        fb,
                        sim_time,
                        &res.trace.trigger,
                        res.trace.urgency,
                        false,
                        res.llm_ms,
                        res.trace.error,
                        world_places,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_decision(
        &mut self,
        citizen_id: u32,
        mut decision: MindDecision,
        sim_time: f64,
        trigger: &str,
        urgency: Urgency,
        llm_live: bool,
        llm_ms: f64,
        error: Option<String>,
        world_places: &[WorldPlace],
    ) {
        let valid_ids: Vec<u32> = self.citizens.iter().map(|c| c.citizen_id).collect();
        let bounds = self.config.city_bounds_m;
        let Some(idx) = self
            .citizens
            .iter()
            .position(|c| c.citizen_id == citizen_id)
        else {
            return;
        };
        let cur_pos = self.citizens[idx].pos;
        let loc = nearest_place_name(cur_pos, world_places);

        // Sanitize step coordinates & target IDs against the real live world.
        let nearest_other = self
            .citizens
            .iter()
            .filter(|o| o.citizen_id != citizen_id)
            .min_by(|a, b| {
                let da = geom::hypot(a.pos[0] - cur_pos[0], a.pos[1] - cur_pos[1]);
                let db = geom::hypot(b.pos[0] - cur_pos[0], b.pos[1] - cur_pos[1]);
                da.total_cmp(&db)
            })
            .map(|o| o.citizen_id);

        for action in &mut decision.steps {
            match action {
                MindAction::WalkTo { x, z, place, .. } => {
                    if !x.is_finite() || !z.is_finite() {
                        if let Some(p) = world_places
                            .iter()
                            .find(|p| p.name.eq_ignore_ascii_case(place))
                            .or_else(|| world_places.first())
                        {
                            *x = p.x;
                            *z = p.z;
                        } else {
                            *x = cur_pos[0];
                            *z = cur_pos[1];
                        }
                    }
                    if let Some((bmin, bmax)) = bounds {
                        *x = x.clamp(bmin[0], bmax[0]);
                        *z = z.clamp(bmin[1], bmax[1]);
                    } else {
                        let dx = *x - cur_pos[0];
                        let dz = *z - cur_pos[1];
                        let d = geom::hypot(dx, dz);
                        if d > 120.0 {
                            *x = cur_pos[0] + dx / d * 120.0;
                            *z = cur_pos[1] + dz / d * 120.0;
                        }
                    }
                }
                MindAction::ApproachCitizen { target_id, .. }
                | MindAction::PhysicalAct { target_id, .. } => {
                    let valid = (*target_id != citizen_id && valid_ids.contains(target_id))
                        || (*target_id == PLAYER_ACTOR_ID && self.player_pos.is_some());
                    if !valid {
                        if let Some(fallback_id) = nearest_other {
                            *target_id = fallback_id;
                        }
                    }
                }
                MindAction::Speak { target_id, .. } => {
                    if let Some(tid) = *target_id {
                        let valid = (tid != citizen_id && valid_ids.contains(&tid))
                            || (tid == PLAYER_ACTOR_ID && self.player_pos.is_some());
                        if !valid {
                            *target_id = nearest_other;
                        }
                    }
                }
                _ => {}
            }
        }

        let spoken_line = decision.steps.iter().find_map(|s| match s {
            MindAction::Speak { line, .. } => Some(line.clone()),
            MindAction::CallEmergency { reason, .. } => Some(format!("Nine-one-one: {reason}")),
            _ => None,
        });

        let c = &mut self.citizens[idx];
        c.in_flight = false;
        c.last_think_time_s = sim_time;
        c.next_routine_think_s = sim_time + self.config.routine_interval_s;
        c.total_decisions = c.total_decisions.saturating_add(1);
        if llm_live {
            c.live_llm_decisions = c.live_llm_decisions.saturating_add(1);
        }
        if !decision.thought.is_empty() {
            c.current_thought = decision.thought.clone();
        }
        if !decision.new_goal.is_empty() {
            c.current_goal = decision.new_goal.clone();
        }
        c.mood = decision.emotion.clone();
        apply_emotion_vector(c, &decision.emotion);

        if !decision.memory_note.is_empty() {
            c.add_memory(MemoryEntry {
                sim_time_s: sim_time,
                summary: decision.memory_note.clone(),
                importance: if urgency == Urgency::Immediate {
                    0.80
                } else {
                    0.50
                },
                actors: vec![citizen_id],
                location: loc,
            });
        }

        c.active_plan.clear();
        for action in &decision.steps {
            c.active_plan.push_back(MindStep::new(action.clone()));
        }

        let citizen_name = c.name.clone();
        self.stats.decisions_applied += 1;
        self.push_log(MindDecisionLog {
            sim_time_s: sim_time,
            citizen_id,
            citizen_name,
            trigger: trigger.to_string(),
            urgency,
            llm_live,
            llm_ms,
            thought: decision.thought,
            new_goal: decision.new_goal,
            memory_note: decision.memory_note,
            emotion: decision.emotion,
            steps: decision.steps,
            spoken_line,
            error,
        });
    }

    fn push_log(&mut self, log: MindDecisionLog) {
        if self.decision_logs.len() >= MAX_DECISION_LOGS {
            self.decision_logs.remove(0);
        }
        self.decision_logs.push(log);
    }

    fn step_citizens_physics(
        &mut self,
        dt: f64,
        sim_time: f64,
        rain: f32,
        world_places: &[WorldPlace],
    ) {
        let n = self.citizens.len();
        // Snapshot positions for clean non-overlapping separation and target tracking.
        let snap: Vec<(u32, [f64; 2], String)> = self
            .citizens
            .iter()
            .map(|c| (c.citizen_id, c.pos, c.name.clone()))
            .collect();

        // Queued side effects to apply after per-citizen step (gossip, knockback, witness alerts).
        let mut pending_speeches: Vec<(
            usize,
            Option<u32>,
            String,
            String,
            SpeakVolume,
            bool,
            bool,
        )> = Vec::new();
        let mut pending_physicals: Vec<(usize, u32, PhysicalActKind)> = Vec::new();
        let mut pending_calls: Vec<(usize, String, bool)> = Vec::new();

        for i in 0..n {
            let c = &mut self.citizens[i];
            let dt_f = dt as f32;

            // Needs & emotional decay.
            c.needs.hunger = (c.needs.hunger + 0.0012 * dt_f).clamp(0.0, 1.0);
            c.needs.social = (c.needs.social - 0.0015 * dt_f).clamp(0.0, 1.0);
            c.needs.curiosity = (c.needs.curiosity + 0.0008 * dt_f).clamp(0.0, 1.0);
            if rain >= 0.25 && !is_sheltered_at(c.pos, world_places) {
                c.needs.stress = (c.needs.stress + 0.008 * dt_f).clamp(0.0, 1.0);
            } else {
                c.needs.stress = (c.needs.stress - 0.010 * dt_f).clamp(0.0, 1.0);
            }
            c.anger = (c.anger - 0.014 * dt_f).clamp(0.0, 1.0);
            c.fear = (c.fear - 0.018 * dt_f).clamp(0.0, 1.0);

            if sim_time >= c.active_speech_until_s {
                c.active_speech_line = None;
                c.active_speech_target = None;
            }

            if sim_time < c.recoil_until_s {
                c.active_action_cue = NpcActionCue::ShoveRecoil;
                c.vel = [c.vel[0] * 0.85, c.vel[1] * 0.85];
                continue;
            }

            let Some(mut step) = c.active_plan.pop_front() else {
                c.vel = [0.0, 0.0];
                c.active_action_cue = NpcActionCue::None;
                c.active_action_phase = 0.0;
                c.active_social_state = SocialState::None;
                c.needs.fatigue = (c.needs.fatigue - 0.010 * dt_f).clamp(0.0, 1.0);
                continue;
            };

            let just_started = !step.started;
            step.started = true;
            step.elapsed_s += dt_f;

            let mut step_done = false;
            match &step.action {
                MindAction::WalkTo { place, x, z, pace } => {
                    c.active_action_cue = NpcActionCue::None;
                    c.active_social_state = SocialState::None;
                    c.active_look_at = Some([*x, *z]);
                    let speed = pace.speed_mps();
                    let (new_pos, new_vel, arrived) = advance_toward(
                        c.citizen_id,
                        c.pos,
                        [*x, *z],
                        0.85,
                        speed,
                        dt,
                        &snap,
                        self.player_pos,
                    );
                    c.pos = new_pos;
                    c.vel = new_vel;
                    let spd = c.speed_mps();
                    if spd > 0.06 {
                        c.facing_yaw = turn_toward_yaw(
                            c.facing_yaw,
                            new_vel[0].atan2(new_vel[1]) as f32,
                            dt_f,
                        );
                        c.gait +=
                            std::f64::consts::PI * crate::pedestrians::cadence_for_speed(spd) * dt;
                    }
                    c.needs.fatigue =
                        (c.needs.fatigue + (speed as f32 * 0.0025) * dt_f).clamp(0.0, 1.0);
                    if arrived || step.elapsed_s >= 22.0 {
                        c.vel = [0.0, 0.0];
                        if arrived {
                            c.add_memory(MemoryEntry {
                                sim_time_s: sim_time,
                                summary: format!("Arrived at {place}"),
                                importance: 0.30,
                                actors: vec![c.citizen_id],
                                location: place.clone(),
                            });
                        }
                        step_done = true;
                    }
                }
                MindAction::ApproachCitizen {
                    target_id,
                    distance_m,
                    pace,
                } => {
                    c.active_action_cue = NpcActionCue::None;
                    let target_pos = resolve_actor_pos(*target_id, &snap, self.player_pos);
                    if let Some(tpos) = target_pos {
                        c.active_look_at = Some(tpos);
                        let stop_d = f64::from(distance_m.clamp(0.9, 6.0));
                        let speed = pace.speed_mps();
                        let (new_pos, new_vel, arrived) = advance_toward(
                            c.citizen_id,
                            c.pos,
                            tpos,
                            stop_d,
                            speed,
                            dt,
                            &snap,
                            self.player_pos,
                        );
                        c.pos = new_pos;
                        c.vel = new_vel;
                        let spd = c.speed_mps();
                        if spd > 0.06 {
                            c.facing_yaw = turn_toward_yaw(
                                c.facing_yaw,
                                new_vel[0].atan2(new_vel[1]) as f32,
                                dt_f,
                            );
                            c.gait += std::f64::consts::PI
                                * crate::pedestrians::cadence_for_speed(spd)
                                * dt;
                        } else {
                            let face = (tpos[0] - c.pos[0]).atan2(tpos[1] - c.pos[1]) as f32;
                            c.facing_yaw = turn_toward_yaw(c.facing_yaw, face, dt_f);
                        }
                        if arrived || step.elapsed_s >= 16.0 {
                            c.vel = [0.0, 0.0];
                            let face = (tpos[0] - c.pos[0]).atan2(tpos[1] - c.pos[1]) as f32;
                            c.facing_yaw = face;
                            step_done = true;
                        }
                    } else {
                        c.vel = [0.0, 0.0];
                        step_done = true;
                    }
                }
                MindAction::Speak {
                    target_id,
                    line,
                    emotion,
                    volume,
                } => {
                    c.vel = [0.0, 0.0];
                    if let Some(tpos) =
                        target_id.and_then(|tid| resolve_actor_pos(tid, &snap, self.player_pos))
                    {
                        c.active_look_at = Some(tpos);
                        let face = (tpos[0] - c.pos[0]).atan2(tpos[1] - c.pos[1]) as f32;
                        c.facing_yaw = turn_toward_yaw(c.facing_yaw, face, dt_f);
                    }
                    c.active_social_state = if *volume == SpeakVolume::Shout || c.anger >= 0.55 {
                        SocialState::ArgueTalk
                    } else if c.warmth >= 0.55 {
                        SocialState::ChatTalk
                    } else {
                        SocialState::ChatTalk
                    };
                    let dur = estimate_speech_duration_s(line, c.voice_profile.speaking_rate);
                    if just_started {
                        c.active_speech_line = Some(line.clone());
                        c.active_speech_emotion = emotion.clone();
                        c.active_speech_target = *target_id;
                        c.active_speech_until_s = sim_time + f64::from(dur);
                        c.needs.social = (c.needs.social + 0.12).clamp(0.0, 1.0);
                        pending_speeches.push((
                            i,
                            *target_id,
                            line.clone(),
                            emotion.clone(),
                            *volume,
                            false,
                            false,
                        ));
                    }
                    if step.elapsed_s >= dur.min(4.2) {
                        step_done = true;
                    }
                }
                MindAction::Pose {
                    posture,
                    duration_s,
                } => {
                    c.vel = [0.0, 0.0];
                    let dur = duration_s.clamp(1.0, 12.0);
                    c.active_action_cue = posture.to_action_cue();
                    c.active_action_phase = (step.elapsed_s / dur).clamp(0.0, 1.0);
                    c.active_held_prop = posture.held_prop();
                    c.active_social_state = posture.social_state();
                    match posture {
                        MindPosture::Coffee => {
                            c.needs.hunger = (c.needs.hunger - 0.04 * dt_f).clamp(0.0, 1.0);
                            c.needs.fatigue = (c.needs.fatigue - 0.03 * dt_f).clamp(0.0, 1.0);
                        }
                        MindPosture::Sit | MindPosture::LeanWall | MindPosture::Idle => {
                            c.needs.fatigue = (c.needs.fatigue - 0.025 * dt_f).clamp(0.0, 1.0);
                        }
                        MindPosture::HandsUp | MindPosture::CrouchCover => {
                            c.fear = c.fear.max(0.75);
                        }
                        _ => {}
                    }
                    if step.elapsed_s >= dur {
                        c.active_action_cue = NpcActionCue::None;
                        c.active_action_phase = 0.0;
                        step_done = true;
                    }
                }
                MindAction::PhysicalAct { target_id, kind } => {
                    let tpos = resolve_actor_pos(*target_id, &snap, self.player_pos);
                    if *kind == PhysicalActKind::FleeFrom {
                        c.active_action_cue = NpcActionCue::None;
                        c.active_social_state = SocialState::PanicFlee;
                        c.fear = c.fear.max(0.75);
                        if let Some(tp) = tpos {
                            let dx = c.pos[0] - tp[0];
                            let dz = c.pos[1] - tp[1];
                            let d = geom::hypot(dx, dz).max(1e-3);
                            let away_goal = [c.pos[0] + dx / d * 12.0, c.pos[1] + dz / d * 12.0];
                            let (new_pos, new_vel, _) = advance_toward(
                                c.citizen_id,
                                c.pos,
                                away_goal,
                                0.2,
                                MindPace::Sprint.speed_mps(),
                                dt,
                                &snap,
                                self.player_pos,
                            );
                            c.pos = new_pos;
                            c.vel = new_vel;
                            let spd = c.speed_mps();
                            if spd > 0.06 {
                                c.facing_yaw = turn_toward_yaw(
                                    c.facing_yaw,
                                    new_vel[0].atan2(new_vel[1]) as f32,
                                    dt_f,
                                );
                                c.gait += std::f64::consts::PI
                                    * crate::pedestrians::cadence_for_speed(spd)
                                    * dt;
                            }
                        }
                        if just_started {
                            pending_physicals.push((i, *target_id, *kind));
                        }
                        if step.elapsed_s >= 2.8 {
                            c.vel = [0.0, 0.0];
                            step_done = true;
                        }
                    } else {
                        c.vel = [0.0, 0.0];
                        if let Some(tp) = tpos {
                            c.active_look_at = Some(tp);
                            let dx = tp[0] - c.pos[0];
                            let dz = tp[1] - c.pos[1];
                            let d = geom::hypot(dx, dz).max(1e-4);
                            c.facing_yaw = turn_toward_yaw(c.facing_yaw, dx.atan2(dz) as f32, dt_f);
                            c.active_action_dir_xz = [(dx / d) as f32, (dz / d) as f32];
                        }
                        c.active_action_cue = kind.to_action_cue();
                        let dur = if kind.is_violent() { 1.25 } else { 1.65 };
                        c.active_action_phase = (step.elapsed_s / dur).clamp(0.0, 1.0);
                        c.active_social_state = if kind.is_hostile() {
                            SocialState::ConfrontThief
                        } else {
                            SocialState::Greeting
                        };
                        if just_started {
                            pending_physicals.push((i, *target_id, *kind));
                        }
                        if step.elapsed_s >= dur {
                            c.active_action_cue = NpcActionCue::None;
                            c.active_action_phase = 0.0;
                            step_done = true;
                        }
                    }
                }
                MindAction::CallEmergency {
                    reason,
                    covert_whisper,
                } => {
                    c.vel = [0.0, 0.0];
                    c.active_held_prop = HeldPropKind::Phone;
                    c.active_action_cue = NpcActionCue::Dial911;
                    let dur = 2.8_f32;
                    c.active_action_phase = (step.elapsed_s / dur).clamp(0.0, 1.0);
                    c.active_social_state = SocialState::BystanderLook;
                    if just_started {
                        let loc = nearest_place_name(c.pos, world_places);
                        let spoken = if *covert_whisper {
                            format!("Nine-one-one, please send help quietly near {loc}, {reason}.")
                        } else {
                            format!("Nine-one-one! Send police to {loc} right now, {reason}!")
                        };
                        let vol = if *covert_whisper {
                            SpeakVolume::Whisper
                        } else {
                            SpeakVolume::Normal
                        };
                        let emo = if *covert_whisper {
                            "afraid"
                        } else {
                            "panicked"
                        }
                        .to_string();
                        c.active_speech_line = Some(spoken.clone());
                        c.active_speech_emotion = emo.clone();
                        c.active_speech_until_s = sim_time + f64::from(dur);
                        pending_speeches.push((i, None, spoken, emo, vol, true, *covert_whisper));
                        pending_calls.push((i, reason.clone(), *covert_whisper));
                    }
                    if step.elapsed_s >= dur {
                        c.active_action_cue = NpcActionCue::None;
                        c.active_action_phase = 0.0;
                        step_done = true;
                    }
                }
                MindAction::Reflect { note, duration_s } => {
                    c.vel = [0.0, 0.0];
                    c.active_action_cue = NpcActionCue::None;
                    let dur = duration_s.clamp(1.0, 6.0);
                    if just_started && !note.is_empty() {
                        c.current_thought = note.clone();
                        c.add_memory(MemoryEntry {
                            sim_time_s: sim_time,
                            summary: format!("Reflected: {note}"),
                            importance: 0.42,
                            actors: vec![c.citizen_id],
                            location: nearest_place_name(c.pos, world_places),
                        });
                    }
                    c.needs.stress = (c.needs.stress - 0.025 * dt_f).clamp(0.0, 1.0);
                    if step.elapsed_s >= dur {
                        step_done = true;
                    }
                }
            }

            if !step_done {
                c.active_plan.push_front(step);
            }
        }

        // Apply gossip & speech propagation side effects.
        for (speaker_idx, target_id, line, emotion, volume, is_911, covert_whisper) in
            pending_speeches
        {
            self.emit_and_propagate_speech(
                speaker_idx,
                target_id,
                line,
                emotion,
                volume,
                is_911,
                covert_whisper,
                sim_time,
                world_places,
            );
        }

        // Apply physical acts, recoil separation, relationship/memory updates, and witness interrupts.
        for (actor_idx, target_id, kind) in pending_physicals {
            self.apply_physical_act(actor_idx, target_id, kind, sim_time, world_places);
        }

        // Apply emergency 911 calls.
        for (caller_idx, reason, covert_whisper) in pending_calls {
            self.apply_emergency_call(caller_idx, reason, covert_whisper, sim_time);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_and_propagate_speech(
        &mut self,
        speaker_idx: usize,
        target_id: Option<u32>,
        line: String,
        emotion: String,
        volume: SpeakVolume,
        is_911: bool,
        covert_whisper: bool,
        sim_time: f64,
        world_places: &[WorldPlace],
    ) {
        let (
            speaker_id,
            speaker_name,
            pos,
            facing_yaw,
            voice_profile,
            anger,
            fear,
            warmth,
            llm_live,
        ) = {
            let s = &self.citizens[speaker_idx];
            (
                s.citizen_id,
                s.name.clone(),
                s.pos,
                s.facing_yaw,
                s.voice_profile.clone(),
                s.anger,
                s.fear,
                s.warmth,
                s.live_llm_decisions > 0,
            )
        };
        let utterance_id = self.next_utterance_id;
        self.next_utterance_id = self.next_utterance_id.saturating_add(1);
        let est_duration_s = estimate_speech_duration_s(&line, voice_profile.speaking_rate);

        let speech = WorldMindSpeech {
            utterance_id,
            sim_time_s: sim_time,
            speaker_id,
            speaker_name: speaker_name.clone(),
            target_id,
            pos,
            facing_yaw,
            line: line.clone(),
            emotion: emotion.clone(),
            volume,
            est_duration_s,
            is_emergency_911: is_911,
            covert_whisper,
            llm_live,
        };
        let dlg = speech.to_dialogue_event(utterance_id, voice_profile, anger, fear, warmth);
        self.out_speeches.push(speech);
        self.out_dialogue_events.push(dlg);
        self.stats.speeches_emitted += 1;

        self.out_events.push(WorldEvent::Speech {
            sim_time_s: sim_time,
            speaker_id,
            speaker_name: speaker_name.clone(),
            target_id,
            pos,
            line: line.clone(),
            emotion: emotion.clone(),
            volume,
        });

        let loc = nearest_place_name(pos, world_places);
        let earshot = volume.earshot_m();
        let hostile_tone = matches!(
            normalize_emotion_label(&emotion),
            "angry" | "annoyed" | "panicked" | "afraid"
        );
        let warm_tone = matches!(
            normalize_emotion_label(&emotion),
            "warm" | "amused" | "calm"
        );

        // Propagate speaker's exact words into every listener within earshot.
        for j in 0..self.citizens.len() {
            if j == speaker_idx {
                continue;
            }
            let dist = geom::hypot(
                self.citizens[j].pos[0] - pos[0],
                self.citizens[j].pos[1] - pos[1],
            );
            if dist > earshot {
                continue;
            }
            let listener_id = self.citizens[j].citizen_id;
            let addressed = target_id == Some(listener_id);
            let importance = if addressed || is_911 || volume == SpeakVolume::Shout {
                0.88
            } else if hostile_tone {
                0.76
            } else {
                0.52
            };
            let summary = if addressed {
                format!("{speaker_name} spoke directly to you ({emotion}): \"{line}\"")
            } else {
                format!("Overheard {speaker_name} ({emotion}): \"{line}\"")
            };
            let mut actors = vec![speaker_id];
            if let Some(tid) = target_id {
                if tid != listener_id {
                    actors.push(tid);
                }
            }
            self.citizens[j].add_memory(MemoryEntry {
                sim_time_s: sim_time,
                summary,
                importance,
                actors,
                location: loc.clone(),
            });
            self.stats.gossip_memories_propagated += 1;

            let trust_delta = if addressed && hostile_tone {
                -0.18
            } else if addressed && warm_tone {
                0.10
            } else if hostile_tone {
                -0.06
            } else {
                0.02
            };
            self.citizens[j].update_relationship(
                speaker_id,
                trust_delta,
                if addressed { 0.08 } else { 0.03 },
                format!("said \"{}\"", truncate_chars(&line, 46)),
            );

            // Organic cognitive interrupt for addressed listener, shouts, or urgent crises.
            if addressed || volume == SpeakVolume::Shout || is_911 {
                let reason = if addressed {
                    format!(
                        "{speaker_name} spoke to you: \"{}\"",
                        truncate_chars(&line, 56)
                    )
                } else if is_911 {
                    format!("Heard {speaker_name} calling 911 nearby")
                } else {
                    format!(
                        "{speaker_name} shouted nearby: \"{}\"",
                        truncate_chars(&line, 56)
                    )
                };
                self.citizens[j].queue_interrupt(Urgency::Immediate, reason);
                self.stats.urgent_interrupts_triggered += 1;
            } else if dist <= 8.5 {
                self.citizens[j].queue_interrupt(
                    Urgency::Reactive,
                    format!(
                        "Overheard {speaker_name} say \"{}\"",
                        truncate_chars(&line, 48)
                    ),
                );
                self.stats.urgent_interrupts_triggered += 1;
            }
        }
    }

    fn apply_physical_act(
        &mut self,
        actor_idx: usize,
        target_id: u32,
        kind: PhysicalActKind,
        sim_time: f64,
        world_places: &[WorldPlace],
    ) {
        let (actor_id, actor_name, actor_pos) = {
            let a = &self.citizens[actor_idx];
            (a.citizen_id, a.name.clone(), a.pos)
        };
        let target_idx = self.citizens.iter().position(|c| c.citizen_id == target_id);
        let target_name = target_idx
            .map(|ti| self.citizens[ti].name.clone())
            .unwrap_or_else(|| format!("citizen #{target_id}"));
        let loc = nearest_place_name(actor_pos, world_places);

        self.stats.physical_acts_executed += 1;
        self.out_events.push(WorldEvent::Physical {
            sim_time_s: sim_time,
            actor_id,
            actor_name: actor_name.clone(),
            target_id,
            target_name: target_name.clone(),
            pos: actor_pos,
            kind,
        });

        // Actor memory & emotions.
        {
            let a = &mut self.citizens[actor_idx];
            a.add_memory(MemoryEntry {
                sim_time_s: sim_time,
                summary: format!("You performed {} toward {}", kind.as_str(), target_name),
                importance: if kind.is_violent() { 0.90 } else { 0.55 },
                actors: vec![actor_id, target_id],
                location: loc.clone(),
            });
            if kind.is_hostile() {
                a.anger = (a.anger + 0.30).min(1.0);
                a.warmth = (a.warmth - 0.25).max(0.0);
                a.needs.stress = (a.needs.stress + 0.22).min(1.0);
                a.update_relationship(
                    target_id,
                    -0.25,
                    0.12,
                    format!("had {} conflict", kind.as_str()),
                );
            } else if matches!(
                kind,
                PhysicalActKind::GreetWarm
                    | PhysicalActKind::HelpUp
                    | PhysicalActKind::GiveItem
                    | PhysicalActKind::BreakUpFight
            ) {
                a.warmth = (a.warmth + 0.18).min(1.0);
                a.needs.social = (a.needs.social + 0.15).min(1.0);
                a.update_relationship(target_id, 0.18, 0.12, format!("did {}", kind.as_str()));
            }
        }

        // Target recoil, emotion spike, memory, and immediate interrupt.
        if let Some(ti) = target_idx {
            let t = &mut self.citizens[ti];
            let dx = t.pos[0] - actor_pos[0];
            let dz = t.pos[1] - actor_pos[1];
            let d = geom::hypot(dx, dz).max(1e-3);
            let ux = dx / d;
            let uz = dz / d;

            if kind.is_violent() {
                let verb = match kind {
                    PhysicalActKind::Shove => "shoved",
                    PhysicalActKind::PushBack => "pushed back against",
                    _ => "struck",
                };
                let push_m = match kind {
                    PhysicalActKind::BrawlStrike => 0.85,
                    PhysicalActKind::Shove | PhysicalActKind::PushBack => 0.65,
                    _ => 0.0,
                };
                t.pos[0] += ux * push_m;
                t.pos[1] += uz * push_m;
                t.facing_yaw = (-ux).atan2(-uz) as f32;
                t.recoil_until_s = sim_time + 0.65;
                t.active_action_cue = NpcActionCue::ShoveRecoil;
                t.active_action_dir_xz = [ux as f32, uz as f32];
                t.anger = (t.anger + 0.45).min(1.0);
                t.fear = (t.fear + 0.35).min(1.0);
                t.warmth = (t.warmth - 0.45).max(0.0);
                t.needs.stress = (t.needs.stress + 0.40).min(1.0);
                t.update_relationship(actor_id, -0.50, 0.18, format!("{verb} you"));
                t.add_memory(MemoryEntry {
                    sim_time_s: sim_time,
                    summary: format!("{actor_name} {verb} you!"),
                    importance: 0.96,
                    actors: vec![actor_id, target_id],
                    location: loc.clone(),
                });
                t.queue_interrupt(Urgency::Immediate, format!("{actor_name} just {verb} you!"));
                self.stats.urgent_interrupts_triggered += 1;
            } else if kind == PhysicalActKind::Argue {
                t.anger = (t.anger + 0.25).min(1.0);
                t.needs.stress = (t.needs.stress + 0.20).min(1.0);
                t.update_relationship(actor_id, -0.22, 0.10, "argued with you");
                t.add_memory(MemoryEntry {
                    sim_time_s: sim_time,
                    summary: format!("{actor_name} started arguing with you"),
                    importance: 0.82,
                    actors: vec![actor_id, target_id],
                    location: loc.clone(),
                });
                t.queue_interrupt(
                    Urgency::Immediate,
                    format!("{actor_name} is arguing with you"),
                );
                self.stats.urgent_interrupts_triggered += 1;
            } else if matches!(
                kind,
                PhysicalActKind::GreetWarm
                    | PhysicalActKind::HelpUp
                    | PhysicalActKind::GiveItem
                    | PhysicalActKind::BreakUpFight
            ) {
                t.warmth = (t.warmth + 0.22).min(1.0);
                t.needs.social = (t.needs.social + 0.18).min(1.0);
                t.needs.stress = (t.needs.stress - 0.12).max(0.0);
                t.update_relationship(
                    actor_id,
                    0.22,
                    0.14,
                    format!("was kind ({})", kind.as_str()),
                );
                t.add_memory(MemoryEntry {
                    sim_time_s: sim_time,
                    summary: format!("{actor_name} did {} for you", kind.as_str()),
                    importance: 0.72,
                    actors: vec![actor_id, target_id],
                    location: loc.clone(),
                });
                t.queue_interrupt(
                    Urgency::Immediate,
                    format!("{actor_name} greeted or helped you ({})", kind.as_str()),
                );
                self.stats.urgent_interrupts_triggered += 1;
            }
        }

        // Bystander witness perception within 18 m.
        for j in 0..self.citizens.len() {
            if j == actor_idx || Some(j) == target_idx {
                continue;
            }
            let dist = geom::hypot(
                self.citizens[j].pos[0] - actor_pos[0],
                self.citizens[j].pos[1] - actor_pos[1],
            );
            if dist > WITNESS_PHYSICAL_RADIUS_M {
                continue;
            }
            let imp = if kind.is_violent() {
                0.90
            } else if kind.is_hostile() {
                0.78
            } else {
                0.45
            };
            self.citizens[j].add_memory(MemoryEntry {
                sim_time_s: sim_time,
                summary: format!(
                    "Witnessed {actor_name} do {} to {target_name}",
                    kind.as_str()
                ),
                importance: imp,
                actors: vec![actor_id, target_id],
                location: loc.clone(),
            });
            self.stats.gossip_memories_propagated += 1;

            if kind.is_hostile() {
                self.citizens[j].needs.stress = (self.citizens[j].needs.stress + 0.18).min(1.0);
                self.citizens[j].update_relationship(
                    actor_id,
                    if kind.is_violent() { -0.28 } else { -0.10 },
                    0.06,
                    format!("saw them {} {target_name}", kind.as_str()),
                );
                self.citizens[j].queue_interrupt(
                    Urgency::Immediate,
                    format!(
                        "Witnessed {actor_name} {} {target_name} nearby!",
                        kind.as_str()
                    ),
                );
                self.stats.urgent_interrupts_triggered += 1;
            }
        }
    }

    fn apply_emergency_call(
        &mut self,
        caller_idx: usize,
        reason: String,
        covert_whisper: bool,
        sim_time: f64,
    ) {
        let (caller_id, caller_name, pos) = {
            let c = &self.citizens[caller_idx];
            (c.citizen_id, c.name.clone(), c.pos)
        };
        let call_id = self.next_call_id;
        self.next_call_id = self.next_call_id.saturating_add(1);
        self.stats.emergency_calls_emitted += 1;
        self.out_emergencies.push(WorldMindEmergency {
            call_id,
            sim_time_s: sim_time,
            caller_id,
            caller_name: caller_name.clone(),
            pos,
            reason: reason.clone(),
            covert_whisper,
        });
        self.out_events.push(WorldEvent::EmergencyCall {
            sim_time_s: sim_time,
            caller_id,
            caller_name,
            pos,
            reason,
            covert_whisper,
        });
    }

    fn schedule_cognition(&mut self, sim_time: f64, rain: f32, world_places: &[WorldPlace]) {
        // Gather eligible citizens sorted by urgency DESC, then longest time since last think.
        let mut candidates: Vec<(Urgency, f64, usize, String)> = Vec::new();
        for (idx, c) in self.citizens.iter().enumerate() {
            // Keep a pending reply while speaking. Replacing a half-spoken
            // plan every time the other party speaks starves its next action.
            if c.in_flight || (sim_time < c.active_speech_until_s && sim_time >= c.recoil_until_s) {
                continue;
            }
            if let Some(urg) = c.pending_interrupt_urgency {
                // Respect a tiny 0.45 s anti-thrash guard for Reactive (Immediate fires immediately).
                let cooldown = if urg == Urgency::Immediate {
                    0.15
                } else {
                    0.60
                };
                if sim_time - c.last_think_time_s >= cooldown {
                    let reason = c
                        .pending_interrupt_reason
                        .clone()
                        .unwrap_or_else(|| "reactive_event".to_string());
                    candidates.push((urg, c.last_think_time_s, idx, reason));
                }
            } else if c.active_plan.is_empty() && sim_time >= c.next_routine_think_s {
                candidates.push((
                    Urgency::Routine,
                    c.last_think_time_s,
                    idx,
                    "plan_completed_choose_next".to_string(),
                ));
            }
        }

        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)));

        for (urgency, _, idx, trigger) in candidates {
            let citizen_id = self.citizens[idx].citizen_id;
            if self.worker.is_some() {
                if let Some(payload) = self.build_prompt_for(
                    citizen_id,
                    sim_time,
                    rain,
                    world_places,
                    urgency,
                    &trigger,
                ) {
                    let submitted = self.worker.as_ref().is_some_and(|w| w.submit(payload));
                    if submitted {
                        let c = &mut self.citizens[idx];
                        c.in_flight = true;
                        c.pending_interrupt_urgency = None;
                        c.pending_interrupt_reason = None;
                        self.stats.jobs_submitted += 1;
                    }
                }
            } else if !self.config.require_live_llm {
                self.citizens[idx].pending_interrupt_urgency = None;
                self.citizens[idx].pending_interrupt_reason = None;
                let fb = self.offline_fallback_decision(citizen_id, sim_time, rain, world_places);
                self.stats.fallback_decisions += 1;
                self.apply_decision(
                    citizen_id,
                    fb,
                    sim_time,
                    &trigger,
                    urgency,
                    false,
                    0.0,
                    None,
                    world_places,
                );
            }
        }
    }

    /// Clean, deterministic offline fallback used ONLY when `endpoint_url` is `None` or unreachable
    /// (and `require_live_llm == false`). Never fabricates canned multi-beat scripts.
    fn offline_fallback_decision(
        &self,
        citizen_id: u32,
        sim_time: f64,
        rain: f32,
        world_places: &[WorldPlace],
    ) -> MindDecision {
        let Some(c) = self.citizen(citizen_id) else {
            return MindDecision {
                thought: "taking a breather".to_string(),
                new_goal: "rest on the sidewalk".to_string(),
                memory_note: String::new(),
                emotion: "calm".to_string(),
                steps: vec![MindAction::Pose {
                    posture: MindPosture::Idle,
                    duration_s: 3.0,
                }],
            };
        };
        let roll = Key::new()
            .int(u64::from(self.config.seed))
            .str("-wm-fb-")
            .int(u64::from(citizen_id))
            .sep()
            .int(u64::from(c.total_decisions))
            .sep()
            .int(sim_time.max(0.0) as u64)
            .draw();

        // Rain shelter priority if raining.
        if rain >= 0.25 {
            if let Some(sh) = world_places
                .iter()
                .filter(|p| p.is_sheltered)
                .min_by(|a, b| {
                    let da = geom::hypot(a.x - c.pos[0], a.z - c.pos[1]);
                    let db = geom::hypot(b.x - c.pos[0], b.z - c.pos[1]);
                    da.total_cmp(&db)
                })
            {
                return MindDecision {
                    thought: "Need to get under cover from this rain.".to_string(),
                    new_goal: format!("step under {}", sh.name),
                    memory_note: format!("Ducked toward {} in the rain", sh.name),
                    emotion: "wet_miserable".to_string(),
                    steps: vec![
                        MindAction::WalkTo {
                            place: sh.name.clone(),
                            x: sh.x,
                            z: sh.z,
                            pace: MindPace::Hurry,
                        },
                        MindAction::Pose {
                            posture: MindPosture::LeanWall,
                            duration_s: 3.5,
                        },
                    ],
                };
            }
        }

        // If another citizen is nearby, greet or comment naturally.
        if let Some(other) = self
            .citizens
            .iter()
            .filter(|o| o.citizen_id != citizen_id)
            .min_by(|a, b| {
                let da = geom::hypot(a.pos[0] - c.pos[0], a.pos[1] - c.pos[1]);
                let db = geom::hypot(b.pos[0] - c.pos[0], b.pos[1] - c.pos[1]);
                da.total_cmp(&db)
            })
            .filter(|o| geom::hypot(o.pos[0] - c.pos[0], o.pos[1] - c.pos[1]) <= 12.0)
        {
            if roll < 0.55 {
                let trust = c
                    .relationships
                    .get(&other.citizen_id)
                    .map_or(0.0, |r| r.trust);
                if trust < -0.35 || c.anger > 0.60 {
                    return MindDecision {
                        thought: format!("Still frustrated with {}.", other.name),
                        new_goal: "clear the air or move along".to_string(),
                        memory_note: format!("Spoke curtly to {}", other.name),
                        emotion: "annoyed".to_string(),
                        steps: vec![MindAction::Speak {
                            target_id: Some(other.citizen_id),
                            line: format!(
                                "Hey {}, give me some space on the sidewalk.",
                                other.name
                            ),
                            emotion: "annoyed".to_string(),
                            volume: SpeakVolume::Normal,
                        }],
                    };
                }
                return MindDecision {
                    thought: format!("Say a quick hello to {}.", other.name),
                    new_goal: format!("chat briefly with {}", other.name),
                    memory_note: format!("Greeted {} on the block", other.name),
                    emotion: "warm".to_string(),
                    steps: vec![
                        MindAction::ApproachCitizen {
                            target_id: other.citizen_id,
                            distance_m: 2.0,
                            pace: MindPace::Walk,
                        },
                        MindAction::Speak {
                            target_id: Some(other.citizen_id),
                            line: format!("Afternoon {}, busy day out here?", other.name),
                            emotion: "warm".to_string(),
                            volume: SpeakVolume::Normal,
                        },
                    ],
                };
            }
        }

        // Otherwise wander to a nearby place.
        if !world_places.is_empty() {
            let p_idx = ((roll * world_places.len() as f64) as usize) % world_places.len();
            let place = &world_places[p_idx];
            return MindDecision {
                thought: format!("Head over by {} for a minute.", place.name),
                new_goal: format!("visit {}", place.name),
                memory_note: format!("Walked over toward {}", place.name),
                emotion: "calm".to_string(),
                steps: vec![
                    MindAction::WalkTo {
                        place: place.name.clone(),
                        x: place.x,
                        z: place.z,
                        pace: MindPace::Walk,
                    },
                    MindAction::Pose {
                        posture: if c.needs.hunger > 0.45 {
                            MindPosture::Coffee
                        } else {
                            MindPosture::Watch
                        },
                        duration_s: 3.0,
                    },
                ],
            };
        }

        MindDecision {
            thought: "Pause and take in the street.".to_string(),
            new_goal: "enjoy the neighborhood".to_string(),
            memory_note: String::new(),
            emotion: "calm".to_string(),
            steps: vec![MindAction::Pose {
                posture: MindPosture::Watch,
                duration_s: 3.0,
            }],
        }
    }

    /// Construct a balanced, grounded default San Francisco neighborhood cast + landmarks
    /// centered around `origin` (zero hardcoded story scripts — purely organic starting personas!).
    pub fn default_sf_cast(origin: [f64; 2], seed: u32) -> (Vec<CitizenMind>, Vec<WorldPlace>) {
        let ox = origin[0];
        let oz = origin[1];
        let places = vec![
            WorldPlace {
                name: "Bay Market".to_string(),
                kind: "market".to_string(),
                x: ox - 10.0,
                z: oz - 6.0,
                is_sheltered: true,
            },
            WorldPlace {
                name: "Corner Espresso".to_string(),
                kind: "cafe".to_string(),
                x: ox + 11.0,
                z: oz - 5.0,
                is_sheltered: true,
            },
            WorldPlace {
                name: "Market Plaza Bench".to_string(),
                kind: "plaza".to_string(),
                x: ox + 1.0,
                z: oz + 8.0,
                is_sheltered: false,
            },
            WorldPlace {
                name: "Muni Bus Shelter".to_string(),
                kind: "transit".to_string(),
                x: ox - 12.0,
                z: oz + 9.0,
                is_sheltered: true,
            },
            WorldPlace {
                name: "Crosswalk Corner".to_string(),
                kind: "corner".to_string(),
                x: ox + 13.0,
                z: oz + 8.0,
                is_sheltered: false,
            },
            WorldPlace {
                name: "Sidewalk Awning".to_string(),
                kind: "awning".to_string(),
                x: ox,
                z: oz - 10.0,
                is_sheltered: true,
            },
        ];

        let specs: &[(u32, &str, u8, &str, &str, &str, [f64; 2])] = &[
            (
                1001,
                "Maya Chen",
                29,
                "barista",
                "warm brisk young woman, clear Bay Area cadence",
                "observant, friendly, caffeinated, protective of regulars",
                [ox + 8.5, oz - 3.5],
            ),
            (
                1002,
                "Devon Brooks",
                34,
                "bike courier",
                "crisp hurried man in his thirties, clipped phrasing",
                "impatient, sharp-tongued when stressed, loyal friend",
                [ox - 4.0, oz + 2.0],
            ),
            (
                1003,
                "Elena Morales",
                42,
                "market clerk",
                "steady warm mid-forties woman, grounded articulation",
                "practical, watchful, dislikes rowdy behavior near the store",
                [ox - 8.0, oz - 4.5],
            ),
            (
                1004,
                "Marcus Reed",
                38,
                "software engineer",
                "dry measured man in his thirties, relaxed vowels",
                "curious, slightly distracted, avoids conflict unless pushed",
                [ox + 2.5, oz + 5.5],
            ),
            (
                1005,
                "Samira Patel",
                25,
                "grad student",
                "bright animated young woman, quick expressive phrasing",
                "sociable, empathetic, quick to check on people or call for help",
                [ox - 7.5, oz + 6.5],
            ),
            (
                1006,
                "Arthur Vance",
                64,
                "retired machinist",
                "gravelly unhurried older man, low resonant chest tone",
                "blunt, neighborhood-proud, enjoys bantering at the corner",
                [ox + 9.5, oz + 5.0],
            ),
        ];

        let mut citizens = Vec::with_capacity(specs.len());
        for &(id, name, age, occ, voice, traits, pos) in specs {
            let mut m = CitizenMind::new(id, name, age, occ, voice, traits, pos, seed);
            m.facing_yaw = (ox - pos[0]).atan2(oz - pos[1]) as f32;
            citizens.push(m);
        }
        (citizens, places)
    }
}

// ---------------------------------------------------------------------------
// Internal Prompt & Physical Steering Helpers
// ---------------------------------------------------------------------------

const WORLD_MIND_SYSTEM_PROMPT: &str = "Choose a natural next action as this resident. Use listed IDs and places. Prefer one action. If speaking, reply in under 10 words. JSON only.";

fn nearest_place_name(pos: [f64; 2], places: &[WorldPlace]) -> String {
    places
        .iter()
        .min_by(|a, b| {
            let da = geom::hypot(a.x - pos[0], a.z - pos[1]);
            let db = geom::hypot(b.x - pos[0], b.z - pos[1]);
            da.total_cmp(&db)
        })
        .map_or_else(|| "the block".to_string(), |p| p.name.clone())
}

fn is_sheltered_at(pos: [f64; 2], places: &[WorldPlace]) -> bool {
    places
        .iter()
        .any(|p| p.is_sheltered && geom::hypot(p.x - pos[0], p.z - pos[1]) <= 4.5)
}

fn resolve_actor_pos(
    actor_id: u32,
    snap: &[(u32, [f64; 2], String)],
    player_pos: Option<[f64; 2]>,
) -> Option<[f64; 2]> {
    if actor_id == PLAYER_ACTOR_ID {
        return player_pos;
    }
    snap.iter()
        .find(|(id, _, _)| *id == actor_id)
        .map(|(_, pos, _)| *pos)
}

#[allow(clippy::too_many_arguments)]
fn advance_toward(
    self_id: u32,
    pos: [f64; 2],
    goal: [f64; 2],
    stop_dist: f64,
    speed: f64,
    dt: f64,
    snap: &[(u32, [f64; 2], String)],
    player_pos: Option<[f64; 2]>,
) -> ([f64; 2], [f64; 2], bool) {
    let dx = goal[0] - pos[0];
    let dz = goal[1] - pos[1];
    let dist = geom::hypot(dx, dz);
    if dist <= stop_dist {
        return (pos, [0.0, 0.0], true);
    }
    let step_speed = speed.min((dist - stop_dist * 0.5).max(0.4) / dt.max(1e-3));
    let mut vx = (dx / dist) * step_speed;
    let mut vz = (dz / dist) * step_speed;

    // Lightweight personal-space separation (`min_sep = 0.80 m`) so citizens never overlap.
    const MIN_SEP: f64 = 0.80;
    for &(oid, opos, _) in snap {
        if oid == self_id {
            continue;
        }
        let rx = pos[0] - opos[0];
        let rz = pos[1] - opos[1];
        let d = geom::hypot(rx, rz);
        if d < MIN_SEP && d > 1e-4 {
            let push = ((MIN_SEP - d) / MIN_SEP) * speed * 1.4;
            vx += (rx / d) * push;
            vz += (rz / d) * push;
        }
    }
    if let Some(pp) = player_pos {
        let rx = pos[0] - pp[0];
        let rz = pos[1] - pp[1];
        let d = geom::hypot(rx, rz);
        if d < MIN_SEP && d > 1e-4 {
            let push = ((MIN_SEP - d) / MIN_SEP) * speed * 1.4;
            vx += (rx / d) * push;
            vz += (rz / d) * push;
        }
    }

    let out_spd = geom::hypot(vx, vz);
    if out_spd > speed && out_spd > 1e-6 {
        vx = vx / out_spd * speed;
        vz = vz / out_spd * speed;
    }
    let next = [pos[0] + vx * dt, pos[1] + vz * dt];
    let arrived = geom::hypot(goal[0] - next[0], goal[1] - next[1]) <= stop_dist;
    (next, [vx, vz], arrived)
}

fn turn_toward_yaw(current: f32, target: f32, dt: f32) -> f32 {
    let diff = normalize_angle(f64::from(target - current)) as f32;
    let max_turn = 5.5 * dt;
    normalize_angle(f64::from(current + diff.clamp(-max_turn, max_turn))) as f32
}

fn apply_emotion_vector(c: &mut CitizenMind, emotion: &str) {
    match normalize_emotion_label(emotion) {
        "warm" | "amused" => {
            c.warmth = (c.warmth + 0.18).min(1.0);
            c.anger = (c.anger - 0.15).max(0.0);
            c.fear = (c.fear - 0.15).max(0.0);
        }
        "annoyed" => {
            c.anger = c.anger.max(0.42);
            c.warmth = (c.warmth - 0.15).max(0.0);
        }
        "angry" => {
            c.anger = c.anger.max(0.78);
            c.warmth = (c.warmth - 0.30).max(0.0);
        }
        "startled" => {
            c.fear = c.fear.max(0.45);
        }
        "afraid" => {
            c.fear = c.fear.max(0.68);
        }
        "panicked" => {
            c.fear = c.fear.max(0.88);
        }
        "calm" | "curious" => {
            c.anger = (c.anger - 0.10).max(0.0);
            c.fear = (c.fear - 0.10).max(0.0);
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Mock HTTP/1.1 Server, Memory Retrieval, Gossip, Physics, Live Smoke)
// ---------------------------------------------------------------------------

use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;

#[test]
fn memory_retrieval_ranks_recency_importance_and_relevance() {
    let mut c = CitizenMind::new(
        1,
        "Maya",
        29,
        "barista",
        "warm young woman",
        "observant",
        [0.0, 0.0],
        7,
    );
    c.add_memory(MemoryEntry {
        sim_time_s: 10.0,
        summary: "Old low-importance walk".into(),
        importance: 0.2,
        actors: vec![99],
        location: "Park".into(),
    });
    c.add_memory(MemoryEntry {
        sim_time_s: 290.0,
        summary: "Devon shoved someone right outside Bay Market".into(),
        importance: 0.95,
        actors: vec![2],
        location: "Bay Market".into(),
    });
    c.add_memory(MemoryEntry {
        sim_time_s: 280.0,
        summary: "Ordered an espresso at Corner Espresso".into(),
        importance: 0.40,
        actors: vec![3],
        location: "Corner Espresso".into(),
    });
    c.add_memory(MemoryEntry {
        sim_time_s: 50.0,
        summary: "Devon helped pick up dropped groceries at Bay Market".into(),
        importance: 0.85,
        actors: vec![2],
        location: "Bay Market".into(),
    });

    let top = c.retrieve_memories(300.0, &[2], "Bay Market", 2);
    assert_eq!(top.len(), 2);
    assert!(top[0].summary.contains("Devon shoved"));
    assert!(top[1].summary.contains("Devon helped"));
}

#[test]
fn json_parser_handles_strict_schema_and_strips_think_tags() {
    let strict = r#"{
        "thought": "Maya looks stressed in the rain",
        "new_goal": "check on Maya near the awning",
        "memory_note": "Saw Maya hurrying under the awning",
        "emotion": "warm",
        "steps": [
            {"action": "approach_citizen", "target_id": 1001, "distance_m": 1.8, "pace": "hurry"},
            {"action": "speak", "target_id": 1001, "line": "Hey Maya, want to grab cover under the awning?", "emotion": "warm", "volume": "normal"},
            {"action": "pose", "posture": "coffee", "duration_s": 3.5}
        ]
    }"#;
    let (dec, had_think) = parse_mind_decision_json(strict).expect("valid MindDecision");
    assert!(!had_think);
    assert_eq!(dec.emotion, "warm");
    assert_eq!(dec.steps.len(), 3);
    assert!(matches!(
        dec.steps[0],
        MindAction::ApproachCitizen {
            target_id: 1001,
            ..
        }
    ));
    assert!(matches!(
        dec.steps[1],
        MindAction::Speak {
            volume: SpeakVolume::Normal,
            ..
        }
    ));
    assert!(matches!(
        dec.steps[2],
        MindAction::Pose {
            posture: MindPosture::Coffee,
            ..
        }
    ));

    let with_think = format!("<think>internal reasoning</think>\n```json\n{strict}\n```");
    let (dec2, had_think2) = parse_mind_decision_json(&with_think).expect("strip think + fences");
    assert!(had_think2);
    assert_eq!(dec2.steps.len(), 3);
}

#[test]
fn resident_planner_rejects_remote_endpoints_before_connecting() {
    for url in [
        "http://example.invalid/v1/chat/completions",
        "http://192.0.2.1:8088/",
    ] {
        let config = WorldMindConfig::with_endpoint(url);
        let error = WorldMindWorker::residents(&config)
            .err()
            .expect("a remote endpoint must be refused");
        assert!(error.to_string().contains("loopback"));
    }
}

#[test]
fn http_url_parser_and_chunked_decoder_work() {
    let u = parse_http_url("http://127.0.0.1:8088/v1/chat/completions").unwrap();
    assert_eq!(u.host, "127.0.0.1");
    assert_eq!(u.port, 8088);
    assert_eq!(u.path, "/v1/chat/completions");

    let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    let (code, body) = parse_http_response(chunked).unwrap();
    assert_eq!(code, 200);
    assert_eq!(body, "hello world");
}

/// Spawn a local mock OpenAI-compatible HTTP/1.1 server on an ephemeral port that responds
/// dynamically based on the citizen ID and trigger in the request body.
fn spawn_mock_llm_server(max_requests: usize) -> (String, Arc<AtomicUsize>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral mock HTTP server");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(false).unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let count_srv = Arc::clone(&count);

    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = None;
            let mut hdr_end = None;
            loop {
                match stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&tmp[..n]);
                        if hdr_end.is_none() {
                            if let Some((e, sep)) = find_header_end(&buf) {
                                hdr_end = Some(e + sep);
                                let hdrs = String::from_utf8_lossy(&buf[..e]);
                                for l in hdrs.lines() {
                                    if let Some((k, v)) = l.split_once(':') {
                                        if k.trim().eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse::<usize>().ok();
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(he), Some(cl)) = (hdr_end, content_len) {
                            if buf.len() >= he + cl {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let Some(body) = hdr_end else { break };
            let req: Value = serde_json::from_slice(&buf[body..]).unwrap();
            let req_text = req["messages"][1]["content"].as_str().unwrap();
            let n = count_srv.fetch_add(1, Ordering::SeqCst);

            // Parse citizen id and build distinct multi-turn organic JSON responses!
            let decision_json = if req_text.starts_with("YOU: id=1001 ") {
                if req_text.contains("just shoved you") || req_text.contains("shoved") {
                    json!({
                        "thought": "I need to call for help right away",
                        "new_goal": "report the street altercation",
                        "memory_note": "Called 911 after altercation",
                        "emotion": "panicked",
                        "steps": [
                            {"action": "call_emergency", "reason": "someone just shoved a resident near Bay Market", "covert_whisper": false}
                        ]
                    })
                } else if req_text.contains("bike chain") {
                    json!({
                        "thought":"Devon wants space",
                        "new_goal":"wait for Devon",
                        "memory_note":"Devon had bike trouble",
                        "emotion":"calm",
                        "steps":[{"action":"pose","posture":"watch","duration_s":2.0}]
                    })
                } else {
                    json!({
                        "thought": "Say hi to Devon across the corner",
                        "new_goal": "greet Devon warmly",
                        "memory_note": "Approached Devon to say hello",
                        "emotion": "warm",
                        "steps": [
                            {"action": "approach_citizen", "target_id": 1002, "distance_m": 1.6, "pace": "walk"},
                            {"action": "speak", "target_id": 1002, "line": "Hey Devon, did the rain slow down your morning deliveries?", "emotion": "warm", "volume": "normal"}
                        ]
                    })
                }
            } else if req_text.starts_with("YOU: id=1002 ") {
                if req_text.contains("morning deliveries") {
                    // Organic escalation test: Devon shoves back in frustration on mock turn 2
                    json!({
                        "thought": "Lost my temper after a rough delivery shift",
                        "new_goal": "push past Maya and vent",
                        "memory_note": "Snapped at Maya in frustration",
                        "emotion": "angry",
                        "steps": [
                            {"action": "speak", "target_id": 1001, "line": "Back off Maya, my bike chain just snapped twice!", "emotion": "angry", "volume": "shout"},
                            {"action": "physical_act", "target_id": 1001, "kind": "shove"}
                        ]
                    })
                } else {
                    json!({
                        "thought": "Grab a coffee before the next drop",
                        "new_goal": "walk to Corner Espresso",
                        "memory_note": "Headed for espresso",
                        "emotion": "rushed",
                        "steps": [
                            {"action": "walk_to", "place": "Corner Espresso", "x": 11.0, "z": -5.0, "pace": "hurry"},
                            {"action": "pose", "posture": "coffee", "duration_s": 2.0}
                        ]
                    })
                }
            } else if req_text.contains("Witnessed") {
                json!({
                    "thought": "That looked heated, call 911 quietly",
                    "new_goal": "alert emergency dispatch",
                    "memory_note": "Reported altercation by Bay Market",
                    "emotion": "afraid",
                    "steps": [
                        {"action": "call_emergency", "reason": "street fight outside Bay Market", "covert_whisper": true}
                    ]
                })
            } else {
                json!({
                    "thought": format!("Watch the block on turn {n}"),
                    "new_goal": "take in the street",
                    "memory_note": "Watched passersby from the plaza",
                    "emotion": "calm",
                    "steps": [
                        {"action": "pose", "posture": "watch", "duration_s": 2.5},
                        {"action": "reflect", "note": "Quiet afternoon on the block", "duration_s": 1.5}
                    ]
                })
            };

            let envelope = json!({
                "id": format!("mock-{n}"),
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": serde_json::to_string(&decision_json).unwrap()
                    }
                }]
            });
            let body = serde_json::to_string(&envelope).unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    (
        format!("http://127.0.0.1:{port}/v1/chat/completions"),
        count,
        handle,
    )
}

#[test]
fn zero_player_autonomous_multi_turn_gossip_shove_witness_and_911_via_mock_http() {
    let (url, req_count, srv_handle) = spawn_mock_llm_server(24);
    let mut cfg = WorldMindConfig::with_endpoint(url);
    cfg.worker_threads = 4;
    cfg.require_live_llm = true;
    cfg.routine_interval_s = 1.5;

    let mut mind = WorldMind::new(cfg);
    assert!(
        mind.player_pos.is_none(),
        "zero-player default must be None"
    );
    assert!(mind.has_live_worker());

    let (cast, places) = WorldMind::default_sf_cast([0.0, 0.0], 42);
    // Place Maya (1001), Devon (1002), and Elena (1003) close enough for immediate organic interaction.
    let mut maya = cast[0].clone();
    maya.pos = [0.0, 0.0];
    let mut devon = cast[1].clone();
    devon.pos = [2.2, 0.0];
    let mut elena = cast[2].clone();
    elena.pos = [4.0, 2.5];
    mind.add_citizen(maya);
    mind.add_citizen(devon);
    mind.add_citizen(elena);

    let mut all_speeches = Vec::new();
    let mut all_dialogues = Vec::new();
    let mut all_emergencies = Vec::new();
    let mut all_events = Vec::new();

    let dt = 1.0 / 60.0;
    for step in 0..720 {
        let sim_time = step as f64 * dt;
        let t0 = Instant::now();
        mind.step(dt, sim_time, 0.0, &places);
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Non-blocking 60 Hz guarantee (allow generous ceiling for debug builds/CI noise).
        assert!(step_ms < 25.0, "WorldMind::step blocked for {step_ms:.2}ms");

        all_speeches.extend(mind.drain_speeches());
        all_dialogues.extend(mind.drain_dialogue_events());
        all_emergencies.extend(mind.drain_emergencies());
        all_events.extend(mind.drain_events());

        if !all_emergencies.is_empty() && all_speeches.len() >= 3 {
            break;
        }
        // Give background HTTP threads real wall-clock slices every few ticks.
        if step % 6 == 0 {
            thread::sleep(Duration::from_millis(4));
        }
    }

    let stats = mind.stats();
    assert!(
        stats.live_llm_decisions >= 3,
        "expected >= 3 live mock LLM decisions, got {stats:?}"
    );
    assert_eq!(
        stats.fallback_decisions, 0,
        "require_live_llm must never use fallback"
    );
    assert_eq!(stats.parse_failures, 0);
    assert_eq!(stats.think_tag_leaks, 0);
    assert!(
        stats.gossip_memories_propagated >= 2,
        "expected gossip memory propagation, got {stats:?}"
    );
    assert!(
        stats.urgent_interrupts_triggered >= 2,
        "expected urgent interrupts on speech/shove, got {stats:?}"
    );
    assert!(
        all_speeches
            .iter()
            .any(|s| s.line.contains("morning deliveries")),
        "expected Maya's live spoken line: {all_speeches:?}"
    );
    assert!(
        all_dialogues
            .iter()
            .all(|d| d.pre_authored_by_llm && d.slm_context_json.is_empty()),
        "every WorldMind DialogueEvent must set pre_authored_by_llm=true and empty slm_context_json"
    );
    assert!(
        all_events.iter().any(|e| matches!(
            e,
            WorldEvent::Physical {
                kind: PhysicalActKind::Shove,
                ..
            }
        )),
        "expected physical shove act executed: {all_events:?}"
    );
    assert!(
        !all_emergencies.is_empty(),
        "expected witness/victim 911 emergency call emitted: {all_emergencies:?}"
    );
    let order = all_emergencies[0].to_crime_dispatch_order();
    assert!(order.police_units_needed >= 1);

    // Verify Devon actually ingested Maya's exact spoken words into episodic memory!
    let devon_mems = &mind.citizen(1002).unwrap().memories;
    assert!(
        devon_mems
            .iter()
            .any(|m| m.summary.contains("morning deliveries")),
        "Devon must remember Maya's spoken line: {devon_mems:?}"
    );
    // Verify Elena witnessed the shove and lowered trust in Devon!
    let elena_rel = mind.citizen(1003).unwrap().relationships.get(&1002);
    assert!(
        elena_rel.is_some_and(|r| r.trust < 0.0),
        "witness Elena should lose trust in Devon after shove: {elena_rel:?}"
    );

    drop(mind);
    // Unblock mock server accept loop if it still expects requests.
    let used = req_count.load(Ordering::SeqCst);
    let _ = used;
    let _ = srv_handle; // detached cleanly on test exit if waiting for extra requests
}

/// Live `Qwen3-1.7B-Q4_K_M` end-to-end smoke test (ignored by default; run explicitly with
/// `EO_NPC_LLM_URL=http://127.0.0.1:8089/v1/chat/completions cargo test --release -p eo-sim --lib world_mind::tests::live_qwen3_parallel_4_slot_smoke -- --ignored --nocapture`).
#[test]
#[ignore]
fn live_qwen3_parallel_4_slot_smoke() {
    let url = std::env::var("EO_NPC_LLM_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8089/v1/chat/completions".to_string());
    let mut cfg = WorldMindConfig::with_endpoint(url);
    cfg.worker_threads = 4;
    cfg.require_live_llm = true;
    cfg.routine_interval_s = 1.0;

    let mut mind = WorldMind::new(cfg);
    assert!(mind.has_live_worker());
    let (cast, places) = WorldMind::default_sf_cast([0.0, 0.0], 2026);
    for c in cast.into_iter().take(4) {
        mind.add_citizen(c);
    }

    let start = Instant::now();
    let dt = 1.0 / 60.0;
    let mut step = 0u64;
    while start.elapsed() < Duration::from_secs(15) {
        mind.step(dt, step as f64 * dt, 0.0, &places);
        step += 1;
        if mind.stats().live_llm_decisions >= 8 {
            break;
        }
        thread::sleep(Duration::from_millis(16));
    }

    let stats = mind.stats();
    let logs = mind.decision_logs();
    eprintln!(
        "[live_qwen3_smoke] elapsed={:.2}s live={} errors={} parse_fail={} think_leaks={} avg_ms={:.1} max_ms={:.1} speeches={}",
        start.elapsed().as_secs_f64(),
        stats.live_llm_decisions,
        stats.llm_errors,
        stats.parse_failures,
        stats.think_tag_leaks,
        stats.avg_llm_ms,
        stats.max_llm_ms,
        stats.speeches_emitted
    );
    for l in logs {
        eprintln!(
            "  [t={:.2}s cid={} {} live={} {:.0}ms emo={}] error={:?} goal={:?} steps={:?}",
            l.sim_time_s,
            l.citizen_id,
            l.citizen_name,
            l.llm_live,
            l.llm_ms,
            l.emotion,
            l.error,
            l.new_goal,
            l.steps
        );
    }
    assert!(
        stats.live_llm_decisions >= 4,
        "expected >=4 live Qwen3 decisions: {stats:?}"
    );
    assert_eq!(stats.parse_failures, 0, "expected 0 JSON parse failures");
    assert_eq!(stats.think_tag_leaks, 0, "expected 0 <think> tag leaks");
    assert_eq!(stats.llm_errors, 0, "expected 0 HTTP/LLM errors");
    assert_eq!(
        stats.fallback_decisions, 0,
        "require_live_llm must never fall back"
    );
}
