//! Opt-in spoken NPC dialogue director, deterministic per-citizen voice profiles,
//! lookahead pre-buffering, multi-turn conversation tracking, barge-in interruption,
//! and optional SLM context serialization (`--npc-behavior`).
//!
//! Pure deterministic CPU simulation layered alongside `BehaviorEngine` and
//! `SocialEngine` inside `LifeSim`. Completely inert when `LifeSim::enable_behavior`
//! is `false` (zero allocations, zero RNG draws, zero events emitted).

use std::collections::{HashMap, VecDeque};

use eo_data::places::PlaceKind;
use serde::{Deserialize, Serialize};

use crate::behavior::{GossipTransfer, MemoryEntry, MemoryKind, PLAYER_ACTOR_ID};
use crate::geom::{self, P2};
use crate::life::{AgeGroup, Occupation};
use crate::output::{HeldPropKind, NpcReactionKind, SocialState};
use crate::rng::Key;
use crate::social::{
    EmotionState, FRIENDLY_AFFINITY_THRESHOLD, HOSTILE_AFFINITY_THRESHOLD, Personality,
    RelationKind, RelationshipGraph, SocialEncounterKind, SocialEncounterSnapshot, in_vision_cone,
};

/// Clear direct hearing radius around the player/focus where live utterances play, metres.
pub const DIALOGUE_HEAR_RADIUS_M: f64 = 14.0;
/// Lookahead pre-buffer radius around the player/focus for asynchronous TTS synthesis, metres.
pub const DIALOGUE_PREBUFFER_RADIUS_M: f64 = 24.0;
/// Minimum lookahead lead time for pre-buffered utterances, seconds.
pub const DIALOGUE_LOOKAHEAD_MIN_S: f64 = 2.0;
/// Maximum lookahead lead time for pre-buffered utterances, seconds.
pub const DIALOGUE_LOOKAHEAD_MAX_S: f64 = 4.0;
/// Retention window for emitted `DialogueEvent`s on `AgentBuffer::npc_dialogue`, seconds.
/// Mirrors `fauna_events` so multi-step `World::advance` and triple-buffered `AsyncSim`
/// consumers tracking `last_utterance_id` never miss an event.
pub const DIALOGUE_EVENT_KEEP_S: f64 = 2.0;
/// Hard cap on retained `DialogueEvent` records in `AgentBuffer::npc_dialogue`.
pub const MAX_RECENT_DIALOGUE_EVENTS: usize = 64;
/// Maximum turn index (`0..=4`) in a multi-turn pairwise exchange.
pub const MAX_CONVERSATION_TURNS: u8 = 4;

/// Utterance priority tiers consumed by `eo-audio` concurrency scheduling.
pub const PRIORITY_AMBIENT_PREBUFFER: u8 = 20;
pub const PRIORITY_AMBIENT_CHAT: u8 = 40;
pub const PRIORITY_GREETING: u8 = 55;
pub const PRIORITY_GOSSIP: u8 = 70;
pub const PRIORITY_ARGUMENT: u8 = 80;
pub const PRIORITY_BARGE_IN: u8 = 95;
pub const PRIORITY_EMERGENCY: u8 = 100;

/// Coarse age band driving pitch, cadence, and VoiceDesign persona synthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoiceAgeBand {
    Child,
    YoungAdult,
    #[default]
    Adult,
    MiddleAged,
    Senior,
}

impl VoiceAgeBand {
    pub const fn as_str(self) -> &'static str {
        match self {
            VoiceAgeBand::Child => "child",
            VoiceAgeBand::YoungAdult => "young_adult",
            VoiceAgeBand::Adult => "adult",
            VoiceAgeBand::MiddleAged => "middle_aged",
            VoiceAgeBand::Senior => "senior",
        }
    }
}

/// Vocal gender presentation driving fundamental frequency and VoiceDesign prompt wording.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoiceGender {
    Feminine,
    Masculine,
    #[default]
    Neutral,
}

impl VoiceGender {
    pub const fn as_str(self) -> &'static str {
        match self {
            VoiceGender::Feminine => "feminine",
            VoiceGender::Masculine => "masculine",
            VoiceGender::Neutral => "neutral",
        }
    }
}

/// Deterministic per-citizen vocal identity derived from `(citizen_id, seed)` and profile.
/// Generates thousands of distinct neural VoiceDesign persona descriptors and prosody
/// parameters with zero pre-downloaded audio packs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcVoiceProfile {
    /// Stable 64-bit voice hash seed for downstream TTS / fallback voice selection.
    pub voice_seed: u64,
    pub age_band: VoiceAgeBand,
    pub gender: VoiceGender,
    /// Natural-language vocal texture & timbre descriptor for neural VoiceDesign TTS
    /// (e.g. `"warm hurried young woman, light breathy cadence"`).
    pub timbre_descriptor: String,
    /// Base pitch scale multiplier relative to neutral (`0.78..=1.36`).
    pub base_pitch_scale: f32,
    /// Base speaking rate multiplier (`0.84..=1.22`).
    pub speaking_rate: f32,
    /// Prosodic pitch and energy expressiveness (`0.25..=1.0`).
    pub expressiveness: f32,
    /// Vocal warmth/brightness bias (`-1.0` gravelly/dark .. `+1.0` bright/crisp).
    pub warmth: f32,
}

impl Default for NpcVoiceProfile {
    fn default() -> Self {
        Self::from_id(0, 0)
    }
}

impl NpcVoiceProfile {
    /// Deterministically derive a voice profile from `(citizen_id, seed)` alone.
    pub fn from_id(citizen_id: u32, seed: u32) -> Self {
        let pers = Personality::for_citizen(citizen_id, seed);
        Self::for_citizen(citizen_id, seed, AgeGroup::Adult, Occupation::OfficeWorker, pers)
    }

    /// Deterministically derive a rich voice profile from citizen ID, world seed,
    /// life stage, occupation, and personality traits.
    pub fn for_citizen(
        citizen_id: u32,
        seed: u32,
        age_group: AgeGroup,
        occupation: Occupation,
        personality: Personality,
    ) -> Self {
        let draw = |salt: &str| {
            Key::new()
                .int(seed as u64)
                .str("-voice-")
                .int(citizen_id as u64)
                .sep()
                .str(salt)
                .draw()
        };

        let seed_hi = (draw("seed_hi") * (u32::MAX as f64)) as u64;
        let seed_lo = (draw("seed_lo") * (u32::MAX as f64)) as u64;
        let voice_seed = (seed_hi << 32) | (seed_lo & 0xFFFF_FFFF);

        let age_roll = draw("age");
        let age_band = if age_group == AgeGroup::Child {
            VoiceAgeBand::Child
        } else {
            match occupation {
                Occupation::Retiree => {
                    if age_roll < 0.78 { VoiceAgeBand::Senior } else { VoiceAgeBand::MiddleAged }
                }
                Occupation::Student => {
                    if age_roll < 0.84 { VoiceAgeBand::YoungAdult } else { VoiceAgeBand::Adult }
                }
                Occupation::Executive => {
                    if age_roll < 0.55 { VoiceAgeBand::MiddleAged } else if age_roll < 0.85 { VoiceAgeBand::Adult } else { VoiceAgeBand::Senior }
                }
                _ => {
                    if age_roll < 0.28 {
                        VoiceAgeBand::YoungAdult
                    } else if age_roll < 0.64 {
                        VoiceAgeBand::Adult
                    } else if age_roll < 0.88 {
                        VoiceAgeBand::MiddleAged
                    } else {
                        VoiceAgeBand::Senior
                    }
                }
            }
        };

        let gen_roll = draw("gender");
        let gender = if gen_roll < 0.46 {
            VoiceGender::Feminine
        } else if gen_roll < 0.92 {
            VoiceGender::Masculine
        } else {
            VoiceGender::Neutral
        };

        const TONES: [&str; 12] = [
            "warm",
            "crisp",
            "dry",
            "bright",
            "mellow",
            "earnest",
            "gravelly",
            "breezy",
            "husky",
            "velvety",
            "clear",
            "raspy",
        ];
        const DEMEANORS: [&str; 10] = [
            "hurried",
            "unhurried",
            "chatty",
            "measured",
            "upbeat",
            "weary",
            "animated",
            "matter-of-fact",
            "relaxed",
            "direct",
        ];
        const CADENCES: [&str; 14] = [
            "light breathy cadence",
            "clear West Coast vowels",
            "crisp conversational delivery",
            "relaxed Bay Area lilt",
            "clipped commuter phrasing",
            "slight nasal resonance",
            "gentle rising inflections",
            "low resonant chest tone",
            "quick expressive phrasing",
            "soft understated delivery",
            "bright percussive consonants",
            "easygoing melodic cadence",
            "steady grounded articulation",
            "lively neighborhood banter tone",
        ];

        let tone_idx = ((draw("tone") * TONES.len() as f64) as usize).min(TONES.len() - 1);
        let dem_raw = ((draw("dem") * DEMEANORS.len() as f64) as usize).min(DEMEANORS.len() - 1);
        let demeanor = if personality.punctuality > 0.78 && dem_raw % 2 == 0 {
            "hurried"
        } else if personality.sociability > 0.78 && dem_raw % 3 == 0 {
            "chatty"
        } else if personality.volatility > 0.78 && dem_raw % 3 == 1 {
            "direct"
        } else {
            DEMEANORS[dem_raw]
        };
        let cad_idx = ((draw("cad") * CADENCES.len() as f64) as usize).min(CADENCES.len() - 1);

        let subject = match (age_band, gender) {
            (VoiceAgeBand::Child, VoiceGender::Feminine) => "young girl",
            (VoiceAgeBand::Child, VoiceGender::Masculine) => "young boy",
            (VoiceAgeBand::Child, VoiceGender::Neutral) => "kid",
            (VoiceAgeBand::YoungAdult, VoiceGender::Feminine) => "young woman",
            (VoiceAgeBand::YoungAdult, VoiceGender::Masculine) => "young man",
            (VoiceAgeBand::YoungAdult, VoiceGender::Neutral) => "young adult",
            (VoiceAgeBand::Adult, VoiceGender::Feminine) => "woman in her thirties",
            (VoiceAgeBand::Adult, VoiceGender::Masculine) => "man in his thirties",
            (VoiceAgeBand::Adult, VoiceGender::Neutral) => "thirty-something local",
            (VoiceAgeBand::MiddleAged, VoiceGender::Feminine) => "mid-forties woman",
            (VoiceAgeBand::MiddleAged, VoiceGender::Masculine) => "mid-forties man",
            (VoiceAgeBand::MiddleAged, VoiceGender::Neutral) => "seasoned resident",
            (VoiceAgeBand::Senior, VoiceGender::Feminine) => "older woman",
            (VoiceAgeBand::Senior, VoiceGender::Masculine) => "older man",
            (VoiceAgeBand::Senior, VoiceGender::Neutral) => "older resident",
        };

        let timbre_descriptor = format!(
            "{} {} {}, {}",
            TONES[tone_idx], demeanor, subject, CADENCES[cad_idx]
        );

        let gender_pitch = match gender {
            VoiceGender::Feminine => 1.10,
            VoiceGender::Neutral => 1.00,
            VoiceGender::Masculine => 0.89,
        };
        let age_pitch = match age_band {
            VoiceAgeBand::Child => 1.24,
            VoiceAgeBand::YoungAdult => 1.04,
            VoiceAgeBand::Adult => 1.00,
            VoiceAgeBand::MiddleAged => 0.96,
            VoiceAgeBand::Senior => 0.93,
        };
        let pitch_jitter = ((draw("pitch") as f32) - 0.5) * 0.14;
        let base_pitch_scale = (gender_pitch * age_pitch + pitch_jitter).clamp(0.76, 1.38);

        let age_rate = match age_band {
            VoiceAgeBand::Child => 1.06,
            VoiceAgeBand::YoungAdult => 1.04,
            VoiceAgeBand::Adult => 1.00,
            VoiceAgeBand::MiddleAged => 0.97,
            VoiceAgeBand::Senior => 0.91,
        };
        let pace_bias = (personality.punctuality - 0.5) * 0.14 + ((draw("rate") as f32) - 0.5) * 0.14;
        let speaking_rate = (age_rate + pace_bias).clamp(0.84, 1.22);

        let expressiveness = (0.35
            + 0.32 * personality.sociability
            + 0.22 * personality.volatility
            + 0.16 * (draw("expr") as f32))
            .clamp(0.25, 1.0);

        let warmth = ((draw("warm") as f32) * 1.4 - 0.7 + (personality.sociability - 0.5) * 0.5)
            .clamp(-1.0, 1.0);

        Self {
            voice_seed,
            age_band,
            gender,
            timbre_descriptor,
            base_pitch_scale,
            speaking_rate,
            expressiveness,
            warmth,
        }
    }
}

/// Grounded topic driving dialogue grammar and multi-turn replies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DialogueTopic {
    #[default]
    SmallTalk,
    RainWeather,
    WitnessGossip,
    MemoryRecognition,
    FriendlyGreeting,
    BumpReaction,
    SprintStartle,
    HonkStartle,
    CarTheftShock,
    HostileArgument,
    CafeBanter,
    MarketBanter,
    CrosswalkRush,
    DogWalk,
}

impl DialogueTopic {
    pub const fn as_str(self) -> &'static str {
        match self {
            DialogueTopic::SmallTalk => "small_talk",
            DialogueTopic::RainWeather => "rain_weather",
            DialogueTopic::WitnessGossip => "witness_gossip",
            DialogueTopic::MemoryRecognition => "memory_recognition",
            DialogueTopic::FriendlyGreeting => "friendly_greeting",
            DialogueTopic::BumpReaction => "bump_reaction",
            DialogueTopic::SprintStartle => "sprint_startle",
            DialogueTopic::HonkStartle => "honk_startle",
            DialogueTopic::CarTheftShock => "car_theft_shock",
            DialogueTopic::HostileArgument => "hostile_argument",
            DialogueTopic::CafeBanter => "cafe_banter",
            DialogueTopic::MarketBanter => "market_banter",
            DialogueTopic::CrosswalkRush => "crosswalk_rush",
            DialogueTopic::DogWalk => "dog_walk",
        }
    }
}

/// Generated spoken utterance payload before spatial event wrapping.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DialogueUtterance {
    pub text: String,
    pub topic: DialogueTopic,
    pub turn_index: u8,
    pub emotion_tag: &'static str,
    pub est_duration_s: f32,
    pub slm_context_json: String,
}

/// Spatialized NPC dialogue event emitted on `AgentBuffer::npc_dialogue` when
/// `--npc-behavior` is enabled (always empty when disabled).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DialogueEvent {
    /// Strictly increasing unique utterance identifier for consumer deduplication.
    pub utterance_id: u64,
    /// Persistent citizen ID of the speaking character.
    pub speaker_id: u32,
    /// Persistent citizen ID of the conversation listener (`None` = player or self-mutter).
    pub listener_id: Option<u32>,
    /// Absolute world-space mouth position `[x, y, z]` in metres.
    pub world_pos: [f64; 3],
    /// Speaker facing yaw in radians (`atan2(dx, dz)`), for directional voice cone filtering.
    pub speaker_yaw: f32,
    /// Deterministic voice identity & VoiceDesign descriptor for this speaker.
    pub voice_profile: NpcVoiceProfile,
    /// Colloquial, context-grounded spoken English line (built-in zero-LLM line / SLM fallback).
    pub text: String,
    /// Expressive delivery tag (e.g. `"calm"`, `"warm"`, `"annoyed"`, `"startled"`, `"panicked"`, `"amused"`, `"rushed"`, `"wet_miserable"`).
    pub emotion_tag: &'static str,
    pub arousal: f32,
    pub anger: f32,
    pub valence: f32,
    pub exertion: f32,
    /// Scheduling priority (`PRIORITY_*`). Higher values pre-empt ambient chatter.
    pub priority: u8,
    /// When `true`, emitted `2–4 s` ahead so audio synthesis completes before playback (`started_at_s > now`).
    pub lookahead_prebuffer: bool,
    /// When `true`, immediately cuts off any in-flight line from `speaker_id` (40 ms fade cut).
    pub interrupt_speaker: bool,
    /// Simulation time (seconds) at which speech starts (future timestamp for lookahead pre-buffers).
    pub started_at_s: f64,
    /// Estimated spoken duration in seconds derived from syllables and speaking rate.
    pub est_duration_s: f32,
    /// Turn index (`0..=4`) in a multi-turn exchange (`0` for standalone/initial lines).
    pub turn_index: u8,
    /// Semantic topic grounding this utterance.
    pub topic: DialogueTopic,
    /// Compact JSON prompt payload for optional local SLM sidecar line upgrading.
    pub slm_context_json: String,
}

impl DialogueEvent {
    /// Borrow-free projection into the compact `DialogueUtterance` view.
    pub fn utterance(&self) -> DialogueUtterance {
        DialogueUtterance {
            text: self.text.clone(),
            topic: self.topic,
            turn_index: self.turn_index,
            emotion_tag: self.emotion_tag,
            est_duration_s: self.est_duration_s,
            slm_context_json: self.slm_context_json.clone(),
        }
    }
}

/// Compact mood vector embedded inside `SlmDialogueContext`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct SlmMoodSnapshot {
    pub valence: f32,
    pub arousal: f32,
    pub anger: f32,
    pub stress: f32,
    pub exertion: f32,
}

/// Structured context serialized into `DialogueEvent::slm_context_json` so an optional
/// local SLM worker can rewrite any line on the fly while falling back instantly to `fallback_line`.
#[derive(Clone, Debug, Serialize)]
pub struct SlmDialogueContext<'a> {
    pub speaker_id: u32,
    pub listener_id: Option<u32>,
    pub persona: &'a str,
    pub occupation: &'a str,
    pub age_band: VoiceAgeBand,
    pub emotion: &'a str,
    pub mood: SlmMoodSnapshot,
    pub relationship: &'a str,
    pub topic: &'a str,
    pub turn_index: u8,
    pub recent_memory: Option<&'a str>,
    pub partner_last_line: Option<&'a str>,
    pub weather: &'a str,
    pub has_umbrella: bool,
    pub street_context: &'a str,
    pub fallback_line: &'a str,
}

/// Serialize a compact, guaranteed-valid JSON prompt payload for optional SLM dialogue generation.
pub fn build_slm_context_json(ctx: &SlmDialogueContext<'_>) -> String {
    serde_json::to_string(ctx).unwrap_or_else(|_| "{}".to_string())
}

/// High-priority real-time trigger capable of barging in on mid-sentence speech.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BargeInKind {
    Bump,
    CloseSprint,
    LoudHonk,
    CarTheftVictimConfront,
    CarTheftVictimFlee,
    CarTheftWitness,
    HeavyRainOnset,
}

/// Aggregate diagnostics reported by `LifeSim::dialogue_stats()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DialogueStats {
    pub utterances_emitted: u64,
    pub prebuffers_emitted: u64,
    pub barge_in_interrupts: u64,
    pub multi_turn_exchanges: u64,
    pub witness_gossip_lines: u64,
}

/// Conversational micro-behavior overlay merged into `NpcBehaviorCue`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DialogueCueOverlay {
    pub is_speaking: bool,
    pub speaking_emphasis: f32,
    pub listening_nod: f32,
    pub conversation_partner_pos: [f64; 3],
}

impl Default for DialogueCueOverlay {
    fn default() -> Self {
        Self {
            is_speaking: false,
            speaking_emphasis: 0.0,
            listening_nod: 0.0,
            conversation_partner_pos: [f64::NAN; 3],
        }
    }
}

/// Per-citizen snapshot fed from `LifeSim` into `DialogueDirector::step`.
#[derive(Clone, Copy, Debug)]
pub struct DialogueActorInput {
    pub citizen_id: u32,
    pub pos: P2,
    pub y: f64,
    pub yaw: f64,
    pub speed: f64,
    pub cruise_speed: f64,
    pub personality: Personality,
    pub age_group: AgeGroup,
    pub occupation: Occupation,
    pub emotion: EmotionState,
    pub social_state: SocialState,
    pub social_partner: u32,
    pub reaction: NpcReactionKind,
    pub exertion: f32,
    pub startle: f32,
    pub tension: f32,
    pub closing_threat: f32,
    pub tail_intensity: f32,
    pub outdoors: bool,
    pub has_umbrella: bool,
    pub is_sheltering: bool,
    pub in_venue: bool,
    pub waiting_at_kerb: bool,
    pub crossing_street: bool,
    pub has_active_dog: bool,
    pub held_prop: HeldPropKind,
    pub current_place_kind: PlaceKind,
    pub schedule_pressure: f32,
    pub strongest_player_memory: Option<MemoryEntry>,
    pub player_affinity: f32,
}

impl DialogueActorInput {
    #[inline]
    fn mouth_pos(&self) -> [f64; 3] {
        let base_y = if self.y.is_finite() { self.y } else { 0.0 };
        let h = if self.age_group == AgeGroup::Child { 1.18 } else { 1.56 };
        [self.pos[0], base_y + h, self.pos[1]]
    }

    #[inline]
    fn eye_pos(&self) -> [f64; 3] {
        let base_y = if self.y.is_finite() { self.y } else { 0.0 };
        let h = if self.age_group == AgeGroup::Child { 1.24 } else { 1.62 };
        [self.pos[0], base_y + h, self.pos[1]]
    }
}

/// Active spoken line currently playing on a citizen (drives `is_speaking` and prosody stress).
#[derive(Clone, Debug)]
struct ActiveSpeech {
    utterance_id: u64,
    listener_id: Option<u32>,
    partner_pos: [f64; 3],
    text: String,
    started_at_s: f64,
    ends_at_s: f64,
    expressiveness: f32,
    arousal: f32,
    anger: f32,
    topic: DialogueTopic,
}

/// Multi-turn conversation state between canonical pair `(a, b)`.
#[derive(Clone, Debug)]
struct ConversationThread {
    pair: (u32, u32),
    topic: DialogueTopic,
    gossip_kind: Option<MemoryKind>,
    next_speaker: u32,
    turn_index: u8,
    max_turns: u8,
    last_line: Option<String>,
    next_turn_at_s: f64,
    /// Pre-buffered upcoming turn (`turn_index`, `speaker_id`, `utterance`) ready for 0 ms playback.
    prebuffered: Option<(u8, u32, DialogueUtterance)>,
    expires_at_s: f64,
}

/// Deterministic spoken dialogue director owned by `LifeSim` (inert unless `enable_behavior == true`).
#[derive(Clone, Debug)]
pub struct DialogueDirector {
    seed: u32,
    next_utterance_id: u64,
    recent_events: VecDeque<DialogueEvent>,
    recent_texts: VecDeque<(String, f64)>,
    citizen_recent_texts: HashMap<u32, VecDeque<String>>,
    active_speech: HashMap<u32, ActiveSpeech>,
    conversations: HashMap<(u32, u32), ConversationThread>,
    /// Cooldown timestamps per `(citizen_id, category_tag)`.
    cooldowns: HashMap<(u32, u8), f64>,
    pair_dialogue_cooldown: HashMap<(u32, u32), f64>,
    prev_rain_intensity: f32,
    last_time: f64,
    /// Last known actor eye positions for smooth partner tracking between steps.
    last_eye_pos: HashMap<u32, [f64; 3]>,
    /// Last known actor sociability & valence for listener nod cadence.
    last_listener_traits: HashMap<u32, (f32, f32)>,
    pub stats: DialogueStats,
}

const CD_MEMORY: u8 = 1;
const CD_RAIN: u8 = 2;
const CD_SPRINT_STARTLE: u8 = 3;
const CD_CROSSWALK: u8 = 4;
const CD_DOG: u8 = 5;
const CD_WITNESS_SOLO: u8 = 6;
const CD_GREET: u8 = 7;

impl DialogueDirector {
    pub fn new(seed: u32) -> Self {
        Self {
            seed,
            next_utterance_id: 1,
            recent_events: VecDeque::new(),
            recent_texts: VecDeque::new(),
            citizen_recent_texts: HashMap::new(),
            active_speech: HashMap::new(),
            conversations: HashMap::new(),
            cooldowns: HashMap::new(),
            pair_dialogue_cooldown: HashMap::new(),
            prev_rain_intensity: 0.0,
            last_time: 0.0,
            last_eye_pos: HashMap::new(),
            last_listener_traits: HashMap::new(),
            stats: DialogueStats::default(),
        }
    }

    /// Recent dialogue events retained in the last `DIALOGUE_EVENT_KEEP_S` seconds,
    /// ordered by strictly increasing `utterance_id`.
    pub fn recent_events(&self) -> impl Iterator<Item = &DialogueEvent> {
        self.recent_events.iter()
    }

    /// True if `citizen_id` currently has an in-flight live utterance at `time`.
    pub fn is_citizen_speaking(&self, citizen_id: u32, time: f64) -> bool {
        self.active_speech
            .get(&citizen_id)
            .is_some_and(|s| time >= s.started_at_s && time < s.ends_at_s)
    }

    /// Active utterance ID currently spoken by `citizen_id` at `time`, if any.
    pub fn active_utterance_id(&self, citizen_id: u32, time: f64) -> Option<u64> {
        self.active_speech
            .get(&citizen_id)
            .filter(|s| time >= s.started_at_s && time < s.ends_at_s)
            .map(|s| s.utterance_id)
    }

    /// Compute conversational micro-behavior overlay for `NpcBehaviorCue` at `time`.
    pub fn cue_overlay_for(&self, citizen_id: u32, time: f64) -> DialogueCueOverlay {
        // 1. Active speaker check.
        if let Some(sp) = self.active_speech.get(&citizen_id) {
            if time >= sp.started_at_s && time < sp.ends_at_s {
                let dur = (sp.ends_at_s - sp.started_at_s).max(0.25) as f32;
                let emphasis = prosodic_emphasis_at(
                    &sp.text,
                    time - sp.started_at_s,
                    dur,
                    sp.expressiveness,
                    sp.arousal,
                    sp.anger,
                );
                let partner_pos = if let Some(lid) = sp.listener_id {
                    self.last_eye_pos.get(&lid).copied().unwrap_or(sp.partner_pos)
                } else {
                    sp.partner_pos
                };
                let sanitized_pos = sanitize_pos3(partner_pos);
                return DialogueCueOverlay {
                    is_speaking: true,
                    speaking_emphasis: emphasis,
                    listening_nod: 0.0,
                    conversation_partner_pos: sanitized_pos,
                };
            }
        }

        // 2. Active listener check: someone else is actively speaking directly to `citizen_id`,
        //    OR `citizen_id` belongs to an active conversation thread right now.
        let mut active_partner_id: Option<u32> = None;
        let mut partner_emphasis = 0.0_f32;
        let mut partner_hostile = false;
        for (&speaker_id, sp) in &self.active_speech {
            if sp.listener_id == Some(citizen_id) && time >= sp.started_at_s && time < sp.ends_at_s {
                active_partner_id = Some(speaker_id);
                let dur = (sp.ends_at_s - sp.started_at_s).max(0.25) as f32;
                partner_emphasis = prosodic_emphasis_at(
                    &sp.text,
                    time - sp.started_at_s,
                    dur,
                    sp.expressiveness,
                    sp.arousal,
                    sp.anger,
                );
                partner_hostile = sp.topic == DialogueTopic::HostileArgument || sp.anger > 0.55;
                break;
            }
        }

        if active_partner_id.is_none() {
            for thread in self.conversations.values() {
                if time < thread.expires_at_s {
                    if thread.pair.0 == citizen_id {
                        active_partner_id = Some(thread.pair.1);
                        partner_hostile = thread.topic == DialogueTopic::HostileArgument;
                        break;
                    } else if thread.pair.1 == citizen_id {
                        active_partner_id = Some(thread.pair.0);
                        partner_hostile = thread.topic == DialogueTopic::HostileArgument;
                        break;
                    }
                }
            }
        }

        if let Some(pid) = active_partner_id {
            let partner_pos = self
                .last_eye_pos
                .get(&pid)
                .copied()
                .map(sanitize_pos3)
                .unwrap_or([f64::NAN; 3]);
            let (soc, val) = self
                .last_listener_traits
                .get(&citizen_id)
                .copied()
                .unwrap_or((0.5, 0.1));
            let nod = if !partner_hostile {
                listener_nod_at(time, citizen_id, partner_emphasis, val, soc)
            } else {
                0.0
            };
            return DialogueCueOverlay {
                is_speaking: false,
                speaking_emphasis: 0.0,
                listening_nod: nod,
                conversation_partner_pos: partner_pos,
            };
        }

        DialogueCueOverlay::default()
    }

    /// Immediately fire a high-priority barge-in reactive exclamation on `actor`,
    /// setting `interrupt_speaker = true` if the citizen was mid-sentence (or had a
    /// queued conversation turn), cancelling any active speech/thread cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_barge_in(
        &mut self,
        actor: &DialogueActorInput,
        kind: BargeInKind,
        event_pos: [f64; 3],
        rain_intensity: f32,
        time: f64,
    ) -> DialogueEvent {
        self.last_time = self.last_time.max(time);
        let cid = actor.citizen_id;
        let was_speaking = self.is_citizen_speaking(cid, time)
            || matches!(
                actor.social_state,
                SocialState::ChatTalk | SocialState::ArgueTalk | SocialState::Greeting
            );
        let had_thread = self
            .conversations
            .keys()
            .any(|&(a, b)| a == cid || b == cid);

        // Cancel in-flight speech and any conversation thread involving this speaker.
        self.active_speech.remove(&cid);
        if had_thread {
            self.conversations.retain(|&(a, b), _| a != cid && b != cid);
        }

        let (topic, priority, emotion_tag) = match kind {
            BargeInKind::Bump => {
                let tag = if actor.personality.volatility > 0.55 || actor.emotion.anger > 0.45 {
                    "annoyed"
                } else {
                    "startled"
                };
                (DialogueTopic::BumpReaction, PRIORITY_BARGE_IN, tag)
            }
            BargeInKind::CloseSprint => (DialogueTopic::SprintStartle, PRIORITY_BARGE_IN, "startled"),
            BargeInKind::LoudHonk => (DialogueTopic::HonkStartle, PRIORITY_BARGE_IN, "startled"),
            BargeInKind::CarTheftVictimConfront => {
                (DialogueTopic::CarTheftShock, PRIORITY_EMERGENCY, "annoyed")
            }
            BargeInKind::CarTheftVictimFlee => {
                (DialogueTopic::CarTheftShock, PRIORITY_EMERGENCY, "panicked")
            }
            BargeInKind::CarTheftWitness => (
                DialogueTopic::CarTheftShock,
                PRIORITY_EMERGENCY.saturating_sub(5),
                if actor.emotion.stress > 0.55 { "panicked" } else { "startled" },
            ),
            BargeInKind::HeavyRainOnset => {
                (DialogueTopic::RainWeather, PRIORITY_BARGE_IN.saturating_sub(5), "wet_miserable")
            }
        };

        let voice = NpcVoiceProfile::for_citizen(
            cid,
            self.seed,
            actor.age_group,
            actor.occupation,
            actor.personality,
        );
        let street_ctx = street_context_label(actor, true);
        let relationship = relationship_to_player_label(actor.player_affinity, actor.strongest_player_memory);
        let mem_desc = actor.strongest_player_memory.map(|m| memory_label(m.kind));
        let utt = self.compose_utterance(
            cid,
            None,
            &voice,
            actor,
            topic,
            0,
            emotion_tag,
            relationship,
            mem_desc,
            None,
            rain_intensity,
            street_ctx,
            kind == BargeInKind::CarTheftVictimConfront,
            time,
        );

        let interrupt_speaker = was_speaking || had_thread;
        if interrupt_speaker {
            self.stats.barge_in_interrupts += 1;
        }

        let partner_pos = if event_pos.iter().all(|v| v.is_finite()) {
            [event_pos[0], event_pos[1] + 1.55, event_pos[2]]
        } else {
            [f64::NAN; 3]
        };
        let ev = self.emit_event(
            actor,
            None,
            partner_pos,
            voice,
            utt,
            priority,
            false,
            interrupt_speaker,
            time,
            time,
        );
        ev
    }

    /// Advance multi-turn conversations, lookahead pre-buffering, witness gossip,
    /// memory recognition, weather chatter, and barge-in triggers for all visible citizens.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        actors: &[DialogueActorInput],
        encounters: &[SocialEncounterSnapshot],
        gossip_transfers: &[GossipTransfer],
        graph: &RelationshipGraph,
        listener_pos: [f64; 3],
        player_pos: Option<[f64; 3]>,
        rain_intensity: f32,
        _hour: f64,
        time: f64,
        _dt: f64,
    ) {
        self.last_time = time;
        self.prune_expired(time);

        // Deterministic citizen ordering + fast lookup map.
        let mut sorted: Vec<DialogueActorInput> = actors.to_vec();
        sorted.sort_by_key(|a| a.citizen_id);
        let actor_map: HashMap<u32, &DialogueActorInput> =
            sorted.iter().map(|a| (a.citizen_id, a)).collect();

        for a in &sorted {
            self.last_eye_pos.insert(a.citizen_id, a.eye_pos());
            self.last_listener_traits
                .insert(a.citizen_id, (a.personality.sociability, a.emotion.valence));
        }

        // Remove stale conversation threads whose participants left the bubble or expired.
        self.conversations.retain(|&(a, b), th| {
            time < th.expires_at_s && actor_map.contains_key(&a) && actor_map.contains_key(&b)
        });

        let dist_to_listener = |pos: P2| -> f64 {
            geom::hypot(pos[0] - listener_pos[0], pos[1] - listener_pos[2])
        };

        // 1. Sudden heavy rain onset barge-in check (mid-sentence exposed citizens cut off cleanly).
        let sudden_heavy_rain = rain_intensity >= 0.45 && self.prev_rain_intensity < 0.15;
        self.prev_rain_intensity = rain_intensity;
        if sudden_heavy_rain {
            for a in &sorted {
                if !a.outdoors || a.has_umbrella {
                    continue;
                }
                let d = dist_to_listener(a.pos);
                if d <= DIALOGUE_HEAR_RADIUS_M && self.is_citizen_speaking(a.citizen_id, time) {
                    let sky_pt = [a.pos[0], 4.0, a.pos[1]];
                    let _ = self.trigger_barge_in(a, BargeInKind::HeavyRainOnset, sky_pt, rain_intensity, time);
                    self.cooldowns.insert((a.citizen_id, CD_RAIN), time + 40.0);
                }
            }
        }

        // 2. Close sprint threat barge-in check (pre-contact startling exclamation).
        if let Some(ppos) = player_pos {
            for a in &sorted {
                if a.closing_threat < 0.48 && a.startle < 0.60 {
                    continue;
                }
                let d = dist_to_listener(a.pos);
                if d > DIALOGUE_HEAR_RADIUS_M {
                    continue;
                }
                if self.on_cooldown(a.citizen_id, CD_SPRINT_STARTLE, time) {
                    continue;
                }
                if a.closing_threat >= 0.48 {
                    let _ = self.trigger_barge_in(a, BargeInKind::CloseSprint, ppos, rain_intensity, time);
                    self.cooldowns.insert((a.citizen_id, CD_SPRINT_STARTLE), time + 12.0);
                }
            }
        }

        // 3. Witness gossip transfers from `BehaviorEngine`: immediately start spoken A<->B gossip!
        for tr in gossip_transfers {
            let (Some(&sp), Some(&ls)) =
                (actor_map.get(&tr.speaker_id), actor_map.get(&tr.listener_id))
            else {
                continue;
            };
            let mid = [(sp.pos[0] + ls.pos[0]) * 0.5, (sp.pos[1] + ls.pos[1]) * 0.5];
            let d = dist_to_listener(mid);
            if d > DIALOGUE_PREBUFFER_RADIUS_M {
                continue;
            }
            let pair = canonical_pair(tr.speaker_id, tr.listener_id);
            let already_gossip = self
                .conversations
                .get(&pair)
                .is_some_and(|t| t.topic == DialogueTopic::WitnessGossip);
            if !already_gossip {
                let start_at = if d > DIALOGUE_HEAR_RADIUS_M {
                    time + lookahead_lead_s(d)
                } else {
                    time
                };
                self.start_or_replace_conversation(
                    pair,
                    DialogueTopic::WitnessGossip,
                    Some(tr.source_kind),
                    tr.speaker_id,
                    start_at,
                    time,
                );
            }
        }

        // 4. Sync active pairwise `SocialEngine` encounters into multi-turn `ConversationThread`s.
        for enc in encounters {
            let (Some(&ia), Some(&ib)) = (actor_map.get(&enc.a), actor_map.get(&enc.b)) else {
                continue;
            };
            let d = dist_to_listener(enc.mid);
            if d > DIALOGUE_PREBUFFER_RADIUS_M {
                continue;
            }
            let pair = canonical_pair(enc.a, enc.b);
            if self.conversations.contains_key(&pair) {
                continue;
            }
            if self
                .pair_dialogue_cooldown
                .get(&pair)
                .is_some_and(|&until| time < until)
            {
                continue;
            }

            let topic = match enc.kind {
                SocialEncounterKind::HostileConfrontation | SocialEncounterKind::HostileColdAvoid => {
                    DialogueTopic::HostileArgument
                }
                SocialEncounterKind::FriendlyWaveOnly => DialogueTopic::FriendlyGreeting,
                SocialEncounterKind::FriendlyChat => {
                    pick_friendly_topic(ia, ib, rain_intensity, self.seed, time)
                }
            };
            let first_speaker = if enc.speaker_is_a { enc.a } else { enc.b };
            let start_at = if d > DIALOGUE_HEAR_RADIUS_M {
                time + lookahead_lead_s(d)
            } else {
                time
            };
            let gossip_kind = if topic == DialogueTopic::WitnessGossip {
                ia.strongest_player_memory
                    .or(ib.strongest_player_memory)
                    .map(|m| m.kind)
            } else {
                None
            };
            self.start_or_replace_conversation(pair, topic, gossip_kind, first_speaker, start_at, time);
        }

        // 5. Proactive lookahead pre-buffering for approaching social pairs in the 14..24 m ring
        //    (or approaching within 8 m of each other inside 24 m before `SocialEngine` locks in).
        let n = sorted.len();
        for i in 0..n {
            let a = &sorted[i];
            if dist_to_listener(a.pos) > DIALOGUE_PREBUFFER_RADIUS_M {
                continue;
            }
            for b in sorted.iter().skip(i + 1) {
                let pair = canonical_pair(a.citizen_id, b.citizen_id);
                if self.conversations.contains_key(&pair) {
                    continue;
                }
                if self
                    .pair_dialogue_cooldown
                    .get(&pair)
                    .is_some_and(|&until| time < until)
                {
                    continue;
                }
                let pair_dist = geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
                if pair_dist > 8.5 {
                    continue;
                }
                let mid = [(a.pos[0] + b.pos[0]) * 0.5, (a.pos[1] + b.pos[1]) * 0.5];
                let d_listener = dist_to_listener(mid);
                if d_listener > DIALOGUE_PREBUFFER_RADIUS_M {
                    continue;
                }
                let Some(edge) = graph.get(a.citizen_id, b.citizen_id) else {
                    continue;
                };
                let eff = edge.effective_affinity();
                let will_interact = eff >= FRIENDLY_AFFINITY_THRESHOLD || eff <= HOSTILE_AFFINITY_THRESHOLD;
                if !will_interact {
                    continue;
                }
                let sees = in_vision_cone(a.pos, a.yaw, b.pos) || in_vision_cone(b.pos, b.yaw, a.pos);
                if !sees {
                    continue;
                }
                let topic = if eff <= HOSTILE_AFFINITY_THRESHOLD {
                    DialogueTopic::HostileArgument
                } else {
                    pick_friendly_topic(a, b, rain_intensity, self.seed, time)
                };
                let lead = lookahead_lead_s(d_listener.max(pair_dist * 2.0));
                let gossip_kind = if topic == DialogueTopic::WitnessGossip {
                    a.strongest_player_memory
                        .or(b.strongest_player_memory)
                        .map(|m| m.kind)
                } else {
                    None
                };
                self.start_or_replace_conversation(
                    pair,
                    topic,
                    gossip_kind,
                    a.citizen_id,
                    time + lead,
                    time,
                );
            }
        }

        // 6. Step all active multi-turn conversation threads: emit lookahead pre-buffers 2-4 s ahead
        //    and fire live turns cleanly when due inside hearing distance!
        let mut pairs: Vec<(u32, u32)> = self.conversations.keys().copied().collect();
        pairs.sort_unstable();

        for pair in pairs {
            let Some(mut thread) = self.conversations.remove(&pair) else {
                continue;
            };
            let (Some(&ia), Some(&ib)) = (actor_map.get(&pair.0), actor_map.get(&pair.1)) else {
                continue;
            };
            let mid = [(ia.pos[0] + ib.pos[0]) * 0.5, (ia.pos[1] + ib.pos[1]) * 0.5];
            let d_listener = dist_to_listener(mid);
            if d_listener > DIALOGUE_PREBUFFER_RADIUS_M {
                // Keep thread alive briefly in case listener steps closer.
                if time < thread.expires_at_s {
                    self.conversations.insert(pair, thread);
                }
                continue;
            }

            let speaker_id = thread.next_speaker;
            let listener_id = if speaker_id == pair.0 { pair.1 } else { pair.0 };
            let (speaker, listener) = if speaker_id == pair.0 { (ia, ib) } else { (ib, ia) };

            // Ensure the upcoming turn is pre-buffered whenever it is 0.05..4.0 s away
            // (or immediately when sitting in the 14..24 m lookahead ring).
            let time_until_turn = thread.next_turn_at_s - time;
            let need_prebuffer = thread
                .prebuffered
                .as_ref()
                .is_none_or(|(t_idx, s_id, _)| *t_idx != thread.turn_index || *s_id != speaker_id);

            if need_prebuffer && (time_until_turn > 0.05 || d_listener > DIALOGUE_HEAR_RADIUS_M) {
                let lead_t = if time_until_turn >= DIALOGUE_LOOKAHEAD_MIN_S {
                    thread.next_turn_at_s
                } else {
                    time + lookahead_lead_s(d_listener)
                };
                thread.next_turn_at_s = lead_t;
                let voice = NpcVoiceProfile::for_citizen(
                    speaker.citizen_id,
                    self.seed,
                    speaker.age_group,
                    speaker.occupation,
                    speaker.personality,
                );
                let rel = relationship_between_label(graph, speaker.citizen_id, listener.citizen_id);
                let emo = emotion_tag_for(speaker, thread.topic, rain_intensity);
                let mem_desc = thread
                    .gossip_kind
                    .or_else(|| speaker.strongest_player_memory.map(|m| m.kind))
                    .map(memory_label);
                let street_ctx = street_context_label(speaker, false);
                let utt = self.compose_utterance(
                    speaker.citizen_id,
                    Some(listener.citizen_id),
                    &voice,
                    speaker,
                    thread.topic,
                    thread.turn_index,
                    emo,
                    rel,
                    mem_desc,
                    thread.last_line.as_deref(),
                    rain_intensity,
                    street_ctx,
                    false,
                    time,
                );
                let prio = if thread.topic == DialogueTopic::WitnessGossip {
                    PRIORITY_GOSSIP
                } else if thread.topic == DialogueTopic::HostileArgument {
                    PRIORITY_ARGUMENT
                } else {
                    PRIORITY_AMBIENT_PREBUFFER
                };
                self.emit_event(
                    speaker,
                    Some(listener.citizen_id),
                    listener.eye_pos(),
                    voice,
                    utt.clone(),
                    prio,
                    true,
                    false,
                    lead_t,
                    time,
                );
                thread.prebuffered = Some((thread.turn_index, speaker_id, utt));
            }

            // Fire the turn LIVE once due AND inside clear hearing radius (`<= 14 m`),
            // provided neither participant is still mid-utterance.
            let partner_speaking = self.is_citizen_speaking(listener_id, time);
            let self_speaking = self.is_citizen_speaking(speaker_id, time);
            if time >= thread.next_turn_at_s
                && d_listener <= DIALOGUE_HEAR_RADIUS_M
                && !partner_speaking
                && !self_speaking
            {
                let voice = NpcVoiceProfile::for_citizen(
                    speaker.citizen_id,
                    self.seed,
                    speaker.age_group,
                    speaker.occupation,
                    speaker.personality,
                );
                let utt = match thread.prebuffered.take() {
                    Some((ti, sid, u)) if ti == thread.turn_index && sid == speaker_id => u,
                    _ => {
                        let rel = relationship_between_label(graph, speaker.citizen_id, listener.citizen_id);
                        let emo = emotion_tag_for(speaker, thread.topic, rain_intensity);
                        let mem_desc = thread
                            .gossip_kind
                            .or_else(|| speaker.strongest_player_memory.map(|m| m.kind))
                            .map(memory_label);
                        let street_ctx = street_context_label(speaker, false);
                        self.compose_utterance(
                            speaker.citizen_id,
                            Some(listener.citizen_id),
                            &voice,
                            speaker,
                            thread.topic,
                            thread.turn_index,
                            emo,
                            rel,
                            mem_desc,
                            thread.last_line.as_deref(),
                            rain_intensity,
                            street_ctx,
                            false,
                            time,
                        )
                    }
                };
                let prio = match thread.topic {
                    DialogueTopic::WitnessGossip => PRIORITY_GOSSIP,
                    DialogueTopic::HostileArgument => PRIORITY_ARGUMENT,
                    DialogueTopic::FriendlyGreeting => PRIORITY_GREETING,
                    _ => PRIORITY_AMBIENT_CHAT,
                };
                let dur = f64::from(utt.est_duration_s);
                let spoken_text = utt.text.clone();
                if thread.topic == DialogueTopic::WitnessGossip {
                    self.stats.witness_gossip_lines += 1;
                }
                self.emit_event(
                    speaker,
                    Some(listener.citizen_id),
                    listener.eye_pos(),
                    voice,
                    utt,
                    prio,
                    false,
                    false,
                    time,
                    time,
                );

                thread.last_line = Some(spoken_text);
                if thread.turn_index == 1 {
                    self.stats.multi_turn_exchanges += 1;
                }

                // Advance to next speaker turn (or retire conversation cleanly).
                if thread.turn_index >= thread.max_turns || thread.topic == DialogueTopic::FriendlyGreeting {
                    self.pair_dialogue_cooldown.insert(pair, time + 35.0);
                    continue;
                }

                thread.turn_index += 1;
                thread.next_speaker = listener_id;
                let pause = 0.35
                    + 0.45
                        * Key::new()
                            .int(self.seed as u64)
                            .str("-dlg-gap-")
                            .int(pair.0 as u64)
                            .sep()
                            .int(thread.turn_index as u64)
                            .draw();
                // Keep lookahead window naturally inside 2.0..4.0 s ahead.
                let next_lead = (dur + pause).clamp(DIALOGUE_LOOKAHEAD_MIN_S, DIALOGUE_LOOKAHEAD_MAX_S);
                thread.next_turn_at_s = time + next_lead;
                thread.expires_at_s = thread.next_turn_at_s + 10.0;

                // Immediately pre-buffer the partner's reply turn (2..4 s ahead) so it hits 0 ms latency!
                let reply_voice = NpcVoiceProfile::for_citizen(
                    listener.citizen_id,
                    self.seed,
                    listener.age_group,
                    listener.occupation,
                    listener.personality,
                );
                let rel_rev = relationship_between_label(graph, listener.citizen_id, speaker.citizen_id);
                let emo_rev = emotion_tag_for(listener, thread.topic, rain_intensity);
                let mem_desc = thread
                    .gossip_kind
                    .or_else(|| listener.strongest_player_memory.map(|m| m.kind))
                    .map(memory_label);
                let street_ctx = street_context_label(listener, false);
                let reply_utt = self.compose_utterance(
                    listener.citizen_id,
                    Some(speaker.citizen_id),
                    &reply_voice,
                    listener,
                    thread.topic,
                    thread.turn_index,
                    emo_rev,
                    rel_rev,
                    mem_desc,
                    thread.last_line.as_deref(),
                    rain_intensity,
                    street_ctx,
                    false,
                    time,
                );
                let pre_prio = if thread.topic == DialogueTopic::WitnessGossip {
                    PRIORITY_GOSSIP
                } else if thread.topic == DialogueTopic::HostileArgument {
                    PRIORITY_ARGUMENT
                } else {
                    PRIORITY_AMBIENT_PREBUFFER
                };
                self.emit_event(
                    listener,
                    Some(speaker.citizen_id),
                    speaker.eye_pos(),
                    reply_voice,
                    reply_utt.clone(),
                    pre_prio,
                    true,
                    false,
                    thread.next_turn_at_s,
                    time,
                );
                thread.prebuffered = Some((thread.turn_index, listener.citizen_id, reply_utt));
            }

            if time < thread.expires_at_s {
                self.conversations.insert(pair, thread);
            }
        }

        // 7. Contextual solo / player-addressed / witness / weather / crosswalk / dog utterances.
        for a in &sorted {
            let cid = a.citizen_id;
            let d = dist_to_listener(a.pos);
            if d > DIALOGUE_HEAR_RADIUS_M {
                continue;
            }
            if self.is_citizen_speaking(cid, time) || self.is_in_conversation(cid) {
                continue;
            }

            // 7a. Player episodic memory recognition / friendly greeting / tailing confrontation.
            if let Some(ppos) = player_pos {
                let pdist = geom::hypot(a.pos[0] - ppos[0], a.pos[1] - ppos[2]);
                if pdist <= 9.5 && !self.on_cooldown(cid, CD_MEMORY, time) {
                    let has_neg_mem = a.strongest_player_memory.is_some_and(|m| {
                        m.actor_id == PLAYER_ACTOR_ID && m.kind.is_negative() && m.effective_weight(time) >= 0.22
                    });
                    let has_pos_mem = a.strongest_player_memory.is_some_and(|m| {
                        m.actor_id == PLAYER_ACTOR_ID
                            && matches!(
                                m.kind,
                                MemoryKind::FriendlyGreeting | MemoryKind::WaveFromPlayer | MemoryKind::GossipPraise
                            )
                            && m.effective_weight(time) >= 0.22
                    });
                    let sees_player = in_vision_cone(a.pos, a.yaw, [ppos[0], ppos[2]]) || pdist <= 3.5;

                    if (has_neg_mem && (sees_player || a.tail_intensity >= 0.45))
                        || (a.tail_intensity >= 0.55)
                        || (has_pos_mem && sees_player && matches!(a.reaction, NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod))
                    {
                        let voice = NpcVoiceProfile::for_citizen(
                            cid, self.seed, a.age_group, a.occupation, a.personality,
                        );
                        let emo = if a.tail_intensity >= 0.55 || has_neg_mem {
                            "annoyed"
                        } else {
                            "warm"
                        };
                        let rel = relationship_to_player_label(a.player_affinity, a.strongest_player_memory);
                        let mem_desc = a.strongest_player_memory.map(|m| memory_label(m.kind));
                        let street_ctx = street_context_label(a, false);
                        let utt = self.compose_utterance(
                            cid,
                            None,
                            &voice,
                            a,
                            DialogueTopic::MemoryRecognition,
                            0,
                            emo,
                            rel,
                            mem_desc,
                            None,
                            rain_intensity,
                            street_ctx,
                            a.tail_intensity >= 0.55,
                            time,
                        );
                        let partner = [ppos[0], ppos[1] + 1.62, ppos[2]];
                        self.emit_event(
                            a,
                            None,
                            partner,
                            voice,
                            utt,
                            if has_neg_mem || a.tail_intensity >= 0.55 { PRIORITY_GOSSIP } else { PRIORITY_GREETING },
                            false,
                            false,
                            time,
                            time,
                        );
                        self.cooldowns.insert((cid, CD_MEMORY), time + 32.0);
                        continue;
                    }
                }
            }

            // 7b. Fresh witness reaction / filming witness spoken aloud after an incident.
            if !self.on_cooldown(cid, CD_WITNESS_SOLO, time) {
                let fresh_witness = a.strongest_player_memory.is_some_and(|m| {
                    matches!(m.kind, MemoryKind::WitnessedBump | MemoryKind::WitnessedCrime | MemoryKind::WitnessedArgument)
                        && (time - m.time) <= 16.0
                });
                if fresh_witness || a.reaction == NpcReactionKind::PauseInspectOrFilm {
                    let voice = NpcVoiceProfile::for_citizen(
                        cid, self.seed, a.age_group, a.occupation, a.personality,
                    );
                    let emo = if a.reaction == NpcReactionKind::PauseInspectOrFilm {
                        "startled"
                    } else if a.emotion.stress > 0.55 {
                        "panicked"
                    } else {
                        "startled"
                    };
                    let mem_desc = a.strongest_player_memory.map(|m| memory_label(m.kind));
                    let street_ctx = street_context_label(a, true);
                    let utt = self.compose_utterance(
                        cid,
                        None,
                        &voice,
                        a,
                        DialogueTopic::WitnessGossip,
                        0,
                        emo,
                        "bystander",
                        mem_desc,
                        None,
                        rain_intensity,
                        street_ctx,
                        a.reaction == NpcReactionKind::PauseInspectOrFilm,
                        time,
                    );
                    self.stats.witness_gossip_lines += 1;
                    let partner = player_pos
                        .map(|p| [p[0], p[1] + 1.55, p[2]])
                        .unwrap_or([f64::NAN; 3]);
                    self.emit_event(
                        a,
                        None,
                        partner,
                        voice,
                        utt,
                        PRIORITY_GOSSIP,
                        false,
                        false,
                        time,
                        time,
                    );
                    self.cooldowns.insert((cid, CD_WITNESS_SOLO), time + 24.0);
                    continue;
                }
            }

            // 7c. Rain onset / exposed-in-rain / awning shelter commentary.
            if rain_intensity >= 0.25 && (a.outdoors || a.is_sheltering) && !self.on_cooldown(cid, CD_RAIN, time) {
                let voice = NpcVoiceProfile::for_citizen(
                    cid, self.seed, a.age_group, a.occupation, a.personality,
                );
                let emo = if a.has_umbrella { "calm" } else { "wet_miserable" };
                let street_ctx = street_context_label(a, false);
                let utt = self.compose_utterance(
                    cid,
                    None,
                    &voice,
                    a,
                    DialogueTopic::RainWeather,
                    0,
                    emo,
                    "self",
                    None,
                    None,
                    rain_intensity,
                    street_ctx,
                    a.is_sheltering,
                    time,
                );
                self.emit_event(
                    a,
                    None,
                    [f64::NAN; 3],
                    voice,
                    utt,
                    PRIORITY_AMBIENT_CHAT,
                    false,
                    false,
                    time,
                    time,
                );
                self.cooldowns.insert((cid, CD_RAIN), time + 42.0);
                continue;
            }

            // 7d. Crosswalk rush mutter for hurried commuters at signals/crosswalks.
            if (a.waiting_at_kerb || a.crossing_street)
                && (a.schedule_pressure > 0.50 || a.reaction == NpcReactionKind::IgnoreRushed)
                && !self.on_cooldown(cid, CD_CROSSWALK, time)
            {
                let voice = NpcVoiceProfile::for_citizen(
                    cid, self.seed, a.age_group, a.occupation, a.personality,
                );
                let street_ctx = street_context_label(a, false);
                let utt = self.compose_utterance(
                    cid,
                    None,
                    &voice,
                    a,
                    DialogueTopic::CrosswalkRush,
                    0,
                    "rushed",
                    "self",
                    None,
                    None,
                    rain_intensity,
                    street_ctx,
                    a.waiting_at_kerb,
                    time,
                );
                self.emit_event(
                    a,
                    None,
                    [f64::NAN; 3],
                    voice,
                    utt,
                    PRIORITY_AMBIENT_CHAT,
                    false,
                    false,
                    time,
                    time,
                );
                self.cooldowns.insert((cid, CD_CROSSWALK), time + 50.0);
                continue;
            }

            // 7e. Dog-walk affection chatter.
            if a.has_active_dog && a.outdoors && !self.on_cooldown(cid, CD_DOG, time) {
                let voice = NpcVoiceProfile::for_citizen(
                    cid, self.seed, a.age_group, a.occupation, a.personality,
                );
                let street_ctx = street_context_label(a, false);
                let utt = self.compose_utterance(
                    cid,
                    None,
                    &voice,
                    a,
                    DialogueTopic::DogWalk,
                    0,
                    "warm",
                    "pet_dog",
                    None,
                    None,
                    rain_intensity,
                    street_ctx,
                    false,
                    time,
                );
                self.emit_event(
                    a,
                    None,
                    [f64::NAN; 3],
                    voice,
                    utt,
                    PRIORITY_AMBIENT_CHAT,
                    false,
                    false,
                    time,
                    time,
                );
                self.cooldowns.insert((cid, CD_DOG), time + 55.0);
            }
        }
    }

    /// Record an immediate friendly player greeting response when the player waves at `actor`.
    pub fn record_player_wave_response(
        &mut self,
        actor: &DialogueActorInput,
        player_pos: [f64; 3],
        rain_intensity: f32,
        time: f64,
    ) {
        self.last_time = self.last_time.max(time);
        let cid = actor.citizen_id;
        if self.on_cooldown(cid, CD_GREET, time) {
            return;
        }
        let voice = NpcVoiceProfile::for_citizen(
            cid,
            self.seed,
            actor.age_group,
            actor.occupation,
            actor.personality,
        );
        let hostile = actor.player_affinity <= HOSTILE_AFFINITY_THRESHOLD;
        let (topic, emo) = if hostile {
            (DialogueTopic::MemoryRecognition, "annoyed")
        } else {
            (DialogueTopic::FriendlyGreeting, "warm")
        };
        let rel = relationship_to_player_label(actor.player_affinity, actor.strongest_player_memory);
        let mem_desc = actor.strongest_player_memory.map(|m| memory_label(m.kind));
        let street_ctx = street_context_label(actor, false);
        let utt = self.compose_utterance(
            cid,
            None,
            &voice,
            actor,
            topic,
            0,
            emo,
            rel,
            mem_desc,
            None,
            rain_intensity,
            street_ctx,
            false,
            time,
        );
        let partner = [player_pos[0], player_pos[1] + 1.62, player_pos[2]];
        self.emit_event(
            actor,
            None,
            partner,
            voice,
            utt,
            PRIORITY_GREETING,
            false,
            false,
            time,
            time,
        );
        self.cooldowns.insert((cid, CD_GREET), time + 8.0);
        self.cooldowns.insert((cid, CD_MEMORY), time + 20.0);
    }

    /// Compose a natural, colloquial, non-repetitive 3–14 word spoken utterance (2–8 words for
    /// punchy barge-in exclamations) grounded in real simulation state + compact `slm_context_json`.
    #[allow(clippy::too_many_arguments)]
    pub fn compose_utterance(
        &mut self,
        speaker_id: u32,
        listener_id: Option<u32>,
        voice: &NpcVoiceProfile,
        actor: &DialogueActorInput,
        topic: DialogueTopic,
        turn_index: u8,
        emotion_tag: &'static str,
        relationship: &'static str,
        recent_memory: Option<&'static str>,
        partner_last_line: Option<&str>,
        rain_intensity: f32,
        street_context: &'static str,
        special_flag: bool,
        time: f64,
    ) -> DialogueUtterance {
        let mut chosen = String::new();
        for attempt in 0..28u32 {
            let candidate = generate_colloquial_line(
                self.seed,
                speaker_id,
                topic,
                turn_index,
                actor,
                recent_memory,
                rain_intensity,
                special_flag,
                attempt,
            );
            let used_globally = self.recent_texts.iter().any(|(t, _)| t == &candidate);
            let used_by_self = self
                .citizen_recent_texts
                .get(&speaker_id)
                .is_some_and(|q| q.iter().any(|t| t == &candidate));
            if !used_globally && !used_by_self {
                chosen = candidate;
                break;
            }
            if chosen.is_empty() {
                chosen = candidate;
            }
        }

        // Remember globally & per-speaker so crowds never repeat identical lines back-to-back.
        self.recent_texts.push_back((chosen.clone(), time));
        while self.recent_texts.len() > 64 {
            self.recent_texts.pop_front();
        }
        let self_hist = self.citizen_recent_texts.entry(speaker_id).or_default();
        self_hist.push_back(chosen.clone());
        while self_hist.len() > 6 {
            self_hist.pop_front();
        }

        let est_duration_s = estimate_speech_duration_s(&chosen, voice.speaking_rate, actor.emotion.arousal);
        let weather_str = if rain_intensity >= 0.45 {
            "heavy_rain"
        } else if rain_intensity >= 0.15 {
            "light_rain"
        } else {
            "clear"
        };
        let slm_ctx = SlmDialogueContext {
            speaker_id,
            listener_id,
            persona: &voice.timbre_descriptor,
            occupation: occupation_label(actor.occupation),
            age_band: voice.age_band,
            emotion: emotion_tag,
            mood: SlmMoodSnapshot {
                valence: clamp_fin(actor.emotion.valence, -1.0, 1.0),
                arousal: clamp_fin(actor.emotion.arousal, 0.0, 1.0),
                anger: clamp_fin(actor.emotion.anger, 0.0, 1.0),
                stress: clamp_fin(actor.emotion.stress, 0.0, 1.0),
                exertion: clamp_fin(actor.exertion, 0.0, 1.0),
            },
            relationship,
            topic: topic.as_str(),
            turn_index,
            recent_memory,
            partner_last_line,
            weather: weather_str,
            has_umbrella: actor.has_umbrella,
            street_context,
            fallback_line: &chosen,
        };
        let slm_context_json = build_slm_context_json(&slm_ctx);

        DialogueUtterance {
            text: chosen,
            topic,
            turn_index,
            emotion_tag,
            est_duration_s,
            slm_context_json,
        }
    }

    fn start_or_replace_conversation(
        &mut self,
        pair: (u32, u32),
        topic: DialogueTopic,
        gossip_kind: Option<MemoryKind>,
        first_speaker: u32,
        start_at_s: f64,
        now: f64,
    ) {
        let turns_roll = Key::new()
            .int(self.seed as u64)
            .str("-turns-")
            .int(pair.0 as u64)
            .sep()
            .int(pair.1 as u64)
            .sep()
            .int((now / 20.0) as u64)
            .draw();
        let max_turns = if topic == DialogueTopic::FriendlyGreeting {
            0
        } else if turns_roll < 0.55 {
            3
        } else {
            MAX_CONVERSATION_TURNS
        };
        self.conversations.insert(
            pair,
            ConversationThread {
                pair,
                topic,
                gossip_kind,
                next_speaker: first_speaker,
                turn_index: 0,
                max_turns,
                last_line: None,
                next_turn_at_s: start_at_s,
                prebuffered: None,
                expires_at_s: start_at_s + 16.0,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_event(
        &mut self,
        speaker: &DialogueActorInput,
        listener_id: Option<u32>,
        partner_pos: [f64; 3],
        voice_profile: NpcVoiceProfile,
        utt: DialogueUtterance,
        priority: u8,
        lookahead_prebuffer: bool,
        interrupt_speaker: bool,
        started_at_s: f64,
        now: f64,
    ) -> DialogueEvent {
        let utterance_id = self.next_utterance_id;
        self.next_utterance_id = self.next_utterance_id.saturating_add(1);

        let arousal = clamp_fin(speaker.emotion.arousal, 0.0, 1.0);
        let anger = clamp_fin(speaker.emotion.anger, 0.0, 1.0);
        let valence = clamp_fin(speaker.emotion.valence, -1.0, 1.0);
        let exertion = clamp_fin(speaker.exertion, 0.0, 1.0);
        let speaker_yaw = if speaker.yaw.is_finite() { speaker.yaw as f32 } else { 0.0 };
        let world_pos = sanitize_pos3_or_zero(speaker.mouth_pos());

        let ev = DialogueEvent {
            utterance_id,
            speaker_id: speaker.citizen_id,
            listener_id,
            world_pos,
            speaker_yaw,
            voice_profile: voice_profile.clone(),
            text: utt.text.clone(),
            emotion_tag: utt.emotion_tag,
            arousal,
            anger,
            valence,
            exertion,
            priority,
            lookahead_prebuffer,
            interrupt_speaker,
            started_at_s,
            est_duration_s: utt.est_duration_s,
            turn_index: utt.turn_index,
            topic: utt.topic,
            slm_context_json: utt.slm_context_json,
        };

        if lookahead_prebuffer {
            self.stats.prebuffers_emitted += 1;
        } else {
            self.stats.utterances_emitted += 1;
            self.active_speech.insert(
                speaker.citizen_id,
                ActiveSpeech {
                    utterance_id,
                    listener_id,
                    partner_pos: sanitize_pos3(partner_pos),
                    text: utt.text,
                    started_at_s,
                    ends_at_s: started_at_s + f64::from(utt.est_duration_s),
                    expressiveness: voice_profile.expressiveness,
                    arousal,
                    anger,
                    topic: utt.topic,
                },
            );
        }

        self.recent_events.push_back(ev.clone());
        while self.recent_events.len() > MAX_RECENT_DIALOGUE_EVENTS {
            self.recent_events.pop_front();
        }
        // Keep retention bounded by `now` without discarding future pre-buffered events.
        self.recent_events
            .retain(|e| now - e.started_at_s <= DIALOGUE_EVENT_KEEP_S);
        ev
    }

    fn prune_expired(&mut self, now: f64) {
        self.active_speech.retain(|_, sp| now < sp.ends_at_s + 0.10);
        self.recent_events
            .retain(|e| now - e.started_at_s <= DIALOGUE_EVENT_KEEP_S);
        if self.cooldowns.len() > 512 {
            self.cooldowns.retain(|_, &mut until| now < until);
        }
        if self.pair_dialogue_cooldown.len() > 256 {
            self.pair_dialogue_cooldown.retain(|_, &mut until| now < until);
        }
        if self.citizen_recent_texts.len() > 256 {
            self.citizen_recent_texts.clear();
        }
    }

    #[inline]
    fn on_cooldown(&self, cid: u32, tag: u8, now: f64) -> bool {
        self.cooldowns.get(&(cid, tag)).is_some_and(|&until| now < until)
    }

    #[inline]
    fn is_in_conversation(&self, cid: u32) -> bool {
        self.conversations.keys().any(|&(a, b)| a == cid || b == cid)
    }
}

// ---------------------------------------------------------------------------
// Prosody, Duration, and Listener Cadence Helpers
// ---------------------------------------------------------------------------

/// Estimate realistic spoken duration (seconds) from syllable count, punctuation pauses,
/// speaking rate, and emotional arousal.
pub fn estimate_speech_duration_s(text: &str, speaking_rate: f32, arousal: f32) -> f32 {
    let mut syllables = 0u32;
    let mut pause_s = 0.0_f32;
    for word in text.split_whitespace() {
        syllables += count_word_syllables(word);
        if word.ends_with(',') || word.contains('—') || word.contains("--") {
            pause_s += 0.16;
        } else if word.ends_with('?') || word.ends_with('!') || word.ends_with('.') {
            pause_s += 0.10;
        }
    }
    let rate = (speaking_rate.clamp(0.80, 1.30)) * (1.0 + 0.14 * arousal.clamp(0.0, 1.0));
    let syl_per_sec = 3.85 * rate;
    let raw = (syllables.max(2) as f32) / syl_per_sec + pause_s + 0.18;
    raw.clamp(0.65, 4.80)
}

fn count_word_syllables(word: &str) -> u32 {
    let mut count = 0u32;
    let mut prev_vowel = false;
    for ch in word.chars() {
        let c = ch.to_ascii_lowercase();
        let is_v = matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
        if is_v && !prev_vowel {
            count += 1;
        }
        prev_vowel = is_v;
    }
    if word.to_ascii_lowercase().ends_with('e') && count > 1 {
        count -= 1;
    }
    count.max(1)
}

/// Prosodic stress beat `[0, 1]` synchronized to the active spoken line for hand gestures
/// and brow/jaw coupling.
pub fn prosodic_emphasis_at(
    text: &str,
    elapsed_s: f64,
    duration_s: f32,
    expressiveness: f32,
    arousal: f32,
    anger: f32,
) -> f32 {
    let dur = duration_s.max(0.25);
    let t = (elapsed_s as f32).clamp(0.0, dur);
    let frac = (t / dur).clamp(0.0, 1.0);

    // Smooth sentence-level onset & release envelope.
    let env = if frac < 0.08 {
        frac / 0.08
    } else if frac > 0.90 {
        (1.0 - frac) / 0.10
    } else {
        1.0
    };

    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return 0.0;
    }
    let total_w: f32 = words.iter().map(|w| count_word_syllables(w) as f32 + 0.4).sum::<f32>().max(1.0);
    let target_w = frac * total_w;
    let mut acc = 0.0_f32;
    let mut local_u = 0.5_f32;
    let mut word_prominence = 0.55_f32;
    for w in &words {
        let span = count_word_syllables(w) as f32 + 0.4;
        if target_w <= acc + span {
            local_u = ((target_w - acc) / span).clamp(0.0, 1.0);
            let clean_len = w.chars().filter(|c| c.is_ascii_alphabetic()).count();
            let punct_boost: f32 = if w.contains('!') || w.contains('?') || w.contains('—') {
                0.28
            } else {
                0.0
            };
            let content_boost: f32 = if clean_len >= 5 { 0.24 } else if clean_len >= 3 { 0.10 } else { -0.10 };
            word_prominence = (0.52_f32 + content_boost + punct_boost).clamp(0.25, 1.0);
            break;
        }
        acc += span;
    }

    // Raised-cosine stress pulse peaking slightly early inside each word (~38% through word).
    let peak_phase = ((local_u - 0.38) / 0.50).clamp(-1.0, 1.0);
    let beat = 0.5 * (1.0 + (peak_phase * std::f32::consts::PI).cos());
    let energy_scale = (0.55 + 0.45 * expressiveness.clamp(0.0, 1.0))
        * (0.75 + 0.35 * arousal.max(anger).clamp(0.0, 1.0));
    (env * (0.20 + 0.80 * beat * word_prominence) * energy_scale).clamp(0.0, 1.0)
}

/// Natural active-listener head-nod cadence `[0, 1]` during friendly/attentive listening.
pub fn listener_nod_at(
    time: f64,
    listener_id: u32,
    partner_emphasis: f32,
    valence: f32,
    sociability: f32,
) -> f32 {
    if valence < -0.25 {
        return 0.0;
    }
    let phase_off = (listener_id.wrapping_mul(2654435761) % 1000) as f64 / 1000.0;
    let period = 2.0 + 1.1 * phase_off;
    let cycle = (time + phase_off * period).rem_euclid(period);
    let nod_dur = 0.55;
    if cycle > nod_dur {
        return 0.0;
    }
    let u = (cycle / nod_dur) as f32;
    let pulse = 0.5 * (1.0 - (u * std::f32::consts::TAU).cos());
    let amp = (0.45 + 0.35 * sociability.clamp(0.0, 1.0) + 0.25 * partner_emphasis.clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    (pulse * amp).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Context-Grounded Colloquial Dialogue Grammar (Zero-LLM Built-In)
// ---------------------------------------------------------------------------

#[inline]
fn canonical_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

#[inline]
fn lookahead_lead_s(dist_m: f64) -> f64 {
    let frac = ((dist_m - DIALOGUE_HEAR_RADIUS_M) / (DIALOGUE_PREBUFFER_RADIUS_M - DIALOGUE_HEAR_RADIUS_M))
        .clamp(0.0, 1.0);
    DIALOGUE_LOOKAHEAD_MIN_S + frac * (DIALOGUE_LOOKAHEAD_MAX_S - DIALOGUE_LOOKAHEAD_MIN_S) * 0.85
}

#[inline]
fn clamp_fin(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { 0.0 }
}

#[inline]
fn sanitize_pos3(p: [f64; 3]) -> [f64; 3] {
    if p.iter().all(|v| v.is_finite()) { p } else { [f64::NAN; 3] }
}

#[inline]
fn sanitize_pos3_or_zero(p: [f64; 3]) -> [f64; 3] {
    if p.iter().all(|v| v.is_finite()) { p } else { [0.0, 1.56, 0.0] }
}

fn pick_friendly_topic(
    a: &DialogueActorInput,
    b: &DialogueActorInput,
    rain_intensity: f32,
    seed: u32,
    time: f64,
) -> DialogueTopic {
    let has_gossip = |x: &DialogueActorInput| {
        x.strongest_player_memory.is_some_and(|m| {
            matches!(
                m.kind,
                MemoryKind::WitnessedBump
                    | MemoryKind::WitnessedCrime
                    | MemoryKind::WitnessedArgument
                    | MemoryKind::BumpedByPlayer
                    | MemoryKind::CarStolenByPlayer
                    | MemoryKind::GossipWarning
            ) && m.effective_weight(time) >= 0.25
        })
    };
    if has_gossip(a) || has_gossip(b) {
        return DialogueTopic::WitnessGossip;
    }
    if rain_intensity >= 0.22 && (a.outdoors || b.outdoors || a.is_sheltering || b.is_sheltering) {
        return DialogueTopic::RainWeather;
    }
    if a.held_prop == HeldPropKind::CoffeeCup
        || b.held_prop == HeldPropKind::CoffeeCup
        || a.current_place_kind == PlaceKind::Cafe
        || b.current_place_kind == PlaceKind::Cafe
    {
        return DialogueTopic::CafeBanter;
    }
    if matches!(
        a.held_prop,
        HeldPropKind::GroceryBag | HeldPropKind::ShoppingCart | HeldPropKind::ShoppingBasket
    ) || matches!(
        b.held_prop,
        HeldPropKind::GroceryBag | HeldPropKind::ShoppingCart | HeldPropKind::ShoppingBasket
    ) || a.current_place_kind == PlaceKind::Supermarket
        || b.current_place_kind == PlaceKind::Supermarket
    {
        return DialogueTopic::MarketBanter;
    }
    if a.has_active_dog || b.has_active_dog {
        return DialogueTopic::DogWalk;
    }
    let r = Key::new()
        .int(seed as u64)
        .str("-ftopic-")
        .int(a.citizen_id as u64)
        .sep()
        .int(b.citizen_id as u64)
        .draw();
    if r < 0.28 {
        DialogueTopic::CafeBanter
    } else if r < 0.48 {
        DialogueTopic::MarketBanter
    } else {
        DialogueTopic::SmallTalk
    }
}

fn emotion_tag_for(actor: &DialogueActorInput, topic: DialogueTopic, rain_intensity: f32) -> &'static str {
    match topic {
        DialogueTopic::HostileArgument => "annoyed",
        DialogueTopic::BumpReaction => {
            if actor.emotion.anger > 0.45 || actor.personality.volatility > 0.55 {
                "annoyed"
            } else {
                "startled"
            }
        }
        DialogueTopic::SprintStartle | DialogueTopic::HonkStartle => "startled",
        DialogueTopic::CarTheftShock => {
            if actor.emotion.anger > 0.70 { "annoyed" } else { "panicked" }
        }
        DialogueTopic::CrosswalkRush => "rushed",
        DialogueTopic::RainWeather => {
            if !actor.has_umbrella && rain_intensity >= 0.25 { "wet_miserable" } else { "calm" }
        }
        DialogueTopic::WitnessGossip => {
            if actor.emotion.stress > 0.50 { "startled" } else { "annoyed" }
        }
        DialogueTopic::FriendlyGreeting | DialogueTopic::DogWalk => "warm",
        DialogueTopic::CafeBanter | DialogueTopic::MarketBanter | DialogueTopic::SmallTalk => {
            if actor.social_state == SocialState::Laugh || actor.emotion.valence > 0.55 {
                "amused"
            } else if actor.emotion.valence > 0.15 {
                "warm"
            } else {
                "calm"
            }
        }
        DialogueTopic::MemoryRecognition => {
            if actor.player_affinity < -0.15 { "annoyed" } else { "warm" }
        }
    }
}

fn relationship_between_label(graph: &RelationshipGraph, a: u32, b: u32) -> &'static str {
    match graph.get(a, b).map(|e| e.kind) {
        Some(RelationKind::Family) => "family",
        Some(RelationKind::Friend) => "friend",
        Some(RelationKind::Neighbor) => "neighbor",
        Some(RelationKind::Coworker) => "coworker",
        Some(RelationKind::Acquaintance) => "acquaintance",
        Some(RelationKind::Rival) => "rival",
        Some(RelationKind::Enemy) => "enemy",
        _ => "stranger",
    }
}

fn relationship_to_player_label(affinity: f32, mem: Option<MemoryEntry>) -> &'static str {
    if affinity <= HOSTILE_AFFINITY_THRESHOLD || mem.is_some_and(|m| m.kind.is_direct_trauma()) {
        "player_hostile"
    } else if affinity >= FRIENDLY_AFFINITY_THRESHOLD {
        "player_friendly"
    } else if mem.is_some_and(|m| m.kind.is_negative()) {
        "player_wary"
    } else {
        "player_stranger"
    }
}

fn memory_label(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::FriendlyGreeting => "player_friendly_greeting",
        MemoryKind::WaveFromPlayer => "player_waved_warmly",
        MemoryKind::BumpedByPlayer => "bumped_by_player_earlier",
        MemoryKind::AggressiveHonk => "startled_by_player_horn",
        MemoryKind::CarStolenByPlayer => "car_stolen_by_player",
        MemoryKind::WitnessedCrime => "witnessed_vehicle_theft",
        MemoryKind::WitnessedBump => "witnessed_sidewalk_shove",
        MemoryKind::WitnessedArgument => "witnessed_street_argument",
        MemoryKind::TailedByPlayer => "tailed_by_player",
        MemoryKind::GossipWarning => "warned_by_neighbor_gossip",
        MemoryKind::GossipPraise => "heard_friendly_word",
        MemoryKind::FriendlyChat => "recent_friendly_chat",
        MemoryKind::HostileArgument => "recent_street_argument",
        MemoryKind::RainCaught => "caught_in_sudden_rain",
    }
}

fn occupation_label(occ: Occupation) -> &'static str {
    match occ {
        Occupation::Executive => "executive",
        Occupation::OfficeWorker => "office_worker",
        Occupation::Cashier => "cashier",
        Occupation::BaristaChef => "barista_chef",
        Occupation::DeliveryDriver => "delivery_driver",
        Occupation::NightShiftWorker => "night_shift_worker",
        Occupation::Student => "student",
        Occupation::Retiree => "retiree",
        Occupation::Homemaker => "homemaker",
        Occupation::Unemployed => "resident",
    }
}

fn street_context_label(actor: &DialogueActorInput, is_incident: bool) -> &'static str {
    if is_incident {
        "street_incident"
    } else if actor.is_sheltering {
        "cafe_awning_shelter"
    } else if actor.in_venue {
        match actor.current_place_kind {
            PlaceKind::Supermarket => "supermarket_interior",
            PlaceKind::Cafe => "cafe_interior",
            _ => "venue_interior",
        }
    } else if actor.waiting_at_kerb || actor.crossing_street {
        "crosswalk_intersection"
    } else if actor.has_active_dog {
        "park_dog_walk"
    } else {
        "san_francisco_sidewalk"
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_colloquial_line(
    seed: u32,
    speaker_id: u32,
    topic: DialogueTopic,
    turn_index: u8,
    actor: &DialogueActorInput,
    recent_memory: Option<&'static str>,
    rain_intensity: f32,
    special_flag: bool,
    attempt: u32,
) -> String {
    let pick = |salt: &str, len: usize| -> usize {
        let h = Key::new()
            .int(seed as u64)
            .str("-line-")
            .int(speaker_id as u64)
            .sep()
            .str(topic.as_str())
            .sep()
            .int(turn_index as u64)
            .sep()
            .int(attempt as u64)
            .sep()
            .str(salt)
            .draw();
        ((h * len as f64) as usize).min(len.saturating_sub(1))
    };

    let compose = |openers: &[&str], cores: &[&str], tails: &[&str]| -> String {
        let o = openers[pick("o", openers.len())];
        let c = cores[pick("c", cores.len())];
        let t = tails[pick("t", tails.len())];
        let mut s = format!("{o}{c}{t}");
        if s.ends_with("..") {
            s.pop();
        }
        s
    };

    match topic {
        DialogueTopic::RainWeather => match turn_index {
            0 => {
                if actor.has_umbrella {
                    const OPEN: [&str; 4] = ["", "Good thing ", "Thank goodness ", "Honestly, "];
                    const CORE: [&str; 8] = [
                        "I actually remembered my umbrella",
                        "I tossed an umbrella in my bag",
                        "I checked the radar before heading out",
                        "this umbrella is earning its keep",
                        "I didn't trust that clear morning sky",
                        "I brought my rain jacket",
                        "the wind isn't flipping this umbrella yet",
                        "I'm staying mostly dry under this",
                    ];
                    const TAIL: [&str; 4] = [" today.", " this time.", " out here.", "."];
                    compose(&OPEN, &CORE, &TAIL)
                } else if special_flag || actor.is_sheltering {
                    const OPEN: [&str; 5] = ["", "Quick, ", "Come on, ", "Whoa, ", "Ugh, "];
                    const CORE: [&str; 10] = [
                        "get under the awning before we're soaked",
                        "let's wait out this squall under the overhang",
                        "this awning is saving my life right now",
                        "duck under the storefront for a minute",
                        "that cloudburst came out of nowhere",
                        "my shoes are already completely drenched",
                        "I'm not walking another block in this pouring rain",
                        "hopefully this downpour lets up in five minutes",
                        "forgot my umbrella again and now I'm stuck here",
                        "classic Bay weather turning into a storm mid-block",
                    ];
                    const TAIL: [&str; 3] = ["!", ".", "—freezing out here."];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 6] = ["", "Ugh, ", "Oh great, ", "Man, ", "Seriously, ", "No way—"];
                    const CORE: [&str; 14] = [
                        "forgot my umbrella again",
                        "of course it starts pouring",
                        "left my rain jacket at home",
                        "this drizzle is soaking right through my coat",
                        "need to find an awning fast",
                        "the forecast swore it would stay dry",
                        "my hair is completely ruined",
                        "that wind is blowing rain sideways",
                        "every puddle on this sidewalk is ankle-deep",
                        "caught in a downpour three blocks from the cafe",
                        "I am soaked to the bone",
                        "should've grabbed the bus instead of walking",
                        "quick, get under the cafe awning",
                        "why did I wear suede shoes in this",
                    ];
                    const TAIL: [&str; 5] = [".", " right now.", " out here.", " today.", "!"];
                    let _ = rain_intensity;
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
            1 => {
                const OPEN: [&str; 4] = ["", "Right? ", "Seriously, ", "Tell me about it—"];
                const CORE: [&str; 8] = [
                    "it was sunny twenty minutes ago",
                    "my forecast app lied to both of us",
                    "let's duck under that cafe overhang",
                    "I'm already shivering out here",
                    "give it ten minutes and the sun'll pop back out",
                    "my tote bag is soaked straight through",
                    "that breeze off the bay makes it twice as cold",
                    "good excuse to grab something hot to drink",
                ];
                const TAIL: [&str; 3] = [".", "!", " honestly."];
                compose(&OPEN, &CORE, &TAIL)
            }
            2 => {
                const CORE: [&str; 6] = [
                    "At least the sidewalks clear out fast in the rain.",
                    "Hot coffee sounds ten times better right now.",
                    "I'm keeping a spare umbrella at work after today.",
                    "Guess we're waiting out the worst of this squall.",
                    "Still beats fighting traffic on the bridge in this.",
                    "My sneakers are going to squeak all afternoon.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 5] = [
                    "Alright, making a dash for it—stay dry!",
                    "Looks like it's letting up a bit, catch you later.",
                    "I'm gonna duck inside and thaw out—see ya!",
                    "Good luck getting home dry!",
                    "Catch you once the clouds clear!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::WitnessGossip => match turn_index {
            0 => {
                if special_flag {
                    const OPEN: [&str; 4] = ["", "Whoa—", "Hold on, ", "No way—"];
                    const CORE: [&str; 8] = [
                        "I'm getting all of this on video",
                        "did you just see what happened over there",
                        "catching the whole scene on my phone right now",
                        "somebody needs to report this immediately",
                        "everyone back up, things are escalating fast",
                        "I cannot believe that just happened on this block",
                        "stay clear, that person is totally unhinged",
                        "keeping my distance and filming just in case",
                    ];
                    const TAIL: [&str; 3] = ["!", "?!", "."];
                    compose(&OPEN, &CORE, &TAIL)
                } else if matches!(recent_memory, Some("witnessed_vehicle_theft" | "car_stolen_by_player")) {
                    const OPEN: [&str; 4] = ["", "Hey, ", "Whoa—", "Did you hear? "];
                    const CORE: [&str; 8] = [
                        "someone just stole a car right off the block",
                        "did you just see that carjacking back there",
                        "somebody ripped a driver right out of their car",
                        "there's a car thief tearing down the street",
                        "keep your eyes open, a car just got boosted",
                        "they took off in someone's car in broad daylight",
                        "people were screaming when that car got stolen",
                        "the driver barely got out of the way in time",
                    ];
                    const TAIL: [&str; 3] = ["!", "?!", "—unreal."];
                    compose(&OPEN, &CORE, &TAIL)
                } else if matches!(recent_memory, Some("warned_by_neighbor_gossip")) {
                    const OPEN: [&str; 4] = ["", "Hey, ", "Heads up—", "Careful—"];
                    const CORE: [&str; 8] = [
                        "someone down the block warned me about that person",
                        "watch out for that troublemaker heading this way",
                        "neighbors said someone's been shoving pedestrians around here",
                        "heard there was a huge commotion just around the corner",
                        "people on the next block are steering clear of them",
                        "might want to cross over until they pass by",
                        "word travels fast, everyone's watching that person",
                        "stay sharp, heard they nearly knocked someone over",
                    ];
                    const TAIL: [&str; 3] = [".", "!", " just now."];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 5] = ["", "Whoa—", "Hey, ", "Seriously, ", "Wait—"];
                    const CORE: [&str; 10] = [
                        "did you just see that guy shove someone",
                        "somebody just body-checked a pedestrian right there",
                        "that person knocked someone aside and kept going",
                        "did you see them barge straight through the sidewalk",
                        "didn't even stop to apologize after shoving them",
                        "someone nearly ran right into me back there",
                        "watch out, there's someone shoving people on this block",
                        "whole crowd jumped back when that happened",
                        "people have completely lost their manners today",
                        "that looked way too close to a real fight",
                    ];
                    const TAIL: [&str; 3] = ["?!", "!", "."];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
            1 => {
                const OPEN: [&str; 4] = ["", "Wait, ", "No way—", "Seriously? "];
                const CORE: [&str; 8] = [
                    "are they alright after that",
                    "right here in broad daylight",
                    "thanks for the heads-up, I'll steer clear",
                    "yeah, I saw everyone backing away just now",
                    "people have completely lost their minds today",
                    "I wondered why everyone on the corner froze",
                    "glad I crossed over when I did",
                    "that explains all the shouting a minute ago",
                ];
                const TAIL: [&str; 3] = ["?", "!", "."];
                compose(&OPEN, &CORE, &TAIL)
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Looked shaken up, everybody scattered pretty quick.",
                    "I'm definitely keeping my distance if they come back.",
                    "Totally caught everyone off guard on the sidewalk.",
                    "Never seen this street get tense that fast.",
                    "Yeah, I'm sticking to the other side of the block.",
                    "Wild afternoon out here already.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 5] = [
                    "Good call—stay safe out here.",
                    "Let's keep moving before it flares up again.",
                    "Appreciate the warning, catch you later.",
                    "Keep an eye out walking home.",
                    "Alright, take care of yourself!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::MemoryRecognition => {
            if special_flag {
                const CORE: [&str; 6] = [
                    "Are you seriously following me down this block?",
                    "Hey—why are you tailing right behind me?",
                    "Back off a bit, you've been right on my heels.",
                    "Can I help you? Stop shadowing me down the street.",
                    "Look, I see you following me—give me space.",
                    "Seriously, take another sidewalk—quit tailing me!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if matches!(recent_memory, Some("car_stolen_by_player")) {
                const CORE: [&str; 4] = [
                    "Hey—that's the thief who took my car!",
                    "You've got nerve showing your face after stealing that car!",
                    "Stay right there—I remember you from my car!",
                    "Someone stop them, they stole a car earlier!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if matches!(recent_memory, Some("bumped_by_player_earlier" | "startled_by_player_horn" | "warned_by_neighbor_gossip"))
                || actor.player_affinity < -0.15
            {
                const OPEN: [&str; 4] = ["", "Hey—", "Wait, ", "Ugh, "];
                const CORE: [&str; 8] = [
                    "that's the guy who nearly ran me over earlier",
                    "you're the one who shoved me back there",
                    "not you again, give me some space this time",
                    "stay back, I remember you from earlier",
                    "watch it—still haven't forgotten you bumping me",
                    "I heard about you from folks down the block",
                    "let's keep plenty of room between us, okay",
                    "great, the person who blared their horn at everyone",
                ];
                const TAIL: [&str; 3] = [".", "!", "—keep moving."];
                compose(&OPEN, &CORE, &TAIL)
            } else {
                const OPEN: [&str; 4] = ["", "Hey, ", "Oh hey—", "Well hello, "];
                const CORE: [&str; 8] = [
                    "good to see you again",
                    "nice running into you out here",
                    "hope your afternoon is going well",
                    "always good to see a friendly face on this block",
                    "fancy bumping into you down the street",
                    "still enjoying the neighborhood walk",
                    "glad our paths crossed again",
                    "hope the rest of your day stays smooth",
                ];
                const TAIL: [&str; 3] = ["!", ".", " today!"];
                compose(&OPEN, &CORE, &TAIL)
            }
        }

        DialogueTopic::BumpReaction => {
            if actor.personality.volatility > 0.55 || actor.emotion.anger > 0.45 {
                const CORE: [&str; 10] = [
                    "Whoa—hey! Watch where you're going!",
                    "Hey, watch it!",
                    "Seriously?! Look where you're walking!",
                    "Excuse you—open your eyes!",
                    "Hey! Don't shove right into people!",
                    "What's your problem?! Watch yourself!",
                    "Back off—you ran right into me!",
                    "Whoa! Slow down before you knock someone over!",
                    "Unbelievable—watch the sidewalk!",
                    "Hey—hands off, watch where you step!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else {
                const CORE: [&str; 8] = [
                    "Whoa—hey!",
                    "Oof—careful there!",
                    "Whoa, watch where you're going!",
                    "Hey—easy there, almost knocked me down!",
                    "Excuse me—little tight on the sidewalk!",
                    "Whoa, didn't see you coming that fast!",
                    "Hey, careful—you clipped my shoulder!",
                    "Yikes—slow down a bit, alright?",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        }

        DialogueTopic::SprintStartle => {
            const CORE: [&str; 10] = [
                "Whoa—slow down!",
                "Whoa—hey, coming through hot!",
                "Easy there—watch out!",
                "Whoa! Almost clipped me!",
                "Careful—sidewalk's not a racetrack!",
                "Whoa, heads up! That was close!",
                "Hey—brake a little, alright?!",
                "Jeez—you nearly flattened me!",
                "Whoa, give people some room!",
                "Easy! Almost ran straight into me!",
            ];
            CORE[pick("c", CORE.len())].to_string()
        }

        DialogueTopic::HonkStartle => {
            const CORE: [&str; 10] = [
                "Whoa—easy on the horn!",
                "Hey! Lay off the horn already!",
                "Jeez, my ears—take a breath!",
                "Relax! We're moving as fast as we can!",
                "Whoa! No need to blast the horn!",
                "Seriously?! Quit leaning on that horn!",
                "Hey—cool it with the horn!",
                "Gah! You scared half the sidewalk!",
                "Take it easy—honking won't clear the street!",
                "Whoa! Almost jumped out of my shoes!",
            ];
            CORE[pick("c", CORE.len())].to_string()
        }

        DialogueTopic::CarTheftShock => {
            if special_flag {
                const CORE: [&str; 6] = [
                    "Hey! Get out of my car right now!",
                    "Stop! That's my car—somebody help!",
                    "Are you kidding me?! Get back here!",
                    "Hey! Hands off my car—call the police!",
                    "No way—stop that car right now!",
                    "Get out of the driver's seat, that's mine!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if actor.emotion.stress > 0.60 {
                const CORE: [&str; 6] = [
                    "Whoa—get back, they're stealing that car!",
                    "Oh God, move—get out of the way!",
                    "Somebody call 911 right now!",
                    "Run—they just jacked that car!",
                    "Get off the curb, they're taking off!",
                    "Watch out—clear the street right now!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else {
                const CORE: [&str; 6] = [
                    "Whoa—did they just steal that car?!",
                    "Hey! Someone just ripped that driver out!",
                    "Unbelievable—right in the middle of the block!",
                    "Somebody grab that license plate!",
                    "Whoa, back up—that car's being stolen!",
                    "Call the cops, they're taking that car!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        }

        DialogueTopic::HostileArgument => match turn_index {
            0 => {
                const CORE: [&str; 8] = [
                    "Are you seriously going to pretend you didn't see me?",
                    "I told you last week to stay out of my way.",
                    "Unbelievable—you never take responsibility for anything.",
                    "Of course I have to run into you on this block.",
                    "Don't even start acting innocent right now.",
                    "You really thought I'd forget what you pulled?",
                    "Great, just the person I didn't want to see.",
                    "We are not brushing past what happened yesterday.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            1 => {
                const CORE: [&str; 8] = [
                    "Oh please, don't start this right here on the street!",
                    "Save it—I'm not doing this with you today.",
                    "You're the one who always blows everything out of proportion!",
                    "Keep your voice down, you're making a scene.",
                    "Yeah, blame me again—classic move.",
                    "Don't point at me like that on the sidewalk!",
                    "Seriously, get over yourself and keep walking.",
                    "I don't owe you a single word of explanation.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Every single time with you, it's the exact same excuse.",
                    "Yeah, keep talking—half the block can hear you anyway.",
                    "Maybe try owning up to your mess for once.",
                    "You always walk away the second you're called out.",
                    "Unbelievable—you never listen to anybody.",
                    "I've had enough of your attitude this whole month.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 6] = [
                    "Whatever—I'm done wasting my breath on this.",
                    "Forget it, I'm out of here.",
                    "Just leave me alone already!",
                    "We're done here—stay on your side of the street.",
                    "Not worth my time—have a terrible afternoon.",
                    "Save the lecture for someone who cares!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::FriendlyGreeting => {
            const OPEN: [&str; 4] = ["", "Hey! ", "Oh hey, ", "Morning—"];
            const CORE: [&str; 10] = [
                "good to see you out here",
                "how's your week treating you",
                "nice catching you on the block",
                "hope your day's going smoothly",
                "great weather for a quick walk",
                "haven't seen you around since last week",
                "grabbing coffee or heading into work",
                "hope everything's going well over there",
                "good timing, I was just heading down the hill",
                "always nice seeing a familiar face",
            ];
            const TAIL: [&str; 3] = ["!", "?", "."];
            compose(&OPEN, &CORE, &TAIL)
        }

        DialogueTopic::CafeBanter => match turn_index {
            0 => {
                const OPEN: [&str; 4] = ["", "Honestly, ", "Hey, ", "Wait—"];
                const CORE: [&str; 10] = [
                    "that espresso line moved surprisingly fast today",
                    "still thinking about that cardamom bun from the corner cafe",
                    "did you try the new cold brew spot down the block",
                    "this oat latte is the only thing keeping me upright",
                    "their morning pastry tray was already half gone",
                    "they finally brought back the seasonal pour-over",
                    "best cortado within six blocks of here, hands down",
                    "I swear the barista already knew my order by heart",
                    "needed a second cup after those early calls",
                    "smelled fresh roasted beans all the way from the corner",
                ];
                const TAIL: [&str; 3] = [".", "!", "—so good."];
                compose(&OPEN, &CORE, &TAIL)
            }
            1 => {
                const CORE: [&str; 8] = [
                    "Right? Usually the line's out the door by nine.",
                    "Honestly, that bakery ruins every other spot for me.",
                    "Yeah, strong enough to wake up the whole neighborhood.",
                    "Same, my caffeine budget is completely out of control.",
                    "Ooh, I need to swing by before they sell out.",
                    "No joke, their espresso saves my Mondays every week.",
                    "Wait, did they still have the almond croissants left?",
                    "That place is way too convenient on my commute.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Definitely worth ducking in before the lunch rush.",
                    "Just a couple left on the counter when I paid.",
                    "Told myself only one cup today, lasted two hours.",
                    "At least the sidewalk tables caught some sun.",
                    "I'll have to grab a bag of beans on the way home.",
                    "Nothing beats a hot mug on a breezy hill walk.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 5] = [
                    "Alright, better head back before my break ends!",
                    "Catch you later—stay caffeinated!",
                    "See you around the corner tomorrow morning.",
                    "Enjoy that cup—have a great rest of your day!",
                    "Gotta run, talk soon!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::MarketBanter => match turn_index {
            0 => {
                const OPEN: [&str; 4] = ["", "Finally ", "Man, ", "Hey, "];
                const CORE: [&str; 10] = [
                    "grabbed groceries before the evening rush hits",
                    "the produce looked way fresher at the market today",
                    "picked up twice as much as what was on my list",
                    "all three checkout lanes were actually moving fast",
                    "scored the last loaf of sourdough from the bakery shelf",
                    "forgot my reusable bags again and had to double-bag",
                    "just grabbing dinner stuff before heading up the hill",
                    "they restocked the local peaches right when I walked in",
                    "never go grocery shopping on an empty stomach",
                    "my arms are already feeling these heavy grocery bags",
                ];
                const TAIL: [&str; 3] = [".", "!", " today."];
                compose(&OPEN, &CORE, &TAIL)
            }
            1 => {
                const CORE: [&str; 8] = [
                    "Smart move, the checkout lines get wild after five.",
                    "Every single time—you walk in for milk and leave loaded.",
                    "Oh nice, I've been meaning to grab peaches all week.",
                    "Good luck hauling all that up the hill!",
                    "At least dinner's sorted for the next couple nights.",
                    "Yeah, their bakery bread disappears by late afternoon.",
                    "Same here, I always forget my tote bags in the hallway.",
                    "Honestly, quick market runs are the best kind.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Definitely counts as my leg workout for the day.",
                    "Grab them early if you swing by—they go quick.",
                    "Just hoping the bottom of this paper bag holds up.",
                    "Planning on making pasta and calling it an early night.",
                    "Beat the crowd by maybe ten minutes.",
                    "Worth the trip just for fresh bread alone.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 5] = [
                    "Sounds like a win to me—take care!",
                    "Thanks for the tip, catch you later!",
                    "Good luck with the climb—see you soon!",
                    "Enjoy dinner, see you around the neighborhood!",
                    "Better get these cold things home—bye!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::CrosswalkRush => {
            const OPEN: [&str; 5] = ["", "Come on, ", "Ugh, ", "Okay, ", "Seriously—"];
            const CORE: [&str; 12] = [
                "light's gotta turn green any second now",
                "gonna miss my bus if this crosswalk stalls",
                "cutting it way too close on this intersection",
                "why is this signal always red when I'm late",
                "brisk pace, I can still make my meeting",
                "finally the walk sign—let's move",
                "ten seconds left on the countdown, hustle up",
                "traffic's backed up half a block already",
                "every single corner caught me on a red today",
                "just need to clear this crossing before the turn",
                "running five minutes behind schedule as usual",
                "alright, power-walk mode all the way down the hill",
            ];
            const TAIL: [&str; 3] = [".", "!", "—let's go."];
            let _ = special_flag;
            compose(&OPEN, &CORE, &TAIL)
        }

        DialogueTopic::DogWalk => match turn_index {
            0 => {
                const CORE: [&str; 10] = [
                    "Easy buddy, we're almost at the park.",
                    "No, leave the pigeons alone—come on, pup.",
                    "Good dog, wait right here for the crosswalk.",
                    "He's got way more energy than I do today.",
                    "Every single tree on this block needs an inspection.",
                    "Slow down, pal, you're pulling my arm off!",
                    "Look at that tail go—someone loves walk time.",
                    "Okay, five more minutes at the plaza then home.",
                    "Hey, stay out of the flowerbed—good pup.",
                    "Best walking buddy in the whole neighborhood.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            1 => {
                const CORE: [&str; 6] = [
                    "Aw, what a sweet pup—looks so excited!",
                    "Haha, clearly running the whole schedule on this walk.",
                    "Mine pulls straight toward the park grass every morning too.",
                    "Looks like somebody's having the best afternoon ever.",
                    "Always brightens up the sidewalk seeing a happy dog.",
                    "Definitely getting your steps in with that pace!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            2 => {
                const CORE: [&str; 4] = [
                    "Rain or shine, he never lets me skip a lap.",
                    "Makes friends with half the block before we hit the park.",
                    "Guaranteed to nap hard the second we get home.",
                    "Honestly keeps me walking way more than I would solo.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 4] = [
                    "Have a fun walk, you two!",
                    "Alright buddy, let's head on—see you around!",
                    "Take care out there!",
                    "Catch you at the park next time!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::SmallTalk => match turn_index {
            0 => {
                const OPEN: [&str; 4] = ["", "Man, ", "Honestly, ", "Hey, "];
                const CORE: [&str; 12] = [
                    "that breeze off the bay actually feels great today",
                    "the bus actually showed up on time for once",
                    "still can't believe how steep this hill feels after lunch",
                    "any good plans once you wrap up work",
                    "this neighborhood feels extra lively this afternoon",
                    "fog stayed right over the water all morning",
                    "finally remembered to bring layers before heading out",
                    "parking on this street gets tighter every single week",
                    "love how the afternoon light hits these bay windows",
                    "feels like half the city is out walking right now",
                    "tried taking the scenic route home for a change",
                    "can't beat a clear afternoon walk down the block",
                ];
                const TAIL: [&str; 3] = [".", "!", "—feels good."];
                compose(&OPEN, &CORE, &TAIL)
            }
            1 => {
                const CORE: [&str; 8] = [
                    "Seriously, best walking weather we've had all month.",
                    "Wait, don't jinx it for the ride home!",
                    "My calves are definitely getting a workout today.",
                    "Probably grabbing takeout and crashing early tonight.",
                    "Right? Way better than being stuck indoors all day.",
                    "Always pack a light jacket—you know how fast it turns.",
                    "Totally, walking beats circling for a curb spot anyway.",
                    "Sounds like the right way to wrap up the week.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Makes living up these hills almost worth the climb.",
                    "True, better enjoy the small victories while they last.",
                    "At least the view down the street makes up for it.",
                    "Honestly, takeout sounds way better than cooking tonight.",
                    "Half the fun of this neighborhood is just walking around.",
                    "Gotta soak up the sunshine before the marine layer rolls in.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 6] = [
                    "Catch you later—have a good one!",
                    "Anyway, gotta run before I'm late!",
                    "Take it easy, see you around the block!",
                    "Good catching up—enjoy the rest of your day!",
                    "See you next time on the hill!",
                    "Alright, off to the next errand—bye!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ID_NONE;
    use std::collections::HashSet;

    fn sample_actor(id: u32, pos: P2) -> DialogueActorInput {
        DialogueActorInput {
            citizen_id: id,
            pos,
            y: 0.0,
            yaw: 0.0,
            speed: 1.2,
            cruise_speed: 1.3,
            personality: Personality::for_citizen(id, 42),
            age_group: AgeGroup::Adult,
            occupation: Occupation::OfficeWorker,
            emotion: EmotionState::default(),
            social_state: SocialState::None,
            social_partner: ID_NONE,
            reaction: NpcReactionKind::None,
            exertion: 0.1,
            startle: 0.0,
            tension: 0.1,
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
            schedule_pressure: 0.3,
            strongest_player_memory: None,
            player_affinity: 0.0,
        }
    }

    #[test]
    fn voice_profiles_are_deterministic_and_highly_diverse() {
        let mut descs = HashSet::new();
        for cid in 0..100u32 {
            let p1 = NpcVoiceProfile::from_id(cid, 1337);
            let p2 = NpcVoiceProfile::from_id(cid, 1337);
            assert_eq!(p1, p2, "voice profile must be bit-for-bit deterministic");
            assert!((0.76..=1.38).contains(&p1.base_pitch_scale));
            assert!((0.84..=1.22).contains(&p1.speaking_rate));
            assert!((0.25..=1.0).contains(&p1.expressiveness));
            assert!(!p1.timbre_descriptor.is_empty());
            descs.insert(p1.timbre_descriptor);
        }
        assert!(
            descs.len() >= 85,
            "expected >= 85 distinct timbre descriptors across 100 citizens, got {}",
            descs.len()
        );
    }

    #[test]
    fn slm_context_json_is_valid_and_contains_grounded_fields() {
        let mut dir = DialogueDirector::new(99);
        let a = sample_actor(7, [0.0, 0.0]);
        let v = NpcVoiceProfile::from_id(7, 99);
        let utt = dir.compose_utterance(
            7,
            Some(8),
            &v,
            &a,
            DialogueTopic::WitnessGossip,
            1,
            "startled",
            "neighbor",
            Some("witnessed_sidewalk_shove"),
            Some("Did you just see that guy shove someone?!"),
            0.0,
            "san_francisco_sidewalk",
            false,
            10.0,
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&utt.slm_context_json).expect("slm_context_json must be valid JSON");
        assert_eq!(parsed["speaker_id"], 7);
        assert_eq!(parsed["listener_id"], 8);
        assert_eq!(parsed["topic"], "witness_gossip");
        assert_eq!(parsed["turn_index"], 1);
        assert_eq!(parsed["recent_memory"], "witnessed_sidewalk_shove");
        assert_eq!(parsed["partner_last_line"], "Did you just see that guy shove someone?!");
        assert_eq!(parsed["fallback_line"], utt.text);
    }

    #[test]
    fn prosodic_emphasis_and_listener_nod_stay_bounded_and_dynamic() {
        let mut peaks = 0;
        let mut vals = Vec::new();
        for i in 0..30 {
            let e = prosodic_emphasis_at(
                "Whoa—did you just see that guy shove someone?!",
                i as f64 * 0.08,
                2.4,
                0.85,
                0.7,
                0.3,
            );
            assert!(e.is_finite() && (0.0..=1.0).contains(&e));
            if e > 0.60 {
                peaks += 1;
            }
            vals.push(e);
        }
        assert!(peaks >= 3, "prosodic stress must produce clear gesture peaks");
        let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_v - min_v > 0.30, "emphasis must modulate across syllables");

        let mut nod_peaks = 0;
        for i in 0..60 {
            let n = listener_nod_at(i as f64 * 0.1, 12, 0.7, 0.4, 0.75);
            assert!(n.is_finite() && (0.0..=1.0).contains(&n));
            if n > 0.40 {
                nod_peaks += 1;
            }
        }
        assert!(nod_peaks >= 2, "friendly listener must emit periodic nod pulses");
        assert_eq!(listener_nod_at(1.0, 12, 0.7, -0.8, 0.75), 0.0, "angry listener does not nod warmly");
    }

    #[test]
    fn fifty_citizens_rain_lines_are_non_repetitive_and_concise() {
        let mut dir = DialogueDirector::new(5050);
        let mut unique = HashSet::new();
        for cid in 0..50u32 {
            let a = sample_actor(cid, [cid as f64 * 0.2, 0.0]);
            let v = NpcVoiceProfile::from_id(cid, 5050);
            let utt = dir.compose_utterance(
                cid,
                None,
                &v,
                &a,
                DialogueTopic::RainWeather,
                0,
                "wet_miserable",
                "self",
                None,
                None,
                0.85,
                "san_francisco_sidewalk",
                false,
                1.0 + cid as f64 * 0.05,
            );
            let wc = utt.text.split_whitespace().count();
            assert!(
                (3..=14).contains(&wc),
                "spoken rain line should be 3..14 words, got {wc}: {:?}",
                utt.text
            );
            unique.insert(utt.text);
        }
        assert!(
            unique.len() >= 40,
            "expected >= 40 unique spoken lines across 50 citizens, got {}",
            unique.len()
        );
    }
}
