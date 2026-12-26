//! Opt-in spoken NPC dialogue director, deterministic per-citizen voice profiles,
//! lookahead pre-buffering, multi-turn conversation tracking, barge-in interruption,
//! and optional SLM context serialization (`--npc-behavior`).
//!
//! Pure deterministic CPU simulation layered alongside `BehaviorEngine` and
//! `SocialEngine` inside `LifeSim`. Completely inert when `LifeSim::enable_behavior`
//! is `false` (zero allocations, zero RNG draws, zero events emitted).

use std::collections::{BTreeMap, HashMap, VecDeque};

mod exchange;
pub use exchange::{ExchangeTopic, ExchangeTurn};
const PRIORITY_EXCHANGE: u8 = 65;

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
/// Minimum retention window for emitted `DialogueEvent`s on `AgentBuffer::npc_dialogue`, seconds.
/// Mirrors `fauna_events` so multi-step `World::advance` and triple-buffered `AsyncSim`
/// consumers tracking `last_utterance_id` never miss an event.
pub const DIALOGUE_EVENT_KEEP_S: f64 = 2.0;
const PAIR_DIALOGUE_COOLDOWN_S: f64 = 35.0;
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

/// Expressive emotion tags aligned 1:1 with neural VoiceDesign profiles in `eo-audio`.
pub const EMOTION_SHOVE_FURIOUS: &str = "shove_furious";
pub const EMOTION_BRAWL_AGGRESSIVE: &str = "brawl_aggressive";
pub const EMOTION_TERRIFIED_ROBBERY: &str = "terrified_robbery";
pub const EMOTION_CARJACK_PANIC: &str = "carjack_panic";
pub const EMOTION_WHISPERED_911: &str = "whispered_911";
pub const EMOTION_RELAXED_CORNER_LAUGH: &str = "relaxed_corner_laugh";

/// Configurable spoken dialogue register controlling street intensity on heated confrontations,
/// shoves, brawls, carjackings, robberies, and road rage.
///
/// - `Everyday` (default): crisp, vivid, natural street speech without heavy profanity.
/// - `RawStreet` (opt-in): authentic gritty street intensity for heated moments (realistic,
///   cinematic, never slurs or hate speech).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DialogueRegister {
    #[default]
    Everyday,
    RawStreet,
}

impl DialogueRegister {
    pub const fn as_str(self) -> &'static str {
        match self {
            DialogueRegister::Everyday => "everyday",
            DialogueRegister::RawStreet => "raw_street",
        }
    }
}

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
    /// Repeated player push/shove escalation ladder (turn 0 bump snap -> turn 1 heated warning -> turn 2 brawl roar).
    ShoveEscalation,
    /// Occupied vehicle carjacking door struggle, curb tumble chase, and passenger bailout screams.
    CarjackingStruggle,
    /// Terrified hands-up vehicle surrender compliance during an occupied carjacking.
    CarjackingComply,
    /// Store robbery cashier lines: trembling register compliance, covert silent-alarm whisper, or rare defiant clerk.
    StoreRobberyCashier,
    /// Store robbery shopper reactions: diving for cover, warning each other, bolting for the door, or hiding covertly.
    StoreRobberyCustomer,
    /// Realistic witness 911 dispatcher calls grounded in active location and crime type (open-street or covert whisper).
    Witness911Call,
    /// 3–4 person casual neighborhood corner hangout banter, stories, laughs, and overlapping backchannel replies.
    CornerHangout,
    /// Relaxed corner smoke/coffee shift break dialogue (offering a light, shift/weather gripes).
    SmokeBreak,
    /// Autonomous NPC-vs-NPC sidewalk friction escalating from glare/shove to fists plus bystander reactions.
    NpcBrawl,
    /// Curbside driver vs jaywalker / double-parked delivery vehicle road-rage spat.
    RoadRage,
    /// Street performer warm patter and plaza audience appreciation (plus rain pack-up).
    StreetBusker,
    /// Respectful, authentic, humane street exchanges between unhoused residents and passersby.
    UnhousedExchange,
    /// Citizens two blocks later gossiping about a carjacking, store robbery, or street brawl they heard about.
    CrimeAftermathGossip,
}

impl DialogueTopic {
    /// Complete list of all dialogue topics (useful for exhaustive verification and tooling).
    pub const ALL: &'static [DialogueTopic] = &[
        DialogueTopic::SmallTalk,
        DialogueTopic::RainWeather,
        DialogueTopic::WitnessGossip,
        DialogueTopic::MemoryRecognition,
        DialogueTopic::FriendlyGreeting,
        DialogueTopic::BumpReaction,
        DialogueTopic::SprintStartle,
        DialogueTopic::HonkStartle,
        DialogueTopic::CarTheftShock,
        DialogueTopic::HostileArgument,
        DialogueTopic::CafeBanter,
        DialogueTopic::MarketBanter,
        DialogueTopic::CrosswalkRush,
        DialogueTopic::DogWalk,
        DialogueTopic::ShoveEscalation,
        DialogueTopic::CarjackingStruggle,
        DialogueTopic::CarjackingComply,
        DialogueTopic::StoreRobberyCashier,
        DialogueTopic::StoreRobberyCustomer,
        DialogueTopic::Witness911Call,
        DialogueTopic::CornerHangout,
        DialogueTopic::SmokeBreak,
        DialogueTopic::NpcBrawl,
        DialogueTopic::RoadRage,
        DialogueTopic::StreetBusker,
        DialogueTopic::UnhousedExchange,
        DialogueTopic::CrimeAftermathGossip,
    ];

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
            DialogueTopic::ShoveEscalation => "shove_escalation",
            DialogueTopic::CarjackingStruggle => "carjacking_struggle",
            DialogueTopic::CarjackingComply => "carjacking_comply",
            DialogueTopic::StoreRobberyCashier => "store_robbery_cashier",
            DialogueTopic::StoreRobberyCustomer => "store_robbery_customer",
            DialogueTopic::Witness911Call => "witness_911_call",
            DialogueTopic::CornerHangout => "corner_hangout",
            DialogueTopic::SmokeBreak => "smoke_break",
            DialogueTopic::NpcBrawl => "npc_brawl",
            DialogueTopic::RoadRage => "road_rage",
            DialogueTopic::StreetBusker => "street_busker",
            DialogueTopic::UnhousedExchange => "unhoused_exchange",
            DialogueTopic::CrimeAftermathGossip => "crime_aftermath_gossip",
        }
    }

    /// True when the topic represents hostility, violent escalation, or an active crisis
    /// where listeners must never exhibit relaxed friendly head-nods.
    pub const fn is_hostile_or_crisis(self) -> bool {
        matches!(
            self,
            DialogueTopic::HostileArgument
                | DialogueTopic::ShoveEscalation
                | DialogueTopic::CarjackingStruggle
                | DialogueTopic::CarjackingComply
                | DialogueTopic::StoreRobberyCashier
                | DialogueTopic::StoreRobberyCustomer
                | DialogueTopic::Witness911Call
                | DialogueTopic::NpcBrawl
                | DialogueTopic::RoadRage
                | DialogueTopic::CarTheftShock
        )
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
    pub pre_authored_by_llm: bool,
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
    /// (`--npc-llm-mind`) True when `text` was already authored directly by a live
    /// cognitive LLM (`WorldMind`), telling `eo-audio` / `eo-app` not to double-rewrite it.
    #[serde(default)]
    pub pre_authored_by_llm: bool,
    /// A turn with a simulation-owned deadline and a resident-specific voice.
    #[serde(default)]
    pub exchange: bool,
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
            pre_authored_by_llm: self.pre_authored_by_llm,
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
    /// Active spoken register (`"everyday"` or `"raw_street"`).
    pub register: &'a str,
    /// Active autonomous street story tag, if driven by `StoryDirector` or 911 witness flow.
    pub active_story: Option<&'a str>,
    /// Active crime stage or crime kind tag, if driven by `CrimeDirector` or aftermath gossip.
    pub crime_stage: Option<&'a str>,
    /// Numeric conflict/crisis escalation tier (`0..=4`), when applicable.
    pub escalation_level: Option<u8>,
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

/// Direct event-driven parameters for `DialogueDirector::emit_story_line` (ready for `stories.rs` wiring).
#[derive(Clone, Debug)]
pub struct StoryDialogueRequest<'a> {
    pub topic: DialogueTopic,
    /// Story kind tag serialized into `SlmDialogueContext::active_story` (e.g. `"corner_hangout"`, `"npc_brawl"`).
    pub story_kind: &'a str,
    pub listener_id: Option<u32>,
    pub partner_pos: [f64; 3],
    pub partner_last_line: Option<&'a str>,
    /// Relationship descriptor (e.g. `"friend"`, `"neighbor"`, `"rival"`, `"bystander"`, `"stranger"`).
    pub relationship: &'a str,
    pub turn_index: u8,
    /// Escalation tier (`0..=4`); values `>= 2` automatically elevate priority and barge in.
    pub escalation_level: u8,
    /// Secondary role flag (e.g. bystander yelling at a brawl, busker performer vs audience, covert note).
    pub is_bystander: bool,
    /// Optional explicit neural TTS emotion tag override (when `None`, derived from topic/escalation/actor).
    pub emotion_override: Option<&'static str>,
    /// Force barge-in cutoff of any in-flight line on this speaker.
    pub interrupt: bool,
    /// World-space listener/camera position for hearing-range culling (`[f64::NAN; 3]` bypasses culling).
    pub listener_pos: [f64; 3],
    pub rain_intensity: f32,
    pub recent_memory: Option<&'static str>,
    /// Optional crime/event label when narrating `CrimeAftermathGossip`.
    pub crime_stage: Option<&'a str>,
}

impl Default for StoryDialogueRequest<'_> {
    fn default() -> Self {
        Self {
            topic: DialogueTopic::CornerHangout,
            story_kind: "corner_hangout",
            listener_id: None,
            partner_pos: [f64::NAN; 3],
            partner_last_line: None,
            relationship: "friend",
            turn_index: 0,
            escalation_level: 0,
            is_bystander: false,
            emotion_override: None,
            interrupt: false,
            listener_pos: [f64::NAN; 3],
            rain_intensity: 0.0,
            recent_memory: None,
            crime_stage: None,
        }
    }
}

/// Direct event-driven parameters for `DialogueDirector::emit_crime_line` (ready for `crime.rs` wiring).
#[derive(Clone, Debug)]
pub struct CrimeDialogueRequest<'a> {
    pub topic: DialogueTopic,
    /// Fine-grained crime stage serialized into `SlmDialogueContext::crime_stage`
    /// (e.g. `"shove_recoil"`, `"push_back"`, `"melee_brawl"`, `"carjack_pull_out"`, `"robbery_hands_up"`).
    pub crime_stage: &'a str,
    /// Conflict/crisis escalation tier (`0` initial bump/threat, `1` heated push-back/struggle, `2+` full brawl/emergency).
    pub escalation_level: u8,
    pub listener_id: Option<u32>,
    /// World-space position of the threat, player, or vehicle door.
    pub event_pos: [f64; 3],
    /// World-space listener/camera position for hearing-range culling (`[f64::NAN; 3]` bypasses culling).
    pub listener_pos: [f64; 3],
    /// Secondary role selector (passenger bailout in carjacking, defiant clerk / covert aisle shopper in robbery).
    pub is_secondary_role: bool,
    /// True when the threat involves a visible weapon or armed intimidation.
    pub is_armed_threat: bool,
    /// Optional explicit neural TTS emotion tag override.
    pub emotion_override: Option<&'static str>,
    pub rain_intensity: f32,
    pub recent_memory: Option<&'static str>,
}

impl Default for CrimeDialogueRequest<'_> {
    fn default() -> Self {
        Self {
            topic: DialogueTopic::ShoveEscalation,
            crime_stage: "shove_recoil",
            escalation_level: 0,
            listener_id: None,
            event_pos: [f64::NAN; 3],
            listener_pos: [f64::NAN; 3],
            is_secondary_role: false,
            is_armed_threat: false,
            emotion_override: None,
            rain_intensity: 0.0,
            recent_memory: None,
        }
    }
}

/// Direct event-driven parameters for `DialogueDirector::emit_911_call` (witness police dispatch report).
#[derive(Clone, Debug)]
pub struct Witness911Request<'a> {
    /// Crime type tag (e.g. `"store_robbery"`, `"carjacking"`, `"street_brawl"`, `"armed_standoff"`, `"petty_theft"`).
    pub crime_kind: &'a str,
    /// Human-readable street/venue location woven into the spoken dispatch report (e.g. `"Bay Market"`, `"Market Street"`).
    pub location_label: &'a str,
    /// World-space incident coordinates.
    pub incident_pos: [f64; 3],
    /// World-space listener/camera position for hearing-range culling (`[f64::NAN; 3]` bypasses culling).
    pub listener_pos: [f64; 3],
    /// When `true`, emits hushed stealth delivery (`"whispered_911"`, e.g. hiding inside Bay Market).
    pub covert_whisper: bool,
    /// `0` for initial urgent report, `1+` for dispatcher follow-up details.
    pub turn_index: u8,
    /// Incident severity (`0.0..=1.0`).
    pub severity: f32,
    pub rain_intensity: f32,
}

impl Default for Witness911Request<'_> {
    fn default() -> Self {
        Self {
            crime_kind: "street_brawl",
            location_label: "the corner",
            incident_pos: [f64::NAN; 3],
            listener_pos: [f64::NAN; 3],
            covert_whisper: false,
            turn_index: 0,
            severity: 0.85,
            rain_intensity: 0.0,
        }
    }
}

/// Aggregate diagnostics reported by `LifeSim::dialogue_stats()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DialogueStats {
    pub utterances_emitted: u64,
    pub prebuffers_emitted: u64,
    pub barge_in_interrupts: u64,
    pub multi_turn_exchanges: u64,
    pub witness_gossip_lines: u64,
    pub story_lines_emitted: u64,
    pub crime_lines_emitted: u64,
    pub calls_911_emitted: u64,
    pub exchange_requests: u64,
    pub exchange_late_results: u64,
    pub exchange_turns: u64,
    pub exchange_model_turns: u64,
    pub exchange_interruptions: u64,
    pub exchange_max_wait_ms: u64,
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
    /// Reference elevation for standing head offsets. Lowered for a seated
    /// actor, or NaN when outdoor elevation has yet to be resolved.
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

pub(crate) fn eye_height(age: AgeGroup) -> f64 {
    if age == AgeGroup::Child { 1.24 } else { 1.62 }
}

impl DialogueActorInput {
    #[inline]
    pub(crate) fn mouth_pos(&self) -> [f64; 3] {
        let base_y = if self.y.is_finite() { self.y } else { 0.0 };
        let h = if self.age_group == AgeGroup::Child { 1.18 } else { 1.56 };
        [self.pos[0], base_y + h, self.pos[1]]
    }

    #[inline]
    fn eye_pos(&self) -> [f64; 3] {
        let base_y = if self.y.is_finite() { self.y } else { 0.0 };
        let h = eye_height(self.age_group);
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
    register: DialogueRegister,
    next_utterance_id: u64,
    recent_events: VecDeque<DialogueEvent>,
    recent_texts: VecDeque<(String, f64)>,
    citizen_recent_texts: HashMap<u32, VecDeque<String>>,
    active_speech: HashMap<u32, ActiveSpeech>,
    conversations: HashMap<(u32, u32), ConversationThread>,
    exchanges: BTreeMap<(u32, u32), exchange::Exchange>,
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
const CD_CALL_911: u8 = 8;

impl DialogueDirector {
    pub fn new(seed: u32) -> Self {
        Self {
            seed,
            register: DialogueRegister::Everyday,
            next_utterance_id: 1,
            recent_events: VecDeque::new(),
            recent_texts: VecDeque::new(),
            citizen_recent_texts: HashMap::new(),
            active_speech: HashMap::new(),
            conversations: HashMap::new(),
            exchanges: BTreeMap::new(),
            cooldowns: HashMap::new(),
            pair_dialogue_cooldown: HashMap::new(),
            prev_rain_intensity: 0.0,
            last_time: 0.0,
            last_eye_pos: HashMap::new(),
            last_listener_traits: HashMap::new(),
            stats: DialogueStats::default(),
        }
    }

    /// Configure the active spoken street register (`DialogueRegister::Everyday` default vs
    /// `DialogueRegister::RawStreet` opt-in).
    pub fn set_register(&mut self, register: DialogueRegister) {
        self.register = register;
    }

    /// Currently active spoken street dialogue register.
    pub fn register(&self) -> DialogueRegister {
        self.register
    }

    /// Recent dialogue events retained through playback and for at least `DIALOGUE_EVENT_KEEP_S` seconds,
    /// ordered by strictly increasing `utterance_id`.
    pub fn recent_events(&self) -> impl Iterator<Item = &DialogueEvent> {
        self.recent_events.iter()
    }

    /// The next ID marks the beginning of this step's delivered lines.
    pub(crate) fn transcript_cursor(&self) -> u64 {
        self.next_utterance_id
    }

    pub(crate) fn social_lines_since(&self, cursor: u64) -> Vec<(u32, u32, f64)> {
        self.recent_events.iter().filter(|e| {
            e.utterance_id >= cursor && e.exchange && e.topic == DialogueTopic::SmallTalk
                && !e.lookahead_prebuffer && !e.text.is_empty()
        }).filter_map(|e| Some((e.speaker_id, e.listener_id?, e.started_at_s))).collect()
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

        // Hold eye contact while a reply is pending. Only a delivered, non-hostile
        // line can elicit a nod. If voices overlap, attend to the newest line.
        let incoming = self.active_speech.iter()
            .filter(|(_, sp)| sp.listener_id == Some(citizen_id) && time >= sp.started_at_s && time < sp.ends_at_s)
            .max_by_key(|(_, sp)| sp.utterance_id);
        let mut active_partner_id = incoming.map(|(&speaker_id, _)| speaker_id);

        if active_partner_id.is_none() {
            for thread in self.conversations.values() {
                if time < thread.expires_at_s {
                    if thread.pair.0 == citizen_id {
                        active_partner_id = Some(thread.pair.1);
                        break;
                    } else if thread.pair.1 == citizen_id {
                        active_partner_id = Some(thread.pair.0);
                        break;
                    }
                }
            }
        }

        if active_partner_id.is_none() {
            active_partner_id = self.exchange_partner(citizen_id);
        }
        if let Some(pid) = active_partner_id {
            let partner_pos = self
                .last_eye_pos
                .get(&pid)
                .copied()
                .map(sanitize_pos3)
                .unwrap_or([f64::NAN; 3]);
            let nod = incoming
                .filter(|(_, sp)| !sp.topic.is_hostile_or_crisis() && sp.anger <= 0.55)
                .map_or(0.0, |(_, sp)| {
                    let (soc, val) = self.last_listener_traits.get(&citizen_id).copied().unwrap_or((0.5, 0.1));
                    let emphasis = prosodic_emphasis_at(
                        &sp.text,
                        time - sp.started_at_s,
                        (sp.ends_at_s - sp.started_at_s).max(0.25) as f32,
                        sp.expressiveness,
                        sp.arousal,
                        sp.anger,
                    );
                    listener_nod_at(time, citizen_id, emphasis, val, soc)
                });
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

        self.interrupt_exchange(cid, time);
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

        // Eye positions belong to the current bubble, not the resident's memory.
        self.last_eye_pos.clear();
        self.last_listener_traits.clear();
        for a in &sorted {
            self.last_eye_pos.insert(a.citizen_id, a.eye_pos());
            self.last_listener_traits
                .insert(a.citizen_id, (a.personality.sociability, a.emotion.valence));
        }

        self.step_exchanges(&actor_map, listener_pos, time);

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

                if !self.advance_conversation(&mut thread, listener_id, spoken_text, dur, time) {
                    continue;
                }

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

    /// Predict just the next friendly wave response. No cooldown, gesture,
    /// memory or repetition state is committed. Actual waves select anew.
    pub(crate) fn preview_player_greeting(&mut self, actor: &DialogueActorInput, time: f64) {
        let cid = actor.citizen_id;
        if !time.is_finite() || actor.player_affinity <= HOSTILE_AFFINITY_THRESHOLD
            || self.on_cooldown(cid, CD_GREET, time) || self.is_citizen_speaking(cid, time)
            || self.is_in_conversation(cid)
            || self.recent_events.iter().any(|e| e.speaker_id == cid
                && e.topic == DialogueTopic::FriendlyGreeting && e.listener_id.is_none()
                && e.lookahead_prebuffer && e.started_at_s >= time)
        {
            return;
        }
        let voice = NpcVoiceProfile::for_citizen(
            cid, self.seed, actor.age_group, actor.occupation, actor.personality,
        );
        let topic = DialogueTopic::FriendlyGreeting;
        let text = self.select_unrepeated(cid, |attempt| {
            generate_colloquial_line(
                self.seed, self.register, cid, voice.age_band, topic, 0, actor,
                None, None, None, 0., false, attempt,
            )
        });
        let utt = DialogueUtterance {
            est_duration_s: estimate_speech_duration_s(&text, voice.speaking_rate, actor.emotion.arousal),
            text,
            topic,
            turn_index: 0,
            emotion_tag: "warm",
            slm_context_json: String::new(),
            pre_authored_by_llm: false,
        };
        self.emit_event(
            actor, None, actor.eye_pos(), voice, utt, PRIORITY_AMBIENT_PREBUFFER,
            true, false, time + DIALOGUE_LOOKAHEAD_MAX_S, time,
        );
    }

    pub(crate) fn can_acknowledge_wave(&self, cid: u32, time: f64) -> bool {
        !self.on_cooldown(cid, CD_GREET, time) && !self.is_citizen_speaking(cid, time)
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

    /// Emit a direct event-driven street-story line (corner hangout, smoke break, autonomous NPC brawl,
    /// road rage, street busker, unhoused exchange, or crime aftermath gossip).
    ///
    /// Returns `None` if outside hearing range or if the speaker is already mid-utterance and
    /// `req.interrupt` is `false` (and `req.escalation_level < 2`).
    pub fn emit_story_line(
        &mut self,
        actor: &DialogueActorInput,
        req: &StoryDialogueRequest<'_>,
        time: f64,
    ) -> Option<DialogueEvent> {
        self.last_time = self.last_time.max(time);
        self.prune_expired(time);

        let high_volume = req.topic.is_hostile_or_crisis() || req.escalation_level >= 2;
        let max_hear = if high_volume {
            DIALOGUE_PREBUFFER_RADIUS_M
        } else {
            DIALOGUE_HEAR_RADIUS_M
        };
        if req.listener_pos[0].is_finite() && req.listener_pos[2].is_finite() {
            let d = geom::hypot(
                actor.pos[0] - req.listener_pos[0],
                actor.pos[1] - req.listener_pos[2],
            );
            if d > max_hear {
                return None;
            }
        }

        let cid = actor.citizen_id;
        let was_speaking = self.is_citizen_speaking(cid, time);
        let should_interrupt = req.interrupt || req.escalation_level >= 2;
        if was_speaking && !should_interrupt {
            return None;
        }

        let had_thread = self.is_in_conversation(cid);
        self.interrupt_exchange(cid, time);
        let interrupt_speaker = if should_interrupt {
            self.active_speech.remove(&cid);
            if had_thread {
                self.conversations.retain(|&(a, b), _| a != cid && b != cid);
            }
            was_speaking || had_thread
        } else {
            false
        };
        if interrupt_speaker {
            self.stats.barge_in_interrupts += 1;
        }

        self.last_eye_pos.insert(cid, actor.eye_pos());
        self.last_listener_traits
            .insert(cid, (actor.personality.sociability, actor.emotion.valence));

        let voice = NpcVoiceProfile::for_citizen(
            cid,
            self.seed,
            actor.age_group,
            actor.occupation,
            actor.personality,
        );
        let emotion_tag = req.emotion_override.unwrap_or_else(|| {
            emotion_tag_for_story(
                actor,
                req.topic,
                req.turn_index,
                req.escalation_level,
                req.is_bystander,
                req.rain_intensity,
            )
        });
        let street_ctx = street_context_for_topic(actor, req.topic, req.is_bystander);
        let utt = self.compose_utterance_detailed(
            cid,
            req.listener_id,
            &voice,
            actor,
            req.topic,
            req.turn_index,
            emotion_tag,
            req.relationship,
            req.recent_memory,
            req.partner_last_line,
            req.rain_intensity,
            street_ctx,
            req.is_bystander,
            Some(req.story_kind),
            req.crime_stage,
            Some(req.escalation_level),
            None,
            time,
        );

        let priority = match req.topic {
            DialogueTopic::NpcBrawl if req.escalation_level >= 2 => PRIORITY_BARGE_IN,
            DialogueTopic::NpcBrawl | DialogueTopic::RoadRage => PRIORITY_ARGUMENT,
            DialogueTopic::CrimeAftermathGossip | DialogueTopic::WitnessGossip => PRIORITY_GOSSIP,
            DialogueTopic::StreetBusker | DialogueTopic::UnhousedExchange => PRIORITY_GREETING,
            _ => PRIORITY_AMBIENT_CHAT,
        };
        if req.topic == DialogueTopic::CrimeAftermathGossip || req.topic == DialogueTopic::WitnessGossip {
            self.stats.witness_gossip_lines += 1;
        }
        self.stats.story_lines_emitted += 1;

        let ev = self.emit_event(
            actor,
            req.listener_id,
            req.partner_pos,
            voice,
            utt,
            priority,
            false,
            interrupt_speaker,
            time,
            time,
        );
        Some(ev)
    }

    /// Emit a direct event-driven player-crime or confrontation line (shove escalation turns 0->2,
    /// occupied carjacking struggle/compliance/passenger bail, or store robbery cashier/customer).
    ///
    /// Live crisis events cleanly barge in over any in-flight chatter with `interrupt_speaker = true`.
    pub fn emit_crime_line(
        &mut self,
        actor: &DialogueActorInput,
        req: &CrimeDialogueRequest<'_>,
        time: f64,
    ) -> Option<DialogueEvent> {
        self.last_time = self.last_time.max(time);
        self.prune_expired(time);

        let max_hear = if req.topic == DialogueTopic::CrimeAftermathGossip {
            DIALOGUE_HEAR_RADIUS_M
        } else {
            DIALOGUE_PREBUFFER_RADIUS_M
        };
        if req.listener_pos[0].is_finite() && req.listener_pos[2].is_finite() {
            let d = geom::hypot(
                actor.pos[0] - req.listener_pos[0],
                actor.pos[1] - req.listener_pos[2],
            );
            if d > max_hear {
                return None;
            }
        }

        let cid = actor.citizen_id;
        let is_live_crisis = req.topic != DialogueTopic::CrimeAftermathGossip;
        let was_speaking = self.is_citizen_speaking(cid, time)
            || matches!(
                actor.social_state,
                SocialState::ChatTalk | SocialState::ArgueTalk | SocialState::Greeting
            );
        let had_thread = self.is_in_conversation(cid);
        self.interrupt_exchange(cid, time);

        let interrupt_speaker = if is_live_crisis {
            self.active_speech.remove(&cid);
            if had_thread {
                self.conversations.retain(|&(a, b), _| a != cid && b != cid);
            }
            was_speaking || had_thread
        } else if was_speaking {
            return None;
        } else {
            false
        };
        if interrupt_speaker {
            self.stats.barge_in_interrupts += 1;
        }

        self.last_eye_pos.insert(cid, actor.eye_pos());
        self.last_listener_traits
            .insert(cid, (actor.personality.sociability, actor.emotion.valence));

        let voice = NpcVoiceProfile::for_citizen(
            cid,
            self.seed,
            actor.age_group,
            actor.occupation,
            actor.personality,
        );
        let turn_index = req.escalation_level;
        let emotion_tag = req.emotion_override.unwrap_or_else(|| {
            emotion_tag_for_crime(
                actor,
                req.topic,
                req.escalation_level,
                req.is_secondary_role,
                req.is_armed_threat,
            )
        });
        let street_ctx = street_context_for_topic(actor, req.topic, req.is_secondary_role);
        let rel = if req.topic == DialogueTopic::CrimeAftermathGossip {
            "neighbor"
        } else if req.is_armed_threat {
            "armed_assailant"
        } else {
            relationship_to_player_label(actor.player_affinity, actor.strongest_player_memory)
        };
        let utt = self.compose_utterance_detailed(
            cid,
            req.listener_id,
            &voice,
            actor,
            req.topic,
            turn_index,
            emotion_tag,
            rel,
            req.recent_memory,
            None,
            req.rain_intensity,
            street_ctx,
            req.is_secondary_role || req.is_armed_threat,
            None,
            Some(req.crime_stage),
            Some(req.escalation_level),
            None,
            time,
        );

        let priority = match req.topic {
            DialogueTopic::StoreRobberyCashier
            | DialogueTopic::StoreRobberyCustomer
            | DialogueTopic::CarjackingStruggle
            | DialogueTopic::CarjackingComply
            | DialogueTopic::CarTheftShock => PRIORITY_EMERGENCY,
            DialogueTopic::ShoveEscalation => {
                if req.escalation_level >= 2 {
                    PRIORITY_EMERGENCY
                } else {
                    PRIORITY_BARGE_IN
                }
            }
            DialogueTopic::CrimeAftermathGossip => PRIORITY_GOSSIP,
            _ => PRIORITY_BARGE_IN,
        };
        if req.topic == DialogueTopic::CrimeAftermathGossip {
            self.stats.witness_gossip_lines += 1;
        }
        self.stats.crime_lines_emitted += 1;

        let partner_pos = if req.event_pos.iter().all(|v| v.is_finite()) {
            [req.event_pos[0], req.event_pos[1] + 1.55, req.event_pos[2]]
        } else {
            [f64::NAN; 3]
        };

        let ev = self.emit_event(
            actor,
            req.listener_id,
            partner_pos,
            voice,
            utt,
            priority,
            false,
            interrupt_speaker,
            time,
            time,
        );
        Some(ev)
    }

    /// Emit a high-priority witness 911 dispatcher phone call grounded in the active location
    /// and crime type (`PRIORITY_EMERGENCY`, clean barge-in, `"whispered_911"` when covert).
    pub fn emit_911_call(
        &mut self,
        actor: &DialogueActorInput,
        req: &Witness911Request<'_>,
        time: f64,
    ) -> Option<DialogueEvent> {
        self.last_time = self.last_time.max(time);
        self.prune_expired(time);

        if req.listener_pos[0].is_finite() && req.listener_pos[2].is_finite() {
            let d = geom::hypot(
                actor.pos[0] - req.listener_pos[0],
                actor.pos[1] - req.listener_pos[2],
            );
            if d > DIALOGUE_PREBUFFER_RADIUS_M {
                return None;
            }
        }

        let cid = actor.citizen_id;
        if req.turn_index == 0 && self.on_cooldown(cid, CD_CALL_911, time) {
            return None;
        }

        let was_speaking = self.is_citizen_speaking(cid, time)
            || matches!(
                actor.social_state,
                SocialState::ChatTalk | SocialState::ArgueTalk | SocialState::Greeting
            );
        let had_thread = self.is_in_conversation(cid);
        self.interrupt_exchange(cid, time);
        self.active_speech.remove(&cid);
        if had_thread {
            self.conversations.retain(|&(a, b), _| a != cid && b != cid);
        }
        let interrupt_speaker = was_speaking || had_thread;
        if interrupt_speaker {
            self.stats.barge_in_interrupts += 1;
        }

        self.last_eye_pos.insert(cid, actor.eye_pos());
        self.last_listener_traits
            .insert(cid, (actor.personality.sociability, actor.emotion.valence));

        let voice = NpcVoiceProfile::for_citizen(
            cid,
            self.seed,
            actor.age_group,
            actor.occupation,
            actor.personality,
        );
        let emotion_tag = if req.covert_whisper {
            EMOTION_WHISPERED_911
        } else {
            "panicked"
        };
        let street_ctx = if req.covert_whisper {
            "covert_store_hiding_911"
        } else {
            "street_emergency_911"
        };
        let esc_level = if req.severity >= 0.85 {
            3
        } else if req.severity >= 0.55 {
            2
        } else {
            1
        };
        let loc = if req.location_label.trim().is_empty() {
            "the corner"
        } else {
            req.location_label.trim()
        };
        let utt = self.compose_utterance_detailed(
            cid,
            None,
            &voice,
            actor,
            DialogueTopic::Witness911Call,
            req.turn_index,
            emotion_tag,
            "dispatcher_911",
            None,
            None,
            req.rain_intensity,
            street_ctx,
            req.covert_whisper,
            Some("witness_911_call"),
            Some(req.crime_kind),
            Some(esc_level),
            Some(loc),
            time,
        );

        self.stats.calls_911_emitted += 1;
        self.cooldowns.insert((cid, CD_CALL_911), time + 6.0);

        let partner_pos = if req.incident_pos.iter().all(|v| v.is_finite()) {
            [req.incident_pos[0], req.incident_pos[1] + 1.55, req.incident_pos[2]]
        } else {
            [f64::NAN; 3]
        };

        let ev = self.emit_event(
            actor,
            None,
            partner_pos,
            voice,
            utt,
            PRIORITY_EMERGENCY,
            false,
            interrupt_speaker,
            time,
            time,
        );
        Some(ev)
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
        self.compose_utterance_detailed(
            speaker_id,
            listener_id,
            voice,
            actor,
            topic,
            turn_index,
            emotion_tag,
            relationship,
            recent_memory,
            partner_last_line,
            rain_intensity,
            street_context,
            special_flag,
            None,
            None,
            None,
            None,
            time,
        )
    }

    /// Pure selection shared with a speech preview. Only a delivered line
    /// should update the repetition history.
    fn select_unrepeated(&self, speaker_id: u32, candidate: impl Fn(u32) -> String) -> String {
        let mut chosen = String::new();
        for attempt in 0..40u32 {
            let candidate = candidate(attempt);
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

        chosen
    }

    #[allow(clippy::too_many_arguments)]
    fn compose_utterance_detailed(
        &mut self,
        speaker_id: u32,
        listener_id: Option<u32>,
        voice: &NpcVoiceProfile,
        actor: &DialogueActorInput,
        topic: DialogueTopic,
        turn_index: u8,
        emotion_tag: &'static str,
        relationship: &str,
        recent_memory: Option<&'static str>,
        partner_last_line: Option<&str>,
        rain_intensity: f32,
        street_context: &'static str,
        special_flag: bool,
        active_story: Option<&str>,
        crime_stage: Option<&str>,
        escalation_level: Option<u8>,
        location_label: Option<&str>,
        time: f64,
    ) -> DialogueUtterance {
        let chosen = self.select_unrepeated(speaker_id, |attempt| {
            generate_colloquial_line(
                self.seed,
                self.register,
                speaker_id,
                voice.age_band,
                topic,
                turn_index,
                actor,
                recent_memory,
                crime_stage,
                location_label,
                rain_intensity,
                special_flag,
                attempt,
            )
        });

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
            register: self.register.as_str(),
            active_story,
            crime_stage,
            escalation_level,
        };
        let slm_context_json = build_slm_context_json(&slm_ctx);

        DialogueUtterance {
            text: chosen,
            topic,
            turn_index,
            emotion_tag,
            est_duration_s,
            slm_context_json,
            pre_authored_by_llm: false,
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
        if self.exchange_partner(pair.0).is_some() || self.exchange_partner(pair.1).is_some() {
            return;
        }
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
            pre_authored_by_llm: utt.pre_authored_by_llm,
            exchange: priority == PRIORITY_EXCHANGE,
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
        self.retain_deliveries(now);
        ev
    }

    /// Both authored and planned openings advance the same conversation.
    fn advance_conversation(
        &mut self,
        thread: &mut ConversationThread,
        listener_id: u32,
        spoken_text: String,
        dur: f64,
        time: f64,
    ) -> bool {
        let pair = thread.pair;
        thread.prebuffered = None;
        thread.last_line = Some(spoken_text);
        if thread.turn_index == 1 {
            self.stats.multi_turn_exchanges += 1;
        }

        // Advance to next speaker turn (or retire conversation cleanly).
        if thread.turn_index >= thread.max_turns || thread.topic == DialogueTopic::FriendlyGreeting
        {
            self.pair_dialogue_cooldown
                .insert(pair, time + PAIR_DIALOGUE_COOLDOWN_S);
            return false;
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
        true
    }

    /// A lookahead buffer is a proposed line. Only its scheduled speaker may
    /// replace it, before the first live turn of a friendly conversation.
    pub(crate) fn pair_available(&self, a: u32, b: u32, now: f64) -> bool {
        let pair = canonical_pair(a, b);
        if self.exchange_partner(a).is_some() || self.exchange_partner(b).is_some() {
            return false;
        }
        self.pair_dialogue_cooldown
            .get(&pair)
            .is_none_or(|&until| now >= until)
            && self.conversations.get(&pair).is_none_or(|thread| {
                thread.next_speaker == a
                    && thread.turn_index == 0
                    && thread.last_line.is_none()
                    && matches!(
                        thread.topic,
                        DialogueTopic::SmallTalk
                            | DialogueTopic::FriendlyGreeting
                            | DialogueTopic::RainWeather
                            | DialogueTopic::CafeBanter
                            | DialogueTopic::MarketBanter
                            | DialogueTopic::DogWalk
                    )
            })
    }

    pub(crate) fn say_planned(
        &mut self,
        speaker: &DialogueActorInput,
        listener: (u32, [f64; 3]),
        voice: NpcVoiceProfile,
        line: String,
        emotion_tag: &'static str,
        time: f64,
    ) {
        let pair = canonical_pair(speaker.citizen_id, listener.0);
        let pending = self.conversations.remove(&pair);
        let utterance = DialogueUtterance {
            est_duration_s: estimate_speech_duration_s(
                &line,
                voice.speaking_rate,
                speaker.emotion.arousal,
            ),
            text: line,
            topic: pending
                .as_ref()
                .map_or(DialogueTopic::SmallTalk, |t| t.topic),
            turn_index: 0,
            emotion_tag,
            slm_context_json: String::new(),
            pre_authored_by_llm: true,
        };
        let event = self.emit_event(
            speaker,
            Some(listener.0),
            listener.1,
            voice,
            utterance,
            PRIORITY_AMBIENT_CHAT,
            false,
            false,
            time,
            time,
        );
        if let Some(mut thread) = pending {
            if self.advance_conversation(
                &mut thread,
                listener.0,
                event.text,
                event.est_duration_s.into(),
                time,
            ) {
                self.conversations.insert(pair, thread);
            }
        } else {
            self.pair_dialogue_cooldown
                .insert(pair, time + PAIR_DIALOGUE_COOLDOWN_S);
        }
    }

    fn retain_deliveries(&mut self, now: f64) {
        let active = &self.active_speech;
        self.recent_events.retain(|event| {
            let age = now - event.started_at_s;
            age <= DIALOGUE_EVENT_KEEP_S
                || (age < f64::from(event.est_duration_s)
                    && active.get(&event.speaker_id)
                        .is_some_and(|speech| speech.utterance_id == event.utterance_id))
        });
    }

    pub(crate) fn prune_expired(&mut self, now: f64) {
        self.active_speech.retain(|_, sp| now < sp.ends_at_s + 0.10);
        self.retain_deliveries(now);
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
        self.exchange_partner(cid).is_some()
            || self.conversations.keys().any(|&(a, b)| a == cid || b == cid)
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
    raw.clamp(0.65, 5.40)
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
            if actor.emotion.anger > 0.70 { "annoyed" } else { EMOTION_CARJACK_PANIC }
        }
        DialogueTopic::CrosswalkRush => "rushed",
        DialogueTopic::RainWeather => {
            if !actor.has_umbrella && rain_intensity >= 0.25 { "wet_miserable" } else { "calm" }
        }
        DialogueTopic::WitnessGossip | DialogueTopic::CrimeAftermathGossip => {
            if actor.emotion.stress > 0.50 { "startled" } else { "annoyed" }
        }
        DialogueTopic::FriendlyGreeting | DialogueTopic::DogWalk | DialogueTopic::UnhousedExchange => "warm",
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
        DialogueTopic::ShoveEscalation => {
            if actor.age_group == AgeGroup::Child
                || (actor.emotion.stress > 0.65 && actor.personality.volatility < 0.35)
            {
                "panicked"
            } else if actor.emotion.anger > 0.65 {
                EMOTION_BRAWL_AGGRESSIVE
            } else {
                EMOTION_SHOVE_FURIOUS
            }
        }
        DialogueTopic::CarjackingStruggle | DialogueTopic::CarjackingComply => EMOTION_CARJACK_PANIC,
        DialogueTopic::StoreRobberyCashier | DialogueTopic::StoreRobberyCustomer => {
            EMOTION_TERRIFIED_ROBBERY
        }
        DialogueTopic::Witness911Call => {
            if actor.in_venue { EMOTION_WHISPERED_911 } else { "panicked" }
        }
        DialogueTopic::CornerHangout => {
            if actor.emotion.valence >= 0.10 || actor.personality.sociability >= 0.45 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "warm"
            }
        }
        DialogueTopic::SmokeBreak => {
            if actor.emotion.valence > 0.35 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "calm"
            }
        }
        DialogueTopic::NpcBrawl => {
            if actor.emotion.anger > 0.55 {
                EMOTION_BRAWL_AGGRESSIVE
            } else {
                EMOTION_SHOVE_FURIOUS
            }
        }
        DialogueTopic::RoadRage => {
            if actor.emotion.anger > 0.50 || actor.personality.volatility > 0.55 {
                EMOTION_SHOVE_FURIOUS
            } else {
                "annoyed"
            }
        }
        DialogueTopic::StreetBusker => {
            if rain_intensity >= 0.25 && actor.outdoors && !actor.has_umbrella {
                "wet_miserable"
            } else if actor.emotion.valence > 0.25 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "warm"
            }
        }
    }
}

fn emotion_tag_for_story(
    actor: &DialogueActorInput,
    topic: DialogueTopic,
    turn_index: u8,
    escalation_level: u8,
    is_bystander: bool,
    rain_intensity: f32,
) -> &'static str {
    match topic {
        DialogueTopic::NpcBrawl => {
            if is_bystander || turn_index >= 3 {
                if actor.emotion.stress > 0.55 { "panicked" } else { "startled" }
            } else if escalation_level >= 2 || turn_index >= 2 {
                EMOTION_BRAWL_AGGRESSIVE
            } else if escalation_level == 1 || turn_index == 1 {
                EMOTION_SHOVE_FURIOUS
            } else {
                "annoyed"
            }
        }
        DialogueTopic::RoadRage => {
            if escalation_level >= 1 || turn_index <= 1 {
                EMOTION_SHOVE_FURIOUS
            } else {
                "annoyed"
            }
        }
        DialogueTopic::CornerHangout => {
            if turn_index >= 1 || actor.emotion.valence >= 0.0 || actor.personality.sociability >= 0.40 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "warm"
            }
        }
        DialogueTopic::SmokeBreak => {
            if turn_index == 1 || actor.emotion.valence > 0.30 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "calm"
            }
        }
        DialogueTopic::StreetBusker => {
            if rain_intensity >= 0.25 && actor.outdoors {
                "wet_miserable"
            } else if !is_bystander && turn_index >= 1 {
                EMOTION_RELAXED_CORNER_LAUGH
            } else {
                "warm"
            }
        }
        DialogueTopic::UnhousedExchange => {
            if actor.schedule_pressure > 0.70 { "rushed" } else { "warm" }
        }
        DialogueTopic::CrimeAftermathGossip => {
            if actor.emotion.stress > 0.45 { "startled" } else { "annoyed" }
        }
        _ => emotion_tag_for(actor, topic, rain_intensity),
    }
}

fn emotion_tag_for_crime(
    actor: &DialogueActorInput,
    topic: DialogueTopic,
    escalation_level: u8,
    is_secondary_role: bool,
    is_armed_threat: bool,
) -> &'static str {
    match topic {
        DialogueTopic::ShoveEscalation => {
            if actor.age_group == AgeGroup::Child
                || (escalation_level >= 1
                    && actor.emotion.stress > 0.65
                    && actor.personality.volatility < 0.35)
            {
                "panicked"
            } else if escalation_level >= 2 {
                EMOTION_BRAWL_AGGRESSIVE
            } else if escalation_level == 1 {
                EMOTION_SHOVE_FURIOUS
            } else if actor.personality.volatility > 0.55 || actor.emotion.anger > 0.45 {
                EMOTION_SHOVE_FURIOUS
            } else {
                "startled"
            }
        }
        DialogueTopic::CarjackingStruggle => {
            if is_secondary_role || escalation_level == 0 {
                EMOTION_CARJACK_PANIC
            } else if actor.emotion.anger > 0.55 || actor.personality.volatility > 0.55 {
                EMOTION_SHOVE_FURIOUS
            } else {
                EMOTION_CARJACK_PANIC
            }
        }
        DialogueTopic::CarjackingComply => {
            if is_armed_threat {
                EMOTION_TERRIFIED_ROBBERY
            } else {
                EMOTION_CARJACK_PANIC
            }
        }
        DialogueTopic::StoreRobberyCashier => {
            if is_secondary_role || escalation_level >= 2 {
                EMOTION_SHOVE_FURIOUS
            } else if escalation_level == 1 {
                EMOTION_WHISPERED_911
            } else {
                EMOTION_TERRIFIED_ROBBERY
            }
        }
        DialogueTopic::StoreRobberyCustomer => {
            if is_secondary_role || escalation_level >= 3 {
                EMOTION_WHISPERED_911
            } else {
                EMOTION_TERRIFIED_ROBBERY
            }
        }
        DialogueTopic::Witness911Call => {
            if is_secondary_role {
                EMOTION_WHISPERED_911
            } else {
                "panicked"
            }
        }
        DialogueTopic::CrimeAftermathGossip => "startled",
        _ => emotion_tag_for(actor, topic, 0.0),
    }
}

fn street_context_for_topic(
    actor: &DialogueActorInput,
    topic: DialogueTopic,
    secondary_flag: bool,
) -> &'static str {
    match topic {
        DialogueTopic::ShoveEscalation => "sidewalk_shove_escalation",
        DialogueTopic::CarjackingStruggle | DialogueTopic::CarjackingComply => {
            if secondary_flag {
                "occupied_carjacking_passenger_bail"
            } else {
                "occupied_carjacking_curbside"
            }
        }
        DialogueTopic::StoreRobberyCashier => {
            if secondary_flag {
                "store_robbery_counter_defiant"
            } else {
                "store_robbery_register"
            }
        }
        DialogueTopic::StoreRobberyCustomer => {
            if secondary_flag {
                "store_robbery_aisle_covert"
            } else {
                "store_robbery_shopper_panic"
            }
        }
        DialogueTopic::Witness911Call => {
            if secondary_flag {
                "covert_store_hiding_911"
            } else {
                "street_emergency_911"
            }
        }
        DialogueTopic::CornerHangout => "neighborhood_corner_hangout",
        DialogueTopic::SmokeBreak => "sidewalk_shift_smoke_break",
        DialogueTopic::NpcBrawl => {
            if secondary_flag {
                "street_brawl_bystander_ring"
            } else {
                "sidewalk_npc_brawl"
            }
        }
        DialogueTopic::RoadRage => "curbside_road_rage_spat",
        DialogueTopic::StreetBusker => "plaza_street_busker_circle",
        DialogueTopic::UnhousedExchange => "san_francisco_street_exchange",
        DialogueTopic::CrimeAftermathGossip => "neighborhood_crime_aftermath",
        _ => street_context_label(actor, false),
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

fn join_parts(opener: &str, core: &str, tail: &str) -> String {
    let capitalize_core = opener.is_empty()
        || opener.ends_with("! ")
        || opener.ends_with("? ")
        || opener.ends_with(". ");
    let mut s = String::with_capacity(opener.len() + core.len() + tail.len() + 2);
    s.push_str(opener);
    if capitalize_core {
        let mut chars = core.chars();
        if let Some(first) = chars.next() {
            for up in first.to_uppercase() {
                s.push(up);
            }
            s.push_str(chars.as_str());
        }
    } else {
        s.push_str(core);
    }
    let ends_punct = s.ends_with('.') || s.ends_with('!') || s.ends_with('?');
    let tail_starts_punct = tail.starts_with('.') || tail.starts_with('!') || tail.starts_with('?');
    if ends_punct && tail_starts_punct {
        if let Some(rest) = tail
            .strip_prefix('.')
            .or_else(|| tail.strip_prefix('!'))
            .or_else(|| tail.strip_prefix('?'))
        {
            s.push_str(rest);
        }
    } else {
        s.push_str(tail);
    }
    if s.ends_with("..") && !s.ends_with("...") {
        s.pop();
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn generate_colloquial_line(
    seed: u32,
    register: DialogueRegister,
    speaker_id: u32,
    age_band: VoiceAgeBand,
    topic: DialogueTopic,
    turn_index: u8,
    actor: &DialogueActorInput,
    recent_memory: Option<&'static str>,
    crime_stage: Option<&str>,
    location_label: Option<&str>,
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
        join_parts(o, c, t)
    };

    // Children never use adult gritty street profanity even when RawStreet is enabled.
    let raw_adult = register == DialogueRegister::RawStreet && age_band != VoiceAgeBand::Child;
    let is_child = age_band == VoiceAgeBand::Child || actor.age_group == AgeGroup::Child;
    let is_senior = age_band == VoiceAgeBand::Senior || actor.occupation == Occupation::Retiree;
    let is_youth = age_band == VoiceAgeBand::YoungAdult || actor.occupation == Occupation::Student;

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
            if raw_adult && (actor.personality.volatility > 0.50 || actor.emotion.anger > 0.40) {
                const OPEN: [&str; 5] = ["", "Yo, ", "Hey—", "Whoa! ", "Seriously?! "];
                const CORE: [&str; 10] = [
                    "what the hell is wrong with you",
                    "watch where the hell you're walking",
                    "get your damn shoulder off me",
                    "back the hell up—you ran right into me",
                    "open your damn eyes on this sidewalk",
                    "watch your ass before you knock somebody down",
                    "are you freaking blind or looking for trouble",
                    "don't slam into people like a damn maniac",
                    "move your ass around instead of bulldozing me",
                    "what the hell?! Give people some damn room",
                ];
                const TAIL: [&str; 3] = ["!", "?!", " right now!"];
                compose(&OPEN, &CORE, &TAIL)
            } else if actor.personality.volatility > 0.55 || actor.emotion.anger > 0.45 {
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
                if raw_adult {
                    const CORE: [&str; 6] = [
                        "Hey! Get the hell out of my car right now!",
                        "Stop! Get your damn hands off my car—somebody help!",
                        "What the hell?! Get your ass back here!",
                        "Screw you—that's my damn car! Call the cops!",
                        "No way—stop that damn car right now!",
                        "Get the hell out of my driver's seat, that's mine!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
                    const CORE: [&str; 6] = [
                        "Hey! Get out of my car right now!",
                        "Stop! That's my car—somebody help!",
                        "Are you kidding me?! Get back here!",
                        "Hey! Hands off my car—call the police!",
                        "No way—stop that car right now!",
                        "Get out of the driver's seat, that's mine!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                }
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
                if raw_adult {
                    const CORE: [&str; 8] = [
                        "Are you damn kidding me right now? You saw me standing here!",
                        "I told your ass last week to stay out of my way!",
                        "What the hell is wrong with you—never own up to anything!",
                        "Cut the bullshit—don't act like you didn't just pull that!",
                        "Of course I run into your sorry ass on this block!",
                        "Don't even start that innocent crap with me today!",
                        "You really thought I'd let that damn stunt slide?!",
                        "We're not walking past that bullshit from yesterday!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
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
            }
            1 => {
                if raw_adult {
                    const CORE: [&str; 8] = [
                        "Save that bullshit—I'm not doing this on the street!",
                        "Get the hell out of my face and keep walking!",
                        "You always blow every damn thing out of proportion!",
                        "Don't point your damn finger at me on this sidewalk!",
                        "Yeah, blame me again—same tired crap every week!",
                        "I don't owe you a damn word of explanation!",
                        "Chill the hell out—half the block is staring at you!",
                        "Screw your attitude—leave me out of your drama!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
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
            }
            2 => {
                if raw_adult {
                    const CORE: [&str; 6] = [
                        "Every damn time with you, it's the exact same bullshit excuse!",
                        "Keep running your mouth—I'm pissed enough as it is!",
                        "Maybe try fixing your own damn mess for once!",
                        "You always bolt the second somebody calls out your crap!",
                        "I've had it up to here with your freaking attitude!",
                        "Not another damn word—I'm sick of listening to you!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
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
            }
            _ => {
                if raw_adult {
                    const CORE: [&str; 6] = [
                        "Screw this—I'm done wasting my damn breath on you!",
                        "Get the hell away from me—we're done!",
                        "Save that crap for somebody who cares!",
                        "Keep your ass on your own side of the street!",
                        "Hell with this—I'm walking away before I lose it!",
                        "Forget this bullshit—I'm out of here!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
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

        // -------------------------------------------------------------------
        // Real-Earth High-Intensity Street Conflict, Crime & 911 Line Banks
        // -------------------------------------------------------------------

        DialogueTopic::ShoveEscalation => {
            if is_child {
                match turn_index {
                    0 => {
                        const CORE: [&str; 6] = [
                            "Hey—watch it! You bumped right into me!",
                            "Ouch—hey, slow down!",
                            "Whoa, quit pushing!",
                            "Hey, be careful—you almost knocked me down!",
                            "Watch out! That hurt!",
                            "Hey! Look where you're running!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    }
                    1 => {
                        const CORE: [&str; 5] = [
                            "Stop it! Don't shove me again!",
                            "Hey! Leave me alone!",
                            "Quit pushing me—back off!",
                            "Somebody help—they won't stop pushing me!",
                            "Stop! Get away from me!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    }
                    _ => {
                        const CORE: [&str; 4] = [
                            "Help! Somebody help me!",
                            "Stop! Get away from me right now!",
                            "Somebody call 911—help!",
                            "Leave me alone! Run!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    }
                }
            } else if is_senior || (turn_index >= 1 && actor.emotion.stress > 0.65 && actor.personality.volatility < 0.35) {
                match turn_index {
                    0 => {
                        const OPEN: [&str; 4] = ["Good grief—", "Whoa now, ", "My goodness—", "Hey! "];
                        const CORE: [&str; 8] = [
                            "watch where you're going on this sidewalk",
                            "you nearly knocked me clean off my feet",
                            "slow down before you hurt somebody",
                            "have some manners and look ahead",
                            "easy there—give people room to walk",
                            "that was completely uncalled for",
                            "you almost sent me straight into the curb",
                            "careful! Some of us are just trying to walk",
                        ];
                        const TAIL: [&str; 2] = ["!", "."];
                        compose(&OPEN, &CORE, &TAIL)
                    }
                    1 => {
                        const OPEN: [&str; 4] = ["Hey! ", "Stay back—", "Whoa, ", "Stop! "];
                        const CORE: [&str; 8] = [
                            "back off right now—I'm calling the police",
                            "don't you dare lay a hand on me again",
                            "I don't want any trouble—just leave me alone",
                            "step away from me before I call 911",
                            "that's assault—get away from me right now",
                            "somebody see this?! Back off immediately",
                            "stay clear—I'm dialing emergency right now",
                            "leave me be and keep walking down the block",
                        ];
                        const TAIL: [&str; 2] = ["!", "—help!"];
                        compose(&OPEN, &CORE, &TAIL)
                    }
                    _ => {
                        const OPEN: [&str; 4] = ["Help! ", "Somebody call 911! ", "Police! ", "Stay back! "];
                        const CORE: [&str; 6] = [
                            "this person is attacking people on the sidewalk",
                            "get away from me right now",
                            "somebody help over here—they're swinging",
                            "I'm getting out of here—stay back",
                            "stop them before somebody gets hurt",
                            "clear the sidewalk—they're out of control",
                        ];
                        const TAIL: [&str; 2] = ["!", "!"];
                        compose(&OPEN, &CORE, &TAIL)
                    }
                }
            } else {
                match turn_index {
                    0 => {
                        if raw_adult {
                            const OPEN: [&str; 6] = ["Yo, ", "Whoa—", "Hey! ", "What the hell—", "Damn, ", ""];
                            const CORE: [&str; 12] = [
                                "what the hell is wrong with you",
                                "watch where the hell you're walking",
                                "get your damn shoulder off me",
                                "you blind or just looking for trouble",
                                "back the hell up—you just slammed right into me",
                                "watch your ass on the sidewalk",
                                "open your damn eyes before you bulldoze somebody",
                                "are you freaking kidding me with that shove",
                                "check yourself before I lose my damn patience",
                                "who the hell do you think you're shoving",
                                "sidewalk's ten feet wide—watch your damn step",
                                "don't run your ass straight into me like that",
                            ];
                            const TAIL: [&str; 3] = ["?!", "!", "—relax!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 6] = ["Whoa—", "Hey! ", "Yo, ", "Seriously?! ", "Oof—", ""];
                            const CORE: [&str; 12] = [
                                "watch where you're going",
                                "you just shoulder-checked me out of nowhere",
                                "open your eyes on the sidewalk",
                                "slow down before you knock someone over",
                                "what's your deal, slamming into people",
                                "easy there—you clipped me hard",
                                "hands off—watch where you're stepping",
                                "you ran straight into my shoulder",
                                "sidewalk's wide enough for both of us",
                                "check yourself before you bulldoze somebody",
                                "didn't even try to step aside",
                                "back up—give people some space out here",
                            ];
                            const TAIL: [&str; 3] = ["!", "?!", "—easy!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    1 => {
                        if raw_adult {
                            const OPEN: [&str; 6] = ["Yo—", "Hey! ", "Alright, ", "Listen—", "Screw this—", ""];
                            const CORE: [&str; 12] = [
                                "back the hell off before I lay you out",
                                "touch me one more damn time and see what happens",
                                "get your damn hands off me right now",
                                "what the hell's your problem—get out of my face",
                                "cut the bullshit and step back right now",
                                "shove me again and I'm dropping your ass",
                                "you're pissed off at the wrong damn person today",
                                "put your damn hands on me again, I dare you",
                                "keep your ass moving before this gets ugly",
                                "I swear to god, push me one more time",
                                "back the hell up—I'm not telling you twice",
                                "try that crap one more time, see how it goes",
                            ];
                            const TAIL: [&str; 3] = ["!", "—I mean it!", " right now!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 6] = ["Hey! ", "Yo—", "Alright, ", "Seriously—", "Listen—", ""];
                            const CORE: [&str; 12] = [
                                "touch me one more time and see what happens",
                                "put your hands on me again, I dare you",
                                "back off right now before this gets ugly",
                                "shove me again and we're gonna have a real problem",
                                "that's twice—step back right now",
                                "don't push your luck, keep walking",
                                "you really want to start something right here",
                                "get out of my face before I drop you",
                                "hands off—I'm not gonna tell you again",
                                "one more shove and I'm swinging",
                                "back up—you picked the wrong person today",
                                "try that one more time, see how it goes",
                            ];
                            const TAIL: [&str; 3] = ["!", "—I mean it!", " right now!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    _ => {
                        if raw_adult {
                            const OPEN: [&str; 5] = ["That's it! ", "Alright—", "Screw talking—", "Come on! ", ""];
                            const CORE: [&str; 12] = [
                                "I'm kicking your ass right on this corner",
                                "square the hell up—let's go right now",
                                "you asked for this bullshit—hands up",
                                "I warned your ass twice—bring it",
                                "hell yeah, you want a fight? You got one",
                                "no more damn warnings—I'm laying you out",
                                "alright tough ass—come get it right now",
                                "you're about to regret this damn afternoon",
                                "hands up—I'm dropping you right here on the pavement",
                                "screw walking away—step the hell up",
                                "talk all that crap now—come on",
                                "you pushed the wrong damn person—let's go",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 5] = ["Alright—", "That's it! ", "Okay, ", "Come on! ", ""];
                            const CORE: [&str; 12] = [
                                "you asked for it—hands up",
                                "we're doing this right now—let's go",
                                "now you've crossed the line—square up",
                                "alright, you want a fight? You got one",
                                "that's it—I'm laying you out right here",
                                "bring it then—step up",
                                "I warned you twice—come on",
                                "you're not walking away from that",
                                "square up—let's see what you've got",
                                "no more talking—hands up right now",
                                "should've kept walking—let's go",
                                "okay tough guy—come get it",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                }
            }
        }

        DialogueTopic::CarjackingStruggle => {
            if is_child {
                const CORE: [&str; 5] = [
                    "Help! Somebody help—they're taking the car!",
                    "Get out! Run onto the sidewalk!",
                    "Let go of the door! Somebody help us!",
                    "Whoa—jump out the other side, hurry!",
                    "Stop! Leave our car alone!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if special_flag || turn_index >= 2 {
                // Passenger screaming while bailing out the opposite door!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Oh hell no—", "Move! ", "Screw the bag—", ""];
                    const CORE: [&str; 10] = [
                        "get the hell out of the car right now",
                        "bail out the passenger door—move your ass",
                        "jump out before they floor the damn gas",
                        "unlock the damn door—run, run",
                        "they just ripped the driver out—get the hell out",
                        "leave your stuff and bail—go, go",
                        "get out on the sidewalk—they're taking the damn car",
                        "what the hell—jump out before we crash",
                        "don't touch me—I'm bailing out right now",
                        "clear the damn door and run",
                    ];
                    const TAIL: [&str; 2] = ["!", "—hurry!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Run! ", "Move! ", "Oh my god—", ""];
                    const CORE: [&str; 10] = [
                        "get out of the car right now",
                        "unlock the door—bail out, bail out",
                        "they're taking the car—jump out",
                        "leave your bag and get out the passenger side",
                        "somebody help us—they pulled the driver out",
                        "go, go—out the other door, onto the sidewalk",
                        "don't grab me—I'm getting out right now",
                        "clear the door—jump out before they hit the gas",
                        "out the passenger side—run to the corner",
                        "everybody out—they're stealing the car",
                    ];
                    const TAIL: [&str; 2] = ["!", "—hurry!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else if turn_index == 1 {
                // Driver tumbling onto curb / furious chase after car!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Hey! ", "Damn it—", "What the hell—", ""];
                    const CORE: [&str; 10] = [
                        "get your ass back here with my damn car",
                        "somebody stop that car—my bag's still inside",
                        "they just threw me onto the damn curb—stop them",
                        "grab that plate—cops are gonna nail your ass",
                        "stop that damn vehicle—somebody block the lane",
                        "you're not getting away with my ride—call the cops",
                        "screw this—somebody call 911 right now",
                        "hey—my phone and wallet are on the damn seat",
                        "stop! That bastard just jacked my car",
                        "get out of my damn car—somebody help",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Hey! ", "Stop! ", "Whoa—", ""];
                    const CORE: [&str; 10] = [
                        "come back here with my car",
                        "stop that car—somebody block the street",
                        "my phone and wallet are still in there—stop",
                        "somebody get their plate—they just jacked my car",
                        "you're not getting away with this—I'm calling the police",
                        "help! They just dragged me onto the curb",
                        "stop right there—that's my car",
                        "somebody call 911—they're taking off down the block",
                        "hey—pull over right now, that's my vehicle",
                        "help! My bag is still in the front seat",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else {
                // Turn 0: driver struggling as thief yanks open the door!
                if raw_adult {
                    const OPEN: [&str; 5] = ["Hey! ", "What the hell—", "Get off! ", "No—", ""];
                    const CORE: [&str; 10] = [
                        "get your damn hands off my car",
                        "let go of my damn door—what are you doing",
                        "get the hell off me—somebody help",
                        "screw you—you're not taking my ride",
                        "get your ass out of my doorway right now",
                        "let go of my damn jacket—that's my car",
                        "get your hands off the damn steering wheel",
                        "what the hell are you doing—back off my vehicle",
                        "stop pulling—somebody get this lunatic off me",
                        "hell no—get away from my driver's door",
                    ];
                    const TAIL: [&str; 3] = ["!", "?!", " right now!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 5] = ["Hey! ", "Get off—", "Whoa! ", "Stop! ", ""];
                    const CORE: [&str; 10] = [
                        "get your hands off my car",
                        "let go of the door—what are you doing",
                        "get off me—somebody help, they're taking my car",
                        "stop pulling—get away from my wheel",
                        "let go of my jacket—that's my vehicle",
                        "back off—you're not taking my car",
                        "get out of my doorway—somebody help",
                        "hands off the steering wheel right now",
                        "no—let go of my arm, call the police",
                        "get away from my door—help",
                    ];
                    const TAIL: [&str; 3] = ["!", "?!", " right now!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
        }

        DialogueTopic::CarjackingComply => {
            if is_child {
                const CORE: [&str; 4] = [
                    "Please don't hurt us—I'm getting out!",
                    "Okay, okay—we're leaving the car!",
                    "Don't hurt my mom—take the car!",
                    "We're stepping back—please let us go!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if raw_adult {
                const OPEN: [&str; 5] = ["Okay, okay—", "Alright, alright—", "Hands up—", "Hell, ", ""];
                const CORE: [&str; 10] = [
                    "take the damn keys—just don't hurt me",
                    "screw the car, it's all yours—I'm stepping back",
                    "take the freaking ride, engine's running—I'm out",
                    "it's all yours—keys are in it, just let me walk away",
                    "don't do anything crazy—take the damn car and go",
                    "take everything, I'm not fighting you over a damn car",
                    "hands are up—let my passenger out and take the damn thing",
                    "alright, it's yours—just keep your cool and let me back off",
                    "take the damn keys, my wallet's in the console—don't hurt me",
                    "no hero crap here—take the vehicle, I'm backing away",
                ];
                const TAIL: [&str; 2] = ["!", "."];
                compose(&OPEN, &CORE, &TAIL)
            } else {
                const OPEN: [&str; 5] = ["Okay, okay—", "All right, all right—", "Please, ", "Hands up—", ""];
                const CORE: [&str; 10] = [
                    "take the keys! Just don't hurt me",
                    "it's yours—I'm stepping back right now",
                    "take the car, I'm not fighting you",
                    "it's running, just let me walk away safe",
                    "take everything, just don't touch me",
                    "keys are in the ignition—I'm backing off slowly",
                    "don't hurt anyone—I'm getting out slow, hands up",
                    "take the whole car, just let my passenger out first",
                    "keep calm—it's all yours, I'm clearing the curb",
                    "just take the vehicle and go—nobody needs to get hurt",
                ];
                const TAIL: [&str; 2] = ["!", "."];
                compose(&OPEN, &CORE, &TAIL)
            }
        }

        DialogueTopic::StoreRobberyCashier => {
            if special_flag || turn_index >= 2 {
                // Rare defiant clerk!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Hey! ", "Screw you—", "Not in my shop—", ""];
                    const CORE: [&str; 8] = [
                        "get the hell out of my store right now",
                        "you're on four damn cameras—walk out while you still can",
                        "step back from my damn counter—cops are already rolling",
                        "drop that bullshit and get your ass out of Bay Market",
                        "try grabbing my damn till and see what happens",
                        "I'm not handing you a damn cent—get out",
                        "get the hell away from my register before I lose it",
                        "you picked the wrong damn clerk today—leave now",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Hey! ", "Not today—", "Back off! ", ""];
                    const CORE: [&str; 8] = [
                        "put that away and get out of my store right now",
                        "you're on four cameras—walk out while you still can",
                        "drop it and get out of Bay Market immediately",
                        "step back from my counter—police are already on the way",
                        "try grabbing that till and see what happens—get out",
                        "I'm not handing you a cent—leave my shop right now",
                        "stay back from the register—everybody saw your face",
                        "walk straight out that door before officers surround this block",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else if turn_index == 1 {
                // Whispered covert silent-alarm tension behind the counter!
                const OPEN: [&str; 4] = ["Shh... ", "Stay low... ", "Easy... ", ""];
                const CORE: [&str; 8] = [
                    "stay down behind the counter—hitting the silent alarm",
                    "don't move—panic button's pressed, police are on the way",
                    "keep your head down—silent alarm just went through",
                    "please don't look behind the counter—dispatch has the alert",
                    "quiet now—button's lit, cruisers should be minutes away",
                    "stay behind the register—alarm tripped, just hold tight",
                    "keep breathing slow—help's coming, don't give it away",
                    "crouch right here—silent alarm's active, stay out of sight",
                ];
                const TAIL: [&str; 2] = ["...", "."];
                compose(&OPEN, &CORE, &TAIL)
            } else {
                // Turn 0: hands up, trembling register compliance!
                if raw_adult {
                    const OPEN: [&str; 5] = ["Okay, okay—", "Hands up—", "Alright, alright—", "Please—", ""];
                    const CORE: [&str; 10] = [
                        "take the damn cash, just don't hurt anybody",
                        "I don't get paid enough for this bullshit—take the drawer",
                        "popping the damn register right now—just stay calm",
                        "take the freaking till—my hands are up, just leave us alone",
                        "every damn bill is right here—don't do anything crazy",
                        "my hands are shaking—give me two damn seconds to open it",
                        "take it all, I'm not playing hero for this crap",
                        "opening the damn cash tray—just let everyone stay safe",
                        "it's all yours—putting the bills in the bag, don't hurt me",
                        "please—take the damn register and walk straight out",
                    ];
                    const TAIL: [&str; 2] = ["!", "."];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 5] = ["Okay, okay—", "Hands up—", "Please—", "Alright, alright—", ""];
                    const CORE: [&str; 10] = [
                        "I'm opening the register, just stay calm",
                        "don't hurt anyone—I'm popping the drawer right now",
                        "take the cash, it's all here—just keep calm",
                        "hands are up—don't hurt me, hitting the register key",
                        "I'm putting all the bills in the bag right now",
                        "I'm just a clerk—take the till and go",
                        "my hands are shaking—give me two seconds to open it",
                        "it's all in the drawer—nobody's gonna be a hero here",
                        "clearing the cash tray for you—please just stay calm",
                        "take everything in the register—just leave everybody safe",
                    ];
                    const TAIL: [&str; 2] = ["!", "."];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
        }

        DialogueTopic::StoreRobberyCustomer => {
            if special_flag || turn_index >= 3 {
                // Hushed covert whisper from behind an aisle!
                const OPEN: [&str; 4] = ["Shh... ", "Quiet... ", "Stay low... ", ""];
                const CORE: [&str; 8] = [
                    "stay behind the shelves, I'm calling 911 quietly",
                    "don't make a sound—wait till they turn toward the door",
                    "crouch right here—I think the cashier tripped the silent alarm",
                    "keep low behind this aisle—don't let them spot us",
                    "stay right behind the display—police have to be close",
                    "hold still... don't drop anything, keep out of sight",
                    "whisper only—I can see the register from the end cap",
                    "stay down behind the boxes till it's clear to run",
                ];
                const TAIL: [&str; 2] = ["...", "."];
                compose(&OPEN, &CORE, &TAIL)
            } else if turn_index == 2 {
                // Bolting for the exit!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Move! ", "Go, go—", "Screw waiting—", ""];
                    const CORE: [&str; 8] = [
                        "door's clear—get the hell out of here now",
                        "run for the damn exit—don't look back",
                        "move your ass—out onto the sidewalk right now",
                        "bolt for the front door—leave the damn basket",
                        "now's our chance—get the hell outside",
                        "clear the damn doorway and run down the block",
                        "get outside and warn people off the damn entrance",
                        "out the door—go, go, go",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Run! ", "Move, move—", "Go! ", ""];
                    const CORE: [&str; 8] = [
                        "door's clear—get outside right now",
                        "bolt for the exit—don't look back",
                        "get out onto the sidewalk—hurry",
                        "now's our chance—out the front door",
                        "leave the cart and run outside",
                        "go warn people outside—active robbery inside",
                        "front sliding doors are open—move",
                        "clear the aisle and sprint for the street",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else if turn_index == 1 {
                // Warning fellow shoppers!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Hey! ", "Whoa—", "Stop! ", ""];
                    const CORE: [&str; 8] = [
                        "stay the hell back from the registers—it's a robbery",
                        "turn your ass around—they're holding up the cashier",
                        "duck into this damn aisle and keep quiet",
                        "don't walk up there—somebody's robbing the damn store",
                        "get your head down—don't make a damn sound",
                        "back aisle's clear—move your ass this way",
                        "stay the hell out of sight behind the shelves",
                        "pull back—they're right by the damn counter",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Hey—", "Stop! ", "Whoa—", ""];
                    const CORE: [&str; 8] = [
                        "don't walk up there—turn around, it's a robbery",
                        "stay back from the registers—duck in here",
                        "keep quiet, keep quiet—don't draw their attention",
                        "pull back behind the display—stay low",
                        "back aisle's clear—crawl this way",
                        "warning everyone—someone's holding up the cashier",
                        "get behind the shelves—stay out of sight",
                        "don't go near the checkout—hide right here",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else {
                // Turn 0: diving for cover!
                if raw_adult {
                    const OPEN: [&str; 4] = ["Get down! ", "Oh hell—", "Whoa—", ""];
                    const CORE: [&str; 8] = [
                        "move your ass—get behind the aisle",
                        "they're robbing the damn counter—stay low",
                        "stay the hell down behind the shelves",
                        "screw the groceries—hit the damn floor",
                        "duck! Somebody's holding up the damn cashier",
                        "get your head down—don't make eye contact",
                        "drop the damn basket and get behind cover",
                        "everybody stay the hell down right now",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Get down! ", "Whoa—", "Oh my god—", ""];
                    const CORE: [&str; 8] = [
                        "behind the aisle—stay low",
                        "they're robbing the counter—hit the floor",
                        "everybody get down—keep your head low",
                        "they're holding up the cashier—duck right now",
                        "drop the basket and get behind the shelves",
                        "stay down—don't make eye contact",
                        "crouch behind the produce stand—hurry",
                        "get behind cover—someone's robbing the store",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
        }

        DialogueTopic::Witness911Call => {
            let stage = crime_stage.or(recent_memory).unwrap_or("street_brawl");
            let is_robbery = stage.contains("robbery") || stage.contains("store") || stage.contains("market");
            let is_carjack = stage.contains("carjack") || stage.contains("vehicle") || stage.contains("car_stolen");
            let is_armed = stage.contains("armed") || stage.contains("weapon") || stage.contains("shot");
            let is_theft = stage.contains("theft") || stage.contains("snatch") || stage.contains("bag");

            let loc = location_label.unwrap_or_else(|| {
                if is_robbery {
                    "Bay Market"
                } else if is_carjack {
                    "Market"
                } else if is_theft {
                    "the plaza"
                } else {
                    "the corner"
                }
            });

            if turn_index >= 1 {
                const FOLLOW_OPEN: [&str; 4] = ["Yeah, ", "Copy that—", "Still here—", "Yes, "];
                const FOLLOW_CORE: [&str; 8] = [
                    "I'm still on the line—they're moving fast toward the next block",
                    "staying back at a safe distance—please get a cruiser down here fast",
                    "crowd's scattering off the sidewalk—sirens would clear this right out",
                    "I can still see them from here—people are ducking into doorways",
                    "no serious injuries that I can tell yet, just hurry with officers",
                    "keeping my head down and watching—they're still right near",
                    "yes, right out front—everybody's backing away from the scene",
                    "please hurry—things are getting tense fast right around",
                ];
                let o = FOLLOW_OPEN[pick("o", FOLLOW_OPEN.len())];
                let idx = pick("c", FOLLOW_CORE.len());
                let c = FOLLOW_CORE[idx];
                if idx == 5 || idx == 7 {
                    format!("{o}{c} {loc}!")
                } else {
                    join_parts(o, c, "!")
                }
            } else if special_flag {
                // Covert hushed 911 call (e.g. hiding behind a store aisle -> "whispered_911").
                if is_robbery {
                    const OPEN: [&str; 4] = ["911, please hurry—", "Shh—911? ", "Please hurry—", "911... "];
                    const CORE: [&str; 6] = [
                        "someone's robbing {LOC} right now, I'm hiding behind an aisle",
                        "active robbery inside {LOC}, cashier has their hands up",
                        "send police to {LOC} fast—someone's holding up the register",
                        "I can't talk loud—there's a robbery happening inside {LOC}",
                        "we're crouched in the back of {LOC}, somebody's robbing the till",
                        "please send officers to {LOC}, shoppers are hiding behind shelves",
                    ];
                    let o = OPEN[pick("o", OPEN.len())];
                    let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                    format!("{o}{c}...")
                } else {
                    const OPEN: [&str; 4] = ["911, please hurry—", "Shh—911? ", "Whispering—", "911... "];
                    const CORE: [&str; 6] = [
                        "send police to {LOC} immediately, I'm staying out of sight",
                        "there's a dangerous situation right at {LOC}, please send units",
                        "I'm ducked behind cover near {LOC}—we need officers fast",
                        "can't speak loud—emergency unfolding right outside {LOC}",
                        "please get cruisers to {LOC}, people are hiding everywhere",
                        "active crisis at {LOC}—staying hidden until officers arrive",
                    ];
                    let o = OPEN[pick("o", OPEN.len())];
                    let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                    format!("{o}{c}...")
                }
            } else if is_robbery {
                const OPEN: [&str; 5] = ["911? Yeah, ", "Hello, 911? ", "911! ", "Dispatch—", "911? "];
                const CORE: [&str; 8] = [
                    "I'm right outside {LOC}—someone's robbing the register right now",
                    "send police to {LOC} immediately—active store robbery inside",
                    "someone's holding up the cashier at {LOC}, shoppers are bolting",
                    "active robbery in progress at {LOC}—people are running out the doors",
                    "we need officers at {LOC} fast—somebody's robbing the counter",
                    "cashier's got their hands up inside {LOC}—please hurry",
                    "somebody's cleaning out the till at {LOC} right now",
                    "shoppers are pouring onto the sidewalk at {LOC}—send police now",
                ];
                let o = OPEN[pick("o", OPEN.len())];
                let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                join_parts(o, &c, "!")
            } else if is_carjack {
                const OPEN: [&str; 5] = ["911? ", "Hello, 911—", "911! ", "Dispatch, hurry—", "911? Yeah, "];
                const CORE: [&str; 8] = [
                    "someone just yanked a driver right out of their car on {LOC}, send police",
                    "active carjacking right here on {LOC}—driver's down on the curb",
                    "send cruisers to {LOC} fast—somebody just stole an occupied car",
                    "a carjacker just threw a driver into the street near {LOC}",
                    "someone just pulled a motorist out of their seat on {LOC}, hurry",
                    "passenger bailed out into the lane on {LOC}—active carjacking",
                    "they just ripped the driver off the wheel on {LOC} and floored it",
                    "occupied vehicle just got jacked in broad daylight on {LOC}",
                ];
                let o = OPEN[pick("o", OPEN.len())];
                let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                join_parts(o, &c, "!")
            } else if is_armed {
                const OPEN: [&str; 4] = ["911! ", "Emergency, 911—", "Dispatch! ", "911, hurry—"];
                const CORE: [&str; 6] = [
                    "somebody pulled a weapon near {LOC}—people are running everywhere",
                    "armed standoff right on {LOC}—send police units immediately",
                    "someone's flashing a weapon at {LOC}, crowd's ducking for cover",
                    "get officers to {LOC} right now—armed confrontation on the sidewalk",
                    "people are screaming and running from {LOC}—suspect looks armed",
                    "code emergency at {LOC}—somebody just brandished a weapon",
                ];
                let o = OPEN[pick("o", OPEN.len())];
                let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                join_parts(o, &c, "!")
            } else if is_theft {
                const OPEN: [&str; 4] = ["911? ", "Hello, 911—", "911? Yeah, ", "Dispatch—"];
                const CORE: [&str; 6] = [
                    "someone just snatched a bag right off the sidewalk near {LOC}",
                    "a thief just grabbed somebody's bag at {LOC} and sprinted east",
                    "send an officer near {LOC}—active snatch-and-run chase right now",
                    "someone's chasing a bag snatcher down the block from {LOC}",
                    "opportunistic theft right outside {LOC}—victim's shouting for help",
                    "somebody just ripped a purse off a walker at {LOC} and took off",
                ];
                let o = OPEN[pick("o", OPEN.len())];
                let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                join_parts(o, &c, "!")
            } else {
                // Street brawl / assault!
                const OPEN: [&str; 5] = ["911? ", "Hello, 911? ", "911! ", "Dispatch—", "911? Yeah, "];
                const CORE: [&str; 8] = [
                    "two guys are throwing punches on {LOC}, somebody's gonna get hurt",
                    "full street fight broke out right on {LOC}—send police",
                    "someone just assaulted a pedestrian on {LOC}, crowd's scattering",
                    "people are brawling right on {LOC}—send officers and maybe EMS",
                    "fistfight happening right on the sidewalk at {LOC}, send a unit",
                    "two people went from shoving to swinging on {LOC}—hurry",
                    "big sidewalk brawl erupting at {LOC}, bystanders can't break it up",
                    "need police at {LOC} right away—active assault in the middle of the block",
                ];
                let o = OPEN[pick("o", OPEN.len())];
                let c = CORE[pick("c", CORE.len())].replace("{LOC}", loc);
                join_parts(o, &c, "!")
            }
        }

        // -------------------------------------------------------------------
        // Everyday Street Life: Corner Hangouts, Smoke Breaks, Buskers, Aftermath
        // -------------------------------------------------------------------

        DialogueTopic::CornerHangout => {
            if is_child {
                const CORE: [&str; 6] = [
                    "Did you see that huge dog at the park earlier?",
                    "Race you to the corner mailbox—ready, go!",
                    "Wait, seriously? That's so cool!",
                    "No way! Tell me what happened next!",
                    "I swear the ice cream truck came down this hill yesterday!",
                    "Look at how steep that street goes all the way to the bay!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else {
                match turn_index {
                    0 => {
                        if raw_adult {
                            const OPEN: [&str; 5] = ["Yo, ", "Man, ", "Damn, ", "Swear to god, ", ""];
                            const CORE: [&str; 12] = [
                                "my landlord bumped rent again and the damn heater still rattles",
                                "my manager pulled that Friday afternoon meeting bullshit again",
                                "that late-night taco truck saves my ass every single Friday",
                                "you missed the fourth quarter last night—whole damn bar went nuts",
                                "the 38 bus crawled three blocks in twenty damn minutes today",
                                "I'm too damn tired to cook tonight—let's grab dumplings",
                                "screw staying late on a Friday—I'm clocking out at five sharp",
                                "my upstairs neighbor's been blasting bass since seven damn AM",
                                "coffee prices went up again—damn robbery on every corner",
                                "weekend weather's finally decent, hell yeah we're hitting the park",
                                "told myself I'd save money and blew it all on damn burritos",
                                "half the crew called out today and left me running the damn floor",
                            ];
                            const TAIL: [&str; 3] = [".", "!", "—unreal."];
                            compose(&OPEN, &CORE, &TAIL)
                        } else if is_senior {
                            const OPEN: [&str; 4] = ["Honestly, ", "You know, ", "Well, ", ""];
                            const CORE: [&str; 8] = [
                                "forty years in this neighborhood and that bakery still smells the same",
                                "they repaved the corner last month and it's already bumpy again",
                                "caught the whole ballgame on the radio while sitting out front",
                                "my neighbor's lemon tree finally started dropping fruit over the fence",
                                "best sourdough in the city is still two blocks down the hill",
                                "good crowd out on the corner today, nice seeing everyone chatting",
                                "weather's warmer here than out by the beach, that's for sure",
                                "never thought I'd see coffee cost seven dollars a cup",
                            ];
                            const TAIL: [&str; 2] = [".", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else if matches!(actor.occupation, Occupation::BaristaChef | Occupation::Cashier | Occupation::NightShiftWorker) {
                            const OPEN: [&str; 5] = ["Man, ", "Yo, ", "Wait till you hear—", "Seriously, ", ""];
                            const CORE: [&str; 10] = [
                                "rush hour hit right at eight and the espresso steamer jammed twice",
                                "someone ordered six custom drinks right as we were mopping up",
                                "my manager really changed the weekend schedule an hour before close",
                                "just wrapped a double shift and all I want is a burrito and a nap",
                                "tip jar actually went crazy today—must be payday across the street",
                                "night shift had my sleep schedule completely upside down all week",
                                "swapped shifts so I finally get a Saturday afternoon out in the sun",
                                "best part of closing early is hitting the taco spot before the line",
                                "feet are barking after ten hours behind the counter today",
                                "regular tipped twenty bucks just because we remembered their order",
                            ];
                            const TAIL: [&str; 3] = [".", "!", "—crazy."];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 6] = ["Yo, ", "Man, ", "Honestly, ", "Wait—", "Dude, ", ""];
                            const CORE: [&str; 14] = [
                                "my landlord raised rent again and the heater still rattles all night",
                                "you missed the fourth quarter last night—whole bar lost its mind",
                                "that late-night taco spot on the next block hits different after work",
                                "my manager scheduled a Friday four-thirty check-in and showed up late",
                                "you should've seen what went down on the 38 bus this morning",
                                "best weekend weather we've had all month—we gotta hit the park",
                                "my neighbor's been rehearsing drums at eight AM every Saturday",
                                "told myself I'd cook all week and folded by Tuesday for dumplings",
                                "three back-to-back calls and my calendar still looks like Tetris",
                                "parking enforcement ticketed the entire block in under four minutes",
                                "found a corner deli with ten-dollar sandwiches that actually fill you up",
                                "tried taking the steep shortcut up the hill and instantly regretted it",
                                "heard that live band practicing down in the plaza all afternoon",
                                "finally cleared my Saturday—ready to do absolutely nothing in the sun",
                            ];
                            const TAIL: [&str; 3] = [".", "!", "—no joke."];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    1 => {
                        if raw_adult {
                            const OPEN: [&str; 4] = ["No way—", "Damn, ", "Wait, seriously? ", "Right?! "];
                            const CORE: [&str; 8] = [
                                "he actually pulled that bullshit right in front of everybody",
                                "after you covered their whole damn shift last weekend",
                                "I would've walked my ass straight out the front door",
                                "that's literally the same crap I've been dealing with all month",
                                "hell no, tell me you didn't let that slide",
                                "classic—only on this damn block, I swear",
                                "what the hell did you even say back to that",
                                "that beats every damn story I've heard all week",
                            ];
                            const TAIL: [&str; 2] = ["?!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 5] = ["No way—", "Wait, seriously? ", "Right?! ", "For real?! ", "Haha, stop—"];
                            const CORE: [&str; 10] = [
                                "he actually said that right in front of the manager",
                                "after you covered their whole shift last weekend",
                                "that's literally what I've been saying all week",
                                "I would've packed my stuff right then and there",
                                "you're making half of that up, there's no way",
                                "wait, what did you even say back to that",
                                "classic—only in this neighborhood, I swear",
                                "that officially tops my entire week",
                                "tell me you at least grabbed food after all that",
                                "my jaw would've hit the floor right on the spot",
                            ];
                            const TAIL: [&str; 3] = ["?!", "!", "."];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    2 => {
                        const OPEN: [&str; 5] = ["Swear to god, ", "Haha, ", "Honestly, ", "Facts—", ""];
                        const CORE: [&str; 10] = [
                            "whole room went dead quiet for five straight seconds",
                            "alright, you win—that officially beats my whole week",
                            "I'm crying laughing right now, pass me a napkin",
                            "I respect the audacity—couldn't be me though",
                            "that's exactly why you never answer work texts after six",
                            "every single time with that spot, worth the line though",
                            "we really need a long weekend before we all lose it",
                            "couldn't write a better comedy sketch if we tried",
                            "saved the whole story just to tell you guys on the corner",
                            "next round of tacos is officially on whoever shows up last",
                        ];
                        const TAIL: [&str; 2] = ["!", "."];
                        compose(&OPEN, &CORE, &TAIL)
                    }
                    3 => {
                        // Crisp natural overlapping backchannels & passing neighbor greetings!
                        if is_youth {
                            const CORE: [&str; 10] = [
                                "No way.",
                                "Wait, seriously?",
                                "Right?!",
                                "For real?",
                                "Say less, I'm in.",
                                "Haha, fair enough.",
                                "Yo, morning guys—still holding down the corner?",
                                "Hold up—tell that part again!",
                                "Lowkey, best plan I've heard all week.",
                                "Bet—grabbing coffee then I'm right behind you.",
                            ];
                            CORE[pick("c", CORE.len())].to_string()
                        } else {
                            const CORE: [&str; 10] = [
                                "No way.",
                                "Wait, seriously?",
                                "Right?!",
                                "Haha, fair enough.",
                                "You can't make this stuff up.",
                                "Yo, morning guys—good seeing you all out here!",
                                "Hold on, let me grab another coffee before we head out.",
                                "Seriously though, we gotta hit that taco spot after work.",
                                "Alright, count me in for Saturday.",
                                "True that—couldn't agree more.",
                            ];
                            CORE[pick("c", CORE.len())].to_string()
                        }
                    }
                    _ => {
                        const CORE: [&str; 6] = [
                            "No way.",
                            "Right?!",
                            "Wait, seriously?",
                            "Haha, I'm dying—catch you after work!",
                            "Alright, gotta bounce before the bus rolls past—later!",
                            "See you guys back on the corner tomorrow!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    }
                }
            }
        }

        DialogueTopic::SmokeBreak => match turn_index {
            0 => {
                if raw_adult {
                    const OPEN: [&str; 4] = ["Man, ", "Damn, ", "Hey, ", ""];
                    const CORE: [&str; 10] = [
                        "you got a damn light on you? Wind keeps killing mine",
                        "five minutes outside feels like heaven after that crap shift",
                        "my feet are killing me—damn lunch rush never stopped",
                        "swear the damn fog waits until my ten-minute break to roll in",
                        "need a quick smoke and some coffee before I lose my damn mind",
                        "boss been breathing down my neck since eight damn o'clock",
                        "fingers are freezing out here—still beats that cramped back room",
                        "got ten minutes before I'm back on that damn register",
                        "wind off the bay keeps blowing my lighter straight out",
                        "grabbed a quick smoke break before the afternoon wave hits",
                    ];
                    const TAIL: [&str; 2] = [".", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 5] = ["Hey, ", "Man, ", "Whew—", "Honestly, ", ""];
                    const CORE: [&str; 12] = [
                        "you got a light on you",
                        "five minutes of fresh air never felt so good",
                        "my feet are killing me—feels like a twelve-hour shift already",
                        "wind keeps killing my lighter every time I step round this corner",
                        "need a quick smoke and a sip of coffee before the lunch rush",
                        "swear the fog rolls in the exact minute I clock out for break",
                        "got ten minutes before I'm back behind the counter",
                        "hands are freezing out here, still beats those fluorescent lights",
                        "that morning rush felt like three Mondays stacked together",
                        "quiet little corner out here when the street clears out",
                        "coffee's the only thing holding this shift together today",
                        "finally caught a breather—place has been packed since nine",
                    ];
                    let o = OPEN[pick("o", OPEN.len())];
                    let idx = pick("c", CORE.len());
                    let tail = if idx == 0 { "?" } else { "." };
                    join_parts(o, CORE[idx], tail)
                }
            }
            1 => {
                const OPEN: [&str; 4] = ["Yeah, ", "Right? ", "Same here—", ""];
                const CORE: [&str; 8] = [
                    "here, shield it from the breeze off the street",
                    "keep the lighter if you need it, I've got a spare in my pocket",
                    "we've been slammed nonstop since eight o'clock",
                    "one more rush like that and I'm sleeping twelve hours tonight",
                    "at least the sun peeked through the clouds for five minutes",
                    "coffee's already lukewarm and I barely took two sips",
                    "my manager kept adding tasks right before my break started",
                    "nothing beats leaning against the brick wall for ten quiet minutes",
                ];
                const TAIL: [&str; 2] = [".", "!"];
                compose(&OPEN, &CORE, &TAIL)
            }
            2 => {
                const CORE: [&str; 6] = [
                    "Three more hours and I'm straight onto the couch.",
                    "Heard Friday's supposed to be warm—finally no jacket weather.",
                    "Thanks for the light—saved me walking to the corner store.",
                    "Half the crew's running on cold brew and pure stubbornness today.",
                    "Definitely grabbing takeout on the way home tonight.",
                    "Best ten minutes of the whole workday right here.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
            _ => {
                const CORE: [&str; 5] = [
                    "Alright, break's up—back into the trenches.",
                    "Better head back inside before the boss starts looking around.",
                    "Catch you on the afternoon break—hang in there!",
                    "See ya after closing—survive the rush!",
                    "Back to it—take it easy out here.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::NpcBrawl => {
            if special_flag || turn_index >= 3 {
                // Bystanders watching, shouting "Break it up!", or filming!
                if raw_adult {
                    const OPEN: [&str; 5] = ["Yo, ", "Whoa! ", "Damn—", "Hey! ", ""];
                    const CORE: [&str; 10] = [
                        "break that crap up before somebody goes to jail",
                        "hold on, I'm getting this whole damn fight on video",
                        "back the hell up—they're throwing real punches",
                        "chill the hell out—somebody pull them apart",
                        "watch out! Don't get caught in this damn mess",
                        "somebody grab him—they're swinging right on the sidewalk",
                        "hell no, clear the corner before somebody hits the pavement",
                        "yo, break it up—it's not worth catching a damn charge",
                        "damn, he almost connected—somebody call the cops",
                        "get back! They're actually brawling out here",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 5] = ["Yo, ", "Whoa—", "Hey! ", "Hold on, ", ""];
                    const CORE: [&str; 10] = [
                        "break it up—it's not worth it",
                        "I'm recording this right now",
                        "chill—somebody pull them apart",
                        "back up, back up—they're actually swinging",
                        "stop it—someone's already calling the police",
                        "give them space, don't get caught in the middle",
                        "right in the middle of the sidewalk—break it up",
                        "oh man, he almost landed that—somebody step in",
                        "clear the corner—full fight just broke out",
                        "somebody stop them before somebody gets hurt",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else {
                match turn_index {
                    0 => {
                        if raw_adult {
                            const OPEN: [&str; 4] = ["Yo—", "Hey! ", "What the hell—", ""];
                            const CORE: [&str; 8] = [
                                "you got a damn problem bumping into me like that",
                                "watch where the hell you're walking, pal",
                                "don't shoulder-check me and give me that damn look",
                                "who the hell do you think you're glaring at",
                                "open your damn eyes—sidewalk's ten feet wide",
                                "you just clipped my shoulder on purpose—what's your deal",
                                "keep staring like that and we're gonna have a damn problem",
                                "watch your ass before you bump the wrong guy",
                            ];
                            const TAIL: [&str; 2] = ["?!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 4] = ["Hey—", "Yo, ", "Excuse you—", ""];
                            const CORE: [&str; 8] = [
                                "did you just walk straight into me on purpose",
                                "watch where you're going, pal—sidewalk's wide enough",
                                "don't bump into me and keep glaring",
                                "you got a problem, or do you shove everybody",
                                "keep talking like that and see where it gets you",
                                "apologize or keep walking—your choice",
                                "step aside next time instead of barging through",
                                "don't look at me like that after you bumped me",
                            ];
                            const TAIL: [&str; 2] = ["?!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    1 => {
                        if raw_adult {
                            const OPEN: [&str; 4] = ["Yo—", "Hey! ", "Screw this—", ""];
                            const CORE: [&str; 8] = [
                                "touch me one more damn time—see what happens",
                                "back the hell off before I put you on the ground",
                                "you really just shoved me?! Let's go right now",
                                "get your damn hands off my chest",
                                "say that bullshit one more time, I dare you",
                                "step the hell back before I swing on you",
                                "don't push your damn luck with me today",
                                "put your hands on me again and you're hitting pavement",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 4] = ["Hey! ", "Yo—", "Alright—", ""];
                            const CORE: [&str; 8] = [
                                "don't put your hands on me—step back right now",
                                "say that one more time and see what happens",
                                "you just shoved me?! We're not walking away from this",
                                "back off—I'm warning you",
                                "keep your hands to yourself before this escalates",
                                "push me one more time and I'm swinging",
                                "get out of my face right now",
                                "you really want to do this in the middle of the street",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                    _ => {
                        if raw_adult {
                            const OPEN: [&str; 4] = ["Come on! ", "Alright—", "Screw it—", ""];
                            const CORE: [&str; 8] = [
                                "square the hell up—let's go right now",
                                "I'm about to drop your ass right on this corner",
                                "talk all that crap now—hands up",
                                "bring it—you picked the wrong damn fight",
                                "that's it—let's go, right here",
                                "keep your damn guard up—here it comes",
                                "you asked for this bullshit—step up",
                                "no backing down now—come get it",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        } else {
                            const OPEN: [&str; 4] = ["Alright, ", "Come on! ", "Let's go—", ""];
                            const CORE: [&str; 8] = [
                                "square up then—let's go",
                                "keep your hands up—come on",
                                "you started this—now deal with it",
                                "step up—let's see what you've got",
                                "hands up—you asked for this",
                                "you're not walking away from that swing",
                                "come on then—bring it",
                                "guard up—right here on the corner",
                            ];
                            const TAIL: [&str; 2] = ["!", "!"];
                            compose(&OPEN, &CORE, &TAIL)
                        }
                    }
                }
            }
        }

        DialogueTopic::RoadRage => match turn_index {
            0 => {
                if raw_adult {
                    const OPEN: [&str; 4] = ["Hey! ", "What the hell—", "Move it! ", ""];
                    const CORE: [&str; 8] = [
                        "get your ass out of the lane—there's a damn crosswalk right there",
                        "you can't park your damn van in a live traffic lane",
                        "light's been green for ten damn seconds—put the phone down",
                        "watch where the hell you're stepping—nearly took off my mirror",
                        "move that damn truck—traffic's backed up half a block",
                        "who the hell taught you to cross a street like that",
                        "clear the damn intersection already",
                        "get the hell off the asphalt before you get clipped",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Hey! ", "Come on—", "Hello?! ", ""];
                    const CORE: [&str; 8] = [
                        "crosswalk's ten feet down—get out of the lane",
                        "you're blocking the whole street right here",
                        "green light—put the phone down and move",
                        "you can't just double-park in a live traffic lane",
                        "look before you step off the curb",
                        "move the van already, traffic's backed up half a block",
                        "clear the lane—we've all got places to be",
                        "wait for the walk signal before darting into traffic",
                    ];
                    const TAIL: [&str; 2] = ["!", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
            1 => {
                if actor.occupation == Occupation::DeliveryDriver {
                    if raw_adult {
                        const CORE: [&str; 4] = [
                            "Chill the hell out—I'm unloading crates for thirty seconds, go around!",
                            "Lay off the damn horn—hazards are on, two lanes are wide open!",
                            "Got twenty drops left on this damn block—take a breath and pass!",
                            "Screw your horn—I'll be out of your way in twenty seconds!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    } else {
                        const CORE: [&str; 4] = [
                            "Relax! I'm unloading for thirty seconds—go around!",
                            "Hazards are on—there's a whole open lane right beside me!",
                            "Two more boxes off the ramp and I'm pulling out—take a breath!",
                            "Lay off the horn, I'm working here—just merge left!",
                        ];
                        CORE[pick("c", CORE.len())].to_string()
                    }
                } else if raw_adult {
                    const CORE: [&str; 6] = [
                        "Slow your ass down—it's a city street, not a damn freeway!",
                        "Lay off the damn horn—I'm moving as fast as I can!",
                        "Chill the hell out—you almost clipped me in the crosswalk!",
                        "Screw you—honking isn't gonna clear the whole damn block!",
                        "Learn to use your damn brakes before yelling at pedestrians!",
                        "Watch your damn turn—pedestrians have the right of way!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
                    const CORE: [&str; 6] = [
                        "Slow down, it's a city street, not a freeway!",
                        "Lay off the horn, I'm already out of your way!",
                        "Pedestrians have the right of way—check your brakes!",
                        "Take a breath, pal—we're all stuck in the same traffic!",
                        "Relax! Honking isn't going to move the cars ahead of you!",
                        "Watch your turn—you nearly clipped the curb!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                }
            }
            _ => {
                if raw_adult {
                    const CORE: [&str; 4] = [
                        "Screw this—not worth catching a damn ticket over you!",
                        "Damn traffic turns everybody crazy out here!",
                        "Keep your ass moving—I'm done arguing!",
                        "Hell with this—green light, I'm out!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
                    const CORE: [&str; 4] = [
                        "Whatever—just watch the street next time!",
                        "Unbelievable—every single afternoon on this block.",
                        "Alright, fine—keep moving already.",
                        "Not worth my blood pressure—have a nice drive!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                }
            }
        },

        DialogueTopic::StreetBusker => {
            if rain_intensity >= 0.25 && actor.outdoors {
                const CORE: [&str; 5] = [
                    "Whoa—rain's coming down, gotta pack the guitar before the wood warps! Thanks everyone!",
                    "Looks like the Bay weather wins this set—catch you all when the sun's back!",
                    "Quick cover on the case—appreciate you all sticking around before the drizzle!",
                    "Saving the strings from the rain—see you back on the plaza tomorrow!",
                    "Thanks for listening in the mist—everybody get somewhere dry!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            } else if special_flag || turn_index == 0 {
                // Street performer warm patter / crowd interaction!
                const OPEN: [&str; 4] = ["", "Appreciate you all—", "Thank you, folks! ", "Good afternoon—"];
                const CORE: [&str; 8] = [
                    "this next one's an old San Francisco favorite",
                    "feel free to clap along if you know the rhythm",
                    "thanks for stopping by the plaza for a couple songs",
                    "taking requests if anybody's got a classic in mind",
                    "shoutout to everyone keeping the groove over there",
                    "really keeps the music alive out here on the block",
                    "let's bring the energy up for this chorus",
                    "best street audience in the Bay right here today",
                ];
                const TAIL: [&str; 2] = ["!", "."];
                compose(&OPEN, &CORE, &TAIL)
            } else if turn_index == 1 {
                if is_child {
                    const CORE: [&str; 4] = [
                        "Whoa, listen to that guitar—they're so good!",
                        "Can we stay for one more song?",
                        "Look how fast their fingers move on the strings!",
                        "Yay! That song was awesome!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
                    const OPEN: [&str; 4] = ["Whoa, ", "Honestly, ", "Love this—", ""];
                    const CORE: [&str; 8] = [
                        "they've got serious soul—listen to that groove",
                        "let me drop a couple bucks in the guitar case",
                        "always love catching live music on the walk home",
                        "that chord change was so clean—great tone",
                        "makes the whole plaza feel alive when someone's playing",
                        "way better than listening to my headphones today",
                        "stopped in my tracks the second I heard that riff",
                        "this neighborhood always has hidden talent on the corner",
                    ];
                    const TAIL: [&str; 2] = ["!", "."];
                    compose(&OPEN, &CORE, &TAIL)
                }
            } else {
                const CORE: [&str; 5] = [
                    "Play one more before you wrap up!",
                    "Right? Best spot on the block on a sunny afternoon.",
                    "Bravo! Thanks for brightening up the commute!",
                    "Alright, gotta run—enjoy the rest of the set!",
                    "Definitely tipping for that encore!",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        }

        DialogueTopic::UnhousedExchange => match turn_index {
            0 => {
                if rain_intensity >= 0.25 {
                    const OPEN: [&str; 4] = ["Hey friend—", "Morning—", "Careful out there—", ""];
                    const CORE: [&str; 6] = [
                        "plenty of dry room under this awning if you need out of the rain",
                        "rain's coming down sideways today—glad this overhang stays dry",
                        "stay dry out here, looks like a real squall rolling off the bay",
                        "good shelter spot right here until the heavy stuff passes",
                        "mind the puddle by the curb—sidewalk's slick today",
                        "hope you've got a warm coat for this breeze",
                    ];
                    const TAIL: [&str; 2] = [".", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                } else {
                    const OPEN: [&str; 4] = ["Morning—", "Hey friend, ", "Good afternoon—", ""];
                    const CORE: [&str; 8] = [
                        "stay warm out there, that bay breeze is picking up",
                        "happen to have a spare dollar or a hot coffee today",
                        "nice seeing folks smile walking down this block",
                        "mind the cart edge—keeping the sidewalk clear for everyone",
                        "hope your day's treating you kindly out here",
                        "sun feels pretty good on this side of the street today",
                        "any spare change for a warm meal down at the deli",
                        "quiet afternoon on the corner—hope work's going smoothly",
                    ];
                    let o = OPEN[pick("o", OPEN.len())];
                    let idx = pick("c", CORE.len());
                    let t = if idx == 1 || idx == 6 { "?" } else { "." };
                    join_parts(o, CORE[idx], t)
                }
            }
            1 => {
                if actor.schedule_pressure > 0.65 {
                    const CORE: [&str; 5] = [
                        "Sorry, no cash on me today—take care out there, though.",
                        "Running late for my shift, sorry friend—hope you have a good afternoon.",
                        "Only carrying my transit card today, sorry—stay warm out here.",
                        "Wish I had cash on me—stay safe on this block, alright?",
                        "No change in my pocket today, sorry—hope the weather holds up for you.",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                } else {
                    const OPEN: [&str; 4] = ["Here you go—", "Morning! ", "Of course—", ""];
                    const CORE: [&str; 8] = [
                        "grab yourself something hot at the corner cafe",
                        "I've got an extra warm coffee right here if you'd like it",
                        "stay warm out here today—glad you found a good spot",
                        "here's a few bucks—take good care of yourself, alright",
                        "picked up an extra sandwich from the deli if you're hungry",
                        "stay dry under that overhang till the clouds clear",
                        "hope the rest of your afternoon stays peaceful out here",
                        "always happy to help a neighbor—have a warm day",
                    ];
                    const TAIL: [&str; 2] = [".", "!"];
                    compose(&OPEN, &CORE, &TAIL)
                }
            }
            _ => {
                const CORE: [&str; 6] = [
                    "Really appreciate you—have a good rest of your day.",
                    "All good, no worries at all—stay safe out there.",
                    "Thank you kindly—take good care of yourself.",
                    "Appreciate the kindness—hope your week goes well.",
                    "Means a lot, truly—enjoy the walk home.",
                    "No problem at all—have a blessed afternoon.",
                ];
                CORE[pick("c", CORE.len())].to_string()
            }
        },

        DialogueTopic::CrimeAftermathGossip => {
            let stage = crime_stage.or(recent_memory).unwrap_or("");
            let is_robbery = stage.contains("robbery") || stage.contains("store") || stage.contains("market");
            let is_carjack = stage.contains("carjack") || stage.contains("car_stolen") || stage.contains("vehicle");
            let is_brawl = stage.contains("brawl") || stage.contains("shove") || stage.contains("fight");

            match turn_index {
                0 => {
                    if is_robbery {
                        const OPEN: [&str; 5] = ["Did you hear? ", "Whoa—", "No way—", "Hey, ", ""];
                        const CORE: [&str; 8] = [
                            "somebody just robbed Bay Market two blocks back",
                            "cops are flying toward Bay Market—someone held up the register",
                            "my friend was inside the market when a robber hit the till",
                            "shoppers were pouring straight out of Bay Market five minutes ago",
                            "heard the cashier hit the silent alarm during a robbery down the street",
                            "whole corner outside the market cleared out when sirens rolled up",
                            "someone actually tried holding up the grocery store in broad daylight",
                            "people down the block said everybody dove behind the aisles",
                        ];
                        const TAIL: [&str; 2] = ["!", "—wild."];
                        compose(&OPEN, &CORE, &TAIL)
                    } else if is_carjack {
                        const OPEN: [&str; 5] = ["No way—", "Did you hear? ", "Whoa—", "Hey, ", ""];
                        const CORE: [&str; 8] = [
                            "somebody just carjacked a driver right off Market two blocks ago",
                            "heard tires screeching—apparently they pulled a guy right out of his car",
                            "whole corner saw a carjacker take off downtown a couple minutes back",
                            "everyone's buzzing about that carjacking—driver barely cleared the curb",
                            "passenger literally had to bail out the side door while it was rolling",
                            "police cruisers went tearing down the avenue after a stolen sedan",
                            "someone boosted an occupied car right at the red light back there",
                            "half the sidewalk called 911 when that driver got yanked out",
                        ];
                        const TAIL: [&str; 2] = ["!", "—unreal."];
                        compose(&OPEN, &CORE, &TAIL)
                    } else if is_brawl {
                        const OPEN: [&str; 5] = ["Did you see that? ", "Whoa—", "Hey, ", "Man, ", ""];
                        const CORE: [&str; 8] = [
                            "two guys got into a full-on brawl two blocks back by the corner",
                            "somebody started shoving people down the block and it turned into fists",
                            "half the sidewalk stopped to film a street fight two blocks over",
                            "heard sirens heading to the corner after a huge fight outside the cafe",
                            "whole crowd backed up into the street when punches started flying",
                            "someone tried breaking up a sidewalk brawl and nearly got clipped",
                            "word down the block is two rivals went straight at it by the bus stop",
                            "never seen a shoulder bump escalate into a full fight that fast",
                        ];
                        const TAIL: [&str; 2] = ["!", "—crazy."];
                        compose(&OPEN, &CORE, &TAIL)
                    } else {
                        const OPEN: [&str; 5] = ["Did you hear? ", "Whoa—", "Hey, ", "Man, ", ""];
                        const CORE: [&str; 8] = [
                            "sirens went flying past—somebody snatched a bag and sprinted down the block",
                            "word travels fast—everyone's talking about the commotion two blocks back",
                            "police just rolled past with lights on—sounds like things got wild down there",
                            "heard folks yelling around the corner before half the crowd scattered",
                            "everyone coming up the hill is talking about what just happened down the street",
                            "two cruisers flew through the intersection a minute ago—must've been big",
                            "somebody caused a massive scene two blocks back before taking off",
                            "neighborhood chat's already lighting up about what went down back there",
                        ];
                        const TAIL: [&str; 2] = ["!", "."];
                        compose(&OPEN, &CORE, &TAIL)
                    }
                }
                1 => {
                    const OPEN: [&str; 5] = ["Wait, seriously?! ", "No way—", "Right?! ", "Whoa—", ""];
                    const CORE: [&str; 8] = [
                        "right here in the middle of the afternoon",
                        "I was literally just about to walk down that exact block",
                        "is everyone alright? That explains all the sirens just now",
                        "thought I heard people shouting a couple minutes ago",
                        "glad I took the side street instead of cutting past the corner",
                        "my coworker literally just texted me the same thing",
                        "I wondered why everyone started walking twice as fast up the hill",
                        "unbelievable how fast a quiet street flips into chaos",
                    ];
                    const TAIL: [&str; 2] = ["!", "?"];
                    compose(&OPEN, &CORE, &TAIL)
                }
                2 => {
                    const CORE: [&str; 6] = [
                        "Sounds like nobody got badly hurt, just everyone rattled.",
                        "Half the block called 911 at once, so police got there quick.",
                        "Definitely keeping my head on a swivel walking home today.",
                        "Crazy how fast a calm afternoon turns upside down out here.",
                        "Apparently a bunch of witnesses got clear video for the cops.",
                        "Let's grab coffee up this way instead of heading back down there.",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                }
                _ => {
                    const CORE: [&str; 5] = [
                        "Thanks for the heads-up—stay safe walking home!",
                        "Yeah, let's steer clear of that intersection for a bit.",
                        "Keep an eye out—catch you later!",
                        "Glad we're two blocks away from all that—take care!",
                        "Stay sharp out here, see you tomorrow!",
                    ];
                    CORE[pick("c", CORE.len())].to_string()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ID_NONE;
    use std::collections::HashSet;

    pub(super) fn sample_actor(id: u32, pos: P2) -> DialogueActorInput {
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
    fn preview_player_greeting_does_not_commit_and_revalidates_on_wave() {
        let mut dir = DialogueDirector::new(99);
        let mut actor = sample_actor(7, [0., 0.]);
        let player = [1., 0., 1.];
        dir.preview_player_greeting(&actor, 0.);
        dir.preview_player_greeting(&actor, 1.);
        assert_eq!(dir.stats.prebuffers_emitted, 1);
        assert_eq!(dir.stats.utterances_emitted, 0);
        assert!(!dir.is_citizen_speaking(7, 1.));
        assert!(dir.recent_texts.is_empty() && dir.citizen_recent_texts.is_empty());
        assert!(dir.cooldowns.is_empty());
        let expected = dir.recent_events().next().unwrap().clone();
        assert!(expected.lookahead_prebuffer && !expected.exchange);
        actor.player_affinity = 0.75;
        dir.record_player_wave_response(&actor, player, 0.3, 2.);
        let spoken = dir.recent_events().last().unwrap();
        assert!(!spoken.lookahead_prebuffer);
        assert_eq!(spoken.text, expected.text);
        assert_eq!(spoken.voice_profile.voice_seed, expected.voice_profile.voice_seed);
        assert_eq!(spoken.emotion_tag, expected.emotion_tag);
        assert_eq!(dir.recent_texts.len(), 1);
        dir.preview_player_greeting(&actor, 7.);
        assert_eq!(dir.stats.prebuffers_emitted, 1);

        let mut hostile = DialogueDirector::new(99);
        hostile.preview_player_greeting(&actor, 0.);
        actor.player_affinity = -1.;
        hostile.record_player_wave_response(&actor, player, 0., 1.);
        let spoken = hostile.recent_events().last().unwrap();
        assert_eq!(spoken.topic, DialogueTopic::MemoryRecognition);
        assert_ne!(spoken.text, expected.text);
        hostile.preview_player_greeting(&actor, 12.);
        assert_eq!(hostile.stats.prebuffers_emitted, 1);
    }

    #[test]
    fn planned_opening_preserves_the_reply_and_cannot_supersede_an_active_exchange() {
        let mut dir = DialogueDirector::new(99);
        let actors = [sample_actor(7, [0., 0.]), sample_actor(8, [2., 0.])];
        let graph = RelationshipGraph::default();
        let step = |dir: &mut DialogueDirector, t: f64| {
            dir.step(
                &actors,
                &[],
                &[],
                &graph,
                [0.; 3],
                None,
                0.,
                10.,
                t,
                1. / 60.,
            );
        };
        dir.start_or_replace_conversation((7, 8), DialogueTopic::SmallTalk, None, 7, 3., 0.);
        step(&mut dir, 0.);
        assert!(
            dir.recent_events()
                .any(|ev| ev.speaker_id == 7 && ev.lookahead_prebuffer)
        );
        assert!(dir.pair_available(7, 8, 0.5));
        assert!(!dir.pair_available(8, 7, 0.5));
        dir.say_planned(
            &actors[0],
            (8, actors[1].eye_pos()),
            NpcVoiceProfile::from_id(7, 99),
            "Have you seen the new cafe?".into(),
            "warm",
            0.5,
        );
        assert!(!dir.pair_available(8, 7, 0.6));
        assert!(!dir.pair_available(7, 8, 0.6));
        let mut live = Vec::new();
        for frame in 31..=300 {
            step(&mut dir, frame as f64 / 60.);
            for event in dir
                .recent_events()
                .filter(|ev| !ev.lookahead_prebuffer && ev.listener_id.is_some())
            {
                let turn = (
                    event.speaker_id,
                    event.listener_id,
                    event.turn_index,
                    event.pre_authored_by_llm,
                );
                if live.last() != Some(&turn) {
                    live.push(turn);
                }
            }
        }
        assert!(
            live.starts_with(&[(7, Some(8), 0, true), (8, Some(7), 1, false)]),
            "{live:?}"
        );
        assert_eq!(live.iter().filter(|turn| turn.2 == 0).count(), 1);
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

    fn contains_whole_word(text: &str, needles: &[&str]) -> Option<String> {
        for raw_word in text.split(|c: char| !c.is_ascii_alphabetic()) {
            if raw_word.is_empty() {
                continue;
            }
            let lower = raw_word.to_ascii_lowercase();
            if needles.iter().any(|&n| n == lower) {
                return Some(lower);
            }
        }
        None
    }

    #[test]
    fn all_topics_everyday_vs_raw_street_separation_and_zero_slurs() {
        const RAW_MARKERS: &[&str] = &[
            "hell", "damn", "bullshit", "crap", "ass", "screw", "freaking", "bastard", "pissed",
            "shit", "fuck", "bitch",
        ];
        // Guard strictly against slurs and hate speech (stored reversed so no raw slur literals appear in source).
        const REVERSED_SLUR_GUARD: &[&str] = &[
            "reggin", "aggin", "toggaf", "gaf", "drater", "dedrater", "cips", "knihc", "ekik",
            "kcabtew", "ynnart", "ekyd", "tuls", "erohw", "tnuc",
        ];
        let slur_guard_owned: Vec<String> = REVERSED_SLUR_GUARD
            .iter()
            .map(|s| s.chars().rev().collect())
            .collect();
        let slur_guard: Vec<&str> = slur_guard_owned.iter().map(String::as_str).collect();

        assert_eq!(DialogueTopic::ALL.len(), 27, "expected 14 original + 13 new DialogueTopic variants");

        let mut dir_everyday = DialogueDirector::new(2026);
        assert_eq!(dir_everyday.register(), DialogueRegister::Everyday);

        let mut dir_raw = DialogueDirector::new(2026);
        dir_raw.set_register(DialogueRegister::RawStreet);
        assert_eq!(dir_raw.register(), DialogueRegister::RawStreet);

        let mut conflict_differences = 0usize;
        let conflict_topics = [
            DialogueTopic::ShoveEscalation,
            DialogueTopic::CarjackingStruggle,
            DialogueTopic::CarjackingComply,
            DialogueTopic::StoreRobberyCashier,
            DialogueTopic::StoreRobberyCustomer,
            DialogueTopic::NpcBrawl,
            DialogueTopic::RoadRage,
            DialogueTopic::HostileArgument,
            DialogueTopic::BumpReaction,
        ];

        for &topic in DialogueTopic::ALL {
            assert!(!topic.as_str().is_empty());
            for turn in 0..=3u8 {
                for cid in 0..16u32 {
                    let mut a = sample_actor(cid, [0.0, 0.0]);
                    a.personality.volatility = if cid % 2 == 0 { 0.80 } else { 0.25 };
                    a.emotion.anger = if cid % 2 == 0 { 0.70 } else { 0.15 };
                    a.occupation = match cid % 6 {
                        0 => Occupation::OfficeWorker,
                        1 => Occupation::BaristaChef,
                        2 => Occupation::Cashier,
                        3 => Occupation::DeliveryDriver,
                        4 => Occupation::Student,
                        _ => Occupation::Retiree,
                    };
                    let v = NpcVoiceProfile::for_citizen(
                        cid,
                        2026,
                        a.age_group,
                        a.occupation,
                        a.personality,
                    );
                    let u_ev = dir_everyday.compose_utterance(
                        cid,
                        Some(cid + 100),
                        &v,
                        &a,
                        topic,
                        turn,
                        emotion_tag_for(&a, topic, 0.0),
                        "neighbor",
                        None,
                        None,
                        0.0,
                        "san_francisco_sidewalk",
                        cid % 4 == 3,
                        10.0 + cid as f64 * 0.1,
                    );
                    let u_raw = dir_raw.compose_utterance(
                        cid,
                        Some(cid + 100),
                        &v,
                        &a,
                        topic,
                        turn,
                        emotion_tag_for(&a, topic, 0.0),
                        "neighbor",
                        None,
                        None,
                        0.0,
                        "san_francisco_sidewalk",
                        cid % 4 == 3,
                        10.0 + cid as f64 * 0.1,
                    );

                    assert!(!u_ev.text.trim().is_empty(), "empty Everyday line on {topic:?} t={turn}");
                    assert!(!u_raw.text.trim().is_empty(), "empty RawStreet line on {topic:?} t={turn}");
                    assert!(
                        !u_ev.text.ends_with("..") || u_ev.text.ends_with("..."),
                        "malformed punctuation in {:?}",
                        u_ev.text
                    );

                    if let Some(bad) = contains_whole_word(&u_ev.text, RAW_MARKERS) {
                        panic!(
                            "Everyday register must stay free of raw profanity ({bad:?}) on {topic:?} t={turn}: {:?}",
                            u_ev.text
                        );
                    }
                    if let Some(slur) = contains_whole_word(&u_ev.text, &slur_guard) {
                        panic!("Forbidden slur token {slur:?} found in Everyday line: {:?}", u_ev.text);
                    }
                    if let Some(slur) = contains_whole_word(&u_raw.text, &slur_guard) {
                        panic!("Forbidden slur token {slur:?} found in RawStreet line: {:?}", u_raw.text);
                    }

                    if conflict_topics.contains(&topic) && u_ev.text != u_raw.text {
                        conflict_differences += 1;
                    }

                    // Verify register is embedded accurately in SLM JSON context.
                    let j_ev: serde_json::Value = serde_json::from_str(&u_ev.slm_context_json).unwrap();
                    let j_raw: serde_json::Value = serde_json::from_str(&u_raw.slm_context_json).unwrap();
                    assert_eq!(j_ev["register"], "everyday");
                    assert_eq!(j_raw["register"], "raw_street");
                }
            }
        }
        assert!(
            conflict_differences >= 200,
            "RawStreet must materially differ from Everyday on conflict topics, got {conflict_differences} diffs"
        );

        // Verify children NEVER emit adult profanity even when RawStreet is enabled.
        for cid in 0..25u32 {
            let mut child = sample_actor(cid, [0.0, 0.0]);
            child.age_group = AgeGroup::Child;
            child.personality.volatility = 0.90;
            let v = NpcVoiceProfile::for_citizen(cid, 2026, AgeGroup::Child, Occupation::Student, child.personality);
            for &topic in &[
                DialogueTopic::ShoveEscalation,
                DialogueTopic::CarjackingStruggle,
                DialogueTopic::CarjackingComply,
                DialogueTopic::CornerHangout,
            ] {
                for turn in 0..=2u8 {
                    let u = dir_raw.compose_utterance(
                        cid,
                        None,
                        &v,
                        &child,
                        topic,
                        turn,
                        "panicked",
                        "stranger",
                        None,
                        None,
                        0.0,
                        "san_francisco_sidewalk",
                        false,
                        5.0,
                    );
                    assert!(
                        contains_whole_word(&u.text, RAW_MARKERS).is_none(),
                        "Child speaker must never emit raw profanity: {:?}",
                        u.text
                    );
                }
            }
        }
    }

    #[test]
    fn fifty_citizens_non_repetition_across_street_and_crime_banks() {
        let cases: &[(DialogueTopic, u8, usize)] = &[
            (DialogueTopic::CornerHangout, 0, 36),
            (DialogueTopic::ShoveEscalation, 0, 36),
            (DialogueTopic::ShoveEscalation, 1, 36),
            (DialogueTopic::ShoveEscalation, 2, 34),
            (DialogueTopic::CarjackingStruggle, 0, 34),
            (DialogueTopic::CarjackingComply, 0, 32),
            (DialogueTopic::StoreRobberyCashier, 0, 32),
            (DialogueTopic::StoreRobberyCustomer, 0, 30),
            (DialogueTopic::Witness911Call, 0, 30),
            (DialogueTopic::SmokeBreak, 0, 34),
            (DialogueTopic::NpcBrawl, 3, 30),
            (DialogueTopic::CrimeAftermathGossip, 0, 32),
        ];

        for &(topic, turn, min_unique) in cases {
            let mut dir = DialogueDirector::new(7777);
            let mut unique = HashSet::new();
            for cid in 0..50u32 {
                let mut a = sample_actor(cid, [cid as f64 * 0.2, 0.0]);
                a.personality.volatility = 0.65;
                a.occupation = match cid % 4 {
                    0 => Occupation::OfficeWorker,
                    1 => Occupation::BaristaChef,
                    2 => Occupation::Cashier,
                    _ => Occupation::Student,
                };
                let v = NpcVoiceProfile::for_citizen(cid, 7777, a.age_group, a.occupation, a.personality);
                let u = dir.compose_utterance(
                    cid,
                    Some(cid + 100),
                    &v,
                    &a,
                    topic,
                    turn,
                    emotion_tag_for(&a, topic, 0.0),
                    "friend",
                    None,
                    None,
                    0.0,
                    "san_francisco_sidewalk",
                    topic == DialogueTopic::NpcBrawl && turn == 3,
                    1.0 + cid as f64 * 0.05,
                );
                unique.insert(u.text);
            }
            assert!(
                unique.len() >= min_unique,
                "expected >= {min_unique} unique lines across 50 citizens for {topic:?} turn {turn}, got {}",
                unique.len()
            );
        }
    }

    #[test]
    fn shove_escalation_ladder_turns_zero_to_two_and_barge_in() {
        let mut dir = DialogueDirector::new(4242);
        dir.set_register(DialogueRegister::RawStreet);

        let mut target = sample_actor(15, [2.0, 0.0]);
        target.personality.volatility = 0.78;
        target.emotion.anger = 0.65;

        // First put the citizen mid-sentence in a relaxed corner hangout!
        let hangout_ev = dir
            .emit_story_line(
                &target,
                &StoryDialogueRequest {
                    topic: DialogueTopic::CornerHangout,
                    story_kind: "corner_hangout",
                    listener_id: Some(16),
                    partner_pos: [3.2, 1.6, 0.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                10.0,
            )
            .expect("hangout opener must emit");
        assert!(!hangout_ev.interrupt_speaker);
        assert!(dir.is_citizen_speaking(15, 10.2));

        // 1st shove (turn 0): immediately interrupts mid-sentence hangout!
        let shove0 = dir
            .emit_crime_line(
                &target,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::ShoveEscalation,
                    crime_stage: "shove_recoil",
                    escalation_level: 0,
                    event_pos: [1.2, 0.0, 0.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                10.3,
            )
            .expect("1st shove must emit");
        assert!(shove0.interrupt_speaker, "1st shove must barge in on mid-sentence chat");
        assert_eq!(shove0.turn_index, 0);
        assert_eq!(shove0.priority, PRIORITY_BARGE_IN);
        assert_eq!(shove0.emotion_tag, EMOTION_SHOVE_FURIOUS);

        // 2nd shove (turn 1): heated warning/push-back!
        let shove1 = dir
            .emit_crime_line(
                &target,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::ShoveEscalation,
                    crime_stage: "push_back",
                    escalation_level: 1,
                    event_pos: [1.2, 0.0, 0.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                11.0,
            )
            .expect("2nd shove must emit");
        assert!(shove1.interrupt_speaker);
        assert_eq!(shove1.turn_index, 1);
        assert_eq!(shove1.priority, PRIORITY_BARGE_IN);
        assert_eq!(shove1.emotion_tag, EMOTION_SHOVE_FURIOUS);
        assert_ne!(shove1.text, shove0.text);

        // 3rd shove (turn 2): full brawl roar at PRIORITY_EMERGENCY!
        let shove2 = dir
            .emit_crime_line(
                &target,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::ShoveEscalation,
                    crime_stage: "melee_brawl",
                    escalation_level: 2,
                    event_pos: [1.2, 0.0, 0.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                11.8,
            )
            .expect("3rd shove brawl roar must emit");
        assert_eq!(shove2.turn_index, 2);
        assert_eq!(shove2.priority, PRIORITY_EMERGENCY);
        assert_eq!(shove2.emotion_tag, EMOTION_BRAWL_AGGRESSIVE);
        let parsed: serde_json::Value = serde_json::from_str(&shove2.slm_context_json).unwrap();
        assert_eq!(parsed["register"], "raw_street");
        assert_eq!(parsed["crime_stage"], "melee_brawl");
        assert_eq!(parsed["escalation_level"], 2);
        assert_eq!(dir.stats.crime_lines_emitted, 3);
        assert!(dir.stats.barge_in_interrupts >= 3);
    }

    #[test]
    fn corner_hangout_multi_turn_back_and_forth_and_backchannels() {
        let mut dir = DialogueDirector::new(3131);
        let crew: Vec<DialogueActorInput> = (0..4u32)
            .map(|i| {
                let mut a = sample_actor(100 + i, [2.0 + i as f64 * 0.6, 0.0]);
                a.emotion.valence = 0.45;
                a.personality.sociability = 0.85;
                a
            })
            .collect();

        let mut last_line: Option<String> = None;
        let mut emitted = Vec::new();
        for turn in 0..=4u8 {
            let speaker = &crew[(turn as usize) % crew.len()];
            let listener = &crew[((turn as usize) + 1) % crew.len()];
            let ev = dir
                .emit_story_line(
                    speaker,
                    &StoryDialogueRequest {
                        topic: DialogueTopic::CornerHangout,
                        story_kind: "corner_hangout",
                        listener_id: Some(listener.citizen_id),
                        partner_pos: [listener.pos[0], 1.6, listener.pos[1]],
                        partner_last_line: last_line.as_deref(),
                        relationship: "friend",
                        turn_index: turn,
                        listener_pos: [0.0, 0.0, 0.0],
                        ..Default::default()
                    },
                    20.0 + turn as f64 * 3.5,
                )
                .expect("each hangout turn must emit");
            assert_eq!(ev.topic, DialogueTopic::CornerHangout);
            assert_eq!(ev.turn_index, turn);
            assert_eq!(ev.emotion_tag, EMOTION_RELAXED_CORNER_LAUGH);
            let j: serde_json::Value = serde_json::from_str(&ev.slm_context_json).unwrap();
            assert_eq!(j["active_story"], "corner_hangout");
            if let Some(prev) = &last_line {
                assert_eq!(j["partner_last_line"].as_str(), Some(prev.as_str()));
            }
            last_line = Some(ev.text.clone());
            emitted.push(ev);
        }

        assert_eq!(emitted.len(), 5);
        assert_eq!(dir.stats.story_lines_emitted, 5);

        // Verify short natural backchannels appear across turn 3/4 speakers!
        let mut saw_short_backchannel = false;
        for cid in 0..40u32 {
            let a = sample_actor(cid, [1.0, 0.0]);
            let v = NpcVoiceProfile::from_id(cid, 3131);
            let u = dir.compose_utterance(
                cid,
                Some(cid + 1),
                &v,
                &a,
                DialogueTopic::CornerHangout,
                3,
                EMOTION_RELAXED_CORNER_LAUGH,
                "friend",
                None,
                None,
                0.0,
                "neighborhood_corner_hangout",
                false,
                40.0 + cid as f64 * 0.1,
            );
            if u.text.split_whitespace().count() <= 3 {
                saw_short_backchannel = true;
                break;
            }
        }
        assert!(saw_short_backchannel, "CornerHangout turn 3 must include crisp short backchannel replies");
    }

    #[test]
    fn witness_911_call_high_priority_location_covert_and_barge_in() {
        let mut dir = DialogueDirector::new(9110);
        let shopper = sample_actor(50, [3.0, 2.0]);
        let witness = sample_actor(51, [5.0, -1.0]);
        let brawl_caller = sample_actor(52, [4.0, 1.0]);

        // Put `witness` mid-sentence so 911 call proves barge-in!
        let _ = dir.emit_story_line(
            &witness,
            &StoryDialogueRequest {
                topic: DialogueTopic::SmokeBreak,
                story_kind: "smoke_break",
                listener_pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            5.0,
        );
        assert!(dir.is_citizen_speaking(51, 5.1));

        // 1. Urgent open-street carjacking 911 call on Market Street.
        let carjack_911 = dir
            .emit_911_call(
                &witness,
                &Witness911Request {
                    crime_kind: "carjacking",
                    location_label: "Market",
                    incident_pos: [7.0, 0.0, -2.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    covert_whisper: false,
                    turn_index: 0,
                    severity: 0.92,
                    rain_intensity: 0.0,
                },
                5.3,
            )
            .expect("carjacking 911 call must emit");
        assert_eq!(carjack_911.priority, PRIORITY_EMERGENCY);
        assert_eq!(carjack_911.topic, DialogueTopic::Witness911Call);
        assert_eq!(carjack_911.emotion_tag, "panicked");
        assert!(carjack_911.interrupt_speaker, "911 call must interrupt mid-sentence smoke break");
        assert!(
            carjack_911.text.contains("Market"),
            "carjacking 911 report must ground on location label, got {:?}",
            carjack_911.text
        );
        let j1: serde_json::Value = serde_json::from_str(&carjack_911.slm_context_json).unwrap();
        assert_eq!(j1["active_story"], "witness_911_call");
        assert_eq!(j1["crime_stage"], "carjacking");
        assert_eq!(j1["escalation_level"], 3);
        assert_eq!(j1["relationship"], "dispatcher_911");

        // Duplicate turn-0 call within cooldown is suppressed; turn-1 follow-up is allowed!
        assert!(
            dir.emit_911_call(
                &witness,
                &Witness911Request {
                    crime_kind: "carjacking",
                    location_label: "Market",
                    listener_pos: [0.0, 0.0, 0.0],
                    turn_index: 0,
                    ..Default::default()
                },
                6.0,
            )
            .is_none(),
            "duplicate turn-0 911 call within cooldown must be deduped"
        );
        let follow = dir
            .emit_911_call(
                &witness,
                &Witness911Request {
                    crime_kind: "carjacking",
                    location_label: "Market",
                    listener_pos: [0.0, 0.0, 0.0],
                    turn_index: 1,
                    ..Default::default()
                },
                8.5,
            )
            .expect("turn-1 911 follow-up must emit");
        assert_eq!(follow.turn_index, 1);
        assert_eq!(follow.priority, PRIORITY_EMERGENCY);

        // 2. Covert whispered 911 call inside Bay Market during store robbery!
        let robbery_911 = dir
            .emit_911_call(
                &shopper,
                &Witness911Request {
                    crime_kind: "store_robbery",
                    location_label: "Bay Market",
                    incident_pos: [3.0, 0.0, 0.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    covert_whisper: true,
                    turn_index: 0,
                    severity: 0.95,
                    rain_intensity: 0.0,
                },
                6.0,
            )
            .expect("covert Bay Market 911 whisper must emit");
        assert_eq!(robbery_911.priority, PRIORITY_EMERGENCY);
        assert_eq!(robbery_911.emotion_tag, EMOTION_WHISPERED_911);
        assert!(
            robbery_911.text.contains("Bay Market"),
            "store robbery 911 call must name Bay Market, got {:?}",
            robbery_911.text
        );

        // 3. Street brawl 911 call.
        let brawl_911 = dir
            .emit_911_call(
                &brawl_caller,
                &Witness911Request {
                    crime_kind: "street_brawl",
                    location_label: "the corner",
                    incident_pos: [6.0, 0.0, 2.0],
                    listener_pos: [0.0, 0.0, 0.0],
                    covert_whisper: false,
                    turn_index: 0,
                    severity: 0.70,
                    rain_intensity: 0.0,
                },
                7.0,
            )
            .expect("street brawl 911 call must emit");
        assert_eq!(brawl_911.priority, PRIORITY_EMERGENCY);
        assert!(brawl_911.text.contains("the corner"));
        assert_eq!(dir.stats.calls_911_emitted, 4);
    }

    #[test]
    fn carjacking_robbery_brawl_and_story_helpers_cover_roles_culling_and_nods() {
        let mut dir = DialogueDirector::new(6060);
        let driver = sample_actor(20, [4.0, 0.0]);
        let passenger = sample_actor(21, [4.5, 1.0]);
        let cashier = sample_actor(22, [3.0, 0.0]);
        let shopper = sample_actor(23, [3.5, 2.0]);
        let far_npc = sample_actor(24, [80.0, 80.0]);

        // Distance culling works cleanly on all three helpers.
        assert!(
            dir.emit_story_line(
                &far_npc,
                &StoryDialogueRequest {
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                1.0,
            )
            .is_none()
        );
        assert!(
            dir.emit_crime_line(
                &far_npc,
                &CrimeDialogueRequest {
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                1.0,
            )
            .is_none()
        );
        assert!(
            dir.emit_911_call(
                &far_npc,
                &Witness911Request {
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                1.0,
            )
            .is_none()
        );

        // Carjacking: driver struggle + passenger bailout + terrified compliance.
        let cj_drv = dir
            .emit_crime_line(
                &driver,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::CarjackingStruggle,
                    crime_stage: "carjack_pull_out",
                    escalation_level: 0,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                2.0,
            )
            .unwrap();
        assert_eq!(cj_drv.emotion_tag, EMOTION_CARJACK_PANIC);
        assert_eq!(cj_drv.priority, PRIORITY_EMERGENCY);

        let cj_pass = dir
            .emit_crime_line(
                &passenger,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::CarjackingStruggle,
                    crime_stage: "carjack_passenger_bail",
                    escalation_level: 0,
                    is_secondary_role: true,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                2.2,
            )
            .unwrap();
        assert_eq!(cj_pass.emotion_tag, EMOTION_CARJACK_PANIC);
        assert_ne!(cj_drv.text, cj_pass.text);

        let cj_comply = dir
            .emit_crime_line(
                &driver,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::CarjackingComply,
                    crime_stage: "carjack_comply_armed",
                    escalation_level: 1,
                    is_armed_threat: true,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                4.0,
            )
            .unwrap();
        assert_eq!(cj_comply.emotion_tag, EMOTION_TERRIFIED_ROBBERY);

        // Store robbery: cashier hands-up -> silent alarm whisper -> rare defiant clerk.
        let rob_hands = dir
            .emit_crime_line(
                &cashier,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::StoreRobberyCashier,
                    crime_stage: "robbery_hands_up",
                    escalation_level: 0,
                    listener_id: Some(shopper.citizen_id),
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                5.0,
            )
            .unwrap();
        assert_eq!(rob_hands.emotion_tag, EMOTION_TERRIFIED_ROBBERY);
        // Listener in an active robbery crisis must NEVER perform warm friendly nodding!
        let ov = dir.cue_overlay_for(shopper.citizen_id, 5.3);
        assert_eq!(ov.listening_nod, 0.0, "listener must not nod warmly during a robbery");

        let rob_alarm = dir
            .emit_crime_line(
                &cashier,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::StoreRobberyCashier,
                    crime_stage: "robbery_silent_alarm",
                    escalation_level: 1,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                7.0,
            )
            .unwrap();
        assert_eq!(rob_alarm.emotion_tag, EMOTION_WHISPERED_911);

        let rob_defy = dir
            .emit_crime_line(
                &cashier,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::StoreRobberyCashier,
                    crime_stage: "robbery_defiant",
                    escalation_level: 2,
                    is_secondary_role: true,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                9.0,
            )
            .unwrap();
        assert_eq!(rob_defy.emotion_tag, EMOTION_SHOVE_FURIOUS);

        // Store robbery shopper: cover + covert aisle hide.
        let cust_cover = dir
            .emit_crime_line(
                &shopper,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::StoreRobberyCustomer,
                    crime_stage: "robbery_shopper_cover",
                    escalation_level: 0,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                5.1,
            )
            .unwrap();
        assert_eq!(cust_cover.emotion_tag, EMOTION_TERRIFIED_ROBBERY);

        let cust_hide = dir
            .emit_crime_line(
                &shopper,
                &CrimeDialogueRequest {
                    topic: DialogueTopic::StoreRobberyCustomer,
                    crime_stage: "robbery_shopper_covert",
                    escalation_level: 3,
                    is_secondary_role: true,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                8.0,
            )
            .unwrap();
        assert_eq!(cust_hide.emotion_tag, EMOTION_WHISPERED_911);

        // Autonomous NPC brawl + bystander + RoadRage + StreetBusker (rain packup) + Unhoused + AftermathGossip.
        let b_fight = dir
            .emit_story_line(
                &driver,
                &StoryDialogueRequest {
                    topic: DialogueTopic::NpcBrawl,
                    story_kind: "npc_brawl",
                    turn_index: 2,
                    escalation_level: 2,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                12.0,
            )
            .unwrap();
        assert_eq!(b_fight.emotion_tag, EMOTION_BRAWL_AGGRESSIVE);
        assert_eq!(b_fight.priority, PRIORITY_BARGE_IN);

        let b_watch = dir
            .emit_story_line(
                &passenger,
                &StoryDialogueRequest {
                    topic: DialogueTopic::NpcBrawl,
                    story_kind: "npc_brawl",
                    turn_index: 3,
                    escalation_level: 2,
                    is_bystander: true,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                12.4,
            )
            .unwrap();
        assert!(matches!(b_watch.emotion_tag, "startled" | "panicked"));

        let busker_rain = dir
            .emit_story_line(
                &cashier,
                &StoryDialogueRequest {
                    topic: DialogueTopic::StreetBusker,
                    story_kind: "street_busker",
                    rain_intensity: 0.60,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                15.0,
            )
            .unwrap();
        assert_eq!(busker_rain.emotion_tag, "wet_miserable");

        let unhoused = dir
            .emit_story_line(
                &shopper,
                &StoryDialogueRequest {
                    topic: DialogueTopic::UnhousedExchange,
                    story_kind: "unhoused_exchange",
                    turn_index: 1,
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                18.0,
            )
            .unwrap();
        assert_eq!(unhoused.topic, DialogueTopic::UnhousedExchange);

        let aftermath = dir
            .emit_story_line(
                &driver,
                &StoryDialogueRequest {
                    topic: DialogueTopic::CrimeAftermathGossip,
                    story_kind: "crime_aftermath",
                    crime_stage: Some("store_robbery"),
                    listener_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                22.0,
            )
            .unwrap();
        assert_eq!(aftermath.priority, PRIORITY_GOSSIP);
        let j_af: serde_json::Value = serde_json::from_str(&aftermath.slm_context_json).unwrap();
        assert_eq!(j_af["crime_stage"], "store_robbery");
        assert_eq!(j_af["active_story"], "crime_aftermath");

        // RoadRage persona-aware reply (delivery driver vs pedestrian) & deterministic replay.
        let run_road_rage = || {
            let mut d = DialogueDirector::new(8844);
            d.set_register(DialogueRegister::RawStreet);
            let mut deliv = sample_actor(31, [2.0, 0.0]);
            deliv.occupation = Occupation::DeliveryDriver;
            let ped = sample_actor(32, [3.0, 0.0]);
            let e0 = d
                .emit_story_line(
                    &ped,
                    &StoryDialogueRequest {
                        topic: DialogueTopic::RoadRage,
                        story_kind: "road_rage_spat",
                        turn_index: 0,
                        escalation_level: 1,
                        listener_pos: [0.0, 0.0, 0.0],
                        ..Default::default()
                    },
                    10.0,
                )
                .unwrap();
            let e1 = d
                .emit_story_line(
                    &deliv,
                    &StoryDialogueRequest {
                        topic: DialogueTopic::RoadRage,
                        story_kind: "road_rage_spat",
                        listener_id: Some(ped.citizen_id),
                        partner_last_line: Some(&e0.text),
                        turn_index: 1,
                        escalation_level: 1,
                        listener_pos: [0.0, 0.0, 0.0],
                        ..Default::default()
                    },
                    12.5,
                )
                .unwrap();
            (e0, e1)
        };
        let (rr_a0, rr_a1) = run_road_rage();
        let (rr_b0, rr_b1) = run_road_rage();
        assert_eq!(rr_a0, rr_b0, "RoadRage turn 0 must be bit-for-bit deterministic");
        assert_eq!(rr_a1, rr_b1, "RoadRage turn 1 must be bit-for-bit deterministic");
        assert_eq!(rr_a0.emotion_tag, EMOTION_SHOVE_FURIOUS);
        assert_eq!(rr_a1.emotion_tag, EMOTION_SHOVE_FURIOUS);
        assert_ne!(rr_a0.text, rr_a1.text);
    }
}
