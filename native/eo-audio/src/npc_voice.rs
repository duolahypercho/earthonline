//! (`--npc-voice`, opt-in, OFF by default) Real-time spatialized neural NPC voice
//! engine and sample-accurate 60 Hz 15-viseme lip-sync pipeline.
//!
//! Architecture:
//! - **Zero main-thread / audio-thread blocking:** All speech synthesis runs on a
//!   dedicated background worker thread (`eo-npc-voice`) spawned only when enabled.
//!   Decoded 48 kHz mono PCM (`Arc<[f32]>`) streams lock-free into [`crate::Mixer`]
//!   via `rtrb` rings, and finished buffers are reclaimed off the audio thread via
//!   a lock-free retire ring so the audio callback never allocates or deallocates.
//! - **3-Tier synthesis waterfall (never crashes offline or in CI):**
//!   - **Tier A (`VoiceBackendKind::NeuralWorker`):** Persistent Python JSON-lines
//!     worker (`native/tools/npc_voice_worker.py`) keeping a local VoiceDesign neural
//!     TTS model warm in RAM (plus optional OpenAI-compatible local SLM rewriting via
//!     `EO_NPC_LLM_URL`).
//!   - **Tier B (`VoiceBackendKind::MacOsSay`):** macOS expressive speech bridge via
//!     `say` with persona-matched voices, emotion rate/pitch modulation, and a
//!     pure-Rust outdoor vocal EQ/breath/dynamics DSP chain.
//!   - **Tier C (`VoiceBackendKind::PureRustFallback`):** Deterministic pure-Rust
//!     phoneme-driven 3-formant + fricative/plosive prosodic vocal synthesizer for
//!     CI, Linux, and deterministic unit tests.
//! - **3D street-scale acoustics:** Stereo binaural ITD + equal-power panning,
//!   `1.5 m .. 26 m` inverse-distance rolloff, speaker head-orientation directional
//!   low-pass cone, air absorption, and 14 ms (left-biased) / 27 ms (right-biased)
//!   3.5 kHz damped outdoor pavement/facade early reflections inside [`crate::Mixer`].
//! - **Per-utterance RMS loudness leveling:** Active-speech gated normalization to
//!   `-18 dBFS` ± emotion offset (`-23 dBFS` covert 911 whispers, `-14 dBFS` angry
//!   brawl/carjack shouts) with smooth `-1.5 dBFS` soft-clip protection.
//! - **Lookahead & frequent-bark LRU cache (32 clips default) & barge-in:**
//!   Pre-buffers nearby conversation turns ahead of earshot for 0 ms playback latency,
//!   shares short high-frequency street barks (`<= 5 words`) across citizens in the
//!   same `(voice_persona_bucket, emotion_tag, text)` key for 0.0 ms repeat synthesis,
//!   caps active simultaneous spatial NPC voices to 3, and performs clean 40 ms ramp
//!   barge-in cuts when urgent events interrupt a mid-sentence NPC.
//! - **60 Hz 15-viseme lip-sync (`SpeechVisemeFrame`):** Combines English
//!   grapheme-to-viseme rules, optional neural word spans, and real synthesized PCM
//!   envelope (`RMS`, zero-crossing sibilance, spectral tilt, syllable onset stress)
//!   indexed identically to `eo-agents::morphs` (`VI_SIL..VI_U`).

use crate::Engine;
use crate::spatial::{self, Listener};
use crate::stream::{NPC_VOICE_SLOTS, VoiceSlotMsg};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f32::consts::{PI, TAU};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

// ------------------------------------------------------------------ Canonical 15 visemes (matches eo-agents::morphs)

pub const VISEME_COUNT: usize = 15;
pub const VI_SIL: usize = 0;
pub const VI_PP: usize = 1;
pub const VI_FF: usize = 2;
pub const VI_TH: usize = 3;
pub const VI_DD: usize = 4;
pub const VI_KK: usize = 5;
pub const VI_CH: usize = 6;
pub const VI_SS: usize = 7;
pub const VI_NN: usize = 8;
pub const VI_RR: usize = 9;
pub const VI_AA: usize = 10;
pub const VI_E: usize = 11;
pub const VI_I: usize = 12;
pub const VI_O: usize = 13;
pub const VI_U: usize = 14;

/// Maximum simultaneous active spatial NPC voices (closest / highest priority).
pub const MAX_ACTIVE_NPC_VOICES: usize = 3;
/// Standard synthesized voice PCM rate, Hz.
pub const VOICE_SAMPLE_RATE: u32 = crate::NULL_RATE;
/// Precomputed viseme timeline cadence, Hz.
pub const VISEME_FPS: u32 = 60;
/// Smooth fade-in, fade-out, and barge-in interruption cut ramp, seconds.
pub const VOICE_FADE_S: f32 = 0.040;
/// Default in-RAM LRU pre-buffer clip cache capacity.
pub const DEFAULT_CACHE_CAPACITY: usize = 32;
/// Maximum word count eligible for shared frequent-bark RAM caching (`<= 5 words`).
pub const MAX_BARK_WORDS: usize = 5;
/// Soft-clip protection peak ceiling (`-1.5 dBFS`).
pub const VOICE_SOFT_CLIP_CEIL: f32 = 0.841_395;

// ------------------------------------------------------------------ Public API types

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoiceBackendKind {
    /// Automatic 3-tier waterfall: NeuralWorker -> MacOsSay -> PureRustFallback.
    #[default]
    Auto,
    /// Tier A: persistent Python JSON-lines neural VoiceDesign TTS worker.
    NeuralWorker,
    /// Tier B: macOS `say` speech bridge with outdoor vocal DSP conditioning.
    MacOsSay,
    /// Tier C: deterministic pure-Rust phoneme-driven formant/prosodic engine.
    PureRustFallback,
}

impl VoiceBackendKind {
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("EO_NPC_TTS_BACKEND").ok()?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "neural" | "tier_a" | "mlx" | "qwen" | "worker" => Some(Self::NeuralWorker),
            "say" | "macos" | "macos_say" | "tier_b" => Some(Self::MacOsSay),
            "rust" | "fallback" | "tier_c" | "procedural" => Some(Self::PureRustFallback),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NeuralWorker => "tier_a_neural",
            Self::MacOsSay => "tier_b_macos_say",
            Self::PureRustFallback => "tier_c_rust_fallback",
        }
    }
}

/// Deterministic per-citizen voice persona specification.
/// Mirrors `eo-sim::dialogue::NpcVoiceProfile` using plain data types.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceSpec {
    pub citizen_id: u32,
    /// Natural-language timbre descriptor for VoiceDesign neural TTS,
    /// e.g. `"warm hurried young woman, light breathy cadence"`.
    pub persona_desc: String,
    /// `"female"`, `"male"`, or `"neutral"` (empty derives deterministically from `citizen_id`).
    pub gender: String,
    /// `"young"`, `"adult"`, `"middle"`, or `"elder"` (empty derives from `citizen_id`).
    pub age_band: String,
    /// Base pitch multiplier (`0.75..=1.30`, default `1.0`).
    pub pitch_scale: f32,
    /// Speaking rate multiplier (`0.75..=1.35`, default `1.0`).
    pub speaking_rate: f32,
    /// Expressive prosodic dynamic range (`0.0..=1.0`, default `0.65`).
    pub expressiveness: f32,
}

impl Default for VoiceSpec {
    fn default() -> Self {
        Self {
            citizen_id: 0,
            persona_desc: "natural conversational San Francisco adult".into(),
            gender: String::new(),
            age_band: "adult".into(),
            pitch_scale: 1.0,
            speaking_rate: 1.0,
            expressiveness: 0.65,
        }
    }
}

impl VoiceSpec {
    /// Deterministic voice persona derived purely from a citizen id.
    pub fn for_citizen(citizen_id: u32) -> Self {
        let h = hash32(citizen_id ^ 0x5A17_C0DE);
        let female = (h & 1) == 0;
        let age_idx = ((h >> 1) % 4) as usize;
        let ages = ["young", "adult", "middle", "elder"];
        let textures_f = [
            "warm hurried young woman, light breathy cadence",
            "crisp articulate San Francisco woman, bright conversational tone",
            "grounded calm mezzo woman, relaxed West Coast rhythm",
            "expressive slightly raspy older woman, lively cadence",
        ];
        let textures_m = [
            "energetic young man, quick casual Bay Area cadence",
            "warm baritone adult man, steady grounded delivery",
            "dry slightly gravelly middle-aged man, brisk conversational pace",
            "weathered deep older man, measured reflective rhythm",
        ];
        let pitch_u = ((h >> 8) & 0xff) as f32 / 255.0;
        let rate_u = ((h >> 16) & 0xff) as f32 / 255.0;
        let expr_u = ((h >> 24) & 0xff) as f32 / 255.0;
        Self {
            citizen_id,
            persona_desc: if female { textures_f[age_idx] } else { textures_m[age_idx] }.into(),
            gender: if female { "female" } else { "male" }.into(),
            age_band: ages[age_idx].into(),
            pitch_scale: 0.90 + 0.20 * pitch_u,
            speaking_rate: 0.92 + 0.18 * rate_u,
            expressiveness: 0.45 + 0.45 * expr_u,
        }
    }

    fn effective_female(&self) -> bool {
        let g = self.gender.trim().to_ascii_lowercase();
        if g.starts_with('f') || g.contains("woman") {
            true
        } else if g.starts_with('m') || g.contains("man") {
            false
        } else {
            let p = self.persona_desc.to_ascii_lowercase();
            if p.contains("woman") || p.contains("female") || p.contains("girl") || p.contains("mezzo") || p.contains("soprano") {
                true
            } else if p.contains("man") || p.contains("male") || p.contains("baritone") || p.contains("tenor") {
                false
            } else {
                (hash32(self.citizen_id ^ 0x5A17_C0DE) & 1) == 0
            }
        }
    }
}

/// Spoken utterance request submitted to [`NpcVoiceRuntime`].
/// Maps 1:1 from `eo-sim::dialogue::DialogueEvent`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceRequest {
    pub utterance_id: u64,
    pub citizen_id: u32,
    pub text: String,
    pub voice: VoiceSpec,
    /// Emotion label (`"calm"`, `"warm"`, `"annoyed"`, `"startled"`, `"panicked"`,
    /// `"amused"`, `"rushed"`, `"wet_miserable"`, `"shove_furious"`,
    /// `"brawl_aggressive"`, `"terrified_robbery"`, `"carjack_panic"`,
    /// `"whispered_911"`, `"relaxed_corner_laugh"`).
    pub emotion_tag: String,
    /// Emotional arousal (`0..=1`).
    pub arousal: f32,
    /// Emotional anger (`0..=1`).
    pub anger: f32,
    /// Emotional valence (`-1..=1`).
    pub valence: f32,
    /// Physical exertion / breathlessness (`0..=1`).
    pub exertion: f32,
    /// World position, metres (`x` east, `y` up, `z` south).
    pub world_pos: [f32; 3],
    /// World velocity, m/s.
    pub world_vel: [f32; 3],
    /// Speaker head yaw in radians (`atan2(dx, dz)`).
    pub speaker_yaw: f32,
    /// Arbitration priority (`0..=7`).
    pub priority: u8,
    /// If true, synthesize asynchronously into the LRU cache without playing yet.
    pub lookahead_prebuffer: bool,
    /// If true, barge-in: cut any active utterance from `citizen_id` in 40 ms and play urgently.
    pub interrupt_speaker: bool,
    /// Simulation clock timestamp when queued, seconds.
    pub sim_time_s: f64,
    /// Optional structured JSON payload for optional local SLM (`EO_NPC_LLM_URL`) rewriting.
    pub slm_context_json: Option<String>,
}

impl Default for VoiceRequest {
    fn default() -> Self {
        Self {
            utterance_id: 1,
            citizen_id: 1,
            text: String::new(),
            voice: VoiceSpec::default(),
            emotion_tag: "calm".into(),
            arousal: 0.25,
            anger: 0.0,
            valence: 0.1,
            exertion: 0.0,
            world_pos: [0.0, 1.6, 2.5],
            world_vel: [0.0; 3],
            speaker_yaw: PI,
            priority: 3,
            lookahead_prebuffer: false,
            interrupt_speaker: false,
            sim_time_s: 0.0,
            slm_context_json: None,
        }
    }
}

/// Per-frame 3D transform update for moving speakers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeakerPose {
    pub citizen_id: u32,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
}

/// Optional word timing span reported by Tier A neural TTS or estimated from text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WordSpan {
    pub word: String,
    pub start_s: f32,
    pub end_s: f32,
}

/// Sample-accurate 60 Hz lip-sync & prosodic stress frame for `eo-agents::morphs`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeechVisemeFrame {
    /// 15 canonical viseme weights (`VI_SIL..VI_U`), each in `0.0..=1.0`.
    pub visemes: [f32; VISEME_COUNT],
    /// Jaw opening (`0.0..=1.0`).
    pub jaw_open: f32,
    /// Lip rounding / funnel (`0.0..=1.0`).
    pub lip_round: f32,
    /// Normalized instantaneous vocal energy (`0.0..=1.0`).
    pub vocal_energy: f32,
    /// Prosodic stress beat impulse (`0.0..=1.0`) for conversational hand gestures & brows.
    pub stress_beat: f32,
    /// True while audible speech is active.
    pub is_speaking: bool,
    /// Active utterance id (`0` if silent).
    pub utterance_id: u64,
    /// Playback offset within the utterance, seconds.
    pub time_s: f32,
}

impl Default for SpeechVisemeFrame {
    fn default() -> Self {
        Self::silent()
    }
}

impl SpeechVisemeFrame {
    pub const fn silent() -> Self {
        let mut visemes = [0.0; VISEME_COUNT];
        visemes[VI_SIL] = 1.0;
        Self {
            visemes,
            jaw_open: 0.0,
            lip_round: 0.0,
            vocal_energy: 0.0,
            stress_beat: 0.0,
            is_speaking: false,
            utterance_id: 0,
            time_s: 0.0,
        }
    }

    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let inv = 1.0 - t;
        let mut visemes = [0.0; VISEME_COUNT];
        for i in 0..VISEME_COUNT {
            visemes[i] = self.visemes[i] * inv + other.visemes[i] * t;
        }
        Self {
            visemes,
            jaw_open: self.jaw_open * inv + other.jaw_open * t,
            lip_round: self.lip_round * inv + other.lip_round * t,
            vocal_energy: self.vocal_energy * inv + other.vocal_energy * t,
            stress_beat: self.stress_beat * inv + other.stress_beat * t,
            is_speaking: if t < 0.5 { self.is_speaking } else { other.is_speaking },
            utterance_id: other.utterance_id,
            time_s: self.time_s * inv + other.time_s * t,
        }
    }

    pub fn scale_envelope(&self, env: f32) -> Self {
        let e = env.clamp(0.0, 1.0);
        let mut out = *self;
        for v in out.visemes.iter_mut().skip(1) {
            *v *= e;
        }
        out.visemes[VI_SIL] = (1.0 - (1.0 - out.visemes[VI_SIL]) * e).clamp(0.0, 1.0);
        out.jaw_open *= e;
        out.lip_round *= e;
        out.vocal_energy *= e;
        out.stress_beat *= e;
        out.is_speaking = out.is_speaking && e > 0.05;
        out
    }
}

/// Complete synthesized utterance held in RAM LRU cache & active playback slots.
#[derive(Clone, Debug)]
pub struct SynthesizedUtterance {
    pub utterance_id: u64,
    pub citizen_id: u32,
    pub spoken_text: String,
    pub pcm: Arc<[f32]>,
    pub sample_rate: u32,
    pub duration_s: f32,
    pub visemes: Arc<[SpeechVisemeFrame]>,
    pub word_spans: Vec<WordSpan>,
    pub backend_used: VoiceBackendKind,
    pub synth_ms: f64,
    pub rtf: f64,
}

impl SynthesizedUtterance {
    /// Sample the 60 Hz viseme timeline at `offset_s` with smooth linear interpolation.
    pub fn sample_viseme(&self, offset_s: f32) -> Option<SpeechVisemeFrame> {
        if self.visemes.is_empty() || offset_s < 0.0 || offset_s > self.duration_s + 0.05 {
            return None;
        }
        let pos = offset_s * VISEME_FPS as f32;
        let i0 = (pos.floor() as usize).min(self.visemes.len() - 1);
        let i1 = (i0 + 1).min(self.visemes.len() - 1);
        let frac = (pos - i0 as f32).clamp(0.0, 1.0);
        let mut frame = self.visemes[i0].lerp(&self.visemes[i1], frac);
        frame.utterance_id = self.utterance_id;
        Some(frame)
    }
}

/// Runtime configuration (strictly opt-in: `enabled == false` by default).
#[derive(Clone, Debug)]
pub struct NpcVoiceConfig {
    /// Master opt-in switch (OFF by default; when false zero threads/work run).
    pub enabled: bool,
    /// Backend tier selection (`Auto` checks `EO_NPC_TTS_BACKEND` env var first).
    pub backend: VoiceBackendKind,
    /// Maximum simultaneous active spatial NPC voices (default 3, clamped to 1..=3).
    pub max_active_voices: usize,
    /// In-RAM LRU cache capacity (default 32 clips).
    pub cache_capacity: usize,
    /// Maximum spatial playback distance, m (default 26.0 m).
    pub max_hearing_dist_m: f32,
    /// Radius within which `lookahead_prebuffer` requests are synthesized ahead (default 34.0 m).
    pub prebuffer_dist_m: f32,
    /// Optional explicit path to `npc_voice_worker.py`.
    pub worker_script: Option<PathBuf>,
    /// Optional explicit Python interpreter binary for Tier A.
    pub python_bin: Option<String>,
    /// Optional local OpenAI-compatible SLM URL (`EO_NPC_LLM_URL`).
    pub llm_url: Option<String>,
    /// Urban street canyon density (`0.0` open park .. `1.0` dense downtown canyon).
    pub street_density: f32,
    /// Master NPC voice gain scalar (default `1.0`).
    pub voice_gain: f32,
}

impl Default for NpcVoiceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: VoiceBackendKind::Auto,
            max_active_voices: MAX_ACTIVE_NPC_VOICES,
            cache_capacity: DEFAULT_CACHE_CAPACITY,
            max_hearing_dist_m: 26.0,
            prebuffer_dist_m: 34.0,
            worker_script: None,
            python_bin: None,
            llm_url: None,
            street_density: 0.65,
            voice_gain: 1.0,
        }
    }
}

impl NpcVoiceConfig {
    /// Resolve effective backend tier honoring `EO_NPC_TTS_BACKEND` when `self.backend == Auto`.
    pub fn effective_backend(&self) -> VoiceBackendKind {
        match self.backend {
            VoiceBackendKind::Auto => VoiceBackendKind::from_env().unwrap_or(VoiceBackendKind::Auto),
            explicit => explicit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitOutcome {
    Disabled,
    EmptyText,
    OutOfRange,
    DuplicateSkipped,
    QueuedPrebuffer,
    QueuedPlayback,
    PlayedFromCache,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NpcVoiceStats {
    pub active_voices: usize,
    pub cached_clips: usize,
    pub pending_jobs: usize,
    pub completed_syntheses: u64,
    pub cache_hits: u64,
    pub lookahead_hits: u64,
    pub bark_cache_hits: u64,
    pub barge_ins: u64,
    pub dropped_out_of_range: u64,
    pub evicted_lower_priority: u64,
    pub tier_a_count: u64,
    pub tier_b_count: u64,
    pub tier_c_count: u64,
    pub last_synth_ms: f64,
    pub avg_synth_ms: f64,
    pub last_rtf: f64,
    pub active_backend: String,
}

// ------------------------------------------------------------------ Internal helpers & cache

#[inline]
fn hash32(x: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA77);
    h ^ (h >> 13)
}

fn fnv1a_64(bytes: &[u8], mut hash: u64) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Returns true when `text` is a short, high-frequency street bark (`1..=5` words)
/// eligible for cross-citizen RAM caching by `(voice_persona_bucket, emotion_tag, text)`.
pub fn is_frequent_bark(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return false;
    }
    let word_count = trimmed
        .split_whitespace()
        .filter(|w| w.chars().any(|c| c.is_ascii_alphanumeric()))
        .count();
    (1..=MAX_BARK_WORDS).contains(&word_count)
}

/// Deterministic acoustic persona bucket (`0..16`) combining gender, age band, and pitch
/// register so cached frequent barks match a speaker's vocal profile across citizens.
pub fn voice_persona_bucket(voice: &VoiceSpec) -> u32 {
    let gender_bit = u32::from(!voice.effective_female());
    let age_lo = voice.age_band.trim().to_ascii_lowercase();
    let age_bin: u32 = if age_lo.contains("young") || age_lo.contains("child") {
        0
    } else if age_lo.contains("middle") {
        2
    } else if age_lo.contains("elder") || age_lo.contains("senior") {
        3
    } else {
        1
    };
    let pitch_bin = u32::from(voice.pitch_scale >= 1.0);
    (gender_bit << 3) | (age_bin << 1) | pitch_bin
}

fn normalize_bark_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.trim().chars() {
        let c = match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{2014}' | '\u{2013}' => '-',
            other => other.to_ascii_lowercase(),
        };
        if c.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out
}

/// Shared frequent-bark LRU key `(voice_persona_bucket, emotion_tag, normalized_text)` for
/// short reactions (`<= 5 words`), returning `None` for longer lines that stay per-citizen.
pub fn bark_cache_key(req: &VoiceRequest) -> Option<u64> {
    if !is_frequent_bark(&req.text) {
        return None;
    }
    let bucket = voice_persona_bucket(&req.voice);
    let norm_text = normalize_bark_text(&req.text);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_64(b"EO_BARK_V1", h);
    h = fnv1a_64(&bucket.to_le_bytes(), h);
    h = fnv1a_64(&[0x1f], h);
    h = fnv1a_64(req.emotion_tag.trim().to_ascii_lowercase().as_bytes(), h);
    h = fnv1a_64(&[0x1f], h);
    h = fnv1a_64(norm_text.as_bytes(), h);
    Some(h)
}

fn cache_key(req: &VoiceRequest) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_64(&req.citizen_id.to_le_bytes(), h);
    h = fnv1a_64(req.text.trim().as_bytes(), h);
    h = fnv1a_64(&[0x1f], h);
    h = fnv1a_64(req.emotion_tag.trim().to_ascii_lowercase().as_bytes(), h);
    h = fnv1a_64(&[0x1f], h);
    h = fnv1a_64(req.voice.persona_desc.trim().as_bytes(), h);
    h = fnv1a_64(&((req.voice.pitch_scale * 100.0).round() as i32).to_le_bytes(), h);
    h = fnv1a_64(&((req.voice.speaking_rate * 100.0).round() as i32).to_le_bytes(), h);
    h
}

fn effective_cache_key(req: &VoiceRequest) -> (u64, bool) {
    match bark_cache_key(req) {
        Some(k) => (k, true),
        None => (cache_key(req), false),
    }
}

struct CachedEntry {
    utt: SynthesizedUtterance,
    was_prebuffered: bool,
}

struct LruCache {
    cap: usize,
    order: VecDeque<u64>,
    map: HashMap<u64, CachedEntry>,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), order: VecDeque::new(), map: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn contains(&self, key: u64) -> bool {
        self.map.contains_key(&key)
    }

    fn get_touch(&mut self, key: u64) -> Option<(SynthesizedUtterance, bool)> {
        let entry = self.map.get_mut(&key)?;
        let was_pre = entry.was_prebuffered;
        entry.was_prebuffered = false;
        let utt = entry.utt.clone();
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some((utt, was_pre))
    }

    fn insert(&mut self, key: u64, utt: SynthesizedUtterance, was_prebuffered: bool) {
        if self.map.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        } else if self.map.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            }
        }
        self.order.push_back(key);
        self.map.insert(key, CachedEntry { utt, was_prebuffered });
    }
}

// ------------------------------------------------------------------ Background worker protocol

struct WorkerJob {
    cache_key: u64,
    req: VoiceRequest,
}

struct WorkerResult {
    cache_key: u64,
    req: VoiceRequest,
    utt: SynthesizedUtterance,
}

struct ActivePlayback {
    slot: usize,
    utterance_id: u64,
    citizen_id: u32,
    priority: u8,
    interrupt_boost: bool,
    pos: [f32; 3],
    vel: [f32; 3],
    yaw: f32,
    gain: f32,
    /// Smoothly tracked priority-weighted overlap ducking factor (`0.70..=1.0`).
    duck_gain: f32,
    started_sim_s: f64,
    last_cursor_samples: u32,
    mixer_seen_active: bool,
    fading_out_since: Option<f64>,
    fade_out_dur: f32,
    utt: SynthesizedUtterance,
}

struct PendingPlay {
    req: VoiceRequest,
    cache_key: u64,
    queued_at_s: f64,
    queued_gen: u64,
}

// ------------------------------------------------------------------ NpcVoiceRuntime

pub struct NpcVoiceRuntime {
    config: NpcVoiceConfig,
    cache: LruCache,
    job_tx: Option<Sender<WorkerJob>>,
    res_rx: Option<Receiver<WorkerResult>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    /// Cache keys currently being synthesized on the worker thread.
    in_flight: HashMap<u64, u64>,
    /// Utterances waiting for synthesis to complete so they can immediately start playing.
    pending_plays: Vec<PendingPlay>,
    /// Utterances cached and ready to start on the next `frame()` call (0 ms latency).
    ready_to_play: Vec<(VoiceRequest, SynthesizedUtterance)>,
    /// Currently playing (or 40 ms fading-out) spatial voices mapped onto mixer slots `0..NPC_VOICE_SLOTS`.
    active: Vec<ActivePlayback>,
    /// Counter for round-robin / free mixer slot allocation.
    next_slot_hint: usize,
    /// Per-citizen latest barge-in sequence so superseded pending synthesis results are dropped.
    citizen_gen: HashMap<u32, u64>,
    stats: NpcVoiceStats,
    synth_ms_sum: f64,
}

impl NpcVoiceRuntime {
    /// Create a disabled runtime (spawns zero threads, allocates nothing).
    pub fn disabled() -> Self {
        Self::new(NpcVoiceConfig::default())
    }

    /// Create a runtime from `config`. Spawns the background `eo-npc-voice` worker
    /// thread ONLY when `config.enabled == true`.
    pub fn new(config: NpcVoiceConfig) -> Self {
        let cache_cap = config.cache_capacity.max(1);
        let stop = Arc::new(AtomicBool::new(false));
        let mut rt = Self {
            config: config.clone(),
            cache: LruCache::new(cache_cap),
            job_tx: None,
            res_rx: None,
            stop: stop.clone(),
            worker: None,
            in_flight: HashMap::new(),
            pending_plays: Vec::new(),
            ready_to_play: Vec::new(),
            active: Vec::new(),
            next_slot_hint: 0,
            citizen_gen: HashMap::new(),
            stats: NpcVoiceStats {
                active_backend: if config.enabled { config.effective_backend().name().into() } else { "disabled".into() },
                ..Default::default()
            },
            synth_ms_sum: 0.0,
        };
        if config.enabled {
            let (jtx, jrx) = mpsc::channel::<WorkerJob>();
            let (rtx, rrx) = mpsc::channel::<WorkerResult>();
            let cfg_w = config;
            let stop_w = stop;
            let handle = std::thread::Builder::new()
                .name("eo-npc-voice".into())
                .spawn(move || {
                    crate::worker_started();
                    worker_loop(cfg_w, jrx, rtx, stop_w);
                })
                .expect("spawn eo-npc-voice worker");
            rt.job_tx = Some(jtx);
            rt.res_rx = Some(rrx);
            rt.worker = Some(handle);
        }
        rt
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn config(&self) -> &NpcVoiceConfig {
        &self.config
    }

    /// Dynamically update the urban street-canyon density (`0.0` open park .. `1.0` dense
    /// downtown facades) so live `place.density` drives outdoor early reflections per frame.
    pub fn set_street_density(&mut self, density: f32) {
        if density.is_finite() {
            self.config.street_density = density.clamp(0.0, 1.0);
        }
    }

    pub fn stats(&self) -> &NpcVoiceStats {
        &self.stats
    }

    pub fn active_speaker_count(&self) -> usize {
        self.active.iter().filter(|a| a.fading_out_since.is_none()).count()
    }

    /// Insert an externally or offline-synthesized utterance directly into the LRU cache.
    pub fn inject_cached(&mut self, req: &VoiceRequest, utt: SynthesizedUtterance, was_prebuffered: bool) {
        let (key, _) = effective_cache_key(req);
        self.cache.insert(key, utt, was_prebuffered);
        self.stats.cached_clips = self.cache.len();
    }

    /// Non-blocking request submission from simulation/render thread (0 ms block!).
    pub fn submit(&mut self, req: VoiceRequest, listener_pos: [f32; 3]) -> SubmitOutcome {
        if !self.config.enabled {
            return SubmitOutcome::Disabled;
        }
        if req.text.trim().is_empty() {
            return SubmitOutcome::EmptyText;
        }
        let dist = spatial::len(spatial::sub(req.world_pos, listener_pos));
        let limit = if req.lookahead_prebuffer {
            self.config.prebuffer_dist_m
        } else {
            self.config.max_hearing_dist_m
        };
        if dist > limit {
            self.stats.dropped_out_of_range += 1;
            return SubmitOutcome::OutOfRange;
        }

        let (key, is_bark) = effective_cache_key(&req);

        // Barge-in supersedes any queued/pending speech for this citizen immediately.
        if req.interrupt_speaker && !req.lookahead_prebuffer {
            let gen_entry = self.citizen_gen.entry(req.citizen_id).or_insert(0);
            *gen_entry = gen_entry.wrapping_add(1);
            self.pending_plays.retain(|p| p.req.citizen_id != req.citizen_id);
            self.ready_to_play.retain(|(r, _)| r.citizen_id != req.citizen_id);
        }

        if req.lookahead_prebuffer {
            if self.cache.contains(key) || self.in_flight.contains_key(&key) {
                return SubmitOutcome::DuplicateSkipped;
            }
            self.enqueue_job(key, req);
            return SubmitOutcome::QueuedPrebuffer;
        }

        // Duplicate live utterance guard (same utterance_id already active or pending).
        if self.active.iter().any(|a| a.utterance_id == req.utterance_id && a.fading_out_since.is_none())
            || self.pending_plays.iter().any(|p| p.req.utterance_id == req.utterance_id)
            || self.ready_to_play.iter().any(|(r, _)| r.utterance_id == req.utterance_id)
        {
            return SubmitOutcome::DuplicateSkipped;
        }

        // Fast-path: 0.0 ms latency cache hit (lookahead pre-buffered lines & shared frequent barks!).
        if let Some((mut utt, was_pre)) = self.cache.get_touch(key) {
            utt.utterance_id = req.utterance_id;
            utt.citizen_id = req.citizen_id;
            utt.synth_ms = 0.0;
            utt.rtf = 0.0;
            self.stats.cache_hits += 1;
            if was_pre {
                self.stats.lookahead_hits += 1;
            }
            if is_bark {
                self.stats.bark_cache_hits += 1;
            }
            self.ready_to_play.push((req, utt));
            return SubmitOutcome::PlayedFromCache;
        }

        // Cache miss: queue synthesis off-thread and register pending play.
        let queued_at_s = req.sim_time_s;
        let queued_gen = *self.citizen_gen.get(&req.citizen_id).unwrap_or(&0);
        self.pending_plays.push(PendingPlay {
            req: req.clone(),
            cache_key: key,
            queued_at_s,
            queued_gen,
        });
        if !self.in_flight.contains_key(&key) {
            self.enqueue_job(key, req);
        }
        self.stats.pending_jobs = self.in_flight.len();
        SubmitOutcome::QueuedPlayback
    }

    fn enqueue_job(&mut self, key: u64, req: VoiceRequest) {
        if let Some(tx) = &self.job_tx {
            let gen_id = *self.citizen_gen.get(&req.citizen_id).unwrap_or(&0);
            if tx.send(WorkerJob { cache_key: key, req }).is_ok() {
                self.in_flight.insert(key, gen_id);
                self.stats.pending_jobs = self.in_flight.len();
            }
        }
    }

    /// Explicitly interrupt a speaking citizen with a smooth 40 ms fade-out cut.
    pub fn interrupt_citizen(&mut self, engine: &mut Engine, citizen_id: u32, fade_out_s: f32) {
        let gen_entry = self.citizen_gen.entry(citizen_id).or_insert(0);
        *gen_entry = gen_entry.wrapping_add(1);
        self.pending_plays.retain(|p| p.req.citizen_id != citizen_id);
        self.ready_to_play.retain(|(r, _)| r.citizen_id != citizen_id);
        let fade = fade_out_s.max(0.005);
        for a in &mut self.active {
            if a.citizen_id == citizen_id && a.fading_out_since.is_none() {
                engine.send_voice(VoiceSlotMsg::Stop {
                    slot: a.slot,
                    utterance_id: a.utterance_id,
                    fade_out_s: fade,
                });
                a.fading_out_since = Some(a.started_sim_s + a.last_cursor_samples as f64 / a.utt.sample_rate.max(1) as f64);
                a.fade_out_dur = fade;
                self.stats.barge_ins += 1;
            }
        }
    }

    /// Smoothly stop all active NPC voices and clear pending queues.
    pub fn stop_all(&mut self, engine: &mut Engine, fade_out_s: f32) {
        self.pending_plays.clear();
        self.ready_to_play.clear();
        self.active.clear();
        engine.send_voice(VoiceSlotMsg::StopAll { fade_out_s: fade_out_s.max(0.0) });
        engine.drain_retired_voices();
        self.stats.active_voices = 0;
    }

    /// Per-frame non-blocking pump: drains completed background syntheses, reclaims
    /// retired audio buffers, starts ready utterances (enforcing max-3 concurrency
    /// and 40 ms barge-in ramps), updates live speaker 3D poses, and syncs cursors.
    pub fn frame(&mut self, engine: &mut Engine, listener: &Listener, poses: &[SpeakerPose], sim_time_s: f64) {
        if !self.config.enabled {
            return;
        }
        engine.drain_retired_voices();

        // 1. Drain completed syntheses from background worker (non-blocking).
        while let Some(res) = self.res_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            let _job_gen = self.in_flight.remove(&res.cache_key).unwrap_or(0);
            self.record_synth_stats(&res.utt);

            // Store in LRU cache (marking whether it arrived as a lookahead prebuffer).
            let mut has_pending = false;
            let mut i = 0;
            while i < self.pending_plays.len() {
                if self.pending_plays[i].cache_key == res.cache_key {
                    let p = self.pending_plays.remove(i);
                    let cur_gen = *self.citizen_gen.get(&p.req.citizen_id).unwrap_or(&0);
                    if p.queued_gen == cur_gen && sim_time_s - p.queued_at_s <= 3.0 {
                        let mut utt = res.utt.clone();
                        utt.utterance_id = p.req.utterance_id;
                        utt.citizen_id = p.req.citizen_id;
                        self.ready_to_play.push((p.req, utt));
                        has_pending = true;
                    }
                } else {
                    i += 1;
                }
            }
            self.cache.insert(res.cache_key, res.utt, res.req.lookahead_prebuffer && !has_pending);
            self.stats.cached_clips = self.cache.len();
        }
        // Expire stale pending requests (> 4.0 s old).
        self.pending_plays.retain(|p| sim_time_s - p.queued_at_s <= 4.0);
        self.stats.pending_jobs = self.in_flight.len();

        // 2. Sync live mixer atomic cursors & prune finished / faded-out voices.
        self.sync_cursors_and_prune(engine, sim_time_s);

        // 3. Dispatch ready utterances (handling barge-in cuts and max-3 concurrency arbitration).
        let ready = std::mem::take(&mut self.ready_to_play);
        for (req, utt) in ready {
            self.dispatch_playback(engine, listener, poses, req, utt, sim_time_s);
        }

        // 4. Push live 3D pose, velocity, head-orientation, and priority-weighted overlap ducking
        //    (when 2-3 NPCs speak simultaneously, secondary voices duck ~2.2-3.0 dB so foreground
        //    and newly-entering opening syllables stay 100% crisp without muddiness).
        for a in &mut self.active {
            if let Some(p) = poses.iter().find(|p| p.citizen_id == a.citizen_id) {
                a.pos = p.pos;
                a.vel = p.vel;
                a.yaw = p.yaw;
            }
        }
        let mut live_ranks: Vec<(usize, f32)> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, a)| a.fading_out_since.is_none())
            .map(|(idx, a)| {
                let age_s = (sim_time_s - a.started_sim_s).max(0.0) as f32;
                let onset_boost = 32.0 * (1.0 - (age_s / 0.65).clamp(0.0, 1.0));
                let score = Self::voice_score(a.priority, a.pos, listener.pos, a.interrupt_boost) + onset_boost;
                (idx, score)
            })
            .collect();
        live_ranks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        for (idx, a) in self.active.iter_mut().enumerate() {
            let target_duck = match live_ranks.iter().position(|&(i, _)| i == idx) {
                Some(0) | None => 1.0,
                Some(1) => 0.77, // ~-2.3 dB gentle secondary duck
                Some(_) => 0.71, // ~-3.0 dB tertiary crowd duck
            };
            a.duck_gain += (target_duck - a.duck_gain) * 0.22;
            engine.send_voice(VoiceSlotMsg::Update {
                slot: a.slot,
                utterance_id: a.utterance_id,
                pos: a.pos,
                vel: a.vel,
                forward: spatial::speaker_forward_from_yaw(a.yaw),
                gain: a.gain * a.duck_gain,
                street_density: self.config.street_density,
            });
        }

        self.stats.active_voices = self.active_speaker_count();
    }

    fn record_synth_stats(&mut self, utt: &SynthesizedUtterance) {
        self.stats.completed_syntheses += 1;
        self.synth_ms_sum += utt.synth_ms;
        self.stats.last_synth_ms = utt.synth_ms;
        self.stats.avg_synth_ms = self.synth_ms_sum / self.stats.completed_syntheses as f64;
        self.stats.last_rtf = utt.rtf;
        self.stats.active_backend = utt.backend_used.name().into();
        match utt.backend_used {
            VoiceBackendKind::NeuralWorker => self.stats.tier_a_count += 1,
            VoiceBackendKind::MacOsSay => self.stats.tier_b_count += 1,
            VoiceBackendKind::PureRustFallback | VoiceBackendKind::Auto => self.stats.tier_c_count += 1,
        }
    }

    fn sync_cursors_and_prune(&mut self, engine: &Engine, sim_time_s: f64) {
        self.active.retain_mut(|a| {
            let (id, cursor, is_active) = engine.voice_cursor(a.slot);
            if id == a.utterance_id {
                a.last_cursor_samples = cursor;
                if is_active {
                    a.mixer_seen_active = true;
                } else if a.mixer_seen_active {
                    return false;
                }
            }
            if let Some(t0) = a.fading_out_since {
                if sim_time_s - t0 >= a.fade_out_dur as f64 + 0.02 {
                    return false;
                }
            }
            let elapsed = sim_time_s - a.started_sim_s;
            elapsed <= a.utt.duration_s as f64 + 0.12
        });
    }

    fn voice_score(priority: u8, pos: [f32; 3], listener_pos: [f32; 3], interrupt: bool) -> f32 {
        let d = spatial::len(spatial::sub(pos, listener_pos));
        priority as f32 * 20.0 + (26.0 - d).max(0.0) + if interrupt { 250.0 } else { 0.0 }
    }

    fn dispatch_playback(
        &mut self,
        engine: &mut Engine,
        listener: &Listener,
        poses: &[SpeakerPose],
        req: VoiceRequest,
        utt: SynthesizedUtterance,
        sim_time_s: f64,
    ) {
        let (pos, vel, yaw) = poses
            .iter()
            .find(|p| p.citizen_id == req.citizen_id)
            .map(|p| (p.pos, p.vel, p.yaw))
            .unwrap_or((req.world_pos, req.world_vel, req.speaker_yaw));

        let dist = spatial::len(spatial::sub(pos, listener.pos));
        if dist > self.config.max_hearing_dist_m {
            self.stats.dropped_out_of_range += 1;
            return;
        }

        // Handle same-speaker barge-in or natural turn replacement cleanly over 40 ms.
        for a in &mut self.active {
            if a.citizen_id == req.citizen_id && a.fading_out_since.is_none() {
                if req.interrupt_speaker {
                    engine.send_voice(VoiceSlotMsg::Stop {
                        slot: a.slot,
                        utterance_id: a.utterance_id,
                        fade_out_s: VOICE_FADE_S,
                    });
                    a.fading_out_since = Some(sim_time_s);
                    a.fade_out_dur = VOICE_FADE_S;
                    self.stats.barge_ins += 1;
                } else {
                    // Speaker already mid-sentence and not interrupting: skip overlap.
                    return;
                }
            }
        }

        // Enforce strict concurrency cap (default 3 active spatial voices).
        let cap = self.config.max_active_voices.clamp(1, MAX_ACTIVE_NPC_VOICES);
        let live_count = self.active_speaker_count();
        if live_count >= cap {
            let new_score = Self::voice_score(req.priority, pos, listener.pos, req.interrupt_speaker);
            let worst = self
                .active
                .iter()
                .enumerate()
                .filter(|(_, a)| a.fading_out_since.is_none())
                .map(|(idx, a)| (idx, Self::voice_score(a.priority, a.pos, listener.pos, a.interrupt_boost)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            if let Some((worst_idx, worst_score)) = worst {
                if new_score > worst_score {
                    let a = &mut self.active[worst_idx];
                    engine.send_voice(VoiceSlotMsg::Stop {
                        slot: a.slot,
                        utterance_id: a.utterance_id,
                        fade_out_s: VOICE_FADE_S,
                    });
                    a.fading_out_since = Some(sim_time_s);
                    a.fade_out_dur = VOICE_FADE_S;
                    self.stats.evicted_lower_priority += 1;
                } else {
                    return;
                }
            }
        }

        // Pick a free physical mixer slot (prefer unused slot so 40 ms fade-out tails keep ringing cleanly!).
        // Emotion loudness offsets are calibrated directly in per-utterance RMS leveling
        // (-23 dBFS whispers .. -18 dBFS calm .. -14 dBFS shouts, soft-clip protected at -1.5 dBFS),
        // with a clean +1.5 dB startle lift on barge-in interruptions while remaining limiter-safe.
        let slot = self.allocate_slot(engine);
        let barge_scale = if req.interrupt_speaker { 1.12 } else { 0.94 };
        let gain = (self.config.voice_gain * barge_scale).clamp(0.05, 1.25);

        let sent = engine.send_voice(VoiceSlotMsg::Play {
            slot,
            utterance_id: utt.utterance_id,
            citizen_id: utt.citizen_id,
            pcm: utt.pcm.clone(),
            sample_rate: utt.sample_rate,
            pos,
            vel,
            forward: spatial::speaker_forward_from_yaw(yaw),
            gain,
            pitch: 1.0,
            street_density: self.config.street_density,
            fade_in_s: VOICE_FADE_S,
        });
        if sent {
            self.active.retain(|a| a.slot != slot);
            self.active.push(ActivePlayback {
                slot,
                utterance_id: utt.utterance_id,
                citizen_id: utt.citizen_id,
                priority: req.priority,
                interrupt_boost: req.interrupt_speaker,
                pos,
                vel,
                yaw,
                gain,
                duck_gain: 1.0,
                started_sim_s: sim_time_s,
                last_cursor_samples: 0,
                mixer_seen_active: false,
                fading_out_since: None,
                fade_out_dur: VOICE_FADE_S,
                utt,
            });
        }
    }

    fn allocate_slot(&mut self, engine: &Engine) -> usize {
        for off in 0..NPC_VOICE_SLOTS {
            let s = (self.next_slot_hint + off) % NPC_VOICE_SLOTS;
            let occupied = self.active.iter().any(|a| a.slot == s);
            let (_, _, mixer_live) = engine.voice_cursor(s);
            if !occupied && !mixer_live {
                self.next_slot_hint = (s + 1) % NPC_VOICE_SLOTS;
                return s;
            }
        }
        // Fallback: reuse the oldest fading-out slot first, else round-robin.
        if let Some(fading) = self.active.iter().find(|a| a.fading_out_since.is_some()) {
            let s = fading.slot;
            self.next_slot_hint = (s + 1) % NPC_VOICE_SLOTS;
            return s;
        }
        let s = self.next_slot_hint % NPC_VOICE_SLOTS;
        self.next_slot_hint = (s + 1) % NPC_VOICE_SLOTS;
        s
    }

    /// Query the sample-accurate 60 Hz lip-sync & prosody frame for `citizen_id`,
    /// synchronized to the audio mixer's playback cursor (or `sim_time_s` when offline).
    pub fn active_viseme_frame(&self, citizen_id: u32, sim_time_s: f64) -> Option<SpeechVisemeFrame> {
        // Prefer an actively speaking (non-fading-out) utterance for this citizen;
        // if currently in a 40 ms barge-in fade-out tail, scale smoothly down.
        let playback = self
            .active
            .iter()
            .rev()
            .find(|a| a.citizen_id == citizen_id && a.fading_out_since.is_none())
            .or_else(|| self.active.iter().rev().find(|a| a.citizen_id == citizen_id))?;

        let offset_s = if playback.mixer_seen_active && playback.last_cursor_samples > 0 {
            playback.last_cursor_samples as f32 / playback.utt.sample_rate.max(1) as f32
        } else {
            (sim_time_s - playback.started_sim_s).max(0.0) as f32
        };

        let mut frame = playback.utt.sample_viseme(offset_s)?;
        frame.utterance_id = playback.utterance_id;
        // Apply matching 40 ms fade-in / barge-in fade-out envelope to mouth shapes.
        let fade_in = (offset_s / VOICE_FADE_S).clamp(0.0, 1.0);
        let fade_out = match playback.fading_out_since {
            Some(t0) => (1.0 - ((sim_time_s - t0) as f32 / playback.fade_out_dur.max(0.005))).clamp(0.0, 1.0),
            None => 1.0,
        };
        frame = frame.scale_envelope(fade_in.min(fade_out));
        if fade_out <= 0.01 {
            return None;
        }
        Some(frame)
    }

    /// Synchronous synthesis helper for offline demos, benchmarks, and deterministic tests.
    pub fn synthesize_blocking(config: &NpcVoiceConfig, req: &VoiceRequest) -> SynthesizedUtterance {
        let mut synth = VoiceSynthesizer::new(config);
        synth.synthesize(req)
    }
}

/// Reusable synchronous synthesizer handle that keeps the persistent Tier A neural
/// worker (and Tier B voice roster) warm across multiple offline lines or scenarios.
pub struct VoiceSynthesizer {
    inner: SynthBackendState,
}

impl VoiceSynthesizer {
    pub fn new(config: &NpcVoiceConfig) -> Self {
        Self { inner: SynthBackendState::new(config) }
    }

    pub fn synthesize(&mut self, req: &VoiceRequest) -> SynthesizedUtterance {
        self.inner.synthesize(req)
    }
}

impl Drop for NpcVoiceRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.job_tx = None;
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ------------------------------------------------------------------ Background worker & 3-tier backends

fn worker_loop(
    config: NpcVoiceConfig,
    rx: Receiver<WorkerJob>,
    tx: Sender<WorkerResult>,
    stop: Arc<AtomicBool>,
) {
    let mut backend = SynthBackendState::new(&config);
    while !stop.load(Ordering::Relaxed) {
        let Ok(job) = rx.recv() else { break };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let utt = backend.synthesize(&job.req);
        if tx.send(WorkerResult { cache_key: job.cache_key, req: job.req, utt }).is_err() {
            break;
        }
    }
}

struct SynthBackendState {
    mode: VoiceBackendKind,
    neural: Option<NeuralWorkerClient>,
    neural_failed: bool,
    #[cfg(target_os = "macos")]
    say_roster: Option<MacOsVoiceRoster>,
    config: NpcVoiceConfig,
}

impl SynthBackendState {
    fn new(config: &NpcVoiceConfig) -> Self {
        Self {
            mode: config.effective_backend(),
            neural: None,
            neural_failed: false,
            #[cfg(target_os = "macos")]
            say_roster: None,
            config: config.clone(),
        }
    }

    fn synthesize(&mut self, req: &VoiceRequest) -> SynthesizedUtterance {
        match self.mode {
            VoiceBackendKind::NeuralWorker => {
                if let Some(utt) = self.try_tier_a(req) {
                    return utt;
                }
                if let Some(utt) = self.try_tier_b(req) {
                    return utt;
                }
                synthesize_tier_c(req)
            }
            VoiceBackendKind::MacOsSay => {
                if let Some(utt) = self.try_tier_b(req) {
                    return utt;
                }
                synthesize_tier_c(req)
            }
            VoiceBackendKind::PureRustFallback => synthesize_tier_c(req),
            VoiceBackendKind::Auto => {
                if let Some(utt) = self.try_tier_a(req) {
                    return utt;
                }
                if let Some(utt) = self.try_tier_b(req) {
                    return utt;
                }
                synthesize_tier_c(req)
            }
        }
    }

    fn try_tier_a(&mut self, req: &VoiceRequest) -> Option<SynthesizedUtterance> {
        if self.neural_failed {
            return None;
        }
        if self.neural.is_none() {
            match NeuralWorkerClient::spawn(&self.config) {
                Some(client) => self.neural = Some(client),
                None => {
                    self.neural_failed = true;
                    return None;
                }
            }
        }
        if let Some(client) = self.neural.as_mut() {
            match client.synthesize(req) {
                Some(utt) => return Some(utt),
                None => {
                    self.neural = None;
                    self.neural_failed = true;
                }
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    fn try_tier_b(&mut self, req: &VoiceRequest) -> Option<SynthesizedUtterance> {
        let roster = self.say_roster.get_or_insert_with(MacOsVoiceRoster::probe);
        if !roster.available {
            return None;
        }
        synthesize_tier_b_macos(req, roster)
    }

    #[cfg(not(target_os = "macos"))]
    fn try_tier_b(&mut self, _req: &VoiceRequest) -> Option<SynthesizedUtterance> {
        None
    }
}

// ------------------------------------------------------------------ Tier A: Persistent Python Neural VoiceDesign Worker

#[derive(Deserialize)]
struct WorkerReadyMsg {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    ok: bool,
}

#[derive(Deserialize)]
struct WorkerSynthResp {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    wav_path: Option<String>,
    #[serde(default)]
    sample_rate: u32,
    #[serde(default)]
    synth_ms: f64,
    #[serde(default)]
    rtf: f64,
    #[serde(default)]
    word_spans: Vec<WordSpan>,
}

struct NeuralWorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl NeuralWorkerClient {
    fn discover_script(config: &NpcVoiceConfig) -> Option<PathBuf> {
        if let Some(p) = &config.worker_script {
            if p.is_file() {
                return Some(p.clone());
            }
        }
        if let Ok(env_p) = std::env::var("EO_NPC_VOICE_WORKER") {
            let p = PathBuf::from(env_p.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(paths) = eo_data::DataPaths::discover() {
            let p = paths.repo_root.join("native/tools/npc_voice_worker.py");
            if p.is_file() {
                return Some(p);
            }
        }
        for rel in ["native/tools/npc_voice_worker.py", "tools/npc_voice_worker.py", "../tools/npc_voice_worker.py"] {
            let p = Path::new(rel);
            if p.is_file() {
                return Some(p.to_path_buf());
            }
        }
        None
    }

    fn discover_python(config: &NpcVoiceConfig) -> Option<(String, Vec<String>)> {
        if let Some(py) = &config.python_bin {
            if !py.trim().is_empty() {
                return Some((py.trim().to_string(), vec![]));
            }
        }
        if let Ok(env_py) = std::env::var("EO_NPC_TTS_PYTHON") {
            if !env_py.trim().is_empty() {
                return Some((env_py.trim().to_string(), vec![]));
            }
        }
        // Check if `python3` on PATH already has `mlx_audio` installed.
        if Command::new("python3")
            .args(["-c", "import mlx_audio"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(("python3".into(), vec![]));
        }
        // Optional opt-in uv runner (avoids unexpected network fetches unless requested).
        if std::env::var("EO_NPC_TTS_USE_UV").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
            return Some(("uv".into(), vec!["run".into(), "--with".into(), "mlx-audio".into(), "python".into()]));
        }
        None
    }

    fn spawn(config: &NpcVoiceConfig) -> Option<Self> {
        let script = Self::discover_script(config)?;
        let (bin, prefix_args) = Self::discover_python(config)?;
        let mut cmd = Command::new(&bin);
        for a in prefix_args {
            cmd.arg(a);
        }
        cmd.arg(&script).arg("--stdio");
        if let Some(url) = config.llm_url.as_deref().or_else(|| std::env::var("EO_NPC_LLM_URL").ok().as_deref().map(|_| "")) {
            if !url.is_empty() {
                cmd.arg("--llm-url").arg(url);
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().ok()?;
        let stdin = child.stdin.take()?;
        let stdout_raw = child.stdout.take()?;
        let mut stdout = BufReader::new(stdout_raw);

        // Wait for startup handshake JSON line (`{"type":"ready","ok":true,...}`).
        let mut line = String::new();
        let n = stdout.read_line(&mut line).ok()?;
        if n == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        let ready: WorkerReadyMsg = serde_json::from_str(line.trim()).ok()?;
        if ready.kind != "ready" || !ready.ok {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        Some(Self { child, stdin, stdout })
    }

    fn synthesize(&mut self, req: &VoiceRequest) -> Option<SynthesizedUtterance> {
        let t0 = Instant::now();
        let slm_val: Option<serde_json::Value> = req
            .slm_context_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok());
        let payload = serde_json::json!({
            "id": req.utterance_id,
            "citizen_id": req.citizen_id,
            "text": req.text,
            "persona": req.voice.persona_desc,
            "gender": req.voice.gender,
            "age_band": req.voice.age_band,
            "emotion": req.emotion_tag,
            "arousal": req.arousal,
            "anger": req.anger,
            "valence": req.valence,
            "exertion": req.exertion,
            "pitch_scale": req.voice.pitch_scale,
            "speaking_rate": req.voice.speaking_rate,
            "slm_context": slm_val,
        });
        let mut msg = serde_json::to_string(&payload).ok()?;
        msg.push('\n');
        self.stdin.write_all(msg.as_bytes()).ok()?;
        self.stdin.flush().ok()?;

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line).ok()?;
        if n == 0 {
            return None;
        }
        let resp: WorkerSynthResp = serde_json::from_str(resp_line.trim()).ok()?;
        if !resp.ok {
            return None;
        }
        let wav_path = resp.wav_path?;
        let (raw_pcm, raw_rate) = read_wav_mono_f32(Path::new(&wav_path))?;
        let _ = std::fs::remove_file(&wav_path);

        let src_rate = if resp.sample_rate > 0 { resp.sample_rate } else { raw_rate };
        let resampled = resample_linear(&raw_pcm, src_rate, VOICE_SAMPLE_RATE);
        let mut pcm = trim_silence(&resampled, VOICE_SAMPLE_RATE);
        condition_outdoor_voice(
            &mut pcm,
            VOICE_SAMPLE_RATE,
            req.exertion,
            &req.emotion_tag,
            req.arousal,
            req.anger,
            req.citizen_id,
        );
        let duration_s = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
        let spoken_text = resp.text.unwrap_or_else(|| req.text.clone());
        let visemes = analyze_visemes(
            req.utterance_id,
            &spoken_text,
            &pcm,
            VOICE_SAMPLE_RATE,
            &resp.word_spans,
            req.arousal,
            req.anger,
        );
        let elapsed_ms = if resp.synth_ms > 0.0 { resp.synth_ms } else { t0.elapsed().as_secs_f64() * 1e3 };
        let rtf = if resp.rtf > 0.0 {
            resp.rtf
        } else if duration_s > 0.01 {
            (elapsed_ms * 1e-3) / duration_s as f64
        } else {
            0.0
        };
        Some(SynthesizedUtterance {
            utterance_id: req.utterance_id,
            citizen_id: req.citizen_id,
            spoken_text,
            pcm: Arc::from(pcm),
            sample_rate: VOICE_SAMPLE_RATE,
            duration_s,
            visemes: Arc::from(visemes),
            word_spans: resp.word_spans,
            backend_used: VoiceBackendKind::NeuralWorker,
            synth_ms: elapsed_ms,
            rtf,
        })
    }
}

impl Drop for NeuralWorkerClient {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"{\"cmd\":\"quit\"}\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ------------------------------------------------------------------ Tier B: macOS Expressive Speech Bridge

#[cfg(target_os = "macos")]
struct MacOsVoiceRoster {
    available: bool,
    female: Vec<String>,
    male: Vec<String>,
}

#[cfg(target_os = "macos")]
impl MacOsVoiceRoster {
    fn probe() -> Self {
        let out = Command::new("say")
            .args(["-v", "?"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output();
        let Ok(out) = out else {
            return Self { available: false, female: vec![], male: vec![] };
        };
        if !out.status.success() {
            return Self { available: false, female: vec![], male: vec![] };
        }
        let listing = String::from_utf8_lossy(&out.stdout);
        let mut installed: Vec<String> = Vec::new();
        for line in listing.lines() {
            // Format: "<Voice Name>     en_US    # Hello..."
            if let Some(idx) = line.find(" en_") {
                let name = line[..idx].trim();
                if !name.is_empty() {
                    installed.push(name.to_string());
                }
            }
        }
        let has = |candidate: &str| installed.iter().any(|v| v == candidate);
        let natural_female = ["Samantha", "Karen", "Ava", "Zoe", "Allison", "Moira", "Tessa", "Tara"];
        let fallback_female = [
            "Shelley (English (US))",
            "Sandy (English (US))",
            "Flo (English (US))",
            "Grandma (English (US))",
        ];
        let natural_male = ["Daniel", "Alex", "Nathan", "Tom", "Evan", "Rishi", "Aman"];
        let fallback_male = [
            "Reed (English (US))",
            "Eddy (English (US))",
            "Rocko (English (US))",
            "Grandpa (English (US))",
        ];
        let mut female: Vec<String> = natural_female.iter().filter(|c| has(c)).map(|s| (*s).into()).collect();
        if female.is_empty() {
            female = fallback_female.iter().filter(|c| has(c)).map(|s| (*s).into()).collect();
        }
        let mut male: Vec<String> = natural_male.iter().filter(|c| has(c)).map(|s| (*s).into()).collect();
        if male.is_empty() {
            male = fallback_male.iter().filter(|c| has(c)).map(|s| (*s).into()).collect();
        }
        let available = !female.is_empty() || !male.is_empty();
        Self { available, female, male }
    }

    fn pick(&self, spec: &VoiceSpec) -> &str {
        let female = spec.effective_female();
        let pool = if female && !self.female.is_empty() {
            &self.female
        } else if !female && !self.male.is_empty() {
            &self.male
        } else if !self.female.is_empty() {
            &self.female
        } else {
            &self.male
        };
        let idx = (hash32(spec.citizen_id ^ 0xA11C_E501) as usize) % pool.len().max(1);
        &pool[idx]
    }
}

#[cfg(target_os = "macos")]
static SAY_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(target_os = "macos")]
fn synthesize_tier_b_macos(req: &VoiceRequest, roster: &MacOsVoiceRoster) -> Option<SynthesizedUtterance> {
    let t0 = Instant::now();
    let voice_name = roster.pick(&req.voice);
    let emotion_rate = match req.emotion_tag.as_str() {
        "rushed" | "panicked" | "carjack_panic" | "brawl_aggressive" => 1.15,
        "startled" | "shove_furious" => 1.12,
        "terrified_robbery" => 1.09,
        "annoyed" => 1.06,
        "amused" | "relaxed_corner_laugh" => 1.03,
        "whispered_911" => 0.95,
        "wet_miserable" => 0.94,
        "calm" => 0.96,
        _ => 1.0,
    };
    let wpm = (182.0 * req.voice.speaking_rate.clamp(0.75, 1.35) * emotion_rate * (1.0 + 0.08 * req.exertion.clamp(0.0, 1.0)))
        .clamp(138.0, 238.0)
        .round() as u32;

    let spoken_text = normalize_tts_speech_text(&req.text);
    let seq = SAY_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!("eo-npc-say-{}-{}-{seq}.wav", std::process::id(), req.utterance_id));
    let status = Command::new("say")
        .args([
            "-v",
            voice_name,
            "-r",
            &wpm.to_string(),
            "--file-format=WAVE",
            "--data-format=LEI16@48000",
            "-o",
        ])
        .arg(&tmp_path)
        .arg("--")
        .arg(&spoken_text)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return None;
    }
    let decoded = read_wav_mono_f32(&tmp_path);
    let _ = std::fs::remove_file(&tmp_path);
    let (raw_pcm, raw_rate) = decoded?;
    if raw_pcm.len() < 400 {
        return None;
    }

    // Subtle expressive pitch variation (+/- 7%) per citizen + emotion without chipmunk artifacts.
    let emotion_pitch = match req.emotion_tag.as_str() {
        "startled" | "panicked" | "carjack_panic" | "terrified_robbery" => 1.05,
        "annoyed" | "shove_furious" | "brawl_aggressive" => 1.02 + 0.03 * req.anger.clamp(0.0, 1.0),
        "amused" | "relaxed_corner_laugh" => 1.03,
        "whispered_911" => 0.98,
        "wet_miserable" => 0.97,
        _ => 1.0,
    };
    let pitch_ratio = (req.voice.pitch_scale.clamp(0.88, 1.12) * emotion_pitch).clamp(0.90, 1.12);
    let resampled_rate = (raw_rate as f32 * pitch_ratio).round() as u32;
    let resampled = resample_linear(&raw_pcm, resampled_rate, VOICE_SAMPLE_RATE);
    let mut pcm = trim_silence(&resampled, VOICE_SAMPLE_RATE);
    condition_outdoor_voice(
        &mut pcm,
        VOICE_SAMPLE_RATE,
        req.exertion,
        &req.emotion_tag,
        req.arousal,
        req.anger,
        req.citizen_id,
    );

    let duration_s = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
    let word_spans = estimate_word_spans(&req.text, &pcm, VOICE_SAMPLE_RATE);
    let visemes = analyze_visemes(
        req.utterance_id,
        &req.text,
        &pcm,
        VOICE_SAMPLE_RATE,
        &word_spans,
        req.arousal,
        req.anger,
    );
    let synth_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rtf = if duration_s > 0.01 { (synth_ms * 1e-3) / duration_s as f64 } else { 0.0 };

    Some(SynthesizedUtterance {
        utterance_id: req.utterance_id,
        citizen_id: req.citizen_id,
        spoken_text: req.text.clone(),
        pcm: Arc::from(pcm),
        sample_rate: VOICE_SAMPLE_RATE,
        duration_s,
        visemes: Arc::from(visemes),
        word_spans,
        backend_used: VoiceBackendKind::MacOsSay,
        synth_ms,
        rtf,
    })
}

// ------------------------------------------------------------------ Tier C: Deterministic Pure-Rust Phoneme Formant Engine

#[derive(Clone, Copy, Debug)]
struct FormantPreset {
    f1: f32,
    f2: f32,
    f3: f32,
    bw1: f32,
    bw2: f32,
    bw3: f32,
    voiced: f32,
    fricative_hz: f32,
    fricative_amp: f32,
    plosive: bool,
}

fn viseme_formant(vi: usize) -> FormantPreset {
    match vi {
        VI_SIL => FormantPreset { f1: 500.0, f2: 1400.0, f3: 2500.0, bw1: 120.0, bw2: 160.0, bw3: 200.0, voiced: 0.0, fricative_hz: 0.0, fricative_amp: 0.0, plosive: false },
        VI_PP => FormantPreset { f1: 300.0, f2: 950.0, f3: 2200.0, bw1: 90.0, bw2: 140.0, bw3: 180.0, voiced: 0.25, fricative_hz: 1600.0, fricative_amp: 0.16, plosive: true },
        VI_FF => FormantPreset { f1: 420.0, f2: 1350.0, f3: 2500.0, bw1: 110.0, bw2: 160.0, bw3: 220.0, voiced: 0.12, fricative_hz: 4200.0, fricative_amp: 0.55, plosive: false },
        VI_TH => FormantPreset { f1: 440.0, f2: 1500.0, f3: 2600.0, bw1: 120.0, bw2: 160.0, bw3: 220.0, voiced: 0.18, fricative_hz: 3800.0, fricative_amp: 0.48, plosive: false },
        VI_DD => FormantPreset { f1: 380.0, f2: 1750.0, f3: 2650.0, bw1: 95.0, bw2: 145.0, bw3: 200.0, voiced: 0.35, fricative_hz: 3200.0, fricative_amp: 0.22, plosive: true },
        VI_KK => FormantPreset { f1: 410.0, f2: 1450.0, f3: 2350.0, bw1: 100.0, bw2: 150.0, bw3: 200.0, voiced: 0.28, fricative_hz: 2400.0, fricative_amp: 0.24, plosive: true },
        VI_CH => FormantPreset { f1: 360.0, f2: 1950.0, f3: 2700.0, bw1: 110.0, bw2: 160.0, bw3: 220.0, voiced: 0.10, fricative_hz: 2900.0, fricative_amp: 0.68, plosive: false },
        VI_SS => FormantPreset { f1: 340.0, f2: 1850.0, f3: 2800.0, bw1: 110.0, bw2: 160.0, bw3: 220.0, voiced: 0.08, fricative_hz: 5600.0, fricative_amp: 0.72, plosive: false },
        VI_NN => FormantPreset { f1: 310.0, f2: 1550.0, f3: 2450.0, bw1: 85.0, bw2: 140.0, bw3: 190.0, voiced: 0.68, fricative_hz: 0.0, fricative_amp: 0.04, plosive: false },
        VI_RR => FormantPreset { f1: 450.0, f2: 1320.0, f3: 1680.0, bw1: 95.0, bw2: 130.0, bw3: 150.0, voiced: 0.80, fricative_hz: 0.0, fricative_amp: 0.05, plosive: false },
        VI_AA => FormantPreset { f1: 730.0, f2: 1090.0, f3: 2440.0, bw1: 95.0, bw2: 130.0, bw3: 180.0, voiced: 1.00, fricative_hz: 0.0, fricative_amp: 0.06, plosive: false },
        VI_E => FormantPreset { f1: 530.0, f2: 1840.0, f3: 2480.0, bw1: 85.0, bw2: 130.0, bw3: 180.0, voiced: 0.96, fricative_hz: 0.0, fricative_amp: 0.05, plosive: false },
        VI_I => FormantPreset { f1: 290.0, f2: 2260.0, f3: 2960.0, bw1: 75.0, bw2: 120.0, bw3: 180.0, voiced: 0.92, fricative_hz: 0.0, fricative_amp: 0.06, plosive: false },
        VI_O => FormantPreset { f1: 540.0, f2: 880.0, f3: 2410.0, bw1: 90.0, bw2: 120.0, bw3: 180.0, voiced: 0.98, fricative_hz: 0.0, fricative_amp: 0.05, plosive: false },
        _ => FormantPreset { f1: 310.0, f2: 870.0, f3: 2240.0, bw1: 80.0, bw2: 115.0, bw3: 175.0, voiced: 0.90, fricative_hz: 0.0, fricative_amp: 0.05, plosive: false },
    }
}

#[derive(Clone, Copy, Default)]
struct BiquadState {
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadState {
    #[inline]
    fn bandpass(&mut self, x: f32, freq: f32, bw: f32, rate: f32) -> f32 {
        let f = freq.clamp(80.0, rate * 0.44);
        let r = (-PI * bw.clamp(40.0, 2400.0) / rate).exp();
        let c = 2.0 * r * (TAU * f / rate).cos();
        let r2 = r * r;
        let g = (1.0 - r2) * 0.5;
        let y = g * (x - self.x2) + c * self.y1 - r2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Expand standalone emergency digits (`911` -> `"Nine-one-one"` / `"nine-one-one"`)
/// so every TTS backend and viseme timeline articulates all three digits cleanly.
pub fn normalize_tts_speech_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 12);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"911") {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let right_ok = i + 3 == bytes.len() || !bytes[i + 3].is_ascii_alphanumeric();
            if left_ok && right_ok {
                let prefix = out.trim_end();
                let sentence_start = prefix.is_empty()
                    || prefix.ends_with(['.', '!', '?', '—', '-', ':', '"', '\'']);
                out.push_str(if sentence_start { "Nine-one-one" } else { "nine-one-one" });
                i += 3;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Deterministic pure-Rust expressive vocal synthesizer (Tier C).
pub fn synthesize_tier_c(req: &VoiceRequest) -> SynthesizedUtterance {
    let t0 = Instant::now();
    let spoken_text = normalize_tts_speech_text(&req.text);
    let tokens = text_to_viseme_tokens(&spoken_text);
    let female = req.voice.effective_female();
    let age = req.voice.age_band.to_ascii_lowercase();
    let is_child = age.contains("child");
    let is_young = age.contains("young");
    let is_senior = age.contains("senior") || age.contains("elder");
    let base_f0 = if is_child {
        265.0
    } else if female {
        if is_young {
            228.0
        } else if is_senior {
            182.0
        } else {
            206.0
        }
    } else if is_young {
        136.0
    } else if is_senior {
        104.0
    } else {
        118.0
    };
    let tract_scale = if is_child { 1.24 } else if female { 1.14 } else { 0.96 };
    let emotion_f0 = match req.emotion_tag.as_str() {
        "startled" | "panicked" | "carjack_panic" | "terrified_robbery" => 1.24,
        "annoyed" | "shove_furious" | "brawl_aggressive" => 1.12 + 0.14 * req.anger.clamp(0.0, 1.0),
        "amused" | "relaxed_corner_laugh" => 1.10,
        "whispered_911" => 0.96,
        "wet_miserable" => 0.93,
        _ => 1.0,
    };
    let f0_nom = (base_f0 * req.voice.pitch_scale.clamp(0.75, 1.30) * emotion_f0).clamp(80.0, 340.0);

    let emotion_speed = match req.emotion_tag.as_str() {
        "rushed" | "panicked" | "startled" | "carjack_panic" | "brawl_aggressive" => 1.16,
        "annoyed" | "shove_furious" | "terrified_robbery" => 1.08,
        "whispered_911" | "wet_miserable" | "calm" => 0.94,
        "relaxed_corner_laugh" => 0.98,
        _ => 1.0,
    };
    let rate_scale = (req.voice.speaking_rate.clamp(0.75, 1.35) * emotion_speed).clamp(0.70, 1.50);
    let base_unit_s = 0.068 / rate_scale;

    let mut total_s = 0.06f32;
    let mut spans: Vec<(usize, f32, f32, bool)> = Vec::with_capacity(tokens.len());
    for tok in &tokens {
        let dur = (tok.rel_dur * base_unit_s).max(0.025);
        spans.push((tok.viseme, total_s, total_s + dur, tok.stressed));
        total_s += dur;
    }
    total_s = (total_s + 0.08).clamp(0.28, 12.0);
    let n_samples = (total_s * VOICE_SAMPLE_RATE as f32) as usize;

    let is_question = req.text.trim_end().ends_with('?');
    let is_exclaim = req.text.trim_end().ends_with('!');
    let is_whisper = matches!(req.emotion_tag.as_str(), "whispered_911" | "whisper" | "hushed");
    let expr = req.voice.expressiveness.clamp(0.1, 1.0);
    let breath_amt = if is_whisper {
        0.58
    } else {
        (0.08
            + 0.14 * req.exertion.clamp(0.0, 1.0)
            + if matches!(req.emotion_tag.as_str(), "panicked" | "carjack_panic" | "terrified_robbery") {
                0.10
            } else {
                0.0
            })
        .clamp(0.05, 0.34)
    };

    let mut pcm = vec![0.0f32; n_samples];
    let mut rng = hash32(req.citizen_id ^ (req.utterance_id as u32) ^ 0x4F1B_BCDC) | 1;
    let mut glottal_phase = 0.0f32;
    let (mut bq1, mut bq2, mut bq3, mut bq_fric) = (
        BiquadState::default(),
        BiquadState::default(),
        BiquadState::default(),
        BiquadState::default(),
    );
    let mut cur_f = viseme_formant(VI_SIL);
    let smooth_k = 1.0 - (-1.0 / (0.018 * VOICE_SAMPLE_RATE as f32)).exp();
    let mut span_idx = 0usize;

    for i in 0..n_samples {
        let t = i as f32 / VOICE_SAMPLE_RATE as f32;
        let u = t / total_s;
        while span_idx + 1 < spans.len() && t >= spans[span_idx].2 {
            span_idx += 1;
        }
        let (vi, seg_start, seg_end, stressed) = if let Some(&s) = spans.get(span_idx) {
            if t >= s.1 && t <= s.2 { s } else { (VI_SIL, 0.0, 1.0, false) }
        } else {
            (VI_SIL, 0.0, 1.0, false)
        };
        let seg_u = ((t - seg_start) / (seg_end - seg_start).max(1e-4)).clamp(0.0, 1.0);
        let target = viseme_formant(vi);
        cur_f.f1 += (target.f1 * tract_scale - cur_f.f1) * smooth_k;
        cur_f.f2 += (target.f2 * tract_scale - cur_f.f2) * smooth_k;
        cur_f.f3 += (target.f3 * tract_scale - cur_f.f3) * smooth_k;
        cur_f.voiced += (target.voiced - cur_f.voiced) * smooth_k;

        // Expressive intonation contour: phrase arc + syllable emphasis + question rise / exclamation punch.
        let phrase_arc = if is_question {
            -0.08 * u + 0.24 * ((u - 0.65).max(0.0) / 0.35).powi(2)
        } else if is_exclaim {
            0.16 * (PI * u).sin() + 0.08 * req.arousal
        } else {
            0.09 * (PI * u).sin() - 0.12 * u
        };
        let stress_pitch = if stressed { 0.10 * (PI * seg_u).sin() } else { 0.0 };
        let vibrato = 0.012 * (TAU * 5.2 * t).sin();
        let f0 = f0_nom * (1.0 + expr * (phrase_arc + stress_pitch) + vibrato);

        glottal_phase += f0 / VOICE_SAMPLE_RATE as f32;
        if glottal_phase >= 1.0 {
            glottal_phase -= 1.0;
        }
        // Rosenberg-B soft glottal pulse (richer, warmer vocal harmonics than raw sawtooth).
        let open_q = 0.42;
        let glottal = if glottal_phase < open_q {
            let q = glottal_phase / open_q;
            0.5 * (1.0 - (PI * q).cos())
        } else if glottal_phase < open_q + 0.16 {
            let q = (glottal_phase - open_q) / 0.16;
            (PI * 0.5 * q).cos()
        } else {
            0.0
        } - 0.32;

        // Fast xorshift noise for aspiration & fricatives.
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let noise = (rng as f32 * (1.0 / 2_147_483_648.0)) - 1.0;

        // Plosive stop closure (first 45% quiet) followed by release burst.
        let seg_env = if vi == VI_SIL {
            0.0
        } else if target.plosive {
            if seg_u < 0.45 {
                0.04
            } else {
                let b = (seg_u - 0.45) / 0.55;
                (b * 6.0).min(1.0) * (1.0 - 0.5 * b)
            }
        } else {
            let a = (seg_u * 6.0).min(1.0);
            let r = ((1.0 - seg_u) * 5.0).min(1.0);
            a * r * if stressed { 1.18 } else { 0.94 }
        };

        let voiced_mix = if is_whisper { 0.22 } else { 1.0 };
        let exc = (glottal * voiced_mix * cur_f.voiced + noise * breath_amt * cur_f.voiced) * seg_env;
        let y1 = bq1.bandpass(exc, cur_f.f1, target.bw1, VOICE_SAMPLE_RATE as f32);
        let y2 = bq2.bandpass(exc, cur_f.f2, target.bw2, VOICE_SAMPLE_RATE as f32);
        let y3 = bq3.bandpass(exc, cur_f.f3, target.bw3, VOICE_SAMPLE_RATE as f32);

        let fric = if target.fricative_amp > 0.0 && target.fricative_hz > 0.0 {
            let burst_scale = if target.plosive && seg_u < 0.45 { 0.0 } else { 1.0 };
            bq_fric.bandpass(noise * target.fricative_amp * seg_env * burst_scale, target.fricative_hz, target.fricative_hz * 0.32, VOICE_SAMPLE_RATE as f32)
        } else {
            0.0
        };

        let global_env = (t / 0.025).min(1.0) * ((total_s - t) / 0.035).clamp(0.0, 1.0);
        pcm[i] = (y1 * 0.72 + y2 * 0.46 + y3 * 0.24 + fric * 0.65) * global_env;
    }

    condition_outdoor_voice(
        &mut pcm,
        VOICE_SAMPLE_RATE,
        req.exertion,
        &req.emotion_tag,
        req.arousal,
        req.anger,
        req.citizen_id,
    );
    let duration_s = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
    let word_spans = estimate_word_spans(&spoken_text, &pcm, VOICE_SAMPLE_RATE);
    let visemes = analyze_visemes(
        req.utterance_id,
        &spoken_text,
        &pcm,
        VOICE_SAMPLE_RATE,
        &word_spans,
        req.arousal,
        req.anger,
    );
    let synth_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rtf = if duration_s > 0.01 { (synth_ms * 1e-3) / duration_s as f64 } else { 0.0 };

    SynthesizedUtterance {
        utterance_id: req.utterance_id,
        citizen_id: req.citizen_id,
        spoken_text,
        pcm: Arc::from(pcm),
        sample_rate: VOICE_SAMPLE_RATE,
        duration_s,
        visemes: Arc::from(visemes),
        word_spans,
        backend_used: VoiceBackendKind::PureRustFallback,
        synth_ms,
        rtf,
    }
}

// ------------------------------------------------------------------ Vocal DSP conditioning & WAV IO

fn read_wav_mono_f32(path: &Path) -> Option<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).ok()?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let rate = spec.sample_rate.max(8_000);
    let frames = reader.duration() as usize;
    let mut out = Vec::with_capacity(frames);
    let mut acc = 0.0f32;
    let mut k = 0usize;
    let mut push = |v: f32| {
        acc += v;
        k += 1;
        if k == ch {
            out.push(acc / ch as f32);
            acc = 0.0;
            k = 0;
        }
    };
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => {
            for s in reader.samples::<f32>() {
                push(s.ok()?);
            }
        }
        (hound::SampleFormat::Int, 16) => {
            for s in reader.samples::<i16>() {
                push(s.ok()? as f32 / 32768.0);
            }
        }
        (hound::SampleFormat::Int, bits) => {
            let scale = 1.0 / (1u64 << (bits.saturating_sub(1))) as f32;
            for s in reader.samples::<i32>() {
                push(s.ok()? as f32 * scale);
            }
        }
    }
    Some((out, rate))
}

fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(input.len() - 1);
        let next = (idx + 1).min(input.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] * (1.0 - frac) + input[next] * frac);
    }
    out
}

/// Trim excessive leading/trailing silence while retaining 15 ms natural breath padding.
fn trim_silence(input: &[f32], rate: u32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let peak = input.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak < 1e-5 {
        return input.to_vec();
    }
    let thr = peak * 0.015;
    let pad = (0.015 * rate as f32) as usize;
    let first = input.iter().position(|&x| x.abs() >= thr).unwrap_or(0).saturating_sub(pad);
    let last = input.iter().rposition(|&x| x.abs() >= thr).map(|i| (i + pad + 1).min(input.len())).unwrap_or(input.len());
    if last <= first {
        input.to_vec()
    } else {
        input[first..last].to_vec()
    }
}

/// Target active-speech RMS level in dBFS for per-utterance loudness leveling:
/// `-18 dBFS` baseline reference, `-23 dBFS` for covert hushed 911 whispers,
/// and up to `-14 dBFS` for angry street shouts and carjack/brawl crises.
pub fn target_speech_rms_dbfs(emotion: &str, arousal: f32, anger: f32) -> f32 {
    let a = arousal.clamp(0.0, 1.0);
    let ang = anger.clamp(0.0, 1.0);
    match emotion.trim().to_ascii_lowercase().as_str() {
        "whispered_911" | "whisper" | "hushed" => -23.0,
        "shove_furious" | "brawl_aggressive" | "carjack_panic" => -14.0,
        "terrified_robbery" => -15.5,
        "startled" => (-15.5 + 1.6 * a).clamp(-15.6, -13.8),
        "panicked" => (-15.8 + 1.4 * a).clamp(-16.0, -14.2),
        "annoyed" => (-16.6 + 1.4 * ang).clamp(-16.8, -14.6),
        "rushed" => -17.0,
        "relaxed_corner_laugh" | "amused" | "warm" => -17.6,
        "wet_miserable" | "calm" => -18.0,
        _ => (-18.0 + 1.2 * a + 1.2 * ang).clamp(-18.5, -14.5),
    }
}

/// C1-continuous soft-knee limiter protecting utterance peaks strictly below `-1.5 dBFS`
/// (`VOICE_SOFT_CLIP_CEIL = 0.8414`) while leaving normal speech dynamics 100% linear.
#[inline]
fn soft_clip_minus_1p5_dbfs(x: f32) -> f32 {
    const KNEE: f32 = 0.62;
    const HEAD: f32 = VOICE_SOFT_CLIP_CEIL - KNEE;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        let over = (ax - KNEE) / HEAD;
        x.signum() * (KNEE + HEAD * over.tanh())
    }
}

/// Active-speech gated RMS measure (20 ms blocks >= 15% of peak block RMS) so silent
/// leading/trailing breaths and dramatic pauses never skew loudness normalization.
fn active_speech_rms(pcm: &[f32], rate: u32) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let block = ((0.020 * rate.max(8_000) as f32) as usize).max(64);
    let mut block_ms: Vec<f32> = Vec::with_capacity(pcm.len() / block + 1);
    let mut max_rms = 0.0f32;
    for chunk in pcm.chunks(block) {
        let ms = chunk.iter().map(|&v| v * v).sum::<f32>() / chunk.len() as f32;
        max_rms = max_rms.max(ms.sqrt());
        block_ms.push(ms);
    }
    if max_rms < 1e-6 {
        return 0.0;
    }
    let thr_ms = (max_rms * 0.15).powi(2);
    let (mut sum_ms, mut count) = (0.0f64, 0usize);
    for ms in block_ms {
        if ms >= thr_ms {
            sum_ms += ms as f64;
            count += 1;
        }
    }
    if count > 0 {
        (sum_ms / count as f64).sqrt() as f32
    } else {
        (pcm.iter().map(|&v| v * v).sum::<f32>() / pcm.len() as f32).sqrt()
    }
}

/// Normalize incoming TTS PCM softly toward its emotion-calibrated speech reference RMS
/// (`-18 dBFS` ± emotion offset: `-23 dBFS` whispered 911 .. `-14 dBFS` angry shout) with
/// smooth `-1.5 dBFS` soft-clip protection so quiet lines never sit below peers.
pub fn level_utterance_rms(pcm: &mut [f32], rate: u32, emotion: &str, arousal: f32, anger: f32) {
    let rms = active_speech_rms(pcm, rate);
    if rms <= 1e-5 {
        return;
    }
    let target_db = target_speech_rms_dbfs(emotion, arousal, anger);
    let target_rms = 10.0f32.powf(target_db / 20.0);
    let gain = (target_rms / rms).clamp(0.20, 8.0);
    for s in pcm.iter_mut() {
        *s = soft_clip_minus_1p5_dbfs(*s * gain);
    }
}

/// Pure-Rust outdoor vocal conditioning chain:
/// DC/85 Hz high-pass, chest warmth (~220 Hz) + clarity presence (~2.7 kHz) EQ,
/// gentle de-ess smoothing, optional exertion/whisper breath texture, soft-knee
/// dynamics compression, and per-utterance RMS leveling (`-18 dBFS` ± emotion offset,
/// soft-clip protected at `-1.5 dBFS`).
fn condition_outdoor_voice(
    pcm: &mut [f32],
    rate: u32,
    exertion: f32,
    emotion: &str,
    arousal: f32,
    anger: f32,
    citizen_id: u32,
) {
    if pcm.is_empty() {
        return;
    }
    let sr = rate as f32;
    let hp_a = spatial::one_pole_coeff(85.0, sr);
    let deess_a = spatial::one_pole_coeff(7_400.0, sr);
    let mut hp_z = 0.0f32;
    let mut deess_z = 0.0f32;
    let mut warm_bq = BiquadState::default();
    let mut pres_bq = BiquadState::default();
    let mut env = 0.0f32;
    let atk = 1.0 - (-1.0 / (0.008 * sr)).exp();
    let rel = 1.0 - (-1.0 / (0.090 * sr)).exp();
    let emo_lo = emotion.trim().to_ascii_lowercase();
    let breath_mix = if emo_lo == "whispered_911" {
        0.042
    } else if exertion > 0.25
        || matches!(
            emo_lo.as_str(),
            "panicked" | "startled" | "carjack_panic" | "terrified_robbery" | "brawl_aggressive"
        )
    {
        (0.026 * exertion.clamp(0.0, 1.0)
            + if matches!(emo_lo.as_str(), "panicked" | "carjack_panic" | "terrified_robbery") {
                0.018
            } else {
                0.0
            })
        .min(0.045)
    } else {
        0.0
    };
    let mut rng = hash32(citizen_id ^ 0xB8EA_7401) | 1;
    let mut breath_lp = 0.0f32;
    let breath_a = spatial::one_pole_coeff(2_600.0, sr);

    for s in pcm.iter_mut() {
        let x0 = if s.is_finite() { *s } else { 0.0 };
        // 85 Hz high-pass (DC & rumble removal).
        hp_z += hp_a * (x0 - hp_z);
        let x_hp = x0 - hp_z;

        // Subtle chest warmth (+1.8 dB @ 220 Hz) & vocal presence (+1.2 dB @ 2.7 kHz).
        let warm = warm_bq.bandpass(x_hp, 220.0, 160.0, sr);
        let pres = pres_bq.bandpass(x_hp, 2_700.0, 1_400.0, sr);
        let mut y = x_hp + warm * 0.20 + pres * 0.12;

        // Gentle outdoor de-ess smoothing above 7.4 kHz (removes studio-mic harshness).
        deess_z += deess_a * (y - deess_z);
        y = deess_z + (y - deess_z) * 0.68;

        // Soft-knee vocal dynamics compressor (2.5:1 above 0.16).
        let a = y.abs();
        let coeff = if a > env { atk } else { rel };
        env += coeff * (a - env);
        if env > 0.16 {
            let over = env / 0.16;
            let comp = over.powf(-0.60);
            y *= comp;
        }

        // Subtle exertion / whisper breath texture modulated by speech envelope.
        if breath_mix > 0.0 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let n = (rng as f32 * (1.0 / 2_147_483_648.0)) - 1.0;
            breath_lp += breath_a * (n - breath_lp);
            y += (n - breath_lp) * breath_mix * env.min(0.35);
        }

        *s = y;
    }

    // Per-utterance RMS loudness leveling (-18 dBFS ± emotion offset, -1.5 dBFS soft-clip).
    level_utterance_rms(pcm, rate, emotion, arousal, anger);

    // 4 ms edge micro-fades to guarantee zero click at buffer boundaries.
    let edge = ((0.004 * sr) as usize).min(pcm.len() / 2);
    for i in 0..edge {
        let w = i as f32 / edge.max(1) as f32;
        pcm[i] *= w;
        let tail = pcm.len() - 1 - i;
        pcm[tail] *= w;
    }
}

// ------------------------------------------------------------------ Text -> Viseme rules & 60 Hz PCM Analyzer

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeToken {
    pub viseme: usize,
    pub rel_dur: f32,
    pub word_idx: usize,
    pub stressed: bool,
}

/// Convert English text into a timed sequence of canonical viseme tokens (`VI_SIL..VI_U`)
/// using grapheme/digraph rules and punctuation pauses.
pub fn text_to_viseme_tokens(text: &str) -> Vec<VisemeToken> {
    let mut out = Vec::new();
    let mut word_idx = 0usize;
    for raw_word in text.split_whitespace() {
        let chars: Vec<char> = raw_word.chars().collect();
        let lower: Vec<char> = raw_word.to_ascii_lowercase().chars().collect();
        let mut i = 0usize;
        let mut vowel_seen = false;
        while i < lower.len() {
            let c = lower[i];
            let next = lower.get(i + 1).copied().unwrap_or('\0');
            let next2 = lower.get(i + 2).copied().unwrap_or('\0');

            // Punctuation pauses.
            if matches!(c, ',' | ';' | ':' | '—' | '-') {
                out.push(VisemeToken { viseme: VI_SIL, rel_dur: 1.5, word_idx, stressed: false });
                i += 1;
                continue;
            }
            if matches!(c, '.' | '!' | '?') {
                out.push(VisemeToken { viseme: VI_SIL, rel_dur: 2.2, word_idx, stressed: false });
                i += 1;
                continue;
            }
            if !c.is_ascii_alphabetic() {
                i += 1;
                continue;
            }

            let (vi, dur, step, is_vowel) = match (c, next, next2) {
                ('t', 'c', 'h') => (VI_CH, 1.1, 3, false),
                ('c', 'h', _) | ('s', 'h', _) | ('d', 'g', _) => (VI_CH, 1.05, 2, false),
                ('t', 'h', _) => (VI_TH, 0.95, 2, false),
                ('p', 'h', _) => (VI_FF, 1.0, 2, false),
                ('w', 'h', _) => (VI_U, 0.95, 2, false),
                ('n', 'g', _) => (VI_NN, 1.0, 2, false),
                ('c', 'k', _) => (VI_KK, 0.70, 2, false),
                ('o', 'o', _) | ('e', 'w', _) | ('u', 'e', _) => (VI_U, 1.75, 2, true),
                ('o', 'a', _) | ('o', 'w', _) | ('o', 'u', _) | ('a', 'w', _) | ('a', 'u', _) => (VI_O, 1.80, 2, true),
                ('e', 'e', _) | ('e', 'a', _) | ('i', 'e', _) => (VI_I, 1.70, 2, true),
                ('a', 'i', _) | ('a', 'y', _) | ('e', 'y', _) | ('e', 'i', _) => (VI_E, 1.75, 2, true),
                ('a', 'r', _) => (VI_AA, 1.65, 2, true),
                ('e', 'r', _) | ('i', 'r', _) | ('u', 'r', _) => (VI_RR, 1.35, 2, true),
                ('c', 'e', _) | ('c', 'i', _) => (VI_SS, 1.0, 1, false),
                ('p', _, _) | ('b', _, _) | ('m', _, _) => (VI_PP, 0.68, 1, false),
                ('f', _, _) | ('v', _, _) => (VI_FF, 0.95, 1, false),
                ('t', _, _) | ('d', _, _) | ('l', _, _) => (VI_DD, 0.72, 1, false),
                ('k', _, _) | ('g', _, _) | ('c', _, _) | ('q', _, _) | ('x', _, _) => (VI_KK, 0.72, 1, false),
                ('j', _, _) => (VI_CH, 0.95, 1, false),
                ('s', _, _) | ('z', _, _) => (VI_SS, 1.05, 1, false),
                ('n', _, _) => (VI_NN, 0.85, 1, false),
                ('r', _, _) => (VI_RR, 0.88, 1, false),
                ('w', _, _) => (VI_U, 0.90, 1, false),
                ('h', _, _) => (VI_AA, 0.60, 1, false),
                ('a', _, _) => (VI_AA, 1.55, 1, true),
                ('e', _, _) => {
                    // Silent trailing 'e' in words > 2 letters (e.g. "make", "time").
                    if i + 1 == lower.len() && lower.len() > 2 && vowel_seen {
                        i += 1;
                        continue;
                    }
                    (VI_E, 1.45, 1, true)
                }
                ('i', _, _) | ('y', _, _) => (VI_I, 1.45, 1, true),
                ('o', _, _) => (VI_O, 1.55, 1, true),
                ('u', _, _) => (VI_U, 1.50, 1, true),
                _ => (VI_AA, 0.8, 1, false),
            };
            let stressed = is_vowel && !vowel_seen && chars.iter().any(|ch| ch.is_ascii_alphabetic());
            if is_vowel {
                vowel_seen = true;
            }
            out.push(VisemeToken { viseme: vi, rel_dur: dur, word_idx, stressed });
            i += step;
        }
        // Brief natural inter-word breath gap.
        out.push(VisemeToken { viseme: VI_SIL, rel_dur: 0.42, word_idx, stressed: false });
        word_idx += 1;
    }
    if out.is_empty() {
        out.push(VisemeToken { viseme: VI_SIL, rel_dur: 1.0, word_idx: 0, stressed: false });
    }
    out
}

/// Detect active speech bounds `(start_s, end_s)` from synthesized PCM energy.
fn active_speech_bounds(pcm: &[f32], rate: u32) -> (f32, f32) {
    let dur = pcm.len() as f32 / rate.max(1) as f32;
    if pcm.is_empty() {
        return (0.0, 0.0);
    }
    let win = ((0.015 * rate as f32) as usize).max(64);
    let mut max_rms = 0.0f32;
    let mut blocks = Vec::new();
    for chunk in pcm.chunks(win) {
        let r = (chunk.iter().map(|&v| v * v).sum::<f32>() / chunk.len() as f32).sqrt();
        max_rms = max_rms.max(r);
        blocks.push(r);
    }
    if max_rms < 1e-5 {
        return (0.0, dur);
    }
    let thr = max_rms * 0.08;
    let b0 = blocks.iter().position(|&r| r >= thr).unwrap_or(0);
    let b1 = blocks.iter().rposition(|&r| r >= thr).map(|i| i + 1).unwrap_or(blocks.len());
    let s0 = (b0 * win) as f32 / rate as f32;
    let s1 = ((b1 * win).min(pcm.len())) as f32 / rate as f32;
    if s1 > s0 + 0.05 { (s0, s1) } else { (0.0, dur) }
}

/// Estimate word timing spans weighted by syllable/character complexity inside active PCM bounds.
pub fn estimate_word_spans(text: &str, pcm: &[f32], rate: u32) -> Vec<WordSpan> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let (s0, s1) = active_speech_bounds(pcm, rate);
    let active_dur = (s1 - s0).max(0.1);
    let weights: Vec<f32> = words
        .iter()
        .map(|w| {
            let alpha = w.chars().filter(|c| c.is_ascii_alphabetic()).count().max(1) as f32;
            let punct = if w.ends_with(['.', '!', '?']) { 2.5 } else if w.ends_with([',', ';', '—']) { 1.4 } else { 0.4 };
            alpha + punct
        })
        .collect();
    let sum: f32 = weights.iter().sum::<f32>().max(1.0);
    let mut spans = Vec::with_capacity(words.len());
    let mut cursor = s0;
    for (w, wt) in words.into_iter().zip(weights) {
        let len = active_dur * (wt / sum);
        spans.push(WordSpan { word: w.to_string(), start_s: cursor, end_s: (cursor + len).min(s1) });
        cursor += len;
    }
    spans
}

/// Precompute a 60 Hz `Vec<SpeechVisemeFrame>` fusing text grapheme/phoneme viseme rules,
/// optional word spans, and real synthesized PCM acoustic features (`RMS`, zero-crossing
/// sibilance, spectral tilt, syllable onset stress beats, co-articulation anticipation,
/// and crisp bilabial `VI_PP` mouth closures).
pub fn analyze_visemes(
    utterance_id: u64,
    text: &str,
    pcm: &[f32],
    sample_rate: u32,
    word_spans: &[WordSpan],
    arousal: f32,
    anger: f32,
) -> Vec<SpeechVisemeFrame> {
    let sr = sample_rate.max(8_000) as f32;
    let duration_s = pcm.len() as f32 / sr;
    let n_frames = ((duration_s * VISEME_FPS as f32).ceil() as usize).max(1);
    let tokens = text_to_viseme_tokens(text);
    let (speech_s0, speech_s1) = active_speech_bounds(pcm, sample_rate);

    // Map each token to a concrete `[start_s, end_s]` interval (aligned to `word_spans` when provided).
    let mut timed: Vec<(usize, f32, f32, bool)> = Vec::with_capacity(tokens.len());
    if !word_spans.is_empty() {
        let mut by_word: HashMap<usize, Vec<&VisemeToken>> = HashMap::new();
        for tok in &tokens {
            by_word.entry(tok.word_idx).or_default().push(tok);
        }
        for (wi, ws) in word_spans.iter().enumerate() {
            if let Some(wtoks) = by_word.get(&wi) {
                let wsum: f32 = wtoks.iter().map(|t| t.rel_dur).sum::<f32>().max(1e-3);
                let wdur = (ws.end_s - ws.start_s).max(0.02);
                let mut t = ws.start_s;
                for tok in wtoks {
                    let dt = wdur * (tok.rel_dur / wsum);
                    timed.push((tok.viseme, t, t + dt, tok.stressed));
                    t += dt;
                }
            }
        }
    }
    if timed.is_empty() {
        let total_w: f32 = tokens.iter().map(|t| t.rel_dur).sum::<f32>().max(1e-3);
        let active_dur = (speech_s1 - speech_s0).max(0.05);
        let mut t = speech_s0;
        for tok in &tokens {
            let dt = active_dur * (tok.rel_dur / total_w);
            timed.push((tok.viseme, t, t + dt, tok.stressed));
            t += dt;
        }
    }

    // Step 1: Extract raw 60 Hz PCM acoustic features (RMS, ZCR, spectral tilt).
    let hop = (sr / VISEME_FPS as f32).round() as usize;
    let win = (hop * 2).max(128);
    let mut energies = vec![0.0f32; n_frames];
    let mut zcrs = vec![0.0f32; n_frames];
    let mut tilts = vec![0.0f32; n_frames]; // 0 = bass/vowel heavy, 1 = high/sibilant heavy
    let lp_a = spatial::one_pole_coeff(1_350.0, sr);
    let mut max_rms = 1e-5f32;

    for f in 0..n_frames {
        let center = f * hop;
        let lo = center.saturating_sub(win / 2);
        let hi = (lo + win).min(pcm.len());
        if hi <= lo + 2 {
            continue;
        }
        let slice = &pcm[lo..hi];
        let mut sum_sq = 0.0f32;
        let mut lo_sq = 0.0f32;
        let mut hi_sq = 0.0f32;
        let mut zc = 0u32;
        let mut lp = slice[0];
        let mut prev = slice[0];
        let inv_n = 1.0 / slice.len() as f32;
        for (i, &x) in slice.iter().enumerate() {
            let w = 0.5 - 0.5 * (TAU * i as f32 * inv_n).cos();
            let xw = x * w;
            sum_sq += xw * xw;
            lp += lp_a * (x - lp);
            let h = x - lp;
            lo_sq += (lp * w) * (lp * w);
            hi_sq += (h * w) * (h * w);
            if (prev <= 0.0 && x > 0.0) || (prev >= 0.0 && x < 0.0) {
                zc += 1;
            }
            prev = x;
        }
        let rms = (sum_sq * inv_n * 2.67).sqrt();
        max_rms = max_rms.max(rms);
        energies[f] = rms;
        zcrs[f] = zc as f32 / slice.len() as f32;
        tilts[f] = hi_sq / (lo_sq + hi_sq + 1e-9);
    }

    // Normalize vocal energy smoothly (`0..=1`) and detect syllable onset stress beats.
    let norm_scale = (0.85 / max_rms.max(0.05)).min(10.0);
    let mut norm_e = vec![0.0f32; n_frames];
    for f in 0..n_frames {
        let raw = (energies[f] * norm_scale).clamp(0.0, 1.5);
        norm_e[f] = (raw / (0.65 + raw)).clamp(0.0, 1.0);
    }

    let mut slow_env = 0.0f32;
    let mut stress_hold = 0.0f32;
    let mut raw_frames = Vec::with_capacity(n_frames);
    let arousal_boost = 1.0 + 0.30 * arousal.clamp(0.0, 1.0) + 0.25 * anger.clamp(0.0, 1.0);

    for f in 0..n_frames {
        let t_s = f as f32 / VISEME_FPS as f32;
        let energy = norm_e[f];
        let zcr = zcrs[f];
        let tilt = tilts[f];
        let speaking = energy > 0.045;

        // Syllable onset detector for conversational hand gestures & brow accents.
        slow_env += 0.14 * (energy - slow_env);
        let onset = ((energy - slow_env) * 3.4 * arousal_boost).clamp(0.0, 1.0);
        stress_hold = (stress_hold * 0.78).max(onset);

        let mut weights = [0.0f32; VISEME_COUNT];
        // Sample timed viseme sequence with 45 ms co-articulation kernel (slight anticipation!).
        let look_t = t_s + 0.022;
        let mut vowel_stress = false;
        let mut total_w = 0.0f32;
        for &(vi, a, b, stressed) in &timed {
            let mid = 0.5 * (a + b);
            let half = (0.5 * (b - a)).max(0.024) + 0.026;
            let d = (look_t - mid).abs();
            if d < half {
                let u = 1.0 - d / half;
                let w = u * u * (3.0 - 2.0 * u);
                weights[vi] += w;
                total_w += w;
                if stressed && d < half * 0.65 {
                    vowel_stress = true;
                }
            }
        }
        if total_w > 1e-4 {
            for w in &mut weights {
                *w /= total_w;
            }
        } else {
            weights[VI_SIL] = 1.0;
        }

        // Acoustic fusion: real PCM sibilance (high ZCR + high spectral tilt) reinforces
        // fricative visemes; strong low-band vowel energy reinforces open vowels!
        if speaking {
            let sibilance = ((zcr - 0.14) / 0.16).clamp(0.0, 1.0) * ((tilt - 0.35) / 0.45).clamp(0.0, 1.0);
            if sibilance > 0.15 {
                let boost = sibilance * 0.55;
                if weights[VI_FF] + weights[VI_TH] + weights[VI_CH] > 0.25 {
                    weights[VI_FF] *= 1.0 + boost;
                    weights[VI_CH] *= 1.0 + boost;
                } else {
                    weights[VI_SS] = (weights[VI_SS] + boost).min(1.0);
                }
            }
            let vowelness = (1.0 - tilt).clamp(0.0, 1.0) * energy;
            if vowelness > 0.25 {
                let v_sum = weights[VI_AA] + weights[VI_E] + weights[VI_I] + weights[VI_O] + weights[VI_U];
                if v_sum > 0.05 {
                    let s = 1.0 + 0.35 * vowelness;
                    for idx in [VI_AA, VI_E, VI_I, VI_O, VI_U] {
                        weights[idx] *= s;
                    }
                }
            }
            // Scale active visemes by acoustic vocal energy so pauses visibly relax mouth.
            let act = ((energy - 0.035) / 0.22).clamp(0.0, 1.0);
            weights[VI_SIL] = (weights[VI_SIL] * 0.35 + (1.0 - act)).clamp(0.0, 1.0);
            let non_sil: f32 = weights[1..].iter().sum();
            if non_sil > 1e-4 {
                let scale = act / non_sil.max(1.0);
                for w in &mut weights[1..] {
                    *w = (*w * scale).clamp(0.0, 1.0);
                }
            }
        } else {
            weights = [0.0; VISEME_COUNT];
            weights[VI_SIL] = 1.0;
        }

        // Preserve crisp bilabial closure on VI_PP (p/b/m forces jaw toward 0 briefly!).
        let pp_close = weights[VI_PP].clamp(0.0, 1.0);
        let raw_jaw = weights[VI_AA] * 0.96
            + weights[VI_O] * 0.66
            + weights[VI_E] * 0.56
            + weights[VI_I] * 0.36
            + weights[VI_U] * 0.32
            + weights[VI_RR] * 0.28
            + weights[VI_CH] * 0.24
            + weights[VI_DD] * 0.20
            + weights[VI_KK] * 0.22
            + weights[VI_NN] * 0.18
            + weights[VI_TH] * 0.18
            + weights[VI_SS] * 0.14
            + weights[VI_FF] * 0.10;
        let jaw_open = (raw_jaw * (0.45 + 0.65 * energy) * (1.0 - 0.88 * pp_close) * arousal_boost.min(1.22))
            .clamp(0.0, 1.0);

        let lip_round = ((weights[VI_U] * 0.96 + weights[VI_O] * 0.78 + weights[VI_CH] * 0.46 + weights[VI_RR] * 0.40)
            * (0.45 + 0.65 * energy))
            .clamp(0.0, 1.0);

        let stress_beat = (stress_hold * if vowel_stress { 1.15 } else { 0.85 }).clamp(0.0, 1.0);

        raw_frames.push(SpeechVisemeFrame {
            visemes: weights,
            jaw_open: if speaking { jaw_open } else { 0.0 },
            lip_round: if speaking { lip_round } else { 0.0 },
            vocal_energy: energy,
            stress_beat: if speaking { stress_beat } else { 0.0 },
            is_speaking: speaking,
            utterance_id,
            time_s: t_s,
        });
    }

    // Step 2: Temporal co-articulation smoothing (crisp attack, smooth decay, keeping VI_PP tight).
    let mut smoothed = raw_frames.clone();
    for f in 1..n_frames {
        let prev = smoothed[f - 1];
        let cur = raw_frames[f];
        let mut v = [0.0f32; VISEME_COUNT];
        for k in 0..VISEME_COUNT {
            let alpha = if k == VI_PP {
                0.78 // crisp bilabial lip closure
            } else if cur.visemes[k] > prev.visemes[k] {
                0.62 // responsive articulation onset
            } else {
                0.38 // natural co-articulated release
            };
            v[k] = (prev.visemes[k] + alpha * (cur.visemes[k] - prev.visemes[k])).clamp(0.0, 1.0);
        }
        let j_a = if cur.jaw_open < prev.jaw_open && cur.visemes[VI_PP] > 0.35 { 0.80 } else { 0.52 };
        smoothed[f] = SpeechVisemeFrame {
            visemes: v,
            jaw_open: (prev.jaw_open + j_a * (cur.jaw_open - prev.jaw_open)).clamp(0.0, 1.0),
            lip_round: (prev.lip_round + 0.48 * (cur.lip_round - prev.lip_round)).clamp(0.0, 1.0),
            vocal_energy: (prev.vocal_energy + 0.55 * (cur.vocal_energy - prev.vocal_energy)).clamp(0.0, 1.0),
            stress_beat: cur.stress_beat,
            is_speaking: cur.is_speaking,
            utterance_id,
            time_s: cur.time_s,
        };
    }

    smoothed
}

// ------------------------------------------------------------------ Unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::Bank;

    fn fallback_config() -> NpcVoiceConfig {
        NpcVoiceConfig {
            enabled: true,
            backend: VoiceBackendKind::PureRustFallback,
            ..Default::default()
        }
    }

    fn req(id: u64, citizen: u32, text: &str, pos: [f32; 3], yaw: f32) -> VoiceRequest {
        VoiceRequest {
            utterance_id: id,
            citizen_id: citizen,
            text: text.into(),
            voice: VoiceSpec::for_citizen(citizen),
            emotion_tag: "calm".into(),
            arousal: 0.4,
            anger: 0.0,
            valence: 0.2,
            exertion: 0.0,
            world_pos: pos,
            world_vel: [0.0; 3],
            speaker_yaw: yaw,
            priority: 3,
            lookahead_prebuffer: false,
            interrupt_speaker: false,
            sim_time_s: 0.0,
            slm_context_json: None,
        }
    }

    fn render_frames(off: &mut crate::Offline, secs: f32) -> Vec<f32> {
        let mut out = Vec::new();
        off.render(&mut out, (secs * VOICE_SAMPLE_RATE as f32) as usize);
        out
    }

    fn channel_rms(stereo: &[f32], ch: usize) -> f32 {
        let n = stereo.len() / 2;
        if n == 0 {
            return 0.0;
        }
        let s: f32 = stereo.iter().skip(ch).step_by(2).map(|x| x * x).sum();
        (s / n as f32).sqrt()
    }

    #[test]
    fn disabled_runtime_is_zero_overhead_and_exact_off_parity() {
        let bank = Arc::new(Bank::empty());
        let (mut engine, mut offline) = Engine::offline(bank, VOICE_SAMPLE_RATE);
        let mut rt = NpcVoiceRuntime::disabled();
        assert!(!rt.is_enabled());
        assert_eq!(rt.submit(req(1, 10, "Hello there!", [0.0, 1.6, -2.0], 0.0), [0.0, 1.6, 0.0]), SubmitOutcome::Disabled);
        rt.frame(&mut engine, &Listener::default(), &[], 0.0);
        assert!(rt.active_viseme_frame(10, 0.1).is_none());
        let pcm = render_frames(&mut offline, 0.1);
        assert!(pcm.iter().all(|&x| x == 0.0), "disabled voice runtime must produce exact silence");
    }

    #[test]
    fn tier_c_deterministic_and_bounded_with_60hz_visemes() {
        let cfg = fallback_config();
        let r = req(7, 42, "Pop by the bay soon, she says!", [0.0, 1.6, -3.0], 0.0);
        let a = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
        let b = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
        assert_eq!(a.backend_used, VoiceBackendKind::PureRustFallback);
        assert_eq!(a.pcm.len(), b.pcm.len());
        assert_eq!(&*a.pcm, &*b.pcm, "Tier C must be sample-exact deterministic");
        assert!(a.pcm.iter().all(|x| x.is_finite() && x.abs() <= 0.96));
        assert!(a.duration_s > 0.6 && a.duration_s < 6.0, "dur {}", a.duration_s);
        let expected_frames = (a.duration_s * VISEME_FPS as f32).ceil() as usize;
        assert_eq!(a.visemes.len(), expected_frames);
        // Must contain real speech energy, bilabial VI_PP ("Pop", "by", "bay"), sibilant VI_SS ("soon", "says"), and rounded vowels.
        assert!(a.visemes.iter().any(|f| f.is_speaking && f.vocal_energy > 0.25));
        assert!(a.visemes.iter().any(|f| f.visemes[VI_PP] > 0.25), "expected VI_PP bilabial");
        assert!(a.visemes.iter().any(|f| f.visemes[VI_SS] > 0.20), "expected VI_SS sibilant");
        assert!(a.visemes.iter().any(|f| f.jaw_open > 0.25), "expected jaw opening on vowels");
        assert!(a.visemes.iter().any(|f| f.lip_round > 0.20), "expected lip rounding on 'soon'");
        assert!(a.visemes.iter().any(|f| f.stress_beat > 0.15), "expected prosodic stress beats");
        for f in a.visemes.iter() {
            assert!(f.visemes.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            assert!(f.jaw_open.is_finite() && (0.0..=1.0).contains(&f.jaw_open));
            assert!(f.lip_round.is_finite() && (0.0..=1.0).contains(&f.lip_round));
            assert!(f.vocal_energy.is_finite() && (0.0..=1.0).contains(&f.vocal_energy));
            assert!(f.stress_beat.is_finite() && (0.0..=1.0).contains(&f.stress_beat));
        }
    }

    #[test]
    fn lookahead_prebuffer_hits_cache_with_zero_latency_and_lru_caps_at_32() {
        let cfg = fallback_config();
        let bank = Arc::new(Bank::empty());
        let (mut engine, mut offline) = Engine::offline(bank, VOICE_SAMPLE_RATE);
        let mut rt = NpcVoiceRuntime::new(cfg.clone());
        let listener = Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        engine.send(crate::Cmd::Listener(listener));

        // 1. Pre-buffer a line while speaker is at 29 m (outside 26 m hearing, inside 34 m prebuffer).
        let mut pre = req(101, 5, "Did you grab coffee at the corner?", [2.0, 1.6, -29.0], 0.0);
        pre.lookahead_prebuffer = true;
        assert_eq!(rt.submit(pre.clone(), listener.pos), SubmitOutcome::QueuedPrebuffer);

        // Wait briefly for the background worker to finish Tier C (~2 ms).
        let t0 = Instant::now();
        while rt.stats().cached_clips == 0 && t0.elapsed().as_secs_f32() < 2.0 {
            rt.frame(&mut engine, &listener, &[], 0.1);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(rt.stats().cached_clips, 1, "lookahead clip should populate cache");
        assert_eq!(rt.active_speaker_count(), 0, "lookahead must NOT start audio playback");

        // 2. Now listener walks closer (3 m) and playback is triggered -> 0 ms cache hit!
        let mut play = pre;
        play.utterance_id = 102;
        play.lookahead_prebuffer = false;
        play.world_pos = [2.0, 1.6, -3.0];
        play.sim_time_s = 1.0;
        assert_eq!(rt.submit(play, listener.pos), SubmitOutcome::PlayedFromCache);
        assert_eq!(rt.stats().cache_hits, 1);
        assert_eq!(rt.stats().lookahead_hits, 1);

        rt.frame(&mut engine, &listener, &[], 1.0);
        assert_eq!(rt.active_speaker_count(), 1);
        let pcm = render_frames(&mut offline, 0.25);
        assert!(channel_rms(&pcm, 1) > channel_rms(&pcm, 0) * 1.15, "speaker at +x must pan right");

        // Sync cursor and verify active_viseme_frame returns live lip-sync data.
        rt.frame(&mut engine, &listener, &[], 1.25);
        let vf = rt.active_viseme_frame(5, 1.25).expect("active viseme frame during speech");
        assert_eq!(vf.utterance_id, 102);

        // 3. Verify LRU cache strictly caps at DEFAULT_CACHE_CAPACITY (32).
        for i in 0..45u64 {
            let r = req(200 + i, 50 + i as u32, &format!("Unique street line number {i}."), [0.0, 1.6, -4.0], 0.0);
            let u = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
            rt.inject_cached(&r, u, true);
        }
        assert_eq!(rt.stats().cached_clips, DEFAULT_CACHE_CAPACITY);
    }

    #[test]
    fn concurrency_cap_enforces_max_three_and_priority_eviction() {
        let cfg = fallback_config();
        let bank = Arc::new(Bank::empty());
        let (mut engine, mut offline) = Engine::offline(bank, VOICE_SAMPLE_RATE);
        let mut rt = NpcVoiceRuntime::new(cfg.clone());
        let listener = Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        engine.send(crate::Cmd::Listener(listener));

        // Pre-populate 4 distinct speakers (3 normal priority, 1 urgent priority 7).
        for i in 0..4u32 {
            let mut r = req(300 + i as u64, 10 + i, "San Francisco fog is rolling in quickly today.", [0.0, 1.6, -(3.0 + i as f32 * 2.0)], 0.0);
            r.priority = if i == 3 { 7 } else { 2 };
            let u = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
            rt.inject_cached(&r, u, false);
            assert_eq!(rt.submit(r, listener.pos), SubmitOutcome::PlayedFromCache);
        }
        rt.frame(&mut engine, &listener, &[], 0.0);
        assert_eq!(rt.active_speaker_count(), MAX_ACTIVE_NPC_VOICES, "must cap at 3 simultaneous speakers");
        assert_eq!(rt.stats().evicted_lower_priority, 1, "priority-7 speaker must evict farthest priority-2 speaker");
        assert!(rt.active_viseme_frame(13, 0.1).is_some(), "priority-7 speaker is active");

        // Advance a few frames and verify priority-weighted overlap ducking attenuates secondary voices (~2-3 dB)
        // while keeping the priority-7 foreground speaker at full 1.0 gain.
        for step in 1..=12 {
            rt.frame(&mut engine, &listener, &[], step as f64 / 60.0);
        }
        let fg = rt.active.iter().find(|a| a.citizen_id == 13 && a.fading_out_since.is_none()).unwrap();
        let bg = rt.active.iter().find(|a| a.citizen_id != 13 && a.fading_out_since.is_none()).unwrap();
        assert!((fg.duck_gain - 1.0).abs() < 0.02, "foreground speaker keeps full level: {}", fg.duck_gain);
        assert!(bg.duck_gain < 0.82 && bg.duck_gain > 0.68, "secondary speaker ducks ~2-3 dB: {}", bg.duck_gain);

        let pcm = render_frames(&mut offline, 0.2);
        assert!(pcm.iter().all(|x| x.is_finite() && x.abs() <= 0.91));
    }

    #[test]
    fn barge_in_interrupts_smoothly_in_40ms_without_click_and_head_cone_muffles_back() {
        let cfg = fallback_config();
        let bank = Arc::new(Bank::empty());
        let (mut engine, mut offline) = Engine::offline(bank, VOICE_SAMPLE_RATE);
        let mut rt = NpcVoiceRuntime::new(cfg.clone());
        let listener = Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        engine.send(crate::Cmd::Listener(listener));

        // Start a calm multi-second sentence.
        let r1 = req(400, 77, "So I was thinking we could grab pastries down on Valencia street after lunch.", [0.0, 1.6, -2.5], 0.0);
        let u1 = NpcVoiceRuntime::synthesize_blocking(&cfg, &r1);
        rt.inject_cached(&r1, u1, false);
        assert_eq!(rt.submit(r1, listener.pos), SubmitOutcome::PlayedFromCache);
        rt.frame(&mut engine, &listener, &[], 0.0);
        let part1 = render_frames(&mut offline, 0.35);

        // Mid-sentence barge-in exclamation!
        let mut r2 = req(401, 77, "Whoa—hey! Watch it!", [0.0, 1.6, -2.5], 0.0);
        r2.emotion_tag = "startled".into();
        r2.arousal = 0.95;
        r2.priority = 7;
        r2.interrupt_speaker = true;
        r2.sim_time_s = 0.35;
        let u2 = NpcVoiceRuntime::synthesize_blocking(&cfg, &r2);
        rt.inject_cached(&r2, u2, false);
        assert_eq!(rt.submit(r2, listener.pos), SubmitOutcome::PlayedFromCache);
        rt.frame(&mut engine, &listener, &[], 0.35);
        assert_eq!(rt.stats().barge_ins, 1);
        assert_eq!(rt.active_viseme_frame(77, 0.38).unwrap().utterance_id, 401);

        let part2 = render_frames(&mut offline, 0.25);
        // Check zero discontinuity click at the barge-in seam.
        let seam_step = (part2[0] - part1[part1.len() - 2]).abs().max((part2[1] - part1[part1.len() - 1]).abs());
        assert!(seam_step < 0.08, "barge-in crossfade had a click: {seam_step}");

        // Head-cone verification: facing listener (yaw=0 -> +z toward listener at z=0 from z=-3) vs facing away (yaw=PI -> -z).
        let measure_energy = |yaw: f32| {
            let (mut e2, mut o2) = Engine::offline(Arc::new(Bank::empty()), VOICE_SAMPLE_RATE);
            e2.send(crate::Cmd::Listener(listener));
            let mut rt2 = NpcVoiceRuntime::new(cfg.clone());
            let mut r = req(500, 88, "She sells seashells down by the foggy San Francisco shore!", [0.0, 1.6, -3.0], yaw);
            r.sim_time_s = 0.0;
            let u = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
            rt2.inject_cached(&r, u, false);
            rt2.submit(r, listener.pos);
            rt2.frame(&mut e2, &listener, &[], 0.0);
            let pcm = render_frames(&mut o2, 0.8);
            // Measure high-frequency (> 3 kHz) energy via 1-sample difference proxy.
            let mono: Vec<f32> = pcm.iter().step_by(2).copied().collect();
            let hf = (mono.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum::<f32>() / mono.len().max(1) as f32).sqrt();
            let rms = channel_rms(&pcm, 0);
            (rms, hf)
        };
        let (rms_front, hf_front) = measure_energy(0.0);
        let (rms_back, hf_back) = measure_energy(PI);
        assert!(rms_front > rms_back * 1.25, "facing toward listener must be louder: {rms_front} vs {rms_back}");
        assert!(hf_front > hf_back * 2.0, "facing away must strongly muffle high frequencies: {hf_front} vs {hf_back}");
    }

    #[test]
    fn director_off_parity_when_npc_voice_not_enabled() {
        use crate::city::{CityInput, Director, Menu, Place, PlayerAudio, Weather};
        let bank = Arc::new(Bank::empty());
        let run = |enable_disabled_check: bool| {
            let (mut engine, mut offline) = Engine::offline(bank.clone(), VOICE_SAMPLE_RATE);
            let mut dir = Director::new(19);
            if enable_disabled_check {
                assert!(dir.npc_voice.is_none());
            }
            let mut pcm = Vec::new();
            for _ in 0..15 {
                let inp = CityInput {
                    dt: 1.0 / 60.0,
                    listener: Listener::default(),
                    player: PlayerAudio::None,
                    cars: &[],
                    walkers_near: 2.0,
                    weather: Weather::default(),
                    hour: 12.0,
                    place: Place { density: 0.5, water: 0.0, green: 0.1 },
                    ui: 0,
                    menu: Menu::None,
                    volume: 1.0,
                };
                dir.frame(&mut engine, &inp);
                offline.render(&mut pcm, (VOICE_SAMPLE_RATE / 60) as usize);
            }
            pcm
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn tier_a_json_lines_ipc_roundtrip_via_worker_mock() {
        // Exercises the real Rust <-> Python JSON-lines subprocess protocol end-to-end
        // without requiring external model weights (skips only if python3 is absent).
        if Command::new("python3").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_err() {
            return;
        }
        let cfg = NpcVoiceConfig {
            enabled: true,
            backend: VoiceBackendKind::NeuralWorker,
            python_bin: Some("python3".into()),
            ..Default::default()
        };
        let Some(script) = NeuralWorkerClient::discover_script(&cfg) else {
            return;
        };
        let mut cmd = Command::new("python3");
        cmd.arg(&script)
            .arg("--stdio")
            .arg("--mock")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn mock worker");
        let stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut ready_line = String::new();
        stdout.read_line(&mut ready_line).unwrap();
        let ready: WorkerReadyMsg = serde_json::from_str(ready_line.trim()).unwrap();
        assert_eq!(ready.kind, "ready");
        assert!(ready.ok);

        let mut client = NeuralWorkerClient { child, stdin, stdout };
        let r = req(901, 14, "911, watch out for the cyclist!", [1.0, 1.6, -2.0], 0.0);
        let utt = client.synthesize(&r).expect("mock worker synthesis");
        assert_eq!(utt.backend_used, VoiceBackendKind::NeuralWorker);
        assert_eq!(utt.spoken_text, "Nine-one-one, watch out for the cyclist!");
        assert_eq!(utt.sample_rate, VOICE_SAMPLE_RATE);
        assert!(utt.duration_s > 0.3 && !utt.pcm.is_empty());
        assert!(!utt.word_spans.is_empty());
        assert!(utt.visemes.iter().any(|v| v.is_speaking && v.vocal_energy > 0.2));
    }

    #[test]
    fn normalizes_911_digit_pronunciation_without_touching_longer_numbers() {
        assert_eq!(
            normalize_tts_speech_text("911, someone just stole a car!"),
            "Nine-one-one, someone just stole a car!"
        );
        assert_eq!(
            normalize_tts_speech_text("Call 911 right now!"),
            "Call nine-one-one right now!"
        );
        assert_eq!(
            normalize_tts_speech_text("Meet at 9110 Market St."),
            "Meet at 9110 Market St."
        );
        let cfg = fallback_config();
        let r = req(912, 15, "911! Hurry!", [0.0, 1.6, -3.0], 0.0);
        let utt = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
        assert_eq!(utt.spoken_text, "Nine-one-one! Hurry!");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn tier_b_macos_say_produces_spoken_audio_and_visemes() {
        let cfg = NpcVoiceConfig {
            enabled: true,
            backend: VoiceBackendKind::MacOsSay,
            ..Default::default()
        };
        let r = req(950, 21, "Hey, did you grab coffee before the rain started?", [0.5, 1.6, -2.5], 0.0);
        let utt = NpcVoiceRuntime::synthesize_blocking(&cfg, &r);
        assert_eq!(utt.backend_used, VoiceBackendKind::MacOsSay);
        assert_eq!(utt.sample_rate, VOICE_SAMPLE_RATE);
        assert!(utt.duration_s > 1.0 && utt.duration_s < 6.0, "dur {}", utt.duration_s);
        assert!(utt.pcm.iter().all(|x| x.is_finite() && x.abs() <= 0.96));
        let rms = (utt.pcm.iter().map(|v| v * v).sum::<f32>() / utt.pcm.len() as f32).sqrt();
        assert!(rms > 0.05 && rms < 0.35, "calibrated speech rms {rms}");
        assert!(utt.visemes.iter().any(|f| f.jaw_open > 0.30 && f.is_speaking));
    }

    #[test]
    fn outdoor_early_reflections_bloom_left_at_14ms_and_right_at_27ms() {
        let listener = Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        let render_burst = |street_density: f32| -> Vec<f32> {
            let (mut engine, mut offline) = Engine::offline(Arc::new(Bank::empty()), VOICE_SAMPLE_RATE);
            engine.send(crate::Cmd::Listener(listener));
            // 2 ms burst centered at t = 1 ms (samples 48..144) inside an 80 ms clip so the
            // direct sound finishes cleanly before the 14 ms and 27 ms outdoor reflection windows.
            let mut burst = vec![0.0f32; (0.080 * VOICE_SAMPLE_RATE as f32) as usize];
            for i in 48..144 {
                let u = (i - 48) as f32 / 96.0;
                burst[i] = 0.65 * (PI * u).sin() * (TAU * 900.0 * i as f32 / VOICE_SAMPLE_RATE as f32).sin();
            }
            engine.send_voice(VoiceSlotMsg::Play {
                slot: 0,
                utterance_id: 777,
                citizen_id: 77,
                pcm: Arc::from(burst),
                sample_rate: VOICE_SAMPLE_RATE,
                pos: [0.0, 1.6, -2.0], // centered 2 m in front of listener
                vel: [0.0; 3],
                forward: [0.0, 0.0, 1.0],
                gain: 1.0,
                pitch: 1.0,
                street_density,
                fade_in_s: 0.0,
            });
            render_frames(&mut offline, 0.060)
        };

        let window_rms = |stereo: &[f32], ch: usize, t0_ms: f32, t1_ms: f32| -> f32 {
            let s0 = ((t0_ms * 1e-3 * VOICE_SAMPLE_RATE as f32) as usize).min(stereo.len() / 2);
            let s1 = ((t1_ms * 1e-3 * VOICE_SAMPLE_RATE as f32) as usize).min(stereo.len() / 2);
            let n = s1.saturating_sub(s0).max(1);
            let sum: f32 = (s0..s1).map(|i| stereo[2 * i + ch].powi(2)).sum();
            (sum / n as f32).sqrt()
        };

        let street = render_burst(0.75);
        let park = render_burst(0.0);

        let direct_l = window_rms(&street, 0, 0.5, 4.5);
        let direct_r = window_rms(&street, 1, 0.5, 4.5);
        assert!((direct_l - direct_r).abs() < direct_l * 0.05, "centered direct sound must be balanced");

        // ~14 ms pavement/near-wall reflection window: left-biased!
        let r14_l = window_rms(&street, 0, 13.5, 19.5);
        let r14_r = window_rms(&street, 1, 13.5, 19.5);
        assert!(r14_l > r14_r * 1.8, "14 ms tap must be left-biased: L={r14_l:.5} R={r14_r:.5}");

        // ~27 ms opposite-facade reflection window: right-biased!
        let r27_l = window_rms(&street, 0, 26.5, 33.5);
        let r27_r = window_rms(&street, 1, 26.5, 33.5);
        assert!(r27_r > r27_l * 1.8, "27 ms tap must be right-biased: L={r27_l:.5} R={r27_r:.5}");

        // Reflection energy sits in subtle outdoor -22..-14 dB band relative to direct and scales with street_density.
        let refl_db = 20.0 * (r14_l / direct_l).log10();
        assert!((-22.5..=-14.0).contains(&refl_db), "outdoor 14 ms reflection level {refl_db:.2} dB");
        let park_r14_l = window_rms(&park, 0, 13.5, 19.5);
        assert!(r14_l > park_r14_l * 1.6, "urban street density must boost outdoor reflections: {r14_l:.5} vs {park_r14_l:.5}");
    }

    #[test]
    fn rms_loudness_leveling_matches_emotion_targets_and_protects_soft_clip() {
        let make_speech_wave = |amp: f32, spike_amp: f32| -> Vec<f32> {
            let n = VOICE_SAMPLE_RATE as usize;
            let mut pcm = vec![0.0f32; n];
            for (i, s) in pcm.iter_mut().enumerate() {
                let t = i as f32 / VOICE_SAMPLE_RATE as f32;
                // Two 350 ms active speech syllables separated by a 150 ms natural pause.
                let active = (0.05..0.40).contains(&t) || (0.55..0.90).contains(&t);
                if active {
                    *s = amp * (TAU * 210.0 * t).sin() * 0.7 + amp * (TAU * 630.0 * t).sin() * 0.3;
                }
            }
            if spike_amp > 0.0 {
                pcm[10_000] = spike_amp;
                pcm[10_001] = -spike_amp;
            }
            pcm
        };

        // Quiet calm line and louder calm line must converge right onto -18 dBFS reference RMS!
        let mut quiet_calm = make_speech_wave(0.035, 0.0);
        let mut loud_calm = make_speech_wave(0.45, 0.0);
        level_utterance_rms(&mut quiet_calm, VOICE_SAMPLE_RATE, "calm", 0.3, 0.0);
        level_utterance_rms(&mut loud_calm, VOICE_SAMPLE_RATE, "calm", 0.3, 0.0);
        let db_q = 20.0 * active_speech_rms(&quiet_calm, VOICE_SAMPLE_RATE).log10();
        let db_l = 20.0 * active_speech_rms(&loud_calm, VOICE_SAMPLE_RATE).log10();
        assert!((db_q - (-18.0)).abs() < 0.6, "quiet calm normalized to -18 dBFS: {db_q:.2}");
        assert!((db_l - (-18.0)).abs() < 0.6, "loud calm normalized to -18 dBFS: {db_l:.2}");
        assert!((db_q - db_l).abs() < 0.3, "peers must match loudness: {db_q:.2} vs {db_l:.2}");

        // Whispered 911 must level ~5 dB quieter (-23 dBFS), angry brawl shout ~4 dB louder (-14 dBFS).
        let mut whisper = make_speech_wave(0.18, 0.0);
        let mut shout = make_speech_wave(0.18, 0.95);
        level_utterance_rms(&mut whisper, VOICE_SAMPLE_RATE, "whispered_911", 0.85, 0.0);
        level_utterance_rms(&mut shout, VOICE_SAMPLE_RATE, "brawl_aggressive", 0.95, 0.95);
        let db_w = 20.0 * active_speech_rms(&whisper, VOICE_SAMPLE_RATE).log10();
        let db_s = 20.0 * active_speech_rms(&shout, VOICE_SAMPLE_RATE).log10();
        assert!((db_w - (-23.0)).abs() < 0.6, "whispered_911 target -23 dBFS: {db_w:.2}");
        assert!((db_s - (-14.0)).abs() < 0.8, "brawl_aggressive target -14 dBFS: {db_s:.2}");
        assert!(db_s - db_w > 7.5, "clear dynamic range between covert whisper and brawl shout");

        // Soft-clip protection: even a massive transient spike stays strictly <= -1.5 dBFS (0.8414)!
        let peak_shout = shout.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak_shout <= VOICE_SOFT_CLIP_CEIL + 1e-4, "soft-clip exceeded -1.5 dBFS: {peak_shout}");
    }

    #[test]
    fn frequent_bark_ram_cache_hits_at_zero_ms_across_same_persona_bucket() {
        let cfg = fallback_config();
        let (mut engine, _offline) = Engine::offline(Arc::new(Bank::empty()), VOICE_SAMPLE_RATE);
        let mut rt = NpcVoiceRuntime::new(cfg.clone());
        let listener = Listener { pos: [0.0, 1.6, 0.0], forward: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0], vel: [0.0; 3] };
        engine.send(crate::Cmd::Listener(listener));

        assert!(is_frequent_bark("Watch it!"));
        assert!(is_frequent_bark("Hey!"));
        assert!(is_frequent_bark("Hands up!"));
        assert!(is_frequent_bark("Whoa, break it up!"));
        assert!(!is_frequent_bark("Did you try the cardamom bun at that new corner spot?"));

        // Two distinct citizens sharing the exact same (gender, age_band, pitch_bin) persona bucket.
        let spec_a = VoiceSpec {
            citizen_id: 1001,
            persona_desc: "young brisk San Francisco woman".into(),
            gender: "female".into(),
            age_band: "young".into(),
            pitch_scale: 1.04,
            speaking_rate: 1.02,
            expressiveness: 0.7,
        };
        let spec_b = VoiceSpec {
            citizen_id: 2002,
            persona_desc: "another young hurried Bay Area woman".into(),
            gender: "female".into(),
            age_band: "young".into(),
            pitch_scale: 1.07,
            speaking_rate: 1.00,
            expressiveness: 0.65,
        };
        let spec_male = VoiceSpec {
            citizen_id: 3003,
            persona_desc: "deep middle-aged man".into(),
            gender: "male".into(),
            age_band: "middle".into(),
            pitch_scale: 0.92,
            speaking_rate: 0.98,
            expressiveness: 0.6,
        };
        assert_eq!(voice_persona_bucket(&spec_a), voice_persona_bucket(&spec_b));
        assert_ne!(voice_persona_bucket(&spec_a), voice_persona_bucket(&spec_male));

        // Citizen A synthesizes "Watch it!" via background worker (cache miss -> populates bark cache).
        let mut bark_a = req(600, 1001, "Watch it!", [-2.0, 1.6, -3.0], 0.0);
        bark_a.voice = spec_a;
        bark_a.emotion_tag = "shove_furious".into();
        assert_eq!(rt.submit(bark_a, listener.pos), SubmitOutcome::QueuedPlayback);
        let t0 = Instant::now();
        while rt.stats().completed_syntheses == 0 && t0.elapsed().as_secs_f32() < 2.0 {
            rt.frame(&mut engine, &listener, &[], 0.05);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(rt.stats().completed_syntheses, 1);

        // Citizen B (different citizen_id, same persona bucket, same emotion + case-variant bark)
        // MUST hit RAM cache instantaneously (0.0 ms synthesis, zero additional worker jobs!).
        let mut bark_b = req(601, 2002, "  watch it! ", [2.0, 1.6, -3.0], 0.0);
        bark_b.voice = spec_b.clone();
        bark_b.emotion_tag = "shove_furious".into();
        assert_eq!(rt.submit(bark_b, listener.pos), SubmitOutcome::PlayedFromCache);
        assert_eq!(rt.stats().bark_cache_hits, 1);
        assert_eq!(rt.stats().completed_syntheses, 1, "repeat bark must cost 0.0 ms / zero synthesis");

        // Different gender/age persona bucket must NOT reuse female young bark (cache miss).
        let mut bark_male = req(602, 3003, "Watch it!", [0.0, 1.6, -4.0], 0.0);
        bark_male.voice = spec_male;
        bark_male.emotion_tag = "shove_furious".into();
        assert_eq!(rt.submit(bark_male, listener.pos), SubmitOutcome::QueuedPlayback);

        // Different emotion for same bucket must also miss (distinct acting performance!).
        let mut bark_diff_emo = req(603, 2002, "Watch it!", [2.0, 1.6, -3.0], 0.0);
        bark_diff_emo.voice = spec_b;
        bark_diff_emo.emotion_tag = "amused".into();
        assert_eq!(rt.submit(bark_diff_emo, listener.pos), SubmitOutcome::QueuedPlayback);
    }
}
