//! Local language model requests for LifeSim. The simulation owns the clock,
//! residents, movement, dialogue and conflict resolution. Workers receive
//! snapshots and return suggestions without touching simulation state.
//!
//! Only the resident planner can apply suggestions in the game. A broader
//! repertoire is exercised by the standalone scenarios in the test module.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::dialogue::{
    EMOTION_BRAWL_AGGRESSIVE, EMOTION_RELAXED_CORNER_LAUGH, EMOTION_SHOVE_FURIOUS,
    EMOTION_WHISPERED_911,
};
use crate::output::{HeldPropKind, NpcActionCue, SocialState};

/// Default local OpenAI-compatible CPU `llama-server` chat completions endpoint.
pub const DEFAULT_LLM_ENDPOINT_URL: &str = "http://127.0.0.1:8088/v1/chat/completions";
/// Default worker thread count matching `run_npc_llm.sh` (`-np 4`).
pub const DEFAULT_WORKER_THREADS: usize = 4;
/// Earshot radii by spoken volume, metres.
pub const EARSHOT_WHISPER_M: f64 = 4.0;
pub const EARSHOT_NORMAL_M: f64 = 14.0;
pub const EARSHOT_SHOUT_M: f64 = 26.0;
// ---------------------------------------------------------------------------
// Composable Open-Ended Action Vocabulary (`MindAction`)
// ---------------------------------------------------------------------------

/// Movement pace for `WalkTo` and `ApproachCitizen`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MindPace {
    Stroll,
    #[default]
    Walk,
    Hurry,
    Sprint,
}

impl MindPace {
    pub const fn speed_mps(self) -> f64 {
        match self {
            MindPace::Stroll => 0.95,
            MindPace::Walk => 1.40,
            MindPace::Hurry => 2.25,
            MindPace::Sprint => 3.70,
        }
    }
}

/// Vocal loudness governing earshot propagation and acoustic interrupt urgency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakVolume {
    Whisper,
    #[default]
    Normal,
    Shout,
}

impl SpeakVolume {
    pub const fn earshot_m(self) -> f64 {
        match self {
            SpeakVolume::Whisper => EARSHOT_WHISPER_M,
            SpeakVolume::Normal => EARSHOT_NORMAL_M,
            SpeakVolume::Shout => EARSHOT_SHOUT_M,
        }
    }
}

/// Expressive physical postures mapped cleanly to `NpcActionCue` and handheld props.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MindPosture {
    #[default]
    Idle,
    LeanWall,
    Sit,
    Smoke,
    Coffee,
    CheckPhone,
    Wave,
    Point,
    Clap,
    Watch,
    HandsUp,
    CrouchCover,
}

impl MindPosture {
    pub const fn to_action_cue(self) -> NpcActionCue {
        match self {
            MindPosture::Idle | MindPosture::Wave | MindPosture::Point | MindPosture::Watch => {
                NpcActionCue::None
            }
            MindPosture::LeanWall => NpcActionCue::WallLean,
            MindPosture::Sit => NpcActionCue::UnhousedSit,
            MindPosture::Smoke => NpcActionCue::SmokePuff,
            MindPosture::Coffee => NpcActionCue::CoffeeSip,
            MindPosture::CheckPhone => NpcActionCue::FilmPhone,
            MindPosture::Clap => NpcActionCue::AudienceClap,
            MindPosture::HandsUp => NpcActionCue::HandsUpSurrender,
            MindPosture::CrouchCover => NpcActionCue::CrouchCover,
        }
    }

    pub const fn held_prop(self) -> HeldPropKind {
        match self {
            MindPosture::Coffee => HeldPropKind::CoffeeCup,
            MindPosture::CheckPhone => HeldPropKind::Phone,
            _ => HeldPropKind::None,
        }
    }

    pub const fn social_state(self) -> SocialState {
        match self {
            MindPosture::Wave => SocialState::Greeting,
            MindPosture::Point | MindPosture::Watch | MindPosture::Clap => {
                SocialState::BystanderLook
            }
            MindPosture::HandsUp | MindPosture::CrouchCover => SocialState::PanicFlee,
            _ => SocialState::None,
        }
    }
}

/// Interactive physical acts directed at another citizen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalActKind {
    GreetWarm,
    HelpUp,
    GiveItem,
    Argue,
    Shove,
    PushBack,
    BrawlStrike,
    BreakUpFight,
    FleeFrom,
}

impl PhysicalActKind {
    pub const fn to_action_cue(self) -> NpcActionCue {
        match self {
            PhysicalActKind::GreetWarm
            | PhysicalActKind::HelpUp
            | PhysicalActKind::GiveItem
            | PhysicalActKind::Argue
            | PhysicalActKind::BreakUpFight
            | PhysicalActKind::FleeFrom => NpcActionCue::None,
            PhysicalActKind::Shove | PhysicalActKind::PushBack => NpcActionCue::PushBack,
            PhysicalActKind::BrawlStrike => NpcActionCue::BrawlStrike,
        }
    }

    pub const fn is_hostile(self) -> bool {
        matches!(
            self,
            PhysicalActKind::Argue
                | PhysicalActKind::Shove
                | PhysicalActKind::PushBack
                | PhysicalActKind::BrawlStrike
        )
    }

    pub const fn is_violent(self) -> bool {
        matches!(
            self,
            PhysicalActKind::Shove | PhysicalActKind::PushBack | PhysicalActKind::BrawlStrike
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            PhysicalActKind::GreetWarm => "greet_warm",
            PhysicalActKind::HelpUp => "help_up",
            PhysicalActKind::GiveItem => "give_item",
            PhysicalActKind::Argue => "argue",
            PhysicalActKind::Shove => "shove",
            PhysicalActKind::PushBack => "push_back",
            PhysicalActKind::BrawlStrike => "brawl_strike",
            PhysicalActKind::BreakUpFight => "break_up_fight",
            PhysicalActKind::FleeFrom => "flee_from",
        }
    }
}

fn default_approach_distance() -> f32 {
    2.0
}
fn default_emotion_str() -> String {
    "calm".to_string()
}
fn default_pose_duration() -> f32 {
    3.0
}
fn default_reflect_duration() -> f32 {
    2.0
}

/// Composable, open-ended physical and communicative actions generated dynamically by the LLM.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum MindAction {
    WalkTo {
        place: String,
        x: f64,
        z: f64,
        #[serde(default)]
        pace: MindPace,
    },
    ApproachCitizen {
        target_id: u32,
        #[serde(default = "default_approach_distance")]
        distance_m: f32,
        #[serde(default)]
        pace: MindPace,
    },
    Speak {
        #[serde(default)]
        target_id: Option<u32>,
        line: String,
        #[serde(default = "default_emotion_str")]
        emotion: String,
        #[serde(default)]
        volume: SpeakVolume,
    },
    Pose {
        posture: MindPosture,
        #[serde(default = "default_pose_duration")]
        duration_s: f32,
    },
    PhysicalAct {
        target_id: u32,
        kind: PhysicalActKind,
    },
    CallEmergency {
        reason: String,
        #[serde(default)]
        covert_whisper: bool,
    },
    Reflect {
        note: String,
        #[serde(default = "default_reflect_duration")]
        duration_s: f32,
    },
}

/// Structured cognitive decision returned by the local CPU LLM (or offline fallback).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MindDecision {
    // Richer backends may annotate a decision. The CPU worker only needs
    // an action and mood, and the simulation records what actually happened.
    #[serde(default)]
    pub thought: String,
    #[serde(default)]
    pub new_goal: String,
    #[serde(default)]
    pub memory_note: String,
    pub emotion: String,
    pub steps: Vec<MindAction>,
}

// ---------------------------------------------------------------------------
// Cognitive Urgency, Decision Telemetry & Config
// ---------------------------------------------------------------------------

/// Cognitive scheduling priority (higher preempts lower in `WorldMindWorker`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Urgency {
    #[default]
    Routine = 0,
    Reactive = 1,
    Immediate = 2,
}

impl Urgency {
    pub const fn as_str(self) -> &'static str {
        match self {
            Urgency::Routine => "routine",
            Urgency::Reactive => "reactive",
            Urgency::Immediate => "immediate",
        }
    }
}

/// Configuration for `WorldMind` and its async CPU HTTP worker pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldMindConfig {
    /// Local OpenAI-compatible chat completions URL (`None` = pure offline mode, zero threads).
    pub endpoint_url: Option<String>,
    /// Model identifier sent in JSON payload (`"local"` works for any `llama-server` GGUF).
    pub model: String,
    /// Concurrent worker threads polling the priority queue (default `4` matching `-np 4`).
    pub worker_threads: usize,
    /// Sampling temperature for open-ended cognitive creativity (default `0.82`).
    pub temperature: f32,
    /// Completion token budget per decision (default `220`).
    pub max_tokens: u32,
    /// Per-request HTTP connect/read/write timeout in milliseconds (default `8000`).
    pub request_timeout_ms: u64,
    /// When `true`, refuses silent offline fallback on HTTP/parse failure so live autonomous
    /// demos strictly guarantee 100% live LLM decisions.
    pub require_live_llm: bool,
    /// Seconds between autonomous routine heartbeats once a plan finishes (default `10.0`).
    pub routine_interval_s: f64,
    /// Maximum queued jobs awaiting worker slots (default `24`).
    pub max_pending_jobs: usize,
    /// Deterministic world seed used for voice profiles and offline fallback variety.
    pub seed: u32,
    /// Current hour of day (`0.0..24.0`) included in perceptions.
    pub time_of_day_hour: f64,
    /// Optional `[min_xz, max_xz]` soft clamp for LLM-chosen coordinates.
    pub city_bounds_m: Option<([f64; 2], [f64; 2])>,
}

impl Default for WorldMindConfig {
    fn default() -> Self {
        let env_url = std::env::var("EO_NPC_LLM_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            endpoint_url: env_url.or_else(|| Some(DEFAULT_LLM_ENDPOINT_URL.to_string())),
            model: std::env::var("EO_NPC_LLM_MODEL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "local".to_string()),
            worker_threads: DEFAULT_WORKER_THREADS,
            temperature: 0.82,
            max_tokens: 220,
            request_timeout_ms: 8_000,
            require_live_llm: false,
            routine_interval_s: 10.0,
            max_pending_jobs: 24,
            seed: 42,
            time_of_day_hour: 14.0,
            city_bounds_m: None,
        }
    }
}

impl WorldMindConfig {
    /// Configure against a specific local HTTP endpoint URL.
    pub fn with_endpoint(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: Some(endpoint_url.into()),
            ..Self::default()
        }
    }

    /// Configure strictly offline (spawns zero worker threads, uses deterministic fallback).
    pub fn offline(seed: u32) -> Self {
        Self {
            endpoint_url: None,
            require_live_llm: false,
            seed,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Async Priority-Queued Pure-Rust HTTP/1.1 CPU LLM Worker Pool
// ---------------------------------------------------------------------------

/// Self-contained prompt job sent to `WorldMindWorker` (immutable snapshot; no shared borrows).
#[derive(Clone, Debug)]
pub struct MindPromptPayload {
    pub citizen_id: u32,
    pub citizen_name: String,
    pub submitted_at_sim_s: f64,
    pub urgency: Urgency,
    pub trigger: String,
    pub system_prompt: String,
    pub user_prompt: String,
    pub(crate) choices: Option<ResidentChoices>,
}

#[derive(Clone, Debug)]
pub(crate) struct ResidentChoices {
    pub listeners: Vec<u32>,
    pub allow_approach: bool,
    pub allow_walk: bool,
}

#[derive(Clone, Debug)]
struct MindJob {
    seq: u64,
    payload: MindPromptPayload,
}

pub(crate) struct MindJobResult {
    pub citizen_id: u32,
    pub llm_ms: f64,
    pub decision: Option<MindDecision>,
    pub parse_failed: bool,
    #[cfg(test)]
    trace: ScenarioTrace,
}

#[cfg(test)]
struct ScenarioTrace {
    citizen_name: String,
    trigger: String,
    urgency: Urgency,
    llm_live: bool,
    error: Option<String>,
    had_think_tags: bool,
}

struct WorkerQueueState {
    jobs: Vec<MindJob>,
    shutdown: bool,
}

/// Non-blocking multi-threaded pure-Rust HTTP/1.1 worker pool targeting local `llama-server`.
pub struct WorldMindWorker {
    endpoint_url: String,
    model: String,
    temperature: f32,
    max_tokens: u32,
    timeout: Duration,
    max_pending: usize,
    next_seq: AtomicU64,
    queue: Arc<(Mutex<WorkerQueueState>, Condvar)>,
    rx: Mutex<mpsc::Receiver<MindJobResult>>,
    handles: Vec<JoinHandle<()>>,
}

impl WorldMindWorker {
    /// Spawn `worker_threads` background threads (clamped `1..=16`) polling the priority queue.
    pub fn new(cfg: &WorldMindConfig) -> Result<Self> {
        Self::with_schema(cfg, mind_decision_response_format())
    }

    // Gameplay only accepts suggestions that the resident simulation can
    // validate against its own world. It owns movement and all conflicts.
    pub(crate) fn residents(cfg: &WorldMindConfig) -> Result<Self> {
        let endpoint = parse_http_url(cfg.endpoint_url.as_deref().unwrap_or_default())?;
        if endpoint.host != "localhost"
            && !endpoint
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
        {
            bail!("NPC planning requires a loopback endpoint");
        }
        let mut format = mind_decision_response_format();
        let steps = &mut format["json_schema"]["schema"]["properties"]["steps"];
        steps["maxItems"] = json!(1);
        steps["items"]["anyOf"]
            .as_array_mut()
            .unwrap()
            .retain(|action| {
                matches!(
                    action["properties"]["action"]["enum"][0].as_str(),
                    Some("speak" | "walk_to" | "approach_citizen" | "reflect")
                )
            });
        Self::with_schema(cfg, format)
    }

    fn with_schema(cfg: &WorldMindConfig, schema: Value) -> Result<Self> {
        let endpoint_url = cfg
            .endpoint_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("WorldMindWorker requires a non-empty endpoint_url"))?;
        // Validate URL upfront so misconfigured URLs fail fast.
        let _ = parse_http_url(&endpoint_url)?;

        let n_threads = cfg.worker_threads.clamp(1, 16);
        let timeout = Duration::from_millis(cfg.request_timeout_ms.clamp(250, 60_000));
        let queue = Arc::new((
            Mutex::new(WorkerQueueState {
                jobs: Vec::with_capacity(cfg.max_pending_jobs.max(8)),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel::<MindJobResult>();
        let schema = Arc::new(schema);
        let mut handles = Vec::with_capacity(n_threads);

        for idx in 0..n_threads {
            let q = Arc::clone(&queue);
            let tx_i = tx.clone();
            let url = endpoint_url.clone();
            let model = cfg.model.clone();
            let temp = cfg.temperature;
            let max_tokens = cfg.max_tokens;
            let schema_i = Arc::clone(&schema);
            let spawned = thread::Builder::new()
                .name(format!("eo-world-mind-{idx}"))
                .spawn(move || {
                    worker_loop(q, tx_i, &url, &model, temp, max_tokens, timeout, &schema_i);
                })
                .context("spawn WorldMindWorker thread");
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    // Release threads that were started before this failure.
                    if let Ok(mut state) = queue.0.lock() {
                        state.shutdown = true;
                        queue.1.notify_all();
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            endpoint_url,
            model: cfg.model.clone(),
            temperature: cfg.temperature,
            max_tokens: cfg.max_tokens,
            timeout,
            max_pending: cfg.max_pending_jobs.max(4),
            next_seq: AtomicU64::new(1),
            queue,
            rx: Mutex::new(rx),
            handles,
        })
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    pub fn worker_count(&self) -> usize {
        self.handles.len()
    }

    /// Enqueue a job with salience priority. Returns `true` if accepted.
    pub(crate) fn submit(&self, payload: MindPromptPayload) -> bool {
        let (lock, cvar) = &*self.queue;
        let Ok(mut state) = lock.lock() else {
            return false;
        };
        if state.shutdown {
            return false;
        }
        // Never enqueue duplicate pending job for the same citizen.
        if let Some(existing) = state
            .jobs
            .iter_mut()
            .find(|j| j.payload.citizen_id == payload.citizen_id)
        {
            if payload.urgency > existing.payload.urgency {
                existing.payload = payload;
            }
            return true;
        }
        if state.jobs.len() >= self.max_pending {
            // Jobs are already marked in flight on the simulation side. Dropping
            // one silently would leave that citizen waiting forever.
            return false;
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        state.jobs.push(MindJob { seq, payload });
        cvar.notify_one();
        true
    }

    pub(crate) fn try_decision(&mut self) -> Option<MindJobResult> {
        self.rx.get_mut().ok()?.try_recv().ok()
    }

    #[cfg(test)]
    /// Non-blocking drain of completed LLM results.
    fn drain_results(&self) -> Vec<MindJobResult> {
        let mut out = Vec::new();
        let Ok(rx) = self.rx.try_lock() else {
            return out;
        };
        while let Ok(res) = rx.try_recv() {
            out.push(res);
        }
        out
    }

    /// Execute one synchronous decision request directly (used by live smoke tests & diagnostics).
    pub fn query_sync(&self, payload: &MindPromptPayload) -> Result<(MindDecision, f64, bool)> {
        let schema = mind_decision_response_format();
        let outcome = execute_llm_http_call(
            &self.endpoint_url,
            &self.model,
            self.temperature,
            self.max_tokens,
            self.timeout,
            &schema,
            payload,
        )?;
        Ok(outcome)
    }
}

impl Drop for WorldMindWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.queue;
        if let Ok(mut state) = lock.lock() {
            state.shutdown = true;
            state.jobs.clear();
            cvar.notify_all();
        }
        // A region can unload while inference is in flight. Never wait
        // for a socket timeout on the simulation thread. Workers own no
        // world data and exit after the current bounded request.
        self.handles.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    queue: Arc<(Mutex<WorkerQueueState>, Condvar)>,
    tx: mpsc::Sender<MindJobResult>,
    endpoint_url: &str,
    model: &str,
    temperature: f32,
    max_tokens: u32,
    timeout: Duration,
    schema: &Value,
) {
    let (lock, cvar) = &*queue;
    loop {
        let job = {
            let Ok(mut state) = lock.lock() else {
                break;
            };
            while state.jobs.is_empty() && !state.shutdown {
                let Ok(guard) = cvar.wait(state) else {
                    return;
                };
                state = guard;
            }
            if state.shutdown {
                break;
            }
            // Pop highest-urgency, then oldest-seq (FIFO within urgency tier).
            let best_idx = state
                .jobs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.payload
                        .urgency
                        .cmp(&b.payload.urgency)
                        .then(b.seq.cmp(&a.seq))
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            state.jobs.remove(best_idx)
        };

        let t0 = Instant::now();
        let outcome = execute_llm_http_call(
            endpoint_url,
            model,
            temperature,
            max_tokens,
            timeout,
            schema,
            &job.payload,
        );
        let (decision, llm_ms, _had_think_tags, error) = match outcome {
            Ok((decision, ms, tags)) => (Some(decision), ms, tags, None),
            Err(err) => (
                None,
                t0.elapsed().as_secs_f64() * 1000.0,
                false,
                Some(err.to_string()),
            ),
        };
        let res = MindJobResult {
            citizen_id: job.payload.citizen_id,
            llm_ms,
            decision,
            parse_failed: error
                .as_ref()
                .is_some_and(|s| s.contains("parse") || s.contains("JSON")),
            #[cfg(test)]
            trace: ScenarioTrace {
                citizen_name: job.payload.citizen_name,
                trigger: job.payload.trigger,
                urgency: job.payload.urgency,
                llm_live: error.is_none(),
                error,
                had_think_tags: _had_think_tags,
            },
        };
        if tx.send(res).is_err() {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Strict OpenAI-Compatible JSON Schema + Pure-Rust HTTP/1.1 Client
// ---------------------------------------------------------------------------

/// Strict JSON Schema (`response_format`) compatible with `llama-server` grammar decoding.
pub fn mind_decision_response_format() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "citizen_mind_decision",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": [
                            "calm", "warm", "amused", "curious", "rushed",
                            "annoyed", "angry", "startled", "afraid",
                            "panicked", "wet_miserable"
                        ]
                    },
                    "steps": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 3,
                        "items": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["walk_to"] },
                                        "place": { "type": "string" },
                                        "x": { "type": "number" },
                                        "z": { "type": "number" },
                                        "pace": { "type": "string", "enum": ["stroll", "walk", "hurry", "sprint"] }
                                    },
                                    "required": ["action", "place", "x", "z", "pace"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["approach_citizen"] },
                                        "target_id": { "type": "integer" },
                                        "distance_m": { "type": "number" },
                                        "pace": { "type": "string", "enum": ["stroll", "walk", "hurry", "sprint"] }
                                    },
                                    "required": ["action", "target_id", "distance_m", "pace"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["speak"] },
                                        "target_id": {
                                            "anyOf": [
                                                { "type": "integer" },
                                                { "type": "null" }
                                            ]
                                        },
                                        "line": { "type": "string" },
                                        "emotion": { "type": "string" },
                                        "volume": { "type": "string", "enum": ["whisper", "normal", "shout"] }
                                    },
                                    "required": ["action", "target_id", "line", "emotion", "volume"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["pose"] },
                                        "posture": {
                                            "type": "string",
                                            "enum": [
                                                "idle", "lean_wall", "sit", "smoke", "coffee",
                                                "check_phone", "wave", "point", "clap", "watch",
                                                "hands_up", "crouch_cover"
                                            ]
                                        },
                                        "duration_s": { "type": "number" }
                                    },
                                    "required": ["action", "posture", "duration_s"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["physical_act"] },
                                        "target_id": { "type": "integer" },
                                        "kind": {
                                            "type": "string",
                                            "enum": [
                                                "greet_warm", "help_up", "give_item", "argue",
                                                "shove", "push_back", "brawl_strike",
                                                "break_up_fight", "flee_from"
                                            ]
                                        }
                                    },
                                    "required": ["action", "target_id", "kind"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["call_emergency"] },
                                        "reason": { "type": "string" },
                                        "covert_whisper": { "type": "boolean" }
                                    },
                                    "required": ["action", "reason", "covert_whisper"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "action": { "type": "string", "enum": ["reflect"] },
                                        "note": { "type": "string" },
                                        "duration_s": { "type": "number" }
                                    },
                                    "required": ["action", "note", "duration_s"],
                                    "additionalProperties": false
                                }
                            ]
                        }
                    }
                },
                "required": ["emotion", "steps"],
                "additionalProperties": false
            }
        }
    })
}

/// Parsed HTTP URL components (`http://host:port/path`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub host: String,
    pub port: u16,
    pub path: String,
}

/// Parse an `http://` URL into `(host, port, path)` without external URL crates.
pub fn parse_http_url(url: &str) -> Result<ParsedHttpUrl> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("only http:// URLs are supported (got '{trimmed}')"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        bail!("missing host in URL '{trimmed}'");
    }
    let (host, port) = if let Some(bracket_rest) = authority.strip_prefix('[') {
        let end = bracket_rest
            .find(']')
            .ok_or_else(|| anyhow!("unclosed IPv6 host in '{trimmed}'"))?;
        let h = &bracket_rest[..end];
        let after = &bracket_rest[end + 1..];
        let p = if let Some(p_str) = after.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .with_context(|| format!("invalid port '{p_str}' in '{trimmed}'"))?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some(colon) = authority.rfind(':') {
        let h = &authority[..colon];
        let p_str = &authority[colon + 1..];
        let p = p_str
            .parse::<u16>()
            .with_context(|| format!("invalid port '{p_str}' in '{trimmed}'"))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        bail!("empty host in URL '{trimmed}'");
    }
    Ok(ParsedHttpUrl {
        host,
        port,
        path: path.to_string(),
    })
}

/// Send an HTTP/1.1 JSON POST over raw `std::net::TcpStream` and return `(status_code, body_utf8)`.
pub fn http_post_json(url: &str, body_json: &str, timeout: Duration) -> Result<(u16, String)> {
    let parsed = parse_http_url(url)?;
    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .with_context(|| format!("resolve {}:{}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| anyhow!("no socket address for {}:{}", parsed.host, parsed.port))?;

    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).with_context(|| format!("connect to {addr}"))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let _ = stream.set_nodelay(true);

    let host_header = if parsed.host.contains(':') {
        format!("[{}]:{}", parsed.host, parsed.port)
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };
    let req = format!(
        "POST {} HTTP/1.1\r\n\
         Host: {}\r\n\
         Content-Type: application/json\r\n\
         Accept: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        parsed.path,
        host_header,
        body_json.len(),
        body_json
    );
    stream
        .write_all(req.as_bytes())
        .context("write HTTP POST")?;
    stream.flush().context("flush HTTP POST")?;

    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if raw.len() > 2 * 1024 * 1024 {
                    bail!("HTTP response exceeded 2 MiB safety limit");
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) => return Err(e).context("read HTTP response"),
        }
    }

    parse_http_response(&raw)
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, String)> {
    let (hdr_end, sep_len) = find_header_end(raw)
        .ok_or_else(|| anyhow!("malformed HTTP response (missing header separator)"))?;
    let header_str = std::str::from_utf8(&raw[..hdr_end]).context("non-UTF8 HTTP headers")?;
    let mut lines = header_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| anyhow!("empty HTTP status line"))?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("missing HTTP status code in '{status_line}'"))?
        .parse::<u16>()
        .with_context(|| format!("invalid HTTP status code in '{status_line}'"))?;

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            let name_l = name.trim().to_ascii_lowercase();
            let val_l = val.trim().to_ascii_lowercase();
            if name_l == "transfer-encoding" && val_l.contains("chunked") {
                is_chunked = true;
            } else if name_l == "content-length" {
                content_length = val.trim().parse::<usize>().ok();
            }
        }
    }

    let body_raw = &raw[hdr_end + sep_len..];
    let body_bytes = if is_chunked {
        decode_chunked_body(body_raw)?
    } else if let Some(len) = content_length {
        body_raw.get(..len).context("truncated HTTP body")?.to_vec()
    } else {
        body_raw.to_vec()
    };
    let body = String::from_utf8(body_bytes).context("non-UTF8 HTTP response body")?;
    Ok((status_code, body))
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len().saturating_sub(3) {
        if &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, 4));
        }
    }
    for i in 0..buf.len().saturating_sub(1) {
        if &buf[i..i + 2] == b"\n\n" {
            return Some((i, 2));
        }
    }
    None
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    while !input.is_empty() {
        let line_end = input
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| anyhow!("malformed chunked transfer encoding"))?;
        let size_str = std::str::from_utf8(&input[..line_end])
            .context("invalid chunk size UTF-8")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .with_context(|| format!("invalid hex chunk size '{size_str}'"))?;
        input = &input[line_end + 2..];
        if size == 0 {
            break;
        }
        if input.len() < size {
            out.extend_from_slice(input);
            break;
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size..];
        if input.starts_with(b"\r\n") {
            input = &input[2..];
        }
    }
    Ok(out)
}

fn execute_llm_http_call(
    endpoint_url: &str,
    model: &str,
    temperature: f32,
    max_tokens: u32,
    timeout: Duration,
    response_format: &Value,
    payload: &MindPromptPayload,
) -> Result<(MindDecision, f64, bool)> {
    let mut req_body = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": payload.system_prompt },
            { "role": "user", "content": payload.user_prompt }
        ],
        "temperature": temperature,
        "top_p": 0.92,
        "max_tokens": max_tokens,
        "stream": false,
        "chat_template_kwargs": { "enable_thinking": false },
        "response_format": response_format
    });
    // Constrain decoding on the worker. LifeSim still validates every reply
    // against the latest positions and walking leg when it comes back.
    if let Some(choices) = &payload.choices {
        let schema = &mut req_body["response_format"]["json_schema"]["schema"];
        let actions = schema["properties"]["steps"]["items"]["anyOf"]
            .as_array_mut()
            .context("missing resident actions")?;
        actions.retain_mut(|item| {
            let fields = &mut item["properties"];
            match fields["action"]["enum"][0].as_str() {
                Some("walk_to") => choices.allow_walk,
                Some("approach_citizen") if !choices.allow_approach => false,
                Some("speak" | "approach_citizen") => {
                    if choices.listeners.is_empty() {
                        return false;
                    }
                    fields["target_id"] = json!({"type":"integer","enum":choices.listeners});
                    true
                }
                Some("reflect") => true,
                _ => false,
            }
        });
    }
    let body_str = serde_json::to_string(&req_body).context("serialize LLM request JSON")?;
    let t0 = Instant::now();
    let (status, resp_body) = http_post_json(endpoint_url, &body_str, timeout)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !(200..300).contains(&status) {
        bail!(
            "LLM HTTP status {status}: {}",
            truncate_chars(&resp_body, 220)
        );
    }

    let root: Value =
        serde_json::from_str(&resp_body).context("parse OpenAI chat completion JSON envelope")?;
    let content = root
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("parse error: missing choices[0].message.content"))?;

    let (decision, had_think) = parse_mind_decision_json(content)?;
    Ok((decision, elapsed_ms, had_think))
}

/// Strip any `<think>...</think>` wrapper or markdown code fences and parse a [`MindDecision`].
/// Returns `(decision, had_think_tags)`.
pub fn parse_mind_decision_json(raw: &str) -> Result<(MindDecision, bool)> {
    let had_think = raw.contains("<think>") || raw.contains("</think>");
    let stripped = strip_think_and_fences(raw);
    let json_slice = extract_json_object(&stripped).unwrap_or(stripped.as_str());

    let mut decision: MindDecision = serde_json::from_str(json_slice).with_context(|| {
        format!(
            "parse MindDecision JSON: {}",
            truncate_chars(json_slice, 180)
        )
    })?;

    // Post-sanitize strings and enforce 1..=3 valid steps.
    decision.thought = clean_short_text(&decision.thought, 140);
    decision.new_goal = clean_short_text(&decision.new_goal, 120);
    decision.memory_note = clean_short_text(&decision.memory_note, 140);
    decision.emotion = normalize_emotion_label(&decision.emotion).to_string();

    if decision.steps.is_empty() {
        bail!("parse MindDecision JSON: steps array was empty");
    }
    decision.steps.truncate(3);

    for step in &mut decision.steps {
        match step {
            MindAction::Speak { line, emotion, .. } => {
                *line = clean_spoken_line(line);
                *emotion = normalize_emotion_label(emotion).to_string();
                if line.is_empty() {
                    *line = "Excuse me.".to_string();
                }
            }
            MindAction::WalkTo { place, .. } => {
                *place = clean_short_text(place, 60);
                if place.is_empty() {
                    *place = "down the block".to_string();
                }
            }
            MindAction::ApproachCitizen { distance_m, .. } => {
                if !distance_m.is_finite() {
                    *distance_m = 2.0;
                }
                *distance_m = distance_m.clamp(0.9, 6.0);
            }
            MindAction::Pose { duration_s, .. } => {
                if !duration_s.is_finite() {
                    *duration_s = 3.0;
                }
                *duration_s = duration_s.clamp(1.0, 12.0);
            }
            MindAction::CallEmergency { reason, .. } => {
                *reason = clean_short_text(reason, 120);
                if reason.is_empty() {
                    *reason = "disturbance on the street".to_string();
                }
            }
            MindAction::Reflect { note, duration_s } => {
                *note = clean_short_text(note, 120);
                if !duration_s.is_finite() {
                    *duration_s = 2.0;
                }
                *duration_s = duration_s.clamp(1.0, 6.0);
            }
            MindAction::PhysicalAct { .. } => {}
        }
    }

    Ok((decision, had_think))
}

fn strip_think_and_fences(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    let s = s.trim();
    let s = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```"))
        .unwrap_or(s);
    let s = s.strip_suffix("```").unwrap_or(s);
    s.trim().to_string()
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

fn clean_short_text(s: &str, max_chars: usize) -> String {
    let cleaned = s.replace(['\n', '\r', '\t'], " ");
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(collapsed.trim(), max_chars)
}

fn clean_spoken_line(s: &str) -> String {
    let mut t = clean_short_text(s, 180);
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
        if t.len() >= 2 {
            t = t[1..t.len() - 1].trim().to_string();
        }
    }
    // Normalize bare "911" to TTS-friendly "Nine-one-one".
    if t.contains("911") {
        t = t.replace("911", "Nine-one-one");
    }
    t
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

fn normalize_emotion_label(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "warm" | "friendly" | "happy" | "cheerful" | "grateful" => "warm",
        "amused" | "playful" | "relaxed" => "amused",
        "curious" | "interested" | "intrigued" => "curious",
        "rushed" | "hurried" | "impatient" | "busy" => "rushed",
        "annoyed" | "irritated" | "frustrated" | "suspicious" => "annoyed",
        "angry" | "furious" | "hostile" | "mad" | "outraged" => "angry",
        "startled" | "surprised" | "shocked" | "alarmed" => "startled",
        "afraid" | "scared" | "nervous" | "worried" | "anxious" => "afraid",
        "panicked" | "terrified" | "frantic" => "panicked",
        "wet_miserable" | "cold" | "soaked" | "miserable" => "wet_miserable",
        _ => "calm",
    }
}

pub(crate) fn map_emotion_to_static_tag(
    emotion: &str,
    is_emergency_911: bool,
    covert_whisper: bool,
    volume: SpeakVolume,
) -> &'static str {
    if is_emergency_911 {
        return if covert_whisper {
            EMOTION_WHISPERED_911
        } else {
            "panicked"
        };
    }
    match normalize_emotion_label(emotion) {
        "angry" => {
            if volume == SpeakVolume::Shout {
                EMOTION_BRAWL_AGGRESSIVE
            } else {
                EMOTION_SHOVE_FURIOUS
            }
        }
        "amused" => EMOTION_RELAXED_CORNER_LAUGH,
        "warm" => "warm",
        "annoyed" => "annoyed",
        "startled" => "startled",
        "afraid" | "panicked" => "panicked",
        "rushed" => "rushed",
        "wet_miserable" => "wet_miserable",
        _ => "calm",
    }
}

#[cfg(test)]
pub mod tests;
