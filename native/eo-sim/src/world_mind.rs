//! Local language model requests for LifeSim. The simulation owns the clock,
//! residents, movement, dialogue and conflict resolution. Workers receive
//! snapshots and return suggestions without touching simulation state.
//!
//! Only the resident planner can apply suggestions in the game. A broader
//! repertoire is exercised by the standalone scenarios in the test module.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError, Weak, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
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
    pub destinations: Vec<(String,[f64;2])>,
}

// Count both queued and executing requests. A cancelled job releases its
// permit when removed from the queue or when its worker finishes.
mod short;
pub use short::ShortReplyStats;

#[derive(Debug)]
struct RequestBudget {
    short: short::Replies,
    limit: AtomicUsize,
    in_flight: AtomicUsize,
}

impl RequestBudget {
    fn reserve(self: &Arc<Self>) -> Option<RequestSlot> {
        let limit = self.limit.load(Ordering::Relaxed);
        self.in_flight
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < limit).then(|| n + 1)
            })
            .ok()?;
        Some(RequestSlot(Arc::clone(self)))
    }
}

#[derive(Debug)]
struct RequestSlot(Arc<RequestBudget>);

impl Drop for RequestSlot {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct MindJob {
    permit: RequestSlot,
    seq: u64,
    payload: MindPromptPayload,
    // Short answers have no path into the movement or speech action parser.
    short: Option<ShortRequest>,
    // Ordinary callers have no trip to cancel. Resident jobs carry only
    // a weak reference, so they cannot keep an abandoned trip alive.
    walk_owner: Option<Weak<()>>,
}

#[derive(Debug)]
struct ShortRequest {
    deadline: Instant,
    route: ReplyRoute,
}

#[derive(Debug)]
enum ReplyRoute {
    Exchange {
        listener: u32,
        source_utterance: Option<u64>,
        // Losing the live turn revokes its request without a blocking message.
        owner: Weak<()>,
        reply: mpsc::SyncSender<(u64, ExchangeLine)>,
    },
    Choice {
        owner: Weak<()>,
        offered: Vec<&'static str>,
        reply: mpsc::SyncSender<ChoiceResult>,
    },
}

impl ShortRequest {
    fn owner(&self) -> &Weak<()> {
        match &self.route {
            ReplyRoute::Exchange { owner, .. } | ReplyRoute::Choice { owner, .. } => owner,
        }
    }

    fn cancelled(&self) -> bool {
        self.owner().strong_count() == 0
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ShortSubmitError {
    Contended(Instant),
    Unavailable,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ChoiceResult {
    Selected(usize),
    Abstained,
    Late,
    Failed,
}

/// Only the line comes from the model. The worker attaches the exact
/// participants and source event selected by the simulation.
pub(crate) struct ExchangeLine {
    pub speaker: u32,
    pub listener: u32,
    pub source_utterance: Option<u64>,
    pub line: String,
}

pub(crate) struct MindJobResult {
    pub seq: u64,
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

impl WorkerQueueState {
    fn reap_cancelled(&mut self) {
        self.jobs.retain(|job| {
            if job.walk_owner.as_ref().is_some_and(|owner| owner.strong_count() == 0) {
                return false;
            }
            if job.short.as_ref().is_some_and(ShortRequest::cancelled) {
                job.permit.0.short.cancelled();
                return false;
            }
            true
        });
    }
}

/// Non-blocking multi-threaded pure-Rust HTTP/1.1 worker pool targeting local `llama-server`.
pub struct WorldMindWorker {
    endpoint_url: String,
    model: String,
    temperature: f32,
    max_tokens: u32,
    timeout: Duration,
    max_pending: usize,
    budget: Arc<RequestBudget>,
    next_seq: AtomicU64,
    queue: Arc<(Mutex<WorkerQueueState>, Condvar)>,
    rx: Mutex<mpsc::Receiver<MindJobResult>>,
    exchange_tx: mpsc::SyncSender<(u64, ExchangeLine)>,
    exchange_rx: Mutex<mpsc::Receiver<(u64, ExchangeLine)>>,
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
        let worker = Self::with_schema(cfg, format)?;
        worker.set_resident_limit(cfg.worker_threads.clamp(1, 4));
        Ok(worker)
    }

    pub(crate) fn set_resident_limit(&self, limit: usize) {
        self.budget.limit.store(limit, Ordering::Relaxed);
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
        let (exchange_tx, exchange_rx) = mpsc::sync_channel(16);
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
            budget: Arc::new(RequestBudget {
                limit: AtomicUsize::new(usize::MAX),
                in_flight: AtomicUsize::new(0),
                short: Default::default(),
            }),
            next_seq: AtomicU64::new(1),
            queue,
            rx: Mutex::new(rx),
            exchange_tx,
            exchange_rx: Mutex::new(exchange_rx),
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
        self.enqueue_decision(payload, None).is_some()
    }

    pub(crate) fn submit_walk(&self, payload: MindPromptPayload, owner: Weak<()>) -> Option<u64> {
        self.enqueue_decision(payload, Some(owner))
    }

    fn enqueue_decision(&self, payload: MindPromptPayload, walk_owner: Option<Weak<()>>) -> Option<u64> {
        let (lock, cvar) = &*self.queue;
        let mut state = lock.try_lock().ok()?;
        if state.shutdown {
            return None;
        }
        state.reap_cancelled();
        // Never enqueue duplicate pending job for the same citizen.
        if let Some(existing) = state
            .jobs
            .iter_mut()
            .find(|j| j.payload.citizen_id == payload.citizen_id)
        {
            if existing.short.is_some() || existing.walk_owner.is_some() || walk_owner.is_some() {
                return None;
            }
            if payload.urgency > existing.payload.urgency {
                existing.payload = payload;
            }
            return Some(existing.seq);
        }
        if state.jobs.len() >= self.max_pending {
            // Jobs are already marked in flight on the simulation side. Dropping
            // one silently would leave that citizen waiting forever.
            return None;
        }
        let slot = self.budget.reserve()?;
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        state.jobs.push(MindJob { permit: slot, seq, payload, short: None, walk_owner });
        cvar.notify_one();
        Some(seq)
    }

    /// Only transient lock contention allows a retry. An exhausted budget or
    /// duplicate speaker immediately falls back to local speech.
    pub(crate) fn submit_exchange(
        &self,
        payload: MindPromptPayload,
        source_utterance: Option<u64>,
        deadline: Instant,
        owner: Weak<()>,
    ) -> Result<u64, ShortSubmitError> {
        let choices = payload.choices.as_ref().ok_or(ShortSubmitError::Unavailable)?;
        let [listener] = choices.listeners.as_slice() else {
            return Err(ShortSubmitError::Unavailable);
        };
        let listener = *listener;
        if payload.citizen_id == listener { return Err(ShortSubmitError::Unavailable); }
        self.enqueue_short(payload, deadline, ReplyRoute::Exchange {
            listener,
            source_utterance,
            owner,
            reply: self.exchange_tx.clone(),
        })
    }

    /// A single bounded reply channel belongs to one immutable offer. Only the
    /// index of an offered label can leave the worker, never a model-supplied value.
    pub(crate) fn submit_choice(
        &self,
        payload: MindPromptPayload,
        offered: &[&'static str],
        available: Duration,
        owner: Weak<()>,
    ) -> Option<mpsc::Receiver<ChoiceResult>> {
        if !(2..=8).contains(&offered.len()) || offered.iter().enumerate().any(|(i, label)| {
            label.is_empty() || *label == "abstain" || offered[..i].contains(label)
        }) {
            return None;
        }
        let (reply, receiver) = mpsc::sync_channel(1);
        let deadline = Instant::now() + available.min(self.timeout);
        self.enqueue_short(payload, deadline, ReplyRoute::Choice {
            owner,
            offered: offered.to_vec(),
            reply,
        }).ok()?;
        Some(receiver)
    }

    fn enqueue_short(
        &self,
        payload: MindPromptPayload,
        deadline: Instant,
        route: ReplyRoute,
    ) -> Result<u64, ShortSubmitError> {
        let now = Instant::now();
        let deadline = deadline.min(now + self.timeout);
        if now >= deadline {
            return Err(ShortSubmitError::Unavailable);
        }
        let (lock, cvar) = &*self.queue;
        let mut state = lock.try_lock().map_err(|err| match err {
            TryLockError::WouldBlock => ShortSubmitError::Contended(deadline),
            TryLockError::Poisoned(_) => ShortSubmitError::Unavailable,
        })?;
        state.reap_cancelled();
        if state.shutdown || state.jobs.len() >= self.max_pending
            || state.jobs.iter().any(|j| j.payload.citizen_id == payload.citizen_id)
        {
            return Err(ShortSubmitError::Unavailable);
        }
        let slot = self.budget.reserve().ok_or(ShortSubmitError::Unavailable)?;
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        state.jobs.push(MindJob {
            permit: slot,
            seq,
            payload,
            short: Some(ShortRequest { deadline, route }),
            walk_owner: None,
        });
        cvar.notify_one();
        Ok(seq)
    }

    /// Leave jobs in the real queue for deterministic saturation tests.
    #[cfg(test)]
    pub(crate) fn hold_jobs(&mut self) {
        let (lock, cvar) = &*self.queue;
        lock.lock().unwrap().shutdown = true;
        cvar.notify_all();
        for handle in self.handles.drain(..) {
            handle.join().unwrap();
        }
        lock.lock().unwrap().shutdown = false;
    }

    #[cfg(test)]
    pub(crate) fn with_contended_queue(&self, f: impl FnOnce()) {
        let _guard = self.queue.0.lock().unwrap();
        f();
    }

    pub(crate) fn try_exchange(&self) -> Option<(u64, ExchangeLine)> {
        self.exchange_rx.try_lock().ok()?.try_recv().ok()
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
            &self.budget.short,
            None,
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
        if let Some(short) = job.short {
            job.permit.0.short.run(short, &job.payload, job.seq, endpoint_url, model, max_tokens);
            continue;
        }
        let owner = job.walk_owner.as_ref();
        if owner.is_some_and(|w| w.strong_count() == 0) {
            continue;
        }
        let outcome = execute_llm_http_call(
            endpoint_url,
            model,
            temperature,
            max_tokens,
            timeout,
            schema,
            &job.payload,
            &job.permit.0.short,
            owner,
        );
        if owner.is_some_and(|w| w.strong_count() == 0) {
            continue;
        }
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
            seq: job.seq,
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
    post_json(url, body_json, timeout, None, None)
}

fn post_json(
    url: &str,
    body_json: &str,
    timeout: Duration,
    replies: Option<&short::Replies>,
    owner: Option<&Weak<()>>,
) -> Result<(u16, String)> {
    let start = Instant::now();
    let parsed = parse_http_url(url)?;
    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .with_context(|| format!("resolve {}:{}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| anyhow!("no socket address for {}:{}", parsed.host, parsed.port))?;

    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).with_context(|| format!("connect to {addr}"))?;
    let remaining = || timeout.checked_sub(start.elapsed()).filter(|t| !t.is_zero())
        .ok_or_else(|| anyhow!("LLM request timed out"));
    stream.set_write_timeout(Some(remaining()?))?;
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
    ensure!(!owner.is_some_and(|w| w.strong_count() == 0), "resident request cancelled");
    stream
        .write_all(req.as_bytes())
        .context("write HTTP POST")?;
    stream.flush().context("flush HTTP POST")?;

    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut head = None;
    loop {
        ensure!(!owner.is_some_and(|w| w.strong_count() == 0), "resident request cancelled");
        let remaining = remaining()?;
        // A cut closes the socket promptly, even if no answer has arrived.
        let read_for = if owner.is_some() { remaining.min(Duration::from_millis(50)) } else { remaining };
        stream.set_read_timeout(Some(read_for))?;
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if raw.len() > 2 * 1024 * 1024 {
                    bail!("HTTP response exceeded 2 MiB safety limit");
                }
                if head.is_none() && let Some((end, separator)) = find_header_end(&raw) {
                    let parsed = HttpHead::parse(&raw[..end], end + separator)?;
                    if let Some(replies) = replies {
                        // Learn the provider even when the owner's deadline
                        // expires while the response body is still arriving.
                        if (200..300).contains(&parsed.status) {
                            replies.server(&raw[..end]);
                        } else if (400..500).contains(&parsed.status) {
                            replies.server(&[]);
                        }
                    }
                    head = Some(parsed);
                }
                // A complete fixed-length response needs no second read
                // for EOF. Chunked and close-delimited bodies keep their
                // existing framing and validation.
                if head.as_ref().is_some_and(|h| h.complete(raw.len())) {
                    break;
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) if owner.is_some()
                && matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(e).context("read HTTP response"),
        }
    }

    head.context("malformed HTTP response (missing header separator)")?.decode(&raw)
}

struct HttpHead {
    status: u16,
    body_start: usize,
    chunked: bool,
    length: Option<usize>,
}

impl HttpHead {
    fn complete(&self, received: usize) -> bool {
        !self.chunked && self.length.is_some_and(|n| received.saturating_sub(self.body_start) >= n)
    }

    fn parse(headers: &[u8], body_start: usize) -> Result<Self> {
        let header_str = std::str::from_utf8(headers).context("non-UTF8 HTTP headers")?;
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

        Ok(Self { status: status_code, body_start, chunked: is_chunked, length: content_length })
    }

    fn decode(&self, raw: &[u8]) -> Result<(u16, String)> {
        let body_raw = &raw[self.body_start..];
        let body_bytes = if self.chunked {
            decode_chunked_body(body_raw)?
        } else if let Some(len) = self.length {
            body_raw.get(..len).context("truncated HTTP body")?.to_vec()
        } else {
            body_raw.to_vec()
        };
        let body = String::from_utf8(body_bytes).context("non-UTF8 HTTP response body")?;
        Ok((self.status, body))
    }
}

#[cfg(test)]
fn parse_http_response(raw: &[u8]) -> Result<(u16, String)> {
    let (end, sep) = find_header_end(raw).context("malformed HTTP response (missing header separator)")?;
    HttpHead::parse(&raw[..end], end + sep)?.decode(raw)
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

#[allow(clippy::too_many_arguments)]
fn execute_llm_http_call(
    endpoint_url: &str,
    model: &str,
    temperature: f32,
    max_tokens: u32,
    timeout: Duration,
    response_format: &Value,
    payload: &MindPromptPayload,
    replies: &short::Replies,
    owner: Option<&Weak<()>>,
) -> Result<(MindDecision, f64, bool)> {
    if let Some(choices) = &payload.choices
        && let Some((request, field)) = resident_walk_request(
            payload, choices, replies, model, max_tokens, temperature,
        )
    {
        let (content, elapsed_ms) = completion_content(endpoint_url, &request, timeout, replies, owner)?;
        let content = short::Replies::unpack(field, content).context("parse walking choice")?;
        let (decision, had_think) = decode_walk(&content, choices)?;
        return Ok((decision, elapsed_ms, had_think));
    }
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
        compact_choices(&mut req_body["response_format"]["json_schema"]["schema"],choices)?;
    }
    let (content, elapsed_ms) = completion_content(endpoint_url, &req_body, timeout, replies, owner)?;
    let (decision, had_think) = if let Some(choices)=&payload.choices{
        ground_choice(&content,choices)?
    }else{parse_mind_decision_json(&content)?};
    Ok((decision, elapsed_ms, had_think))
}

// The first reply identifies the server. Keep the full reply format for
// providers that have not demonstrated support for compact schemas.
fn resident_walk_request(
    payload: &MindPromptPayload,
    choices: &ResidentChoices,
    replies: &short::Replies,
    model: &str,
    max_tokens: u32,
    temperature: f32,
) -> Option<(Value, Option<&'static str>)> {
    let prompt = match payload.trigger.as_str() {
        "walking" => payload.user_prompt.clone(),
        "walking_reply" if replies.supports_strings() => {
            let mut prompt = payload.user_prompt.clone();
            prompt.push_str(r#" Use {"choice":"say ID","line":"few words"} or "continue" for silence."#);
            if choices.allow_approach {
                prompt.push_str(r#" Or choose "approach ID"."#);
            }
            if !choices.destinations.is_empty() {
                prompt.push_str(" A listed Place name means a stop.");
            }
            prompt
        }
        _ => return None,
    };
    let mut request = walking_request(model, &prompt, max_tokens, temperature, choices);
    let field = replies.string_field(&mut request);
    Some((request, field))
}

// Voluntary walks need only a choice. A passerby can also speak, but a
// quiet walk or detour never needs generated prose, coordinates or a mood.
fn walking_request(
    model: &str,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    choices: &ResidentChoices,
) -> Value {
    let mut labels = vec!["continue".to_owned()];
    labels.extend(choices.destinations.iter().map(|(name, _)| name.clone()));
    if choices.allow_approach {
        labels.extend(choices.listeners.iter().map(|id| format!("approach {id}")));
    }
    let mut request = short_request(model, prompt, max_tokens, "choice",
        json!({"type":"string","enum":labels}));
    request["temperature"] = json!(temperature);
    if !choices.listeners.is_empty() {
        let say: Vec<_> = choices.listeners.iter().map(|id| format!("say {id}")).collect();
        let schema = &mut request["response_format"]["json_schema"]["schema"];
        *schema = json!({"anyOf":[schema.take(),{
            "type":"object",
            "properties":{
                "choice":{"type":"string","enum":say},
                "line":{"type":"string","minLength":1,"maxLength":72}
            },
            "required":["choice","line"],"additionalProperties":false
        }]});
        request["max_tokens"] = json!(max_tokens.min(24));
    }
    request
}

fn decode_walk(content: &str, choices: &ResidentChoices) -> Result<(MindDecision, bool)> {
    #[derive(Deserialize)]
    #[serde(untagged, deny_unknown_fields)]
    enum Reply {
        Walk { choice: String },
        Speak { choice: String, line: String },
        Legacy { emotion: String, steps: Vec<Value> },
    }
    let had_think = content.contains("<think>") || content.contains("</think>");
    let stripped = strip_think_and_fences(content);
    let step = match serde_json::from_str::<Reply>(&stripped).context("parse walking reply")? {
        Reply::Walk { choice } if choice == "continue" => {
            json!({"action":"reflect","note":""})
        }
        Reply::Walk { choice } if choices.destinations.iter().any(|(name, _)| *name == choice) => {
            json!({"action":"walk_to","place":choice})
        }
        Reply::Walk { choice } if choices.allow_approach => {
            let target = choices.listeners.iter().find(|id| choice == format!("approach {id}"))
                .context("parse walking reply: unoffered choice")?;
            json!({"action":"approach_citizen","target_id":target})
        }
        Reply::Speak { choice, line } => {
            let target = choices.listeners.iter().find(|id| choice == format!("say {id}"))
                .context("parse walking reply: unoffered listener")?;
            json!({"action":"speak","target_id":target,"line":line})
        }
        // Older local servers can still return the full one-step decision.
        Reply::Legacy { emotion, steps } => {
            let legacy = json!({"emotion":emotion,"steps":steps});
            let (decision, _) = ground_choice(&legacy.to_string(), choices)?;
            return Ok((decision, had_think));
        }
        Reply::Walk { .. } => bail!("parse walking reply: unoffered choice"),
    };
    let (decision, _) = ground_choice(&json!({"emotion":"calm","steps":[step]}).to_string(), choices)?;
    Ok((decision, had_think))
}

// The planner picks a named, offered destination. The engine owns its
// coordinates, route, speed and transaction. Older model servers may still
// send coordinates. Preserve those for the native stale/offer checks.
fn ground_choice(content: &str, choices: &ResidentChoices) -> Result<(MindDecision, bool)> {
    let had_think = content.contains("<think>") || content.contains("</think>");
    let stripped = strip_think_and_fences(content);
    let mut reply: Value = serde_json::from_str(&stripped).context("parse resident reply")?;
    let mood = reply.get("emotion").cloned();
    let steps = reply["steps"].as_array_mut().context("parse resident reply: missing steps")?;
    ensure!(steps.len() == 1, "parse resident reply: expected one choice");
    let step = &mut steps[0];
    if step["action"] == "walk_to" && step.get("x").is_none() && step.get("z").is_none() {
        let mut doors = choices.destinations.iter()
            .filter(|(name, _)| step["place"].as_str() == Some(name.as_str()));
        let Some((_, [x, z])) = doors.next() else {
            bail!("parse resident reply: unknown destination");
        };
        ensure!(doors.next().is_none() && x.is_finite() && z.is_finite(),
            "parse resident reply: ambiguous destination");
        step["x"] = json!(x);
        step["z"] = json!(z);
    }
    if step["action"] == "speak" {
        ensure!(step["line"].as_str().is_some_and(|line| {
            line.chars().count() <= 72 && !clean_spoken_line(line).is_empty()
        }), "parse resident reply: invalid line");
        if step.get("emotion").is_none() && let Some(mood) = mood {
            step["emotion"] = mood;
        }
    }
    let (decision, _) = parse_mind_decision_json(&reply.to_string())?;
    Ok((decision, had_think))
}

fn compact_choices(schema:&mut Value,choices:&ResidentChoices)->Result<()> {
    let steps=&mut schema["properties"]["steps"];
    let actions=steps["items"]["anyOf"].as_array_mut().context("missing resident actions")?;
    actions.retain_mut(|item|{
        let Some(name)=item["properties"]["action"]["enum"][0].as_str().map(str::to_owned) else{return false};
        let mut props=json!({"action":{"type":"string","enum":[name]}});
        let mut required=vec!["action"];
        match name.as_str(){
            "walk_to" if !choices.destinations.is_empty()=>{
                let names:Vec<_>=choices.destinations.iter().map(|(name,_)|name).collect();
                props["place"]=json!({"type":"string","enum":names});
                required.push("place");
            }
            "approach_citizen" if !choices.allow_approach=>return false,
            "speak"|"approach_citizen" if !choices.listeners.is_empty()=>{
                props["target_id"]=json!({"type":"integer","enum":choices.listeners});
                required.push("target_id");
                if name=="speak" {
                    props["line"]=json!({"type":"string","minLength":1,"maxLength":72});
                    required.push("line");
                }
            }
            "reflect"=>{
                props["note"]=json!({"type":"string","maxLength":32});
                required.push("note");
            }
            _=>return false
        }
        item["properties"]=props;
        item["required"]=json!(required);
        true
    });
    ensure!(!actions.is_empty(),"no available resident choice");
    steps["maxItems"]=json!(1);
    Ok(())
}

#[test]
fn local_walking_replies_keep_context_and_only_offered_actions() {
    let replies = short::Replies::default();
    let mut payload = MindPromptPayload {
        citizen_id: 7,
        citizen_name: "Resident 7".into(),
        submitted_at_sim_s: 1.,
        urgency: Urgency::Routine,
        trigger: "walking_reply".into(),
        system_prompt: "Speak or reflect.".into(),
        user_prompt: "Nearby id=14. Heard from 14: Morning!".into(),
        choices: Some(ResidentChoices {
            listeners: vec![14],
            allow_approach: false,
            destinations: vec![],
        }),
    };
    let request = |payload: &MindPromptPayload| {
        resident_walk_request(payload, payload.choices.as_ref().unwrap(), &replies, "local", 220, 0.82)
    };
    assert!(request(&payload).is_none());
    replies.server(b"HTTP/1.1 200 OK\r\nServer: llama.cpp\r\n");
    let (body, field) = request(&payload).unwrap();
    assert_eq!(field, None);
    assert_eq!(body["max_tokens"], 24);
    let prompt = body["messages"][0]["content"].as_str().unwrap();
    assert!(prompt.contains("Heard from 14: Morning!") && !prompt.contains("approach"));
    let options = &body["response_format"]["json_schema"]["schema"]["anyOf"];
    assert_eq!(options[0]["properties"]["choice"]["enum"], json!(["continue"]));
    assert_eq!(options[1]["properties"]["choice"]["enum"], json!(["say 14"]));
    let choices = payload.choices.as_ref().unwrap();
    let (reply, _) = decode_walk(r#"{"choice":"say 14","line":"Morning!"}"#, choices).unwrap();
    assert!(matches!(&reply.steps[0], MindAction::Speak { target_id: Some(14), line, .. } if line == "Morning!"));
    assert!(decode_walk(r#"{"choice":"say 15","line":"Morning!"}"#, choices).is_err());
    assert!(decode_walk(r#"{"choice":"approach 14"}"#, choices).is_err());

    payload.trigger = "walking".into();
    payload.user_prompt = "Choose continue or Cafe.".into();
    payload.choices = Some(ResidentChoices {
        listeners: vec![],
        allow_approach: true,
        destinations: vec![("Cafe".into(), [2., 3.])],
    });
    let (body, field) = request(&payload).unwrap();
    assert_eq!(body["max_tokens"], 16);
    assert_eq!(field, Some("choice"));
    let schema = &body["response_format"]["json_schema"]["schema"];
    assert_eq!(schema["enum"], json!(["continue", "Cafe"]));
    let unpack = |raw: &str| short::Replies::unpack(field, raw.to_owned());
    let reply = unpack(r#""Cafe""#).unwrap();
    let choices = payload.choices.as_ref().unwrap();
    let (decision, _) = decode_walk(&reply, choices).unwrap();
    assert!(matches!(decision.steps[0], MindAction::WalkTo { x: 2., z: 3., .. }));
    assert!(decode_walk(&unpack(r#""Park""#).unwrap(), choices).is_err());
    assert!(unpack(r#"{"choice":"Cafe"}"#).is_none());
    assert!(unpack(r#""Cafe"#).is_none());
    replies.server(b"HTTP/1.1 200 OK\r\nServer: Other\r\n");
    assert_eq!(request(&payload).unwrap().1, None);
}

#[test]
fn voluntary_walking_choices_match_only_their_prompt() {
    let mut choices = ResidentChoices {
        listeners: vec![],
        allow_approach: true,
        destinations: vec![("ParkPlaza".into(), [5., -3.]), ("Cafe".into(), [4., 8.])],
    };
    let request = walking_request("local", "routine", 220, 0.82, &choices);
    let schema = &request["response_format"]["json_schema"]["schema"];
    assert_eq!(request["max_tokens"], 16);
    assert_eq!(schema["properties"]["choice"]["enum"], json!(["continue","ParkPlaza","Cafe"]));
    let decode = |raw: &str, offered: &ResidentChoices| decode_walk(raw, offered).unwrap().0.steps.remove(0);
    assert!(matches!(decode(r#"{"choice":"continue"}"#, &choices), MindAction::Reflect { .. }));
    assert!(matches!(decode(r#"{"choice":"ParkPlaza"}"#, &choices), MindAction::WalkTo { x: 5., z: -3., .. }));
    assert!(matches!(decode(r#"{"choice":"Cafe"}"#, &choices), MindAction::WalkTo { x: 4., z: 8., .. }));
    assert!(decode_walk(r#"{"choice":"say 14","line":"Morning!"}"#, &choices).is_err());

    choices.listeners = vec![14, 27];
    let request = walking_request("local", "routine", 220, 0.82, &choices);
    let options = &request["response_format"]["json_schema"]["schema"]["anyOf"];
    assert_eq!(request["max_tokens"], 24);
    assert_eq!(options[0]["properties"]["choice"]["enum"], json!(["continue","ParkPlaza","Cafe","approach 14","approach 27"]));
    assert_eq!(options[1]["properties"]["choice"]["enum"], json!(["say 14","say 27"]));
    assert!(matches!(decode(r#"{"choice":"approach 27"}"#, &choices), MindAction::ApproachCitizen { target_id: 27, .. }));
    assert!(matches!(decode(r#"{"choice":"say 14","line":"Morning!"}"#, &choices),
        MindAction::Speak { target_id: Some(14), line, .. } if line == "Morning!"));
    for invalid in [
        r#"{"choice":"Park"}"#,
        r#"{"choice":"Cafe","x":4.0}"#,
        r#"{"choice":"continue","choice":"Cafe"}"#,
        r#"{"choice":"continue","line":"Hi"}"#,
        r#"{"choice":"continue","steps":[{"action":"walk_to","place":"Cafe"}],"emotion":"warm"}"#,
        r#"{"choice":"approach 99"}"#,
        r#"{"choice":"say 27"}"#,
        r#"{"choice":"say 27","line":" "}"#,
        r#"{"choice":"say 41","line":"Hello."}"#,
        r#"{"choice":"say 27","line":"Hello.","pay":1}"#,
        r#"{"choice":null}"#,
        r#"{"choice":"Cafe""#,
    ] {
        assert!(decode_walk(invalid, &choices).is_err(), "{invalid}");
    }
    choices.allow_approach = false;
    assert!(decode_walk(r#"{"choice":"approach 27"}"#, &choices).is_err());
    choices.destinations.push(("Cafe".into(), [7., 3.]));
    assert!(decode_walk(r#"{"choice":"Cafe"}"#, &choices).is_err());
}

#[test]
fn resident_choices_resolve_only_the_offered_door_and_listener() {
    let mut choices=ResidentChoices{listeners:vec![14],allow_approach:false,destinations:vec![("Cafe".into(),[2.53,-1.63])]};
    let mut format=mind_decision_response_format();
    compact_choices(&mut format["json_schema"]["schema"],&choices).unwrap();
    let options=format["json_schema"]["schema"]["properties"]["steps"]["items"]["anyOf"].as_array().unwrap();
    assert_eq!(options.len(),3);
    let name=|i:&Value|i["properties"]["action"]["enum"][0].clone();
    let walk=options.iter().find(|s|name(s)=="walk_to").unwrap();
    assert_eq!(walk["properties"]["place"]["enum"],json!(["Cafe"]));
    assert_eq!(walk["required"],json!(["action","place"]));
    assert_eq!(options.iter().find(|s|name(s)=="speak").unwrap()["properties"]["target_id"]["enum"],json!([14]));
    let answer=|p:&str|json!({"emotion":"calm","steps":[{"action":"walk_to","place":p}]}).to_string();
    let (r,_)=ground_choice(&answer("Cafe"),&choices).unwrap();
    assert!(matches!(r.steps[0],MindAction::WalkTo{x:2.53,z:-1.63,..}));
    assert!(ground_choice(&answer("Elsewhere"),&choices).is_err());
    let wrapped = format!("<think>...</think>\n```json\n{}\n```", answer("Cafe"));
    let (decision, had_think) = ground_choice(&wrapped, &choices).unwrap();
    assert!(had_think);
    assert!(matches!(decision.steps[0], MindAction::WalkTo { x: 2.53, z: -1.63, .. }));
    let empty = json!({"emotion":"calm","steps":[{"action":"speak","target_id":14,"line":"  "}]});
    assert!(ground_choice(&empty.to_string(), &choices).is_err());
    let older=json!({"emotion":"calm","steps":[{"action":"walk_to","place":"Cafe","x":100.,"z":-3.}]});
    let (r,_)=ground_choice(&older.to_string(),&choices).unwrap();
    assert!(matches!(r.steps[0],MindAction::WalkTo{x:100.,z:-3.,..}));
    choices.destinations.push(("Cafe".into(),[14.,7.]));
    assert!(ground_choice(&answer("Cafe"),&choices).is_err());
}

fn exchange_request(model: &str, prompt: &str, max_tokens: u32) -> Value {
    // An unfinished second sentence is audible as a stray word. Constrain
    // the short response to one complete sentence and keep the remaining
    // generation budget for closing the JSON object.
    let mut request = short_request(model, prompt, max_tokens, "line",
        json!({"type":"string","pattern":"^[A-Za-z][A-Za-z ,'-]{1,24}[a-z][.?!]$"}));
    request["temperature"] = json!(0.0);
    request
}

fn choice_request(model: &str, prompt: &str, max_tokens: u32, offered: &[&str]) -> Value {
    let mut labels = offered.to_vec();
    labels.push("abstain");
    // Even a short label can require a complete, indented JSON object.
    short_request(model, prompt, max_tokens, "choice", json!({"type":"string","enum":labels}))
}

fn short_request(model: &str, prompt: &str, max_tokens: u32, field: &str, constraint: Value) -> Value {
    json!({
        "model": model,
        "messages": [{"role":"user", "content":prompt}],
        "temperature": 0.5,
        "max_tokens": max_tokens.min(16),
        "stream": false,
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {
            "type":"json_schema",
            "json_schema": {
                "name":"reply", "strict":true,
                "schema": {
                    "type":"object", "properties":{(field):constraint},
                    "required":[field], "additionalProperties":false
                }
            }
        }
    })
}

fn decode_choice(content: &str, offered: &[&str]) -> ChoiceResult {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Reply { choice: String }
    let Ok(reply) = serde_json::from_str::<Reply>(content) else {
        return ChoiceResult::Failed;
    };
    if reply.choice == "abstain" {
        return ChoiceResult::Abstained;
    }
    offered.iter().position(|name| *name == reply.choice)
        .map_or(ChoiceResult::Failed, ChoiceResult::Selected)
}

#[test]
fn constrained_choice_accepts_only_an_exact_label_or_abstention() {
    let offered = ["espresso", "cappuccino"];
    let request = choice_request("local", "Choose a drink.", 220, &offered);
    assert_eq!(request["max_tokens"], 16);
    assert_eq!(choice_request("local", "Choose.", 7, &offered)["max_tokens"], 7);
    let schema = &request["response_format"]["json_schema"]["schema"];
    assert_eq!(schema["properties"]["choice"]["enum"], json!(["espresso", "cappuccino", "abstain"]));
    assert_eq!(decode_choice(r#"{"choice":"espresso"}"#, &offered), ChoiceResult::Selected(0));
    assert_eq!(decode_choice(r#"{"choice":"abstain"}"#, &offered), ChoiceResult::Abstained);
    for invalid in [
        r#"{"choice":"Espresso"}"#, r#"{"choice":"tea"}"#,
        r#"{"choice":"espresso","cents":0}"#, r#"{"choice":1}"#,
        r#"{"choice":"espresso","choice":"cappuccino"}"#,
    ] {
        assert_eq!(decode_choice(invalid, &offered), ChoiceResult::Failed);
    }
}

fn decode_exchange(content: &str) -> Result<String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Reply { line: String }
    let reply: Reply = serde_json::from_str(content).context("parse social reply")?;
    let line = reply.line.trim();
    ensure!((2..=48).contains(&line.len()) && line.split_whitespace().count() <= 8, "invalid reply length");
    ensure!(line.as_bytes()[0].is_ascii_alphabetic()
        && line.bytes().all(|b| b.is_ascii_alphabetic() || b" ,.'?!-".contains(&b)),
        "invalid reply characters");
    let body = line.trim_end_matches(['.', '!', '?']);
    ensure!(!body.contains(['.', '!', '?']) && !body.ends_with([',', '-', '\'']),
        "invalid social sentence");
    // A final article or a detached letter after a comma is an unfinished
    // generation, even when the server managed to close its JSON string.
    ensure!(!body.split_whitespace().last().is_some_and(|word| {
        matches!(word.to_ascii_lowercase().as_str(), "a" | "an" | "the")
    }) && !body.as_bytes().windows(2).any(|p| p[0] == b',' && p[1] != b' '),
        "truncated social sentence");
    Ok(line.to_owned())
}

#[test]
fn social_reply_has_one_bounded_spoken_field_and_no_actions() {
    let request = exchange_request("local", "Reply to a friend.", 220);
    assert_eq!(request["max_tokens"], 16);
    assert_eq!(request["messages"].as_array().unwrap().len(), 1);
    assert_eq!(request["response_format"]["json_schema"]["schema"]["additionalProperties"], false);
    assert_eq!(decode_exchange(r#"{"line":"How are you?"}"#).unwrap(), "How are you?");
    for invalid in [
        r#"{"line":"It's good to see you! You"}"#,
        r#"{"line":"Hi, good to catch up! You,"}"#,
        r#"{"line":"Drinking espresso, it's a."}"#,
        r#"{"line":"You're amazing, sunshine,l!"}"#,
        r#"{"line":"Hi there!","target_id":1}"#,
        r#"{"line":"Hi there!","steps":[]}"#,
        r#"{"line":"<think>"}"#,
        r#"{"line":"こんにちは"}"#,
        r#"{"line":"one two three four five six seven eight nine"}"#,
        r#"{"line":"    "}"#,
    ] {
        assert!(decode_exchange(invalid).is_err(), "{invalid}");
    }
}

fn completion_content(
    endpoint_url: &str,
    req_body: &Value,
    timeout: Duration,
    replies: &short::Replies,
    owner: Option<&Weak<()>>,
) -> Result<(String, f64)> {
    let body_str = serde_json::to_string(req_body).context("serialize LLM request JSON")?;
    let t0 = Instant::now();
    let (status, resp_body) = post_json(endpoint_url, &body_str, timeout, Some(replies), owner)?;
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

    Ok((content.to_owned(), elapsed_ms))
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
#[test]
fn cancelling_a_walk_closes_its_http_request_and_releases_the_single_worker() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut cfg = WorldMindConfig::with_endpoint(format!(
        "http://{}/v1/chat/completions", listener.local_addr().unwrap()
    ));
    cfg.worker_threads = 1;
    let mut worker = WorldMindWorker::residents(&cfg).unwrap();
    let payload = MindPromptPayload {
        citizen_id: 7,
        citizen_name: String::new(),
        submitted_at_sim_s: 0.,
        urgency: Urgency::Routine,
        trigger: "walking".into(),
        system_prompt: String::new(),
        user_prompt: "Choose.".into(),
        choices: Some(ResidentChoices {
            listeners: vec![],
            allow_approach: false,
            destinations: vec![("Cafe".into(), [1., 2.])],
        }),
    };
    let submit = |owner: &Arc<()>| {
        let started = Instant::now();
        loop {
            if let Some(seq) = worker.submit_walk(payload.clone(), Arc::downgrade(owner)) {
                break seq;
            }
            assert!(started.elapsed() < Duration::from_secs(3), "worker stayed occupied");
            std::thread::yield_now();
        }
    };
    let receive = || {
        let started = Instant::now();
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(started.elapsed() < Duration::from_secs(3), "missing request");
                    std::thread::yield_now();
                }
                Err(e) => panic!("accept: {e}"),
            }
        };
        // A BSD accept can inherit the listener's nonblocking flag. We
        // need bounded blocking reads to distinguish EOF from EWOULDBLOCK.
        stream.set_nonblocking(false).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut size = 0;
        loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            if line == "\r\n" { break; }
            if let Some(value) = line.strip_prefix("Content-Length: ") {
                size = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; size];
        reader.read_exact(&mut body).unwrap();
        stream
    };

    let first = Arc::new(());
    let old = submit(&first);
    let mut blocked = receive();
    drop(first);
    // No reply was supplied. The worker must close the socket itself.
    assert_eq!(blocked.read(&mut [0; 1]).unwrap(), 0);
    let second = Arc::new(());
    let fresh = submit(&second);
    assert_ne!(fresh, old);
    let mut stream = receive();
    let body = json!({"choices":[{"message":{"content":r#"{"choice":"continue"}"#}}]}).to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
    // Keep the connection open. A complete fixed-length frame must
    // finish without waiting for the peer to close the socket.
    let started = Instant::now();
    let result = loop {
        if let Some(result) = worker.try_decision() { break result; }
        assert!(started.elapsed() < Duration::from_secs(3), "missing new decision");
        std::thread::yield_now();
    };
    drop(stream);
    assert_eq!(result.seq, fresh);
    assert!(matches!(result.decision.unwrap().steps[0], MindAction::Reflect { .. }));
    assert_eq!(worker.short_stats().cancelled, 0);
}

#[cfg(test)]
#[test]
fn http_response_completes_only_at_its_declared_byte_boundary() {
    let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\ntrue";
    let (end, sep) = find_header_end(raw).unwrap();
    let head = HttpHead::parse(&raw[..end], end + sep).unwrap();
    assert!(!head.complete(raw.len() - 1));
    assert!(head.decode(&raw[..raw.len() - 1]).is_err());
    assert!(head.complete(raw.len()));
    assert_eq!(head.decode(raw).unwrap(), (200, "true".to_owned()));

    let chunked = HttpHead::parse(
        b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nTransfer-Encoding: chunked", 0
    ).unwrap();
    assert!(!chunked.complete(4));
    assert_eq!(chunked.decode(b"4\r\ntrue\r\n0\r\n\r\n").unwrap().1, "true");
    let close = HttpHead::parse(b"HTTP/1.1 200 OK", 0).unwrap();
    assert!(!close.complete(4));
}

#[cfg(test)]
#[test]
fn shared_request_budget_counts_queued_and_running_jobs() {
    let budget = Arc::new(RequestBudget {
        limit: AtomicUsize::new(2),
        in_flight: AtomicUsize::new(0),
        short: Default::default(),
    });
    let plan = budget.reserve().unwrap();
    let reply = budget.reserve().unwrap();
    assert!(budget.reserve().is_none());
    budget.limit.store(1, Ordering::Relaxed);
    drop(reply);
    assert!(budget.reserve().is_none());
    drop(plan);
    let next = budget.reserve().unwrap();
    budget.limit.store(0, Ordering::Relaxed);
    drop(next);
    assert!(budget.reserve().is_none());
}

#[cfg(test)]
pub mod tests;
