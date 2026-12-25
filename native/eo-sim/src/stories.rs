//! Opt-in Autonomous Street Story, Corner Hangouts, Unhoused Street Routines &
//! Emergent Micro-Drama Engine (`StoryDirector`).
//!
//! Pure deterministic CPU simulation layered alongside `LifeSim`, `SocialEngine`,
//! `BehaviorEngine`, and `DialogueDirector`. Completely inert when disabled
//! (`enabled == false`: zero allocations, zero RNG draws, empty output in ~0 ns).
//!
//! Subsystems:
//! - **Street Subcultures & Unhoused Resident Routines (`StreetRole`, `UnhousedState`):**
//!   Humane daytime resting/sitting zones near plazas and storefronts, shopping-cart
//!   and belongings care, proactive awning/underpass shelter seeking in rain
//!   (`rain_intensity >= 0.25`), and brief respectful exchanges with passersby.
//! - **Autonomous Multi-NPC Street Stories (`StoryKind`, 3–5 concurrent near focus):**
//!   - `CornerHangout` (2–4 regulars/friends): wall-lean / semicircle cluster,
//!     alternating `SmokePuff` inhale/exhale cycles & `CoffeeSip` breaks, multi-turn
//!     friendly jokes/laughs, and greeting passing acquaintances to build familiarity
//!     and affinity organically.
//!   - `NpcFrictionAndBrawl`: autonomous NPC-vs-NPC conflict escalation ladder
//!     (Level 0 `Glare` → Level 1 `VerbalExchange` → Level 2 `Shove` → Level 3
//!     `DeescalateWalkOff` / `FistfightBrawl` / rare `ArmedStandoff` → Level 4
//!     heterogeneous witness scatter/film/intervene/911 + commotion + gossip seed).
//!   - `RoadRageSpat`: blocked/honked driver leaning out / stepping beside curb
//!     arguing with an impatient pedestrian or double-parked stop, then cooling off.
//!   - `PettyTheftChase`: opportunistic bag/item snatch near a market/plaza,
//!     sprint escape with vocal victim/good-samaritan chase and witness reactions.
//!   - `StreetBuskerCluster`: plaza-edge performer drawing 2–5 rhythmic clapping /
//!     swaying listeners who disperse cleanly on rain onset.
//!   - `JoggerOrDogMeetup`: two regulars crossing paths for a warm catch-up before
//!     resuming their routes.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::geom::{self, P2};
use crate::life::{AgeGroup, CitizenId, Occupation};
use crate::rng::Key;
use crate::social::Personality;

/// Focus bubble radius within which new autonomous stories spawn, metres.
pub const STORY_FOCUS_RADIUS_M: f64 = 55.0;
/// Hysteresis teardown radius beyond which active stories release cleanly, metres.
pub const STORY_TEARDOWN_RADIUS_M: f64 = 72.0;
/// Hard ceiling on concurrent multi-NPC stories around focus.
pub const MAX_CONCURRENT_STORIES: usize = 5;
/// Rain intensity threshold triggering awning/underpass shelter seeking & busker dispersion.
pub const RAIN_SHELTER_THRESHOLD: f32 = 0.25;
/// Rain intensity hysteresis threshold below which shelter-seekers resume normal routine.
pub const RAIN_CLEAR_THRESHOLD: f32 = 0.15;
/// Cadence for evaluating new multi-NPC story spawns, seconds.
const SPAWN_EVAL_INTERVAL_S: f64 = 0.5;
/// Local spatial grid half-extent covering ±80 m around `focus_pos` in 16 m cells (10x10 = 100 cells).
const GRID_CELL_M: f64 = 16.0;
const GRID_DIM: usize = 10;
const GRID_HALF_SPAN_M: f64 = (GRID_DIM as f64) * GRID_CELL_M * 0.5;

/// Stable identifier for an active or historical street story instance.
pub type StoryId = u32;

// ---------------------------------------------------------------------------
// Public Configuration, Input, Anchor & Role Types
// ---------------------------------------------------------------------------

/// Tunable parameters for `StoryDirector` (all defaults tuned for lived-in SF streets).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoryConfig {
    /// Maximum concurrent multi-NPC stories near focus (`1..=MAX_CONCURRENT_STORIES`).
    pub max_concurrent_stories: usize,
    /// Focus spawn radius, metres (default `55.0`).
    pub focus_radius_m: f64,
    /// Minimum cooldown before the same citizen joins another multi-NPC story, seconds.
    pub citizen_cooldown_s: f64,
    /// Global cooldown after an `NpcFrictionAndBrawl` concludes, seconds.
    pub brawl_global_cooldown_s: f64,
    /// Global cooldown after a `PettyTheftChase` concludes, seconds.
    pub theft_global_cooldown_s: f64,
    /// Conditional probability `[0.0, 1.0]` that a Level 2 shove between extreme-volatility
    /// rivals escalates into a rare `ArmedStandoff` (default `0.06`).
    pub armed_standoff_chance: f64,
    /// Rain threshold triggering unhoused shelter seeking and busker dispersion (default `0.25`).
    pub rain_shelter_threshold: f32,
}

impl Default for StoryConfig {
    fn default() -> Self {
        Self {
            max_concurrent_stories: MAX_CONCURRENT_STORIES,
            focus_radius_m: STORY_FOCUS_RADIUS_M,
            citizen_cooldown_s: 28.0,
            brawl_global_cooldown_s: 36.0,
            theft_global_cooldown_s: 65.0,
            armed_standoff_chance: 0.06,
            rain_shelter_threshold: RAIN_SHELTER_THRESHOLD,
        }
    }
}

/// Urban micro-anchor kind supplied by the city map for grounded story placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AnchorKind {
    #[default]
    SidewalkCorner,
    PlazaEdge,
    Storefront,
    Awning,
    Underpass,
    MarketEntrance,
    CurbStop,
}

/// Optional world-space urban anchor (corner wall, awning, underpass, plaza edge, market).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoryAnchor {
    pub pos: P2,
    /// Outward-facing unit direction (away from building facade / into sidewalk or plaza).
    pub normal: P2,
    pub kind: AnchorKind,
}

impl StoryAnchor {
    pub fn new(pos: P2, normal: P2, kind: AnchorKind) -> Self {
        Self { pos, normal: safe_unit(normal, [0.0, 1.0]), kind }
    }
}

/// Per-step environmental context passed into `StoryDirector::step`.
#[derive(Clone, Copy, Debug)]
pub struct StoryStepContext<'a> {
    pub time_s: f64,
    pub dt_s: f64,
    pub focus_pos: P2,
    /// Current rainfall intensity in `[0.0, 1.0]`.
    pub rain_intensity: f32,
    /// Local hour of day in `[0.0, 24.0)`.
    pub hour_of_day: f32,
    /// Nearby urban anchors (may be empty; director synthesizes deterministic local spots).
    pub anchors: &'a [StoryAnchor],
}

impl<'a> Default for StoryStepContext<'a> {
    fn default() -> Self {
        Self {
            time_s: 0.0,
            dt_s: 1.0 / 60.0,
            focus_pos: [0.0, 0.0],
            rain_intensity: 0.0,
            hour_of_day: 14.0,
            anchors: &[],
        }
    }
}

/// Street subculture / everyday neighborhood archetype deterministically assigned per citizen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StreetRole {
    #[default]
    Regular,
    CornerRegular,
    StreetBusker,
    JoggerOrWalker,
    UnhousedResident,
    Opportunist,
    ImpatientCommuter,
}

/// Humane, realistic routine state for an unhoused San Francisco street resident.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnhousedState {
    /// Daytime resting/sitting calmly near a plaza edge or storefront.
    RestingAtSpot { spot_pos: P2, seated: bool, elapsed_s: f64, dwell_s: f64 },
    /// Organizing backpack or shopping cart belongings at current spot.
    TendingBelongings { spot_pos: P2, elapsed_s: f64, dwell_s: f64 },
    /// Steadily pushing cart along the sidewalk to another resting spot.
    RelocatingWithCart { target_pos: P2, started_s: f64, max_duration_s: f64 },
    /// Proactively seeking or resting beneath an awning/underpass during rain.
    SeekingRainShelter { shelter_pos: P2, arrived: bool, started_s: f64, dry_clear_s: f64 },
    /// Brief respectful street exchange with a passing pedestrian.
    BriefPasserbyExchange {
        partner_id: CitizenId,
        partner_pos: P2,
        compassionate: bool,
        elapsed_s: f64,
        duration_s: f64,
    },
}

/// Lightweight per-citizen snapshot fed to `StoryDirector::step` each tick.
#[derive(Clone, Debug, PartialEq)]
pub struct StoryCitizenInput {
    pub id: CitizenId,
    pub pos: P2,
    pub yaw: f64,
    pub speed: f64,
    pub personality: Personality,
    pub age_group: AgeGroup,
    pub occupation: Occupation,
    pub is_unhoused: bool,
    pub outdoors: bool,
    pub in_vehicle: bool,
    pub in_crime: bool,
    pub friend_ids: Vec<CitizenId>,
    pub rival_ids: Vec<CitizenId>,
    pub has_umbrella: bool,
    pub has_dog: bool,
}

impl Default for StoryCitizenInput {
    fn default() -> Self {
        Self {
            id: 0,
            pos: [0.0, 0.0],
            yaw: 0.0,
            speed: 1.2,
            personality: Personality {
                sociability: 0.5,
                patience: 0.5,
                volatility: 0.3,
                punctuality: 0.5,
            },
            age_group: AgeGroup::Adult,
            occupation: Occupation::OfficeWorker,
            is_unhoused: false,
            outdoors: true,
            in_vehicle: false,
            in_crime: false,
            friend_ids: Vec::new(),
            rival_ids: Vec::new(),
            has_umbrella: false,
            has_dog: false,
        }
    }
}

impl StoryCitizenInput {
    /// Convenience constructor with deterministic personality derived from `(id, seed)`.
    pub fn simple(id: CitizenId, seed: u32, pos: P2) -> Self {
        Self {
            id,
            pos,
            personality: Personality::for_citizen(id, seed),
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Story Output Directives & Events
// ---------------------------------------------------------------------------

/// High-level autonomous street story category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StoryKind {
    CornerHangout,
    NpcFrictionAndBrawl,
    RoadRageSpat,
    PettyTheftChase,
    StreetBuskerCluster,
    JoggerOrDogMeetup,
    UnhousedRoutine,
}

/// Role held by an individual citizen inside an active story.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StoryRole {
    Speaker,
    #[default]
    Listener,
    Smoker,
    WallLeaner,
    UnhousedRest,
    Passerby,
    Busker,
    Audience,
    Aggressor,
    Defender,
    BystanderFilm,
    Bystander911,
    BystanderScatter,
    BystanderIntervene,
    RoadRageDriver,
    RoadRagePedestrian,
    Thief,
    Victim,
    Chaser,
    MeetupPartner,
}

/// Physical choreography / pose hint consumed by `eo-agents` motion layering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StoryPoseHint {
    #[default]
    None,
    WallLean,
    SmokePuff,
    CoffeeSip,
    UnhousedSit,
    CartPush,
    BuskerPlay,
    AudienceClap,
    BrawlGuard,
    BrawlWindup,
    BrawlStrike,
    ShoveRecoil,
    StumbleBack,
    Dial911,
    FilmPhone,
    BrandishThreat,
    PanicCower,
}

/// Semantic dialogue topic hint bridging `StoryDirector` to `DialogueDirector`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StoryTopicHint {
    CornerHangout,
    SmokeBreak,
    NpcBrawl,
    ShoveEscalation,
    RoadRage,
    PettyTheftChase,
    StreetBusker,
    JoggerMeetup,
    UnhousedExchange,
    Witness911Call,
    CrimeAftermathGossip,
}

impl StoryTopicHint {
    pub const fn as_str(self) -> &'static str {
        match self {
            StoryTopicHint::CornerHangout => "corner_hangout",
            StoryTopicHint::SmokeBreak => "smoke_break",
            StoryTopicHint::NpcBrawl => "npc_brawl",
            StoryTopicHint::ShoveEscalation => "shove_escalation",
            StoryTopicHint::RoadRage => "road_rage",
            StoryTopicHint::PettyTheftChase => "petty_theft_chase",
            StoryTopicHint::StreetBusker => "street_busker",
            StoryTopicHint::JoggerMeetup => "jogger_meetup",
            StoryTopicHint::UnhousedExchange => "unhoused_exchange",
            StoryTopicHint::Witness911Call => "witness_911_call",
            StoryTopicHint::CrimeAftermathGossip => "crime_aftermath_gossip",
        }
    }
}

/// Per-citizen behavioral & choreography directive emitted for each active participant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoryDirective {
    pub citizen_id: CitizenId,
    pub story_id: StoryId,
    pub story_kind: StoryKind,
    pub role: StoryRole,
    pub pose_hint: StoryPoseHint,
    pub target_pos: P2,
    pub face_pos: P2,
    pub speed_scale: f32,
    pub hold_position: bool,
    /// Continuous puff phase in `[0.0, 1.0)` when `pose_hint == StoryPoseHint::SmokePuff`
    /// (`0.0..0.2` relaxed hold, `0.2..0.4` raise to mouth, `0.4..0.55` inhale,
    /// `0.55..0.85` exhale, `0.85..1.0` rest); `0.0` otherwise.
    pub smoke_phase: f32,
    /// Conflict escalation ladder (`0..=4`), `0` for peaceful stories.
    pub escalation_level: u8,
    /// Normalized phase progress `[0.0, 1.0]` for the active choreography pose.
    pub action_phase: f32,
}

/// Decoupled side-effect events emitted by `StoryDirector` for Wave 2 `LifeSim` wiring
/// (`dialogue.rs`, `social.rs`, `behavior.rs`, `emergency.rs`).
#[derive(Clone, Debug, PartialEq)]
pub enum StoryEvent {
    DialogueCue {
        speaker_id: CitizenId,
        listener_id: Option<CitizenId>,
        topic_hint: StoryTopicHint,
        emotion_tag: &'static str,
        text_context: String,
    },
    Commotion {
        pos: P2,
        severity: f32,
        source_id: CitizenId,
    },
    RelationshipDelta {
        a: CitizenId,
        b: CitizenId,
        affinity_delta: f32,
        familiarity_delta: f32,
        grievance_delta: f32,
    },
    Witness911 {
        caller_id: CitizenId,
        pos: P2,
        incident_pos: P2,
        crime_label: &'static str,
        severity: f32,
    },
    GossipSeed {
        pos: P2,
        summary_tag: &'static str,
        source_id: CitizenId,
    },
}

/// Output produced by one `StoryDirector::step` call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoryStepOutput {
    /// Sorted by `citizen_id` for strict determinism and O(log N) lookup.
    pub directives: Vec<StoryDirective>,
    /// Chronological events emitted during this step.
    pub events: Vec<StoryEvent>,
}

impl StoryStepOutput {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.directives.is_empty() && self.events.is_empty()
    }

    /// Look up the directive for `citizen_id` in O(log K).
    #[inline]
    pub fn directive_for(&self, citizen_id: CitizenId) -> Option<&StoryDirective> {
        self.directives
            .binary_search_by_key(&citizen_id, |d| d.citizen_id)
            .ok()
            .map(|i| &self.directives[i])
    }
}

/// Diagnostic counters for deterministic verification and telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoryStats {
    pub stories_spawned: u64,
    pub stories_completed: u64,
    pub hangouts_spawned: u64,
    pub brawls_spawned: u64,
    pub armed_standoffs_spawned: u64,
    pub road_rages_spawned: u64,
    pub petty_thefts_spawned: u64,
    pub buskers_spawned: u64,
    pub meetups_spawned: u64,
    pub unhoused_shelter_seeks: u64,
    pub witness_911_calls: u64,
    pub gossip_seeds_emitted: u64,
    pub relationship_deltas_emitted: u64,
    pub active_story_count: usize,
    pub active_unhoused_count: usize,
}

// ---------------------------------------------------------------------------
// Internal Story State Machines
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct UnhousedRoutine {
    story_id: StoryId,
    home_spot: P2,
    state: UnhousedState,
    last_exchange_s: f64,
    greeted_partners: BTreeMap<CitizenId, f64>,
    last_seen_s: f64,
}

#[derive(Clone, Debug)]
struct HangoutMember {
    citizen_id: CitizenId,
    slot_pos: P2,
    is_wall_leaner: bool,
    is_smoker: bool,
    smoke_period_s: f64,
    smoke_offset_s: f64,
    coffee_period_s: f64,
    coffee_offset_s: f64,
}

#[derive(Clone, Debug)]
struct CornerHangoutState {
    anchor_pos: P2,
    anchor_normal: P2,
    members: Vec<HangoutMember>,
    speaker_idx: usize,
    turn_index: u32,
    turn_timer_s: f64,
    next_turn_s: f64,
    greeted_passersby: BTreeSet<CitizenId>,
    rain_shortened: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BrawlStage {
    /// Level 0: shoulder brush / dirty look.
    Glare,
    /// Level 1: heated shouting match.
    VerbalExchange,
    /// Level 2: physical chest shove + stumble recovery.
    Shove,
    /// Level 3a: cooling off & walking away.
    DeescalateWalkOff,
    /// Level 3b: dynamic alternating fistfight rounds.
    FistfightBrawl,
    /// Level 3c: rare weapon brandish + shots-fired panic.
    ArmedStandoff,
    /// Level 4: separation & witness 911 / gossip aftermath.
    Aftermath,
}

#[derive(Clone, Debug)]
struct BrawlWitness {
    citizen_id: CitizenId,
    role: StoryRole,
    anchor_pos: P2,
    elapsed_s: f64,
    dial_duration_s: f64,
    reported_911: bool,
    spoke_reaction: bool,
}

#[derive(Clone, Debug)]
struct NpcFrictionBrawlState {
    anchor_pos: P2,
    aggressor_id: CitizenId,
    defender_id: CitizenId,
    stage: BrawlStage,
    escalation_level: u8,
    stage_elapsed_s: f64,
    stage_duration_s: f64,
    turns_spoken: u8,
    brawl_rounds_total: u8,
    brawl_round: u8,
    aggressor_on_offense: bool,
    shots_fired_emitted: bool,
    gossip_emitted: bool,
    interventions: u8,
    witnesses: Vec<BrawlWitness>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoadRageStage {
    HonkAndHalt,
    CurbArgument,
    CoolOffAndResume,
}

#[derive(Clone, Debug)]
struct RoadRageState {
    anchor_pos: P2,
    driver_id: CitizenId,
    pedestrian_id: CitizenId,
    stage: RoadRageStage,
    stage_elapsed_s: f64,
    stage_duration_s: f64,
    turns_spoken: u8,
    gossip_emitted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TheftStage {
    Snatch,
    SprintChase,
    EscapeAndAftermath,
}

#[derive(Clone, Debug)]
struct PettyTheftState {
    origin_pos: P2,
    escape_dir: P2,
    thief_id: CitizenId,
    victim_id: CitizenId,
    chaser_id: Option<CitizenId>,
    stage: TheftStage,
    stage_elapsed_s: f64,
    stage_duration_s: f64,
    shout_timer_s: f64,
    gossip_emitted: bool,
    witnesses: Vec<BrawlWitness>,
}

#[derive(Clone, Debug)]
struct BuskerListener {
    citizen_id: CitizenId,
    slot_pos: P2,
    phase_offset: f32,
    joined_s: f64,
    max_stay_s: f64,
}

#[derive(Clone, Debug)]
struct BuskerClusterState {
    anchor_pos: P2,
    anchor_normal: P2,
    busker_id: CitizenId,
    listeners: Vec<BuskerListener>,
    chatter_timer_s: f64,
    dispersing_for_rain: bool,
    disperse_elapsed_s: f64,
    applause_turn: u32,
}

#[derive(Clone, Debug)]
struct MeetupState {
    anchor_pos: P2,
    citizen_a: CitizenId,
    citizen_b: CitizenId,
    turn_index: u32,
    turn_timer_s: f64,
    farewell: bool,
    farewell_elapsed_s: f64,
}

#[derive(Clone, Debug)]
enum ActiveStoryBody {
    CornerHangout(CornerHangoutState),
    NpcFrictionAndBrawl(NpcFrictionBrawlState),
    RoadRageSpat(RoadRageState),
    PettyTheftChase(PettyTheftState),
    StreetBuskerCluster(BuskerClusterState),
    JoggerOrDogMeetup(MeetupState),
}

#[derive(Clone, Debug)]
struct ActiveStory {
    id: StoryId,
    kind: StoryKind,
    started_s: f64,
    max_duration_s: f64,
    body: ActiveStoryBody,
}

impl ActiveStory {
    fn anchor_pos(&self) -> P2 {
        match &self.body {
            ActiveStoryBody::CornerHangout(s) => s.anchor_pos,
            ActiveStoryBody::NpcFrictionAndBrawl(s) => s.anchor_pos,
            ActiveStoryBody::RoadRageSpat(s) => s.anchor_pos,
            ActiveStoryBody::PettyTheftChase(s) => s.origin_pos,
            ActiveStoryBody::StreetBuskerCluster(s) => s.anchor_pos,
            ActiveStoryBody::JoggerOrDogMeetup(s) => s.anchor_pos,
        }
    }

    fn collect_participants(&self, out: &mut BTreeSet<CitizenId>) {
        match &self.body {
            ActiveStoryBody::CornerHangout(s) => {
                for m in &s.members {
                    out.insert(m.citizen_id);
                }
            }
            ActiveStoryBody::NpcFrictionAndBrawl(s) => {
                out.insert(s.aggressor_id);
                out.insert(s.defender_id);
                for w in &s.witnesses {
                    out.insert(w.citizen_id);
                }
            }
            ActiveStoryBody::RoadRageSpat(s) => {
                out.insert(s.driver_id);
                out.insert(s.pedestrian_id);
            }
            ActiveStoryBody::PettyTheftChase(s) => {
                out.insert(s.thief_id);
                out.insert(s.victim_id);
                if let Some(c) = s.chaser_id {
                    out.insert(c);
                }
                for w in &s.witnesses {
                    out.insert(w.citizen_id);
                }
            }
            ActiveStoryBody::StreetBuskerCluster(s) => {
                out.insert(s.busker_id);
                for l in &s.listeners {
                    out.insert(l.citizen_id);
                }
            }
            ActiveStoryBody::JoggerOrDogMeetup(s) => {
                out.insert(s.citizen_a);
                out.insert(s.citizen_b);
            }
        }
    }
}

/// Reusable lightweight 10x10 local spatial grid centered around `focus_pos` (±80 m).
#[derive(Clone, Debug)]
struct LocalGrid {
    origin: P2,
    cells: Vec<Vec<usize>>,
}

impl LocalGrid {
    fn new() -> Self {
        Self { origin: [0.0, 0.0], cells: vec![Vec::new(); GRID_DIM * GRID_DIM] }
    }

    fn rebuild(&mut self, focus: P2, citizens: &[StoryCitizenInput], sorted_indices: &[usize]) {
        self.origin = [focus[0] - GRID_HALF_SPAN_M, focus[1] - GRID_HALF_SPAN_M];
        for cell in &mut self.cells {
            cell.clear();
        }
        for &idx in sorted_indices {
            let p = citizens[idx].pos;
            if let Some(ci) = self.cell_index(p) {
                self.cells[ci].push(idx);
            }
        }
    }

    #[inline]
    fn cell_coords(&self, p: P2) -> Option<(usize, usize)> {
        let gx = ((p[0] - self.origin[0]) / GRID_CELL_M).floor() as isize;
        let gz = ((p[1] - self.origin[1]) / GRID_CELL_M).floor() as isize;
        if gx >= 0 && gx < GRID_DIM as isize && gz >= 0 && gz < GRID_DIM as isize {
            Some((gx as usize, gz as usize))
        } else {
            None
        }
    }

    #[inline]
    fn cell_index(&self, p: P2) -> Option<usize> {
        self.cell_coords(p).map(|(x, z)| z * GRID_DIM + x)
    }

    /// Collect candidate indices in `citizens` within `radius_m` of `center` (deterministic order).
    fn query_radius(
        &self,
        center: P2,
        radius_m: f64,
        citizens: &[StoryCitizenInput],
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let r2 = radius_m * radius_m;
        let min_x = (((center[0] - radius_m - self.origin[0]) / GRID_CELL_M).floor() as isize)
            .clamp(0, (GRID_DIM - 1) as isize) as usize;
        let max_x = (((center[0] + radius_m - self.origin[0]) / GRID_CELL_M).floor() as isize)
            .clamp(0, (GRID_DIM - 1) as isize) as usize;
        let min_z = (((center[1] - radius_m - self.origin[1]) / GRID_CELL_M).floor() as isize)
            .clamp(0, (GRID_DIM - 1) as isize) as usize;
        let max_z = (((center[1] + radius_m - self.origin[1]) / GRID_CELL_M).floor() as isize)
            .clamp(0, (GRID_DIM - 1) as isize) as usize;

        for gz in min_z..=max_z {
            let row = gz * GRID_DIM;
            for gx in min_x..=max_x {
                for &idx in &self.cells[row + gx] {
                    let p = citizens[idx].pos;
                    let dx = p[0] - center[0];
                    let dz = p[1] - center[1];
                    if dx * dx + dz * dz <= r2 {
                        out.push(idx);
                    }
                }
            }
        }
        out.sort_unstable_by_key(|&idx| citizens[idx].id);
    }
}

// ---------------------------------------------------------------------------
// StoryDirector
// ---------------------------------------------------------------------------

/// Opt-in deterministic Autonomous Street Story & Micro-Drama Director.
///
/// Off by default (`StoryDirector::default().is_enabled() == false`).
/// When disabled, `step()` returns an empty `StoryStepOutput` immediately with
/// zero heap allocations and zero RNG draws.
#[derive(Clone, Debug)]
pub struct StoryDirector {
    seed: u32,
    enabled: bool,
    config: StoryConfig,
    next_story_id: StoryId,
    last_spawn_eval_s: f64,
    last_brawl_end_s: f64,
    last_theft_end_s: f64,
    stories: Vec<ActiveStory>,
    unhoused: BTreeMap<CitizenId, UnhousedRoutine>,
    citizen_cooldowns: BTreeMap<CitizenId, f64>,
    stats: StoryStats,
    // Reusable scratch buffers to keep per-frame allocations near zero.
    sorted_indices: Vec<usize>,
    busy_citizens: BTreeSet<CitizenId>,
    grid: LocalGrid,
    query_scratch: Vec<usize>,
}

impl Default for StoryDirector {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl StoryDirector {
    /// Construct a new `StoryDirector`. Pass `enabled: false` for zero-cost off-parity.
    pub fn new(seed: u32, enabled: bool) -> Self {
        Self::with_config(seed, enabled, StoryConfig::default())
    }

    /// Construct a new `StoryDirector` with custom tuning parameters.
    pub fn with_config(seed: u32, enabled: bool, mut config: StoryConfig) -> Self {
        config.max_concurrent_stories =
            config.max_concurrent_stories.clamp(1, MAX_CONCURRENT_STORIES);
        config.focus_radius_m = config.focus_radius_m.clamp(15.0, 75.0);
        config.armed_standoff_chance = config.armed_standoff_chance.clamp(0.0, 1.0);
        Self {
            seed,
            enabled,
            config,
            next_story_id: 1,
            last_spawn_eval_s: f64::NEG_INFINITY,
            last_brawl_end_s: f64::NEG_INFINITY,
            last_theft_end_s: f64::NEG_INFINITY,
            stories: Vec::new(),
            unhoused: BTreeMap::new(),
            citizen_cooldowns: BTreeMap::new(),
            stats: StoryStats::default(),
            sorted_indices: Vec::new(),
            busy_citizens: BTreeSet::new(),
            grid: LocalGrid::new(),
            query_scratch: Vec::new(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Toggle the director on or off. Turning it off clears active story state cleanly.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled && !enabled {
            self.stories.clear();
            self.unhoused.clear();
            self.citizen_cooldowns.clear();
            self.busy_citizens.clear();
            self.stats.active_story_count = 0;
            self.stats.active_unhoused_count = 0;
        }
        self.enabled = enabled;
    }

    #[inline]
    pub fn config(&self) -> &StoryConfig {
        &self.config
    }

    #[inline]
    pub fn stats(&self) -> StoryStats {
        self.stats
    }

    #[inline]
    pub fn active_story_count(&self) -> usize {
        self.stories.len()
    }

    /// Inspect active multi-NPC story kinds (in deterministic story ID order).
    pub fn active_story_kinds(&self) -> Vec<(StoryId, StoryKind)> {
        self.stories.iter().map(|s| (s.id, s.kind)).collect()
    }

    /// Inspect current `UnhousedState` for a tracked unhoused resident, if active.
    pub fn unhoused_state(&self, citizen_id: CitizenId) -> Option<UnhousedState> {
        self.unhoused.get(&citizen_id).map(|u| u.state)
    }

    /// True if `citizen_id` currently participates in an active street story or unhoused routine.
    #[inline]
    pub fn is_citizen_in_story(&self, citizen_id: CitizenId) -> bool {
        self.busy_citizens.contains(&citizen_id) || self.unhoused.contains_key(&citizen_id)
    }

    /// Deterministically classify a citizen's everyday street subculture / routine role.
    pub fn street_role(&self, input: &StoryCitizenInput) -> StreetRole {
        if input.is_unhoused {
            return StreetRole::UnhousedResident;
        }
        if input.age_group == AgeGroup::Child {
            return StreetRole::Regular;
        }
        if input.has_dog || input.speed >= 2.05 {
            return StreetRole::JoggerOrWalker;
        }
        let roll = self.draw_citizen(input.id, "street_role");
        match input.occupation {
            Occupation::Unemployed => {
                if roll < 0.22 && input.personality.sociability >= 0.45 {
                    StreetRole::StreetBusker
                } else if roll < 0.48
                    && input.personality.volatility >= 0.62
                    && input.personality.patience <= 0.42
                {
                    StreetRole::Opportunist
                } else if roll < 0.80 {
                    StreetRole::CornerRegular
                } else {
                    StreetRole::Regular
                }
            }
            Occupation::Student | Occupation::BaristaChef => {
                if roll < 0.14 && input.personality.sociability >= 0.52 {
                    StreetRole::StreetBusker
                } else if roll < 0.56 {
                    StreetRole::CornerRegular
                } else if roll < 0.72 {
                    StreetRole::JoggerOrWalker
                } else {
                    StreetRole::Regular
                }
            }
            Occupation::DeliveryDriver | Occupation::Executive => {
                if input.personality.patience <= 0.42 || roll < 0.35 {
                    StreetRole::ImpatientCommuter
                } else if roll < 0.55 {
                    StreetRole::CornerRegular
                } else {
                    StreetRole::Regular
                }
            }
            _ => {
                if roll < 0.08 && input.personality.sociability >= 0.60 {
                    StreetRole::StreetBusker
                } else if roll < 0.36 && input.personality.sociability >= 0.38 {
                    StreetRole::CornerRegular
                } else if roll < 0.50 {
                    StreetRole::JoggerOrWalker
                } else if input.personality.volatility >= 0.72 && input.personality.patience <= 0.35 {
                    StreetRole::ImpatientCommuter
                } else {
                    StreetRole::Regular
                }
            }
        }
    }

    /// Advance all active street stories, unhoused resident routines, and spawn new emergent
    /// stories within `focus_radius_m` of `ctx.focus_pos`.
    ///
    /// Returns an empty `StoryStepOutput` in ~0 ns when `!self.enabled`.
    pub fn step(
        &mut self,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> StoryStepOutput {
        if !self.enabled {
            return StoryStepOutput::default();
        }

        let dt = if ctx.dt_s.is_finite() { ctx.dt_s.clamp(0.0, 0.5) } else { 0.0 };
        let time_s = if ctx.time_s.is_finite() { ctx.time_s } else { 0.0 };
        let rain = if ctx.rain_intensity.is_finite() {
            ctx.rain_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 1. Sort valid finite-position citizen indices by ID for order-independent determinism.
        self.sorted_indices.clear();
        self.sorted_indices.reserve(citizens.len());
        for (i, c) in citizens.iter().enumerate() {
            if c.pos[0].is_finite() && c.pos[1].is_finite() {
                self.sorted_indices.push(i);
            }
        }
        self.sorted_indices.sort_unstable_by_key(|&i| citizens[i].id);

        // 2. Build local 10x10 spatial grid (±80 m around focus_pos).
        self.grid.rebuild(ctx.focus_pos, citizens, &self.sorted_indices);

        // 3. Prune expired per-citizen cooldowns periodically.
        if time_s - self.last_spawn_eval_s >= SPAWN_EVAL_INTERVAL_S {
            self.citizen_cooldowns.retain(|_, &mut until| until > time_s);
        }

        let mut out = StoryStepOutput::default();

        // 4. Advance active multi-NPC stories & retire finished/out-of-range stories.
        self.step_active_stories(time_s, dt, rain, ctx, citizens, &mut out);

        // 5. Rebuild busy participant set from surviving active stories.
        self.busy_citizens.clear();
        for s in &self.stories {
            s.collect_participants(&mut self.busy_citizens);
        }

        // 6. Advance humane unhoused resident routines (independent of multi-NPC slot cap).
        self.step_unhoused_routines(time_s, dt, rain, ctx, citizens, &mut out);

        // 7. Throttled spawn evaluation for new autonomous multi-NPC street stories.
        if self.stories.len() < self.config.max_concurrent_stories
            && (time_s - self.last_spawn_eval_s >= SPAWN_EVAL_INTERVAL_S
                || self.last_spawn_eval_s.is_infinite())
        {
            self.last_spawn_eval_s = time_s;
            self.try_spawn_stories(time_s, rain, ctx, citizens, &mut out);
        }

        // 8. Finalize deterministic directive order and update live counters.
        out.directives.sort_unstable_by_key(|d| d.citizen_id);
        // Deduplicate defensively (in case a citizen transferred in the exact same tick).
        out.directives.dedup_by_key(|d| d.citizen_id);

        for ev in &out.events {
            match ev {
                StoryEvent::Witness911 { .. } => self.stats.witness_911_calls += 1,
                StoryEvent::GossipSeed { .. } => self.stats.gossip_seeds_emitted += 1,
                StoryEvent::RelationshipDelta { .. } => self.stats.relationship_deltas_emitted += 1,
                _ => {}
            }
        }
        self.stats.active_story_count = self.stories.len();
        self.stats.active_unhoused_count = self.unhoused.len();

        out
    }

    // -----------------------------------------------------------------------
    // Lookup & Deterministic RNG Helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn find_citizen<'a>(
        sorted_indices: &[usize],
        citizens: &'a [StoryCitizenInput],
        id: CitizenId,
    ) -> Option<&'a StoryCitizenInput> {
        sorted_indices
            .binary_search_by_key(&id, |&i| citizens[i].id)
            .ok()
            .map(|pos| &citizens[sorted_indices[pos]])
    }

    #[inline]
    fn alloc_story_id(&mut self) -> StoryId {
        let id = self.next_story_id;
        self.next_story_id = self.next_story_id.wrapping_add(1).max(1);
        id
    }

    #[inline]
    fn draw_citizen(&self, citizen_id: CitizenId, salt: &str) -> f64 {
        Key::new()
            .int(self.seed as u64)
            .str("-st-c-")
            .int(citizen_id as u64)
            .sep()
            .str(salt)
            .draw()
    }

    #[inline]
    fn draw_story(&self, story_id: StoryId, tag: u64, salt: &str) -> f64 {
        Key::new()
            .int(self.seed as u64)
            .str("-st-s-")
            .int(story_id as u64)
            .str("-")
            .int(tag)
            .sep()
            .str(salt)
            .draw()
    }

    #[inline]
    fn draw_pair(&self, a: CitizenId, b: CitizenId, bucket: u64, salt: &str) -> f64 {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        Key::new()
            .int(self.seed as u64)
            .str("-st-p-")
            .int(lo as u64)
            .str("-")
            .int(hi as u64)
            .str("-")
            .int(bucket)
            .sep()
            .str(salt)
            .draw()
    }

    #[inline]
    fn is_on_cooldown(&self, citizen_id: CitizenId, time_s: f64) -> bool {
        self.citizen_cooldowns.get(&citizen_id).is_some_and(|&until| until > time_s)
    }

    #[inline]
    fn count_kind(&self, kind: StoryKind) -> usize {
        self.stories.iter().filter(|s| s.kind == kind).count()
    }

    #[inline]
    fn is_story_eligible(&self, c: &StoryCitizenInput, time_s: f64, focus: P2) -> bool {
        c.outdoors
            && !c.in_vehicle
            && !c.in_crime
            && !c.is_unhoused
            && c.age_group == AgeGroup::Adult
            && !self.busy_citizens.contains(&c.id)
            && !self.is_on_cooldown(c.id, time_s)
            && dist2(c.pos, focus) <= self.config.focus_radius_m * self.config.focus_radius_m
    }

    // -----------------------------------------------------------------------
    // Unhoused Resident Humane Routine Engine
    // -----------------------------------------------------------------------

    fn step_unhoused_routines(
        &mut self,
        time_s: f64,
        dt: f64,
        rain: f32,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) {
        let teardown_r2 = STORY_TEARDOWN_RADIUS_M * STORY_TEARDOWN_RADIUS_M;
        let rain_active = rain >= self.config.rain_shelter_threshold;

        // Register any newly arrived outdoor unhoused citizens near focus.
        for k in 0..self.sorted_indices.len() {
            let idx = self.sorted_indices[k];
            let c = &citizens[idx];
            if !c.is_unhoused || !c.outdoors || c.in_vehicle || c.in_crime {
                continue;
            }
            if dist2(c.pos, ctx.focus_pos) > teardown_r2 {
                continue;
            }
            if !self.unhoused.contains_key(&c.id) {
                let story_id = self.alloc_story_id();
                let spot_pos = best_anchor_near(
                    ctx.anchors,
                    c.pos,
                    14.0,
                    &[AnchorKind::PlazaEdge, AnchorKind::Storefront, AnchorKind::SidewalkCorner],
                )
                .map(|a| a.pos)
                .unwrap_or(c.pos);
                let dwell_s = 28.0 + 26.0 * self.draw_citizen(c.id, "unhoused_dwell");
                let start_seated = self.draw_citizen(c.id, "unhoused_seated") < 0.72;
                let init_state = UnhousedState::RestingAtSpot {
                    spot_pos,
                    seated: start_seated,
                    elapsed_s: 0.0,
                    dwell_s,
                };
                self.unhoused.insert(
                    c.id,
                    UnhousedRoutine {
                        story_id,
                        home_spot: spot_pos,
                        state: init_state,
                        last_exchange_s: f64::NEG_INFINITY,
                        greeted_partners: BTreeMap::new(),
                        last_seen_s: time_s,
                    },
                );
            }
        }

        // Remove residents who left the bubble, went indoors, or entered a crime/vehicle.
        let mut remove_ids = Vec::new();
        for (&cid, _) in &self.unhoused {
            let valid = Self::find_citizen(&self.sorted_indices, citizens, cid).is_some_and(|c| {
                c.is_unhoused
                    && c.outdoors
                    && !c.in_vehicle
                    && !c.in_crime
                    && dist2(c.pos, ctx.focus_pos) <= teardown_r2
            });
            if !valid {
                remove_ids.push(cid);
            }
        }
        for cid in remove_ids {
            self.unhoused.remove(&cid);
        }

        // Step each unhoused resident deterministically.
        let ids: Vec<CitizenId> = self.unhoused.keys().copied().collect();
        let mut query = std::mem::take(&mut self.query_scratch);

        for cid in ids {
            let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, cid) else {
                continue;
            };
            let mut routine = match self.unhoused.get(&cid).cloned() {
                Some(r) => r,
                None => continue,
            };
            routine.last_seen_s = time_s;
            routine.greeted_partners.retain(|_, &mut until| until > time_s);

            // Proactive rain-shelter transition whenever rain_intensity >= threshold.
            if rain_active && !matches!(routine.state, UnhousedState::SeekingRainShelter { .. }) {
                let shelter_pos = self.pick_rain_shelter_pos(cid, c.pos, ctx.anchors);
                routine.state = UnhousedState::SeekingRainShelter {
                    shelter_pos,
                    arrived: dist(c.pos, shelter_pos) <= 0.9,
                    started_s: time_s,
                    dry_clear_s: 0.0,
                };
                self.stats.unhoused_shelter_seeks += 1;
            }

            let mut passerby_directive: Option<StoryDirective> = None;
            let mut next_state: Option<UnhousedState> = None;

            match &mut routine.state {
                UnhousedState::SeekingRainShelter {
                    shelter_pos,
                    arrived,
                    started_s,
                    dry_clear_s,
                } => {
                    let d = dist(c.pos, *shelter_pos);
                    if d <= 0.95 || (time_s - *started_s) >= 18.0 {
                        *arrived = true;
                    }
                    let face = [shelter_pos[0] + 1.5, shelter_pos[1] + 1.5];
                    let (pose, hold, spd) = if *arrived {
                        (StoryPoseHint::UnhousedSit, true, 0.0)
                    } else {
                        (StoryPoseHint::CartPush, false, 1.05)
                    };
                    out.directives.push(StoryDirective {
                        citizen_id: cid,
                        story_id: routine.story_id,
                        story_kind: StoryKind::UnhousedRoutine,
                        role: StoryRole::UnhousedRest,
                        pose_hint: pose,
                        target_pos: *shelter_pos,
                        face_pos: face,
                        speed_scale: spd,
                        hold_position: hold,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: ((time_s * 0.25) % 1.0) as f32,
                    });

                    if rain < RAIN_CLEAR_THRESHOLD {
                        *dry_clear_s += dt;
                        if *dry_clear_s >= 4.0 {
                            let spot = routine.home_spot;
                            let dwell =
                                30.0 + 20.0 * self.draw_story(routine.story_id, time_s as u64, "dry_dwell");
                            routine.state = UnhousedState::RestingAtSpot {
                                spot_pos: spot,
                                seated: true,
                                elapsed_s: 0.0,
                                dwell_s: dwell,
                            };
                        }
                    } else {
                        *dry_clear_s = 0.0;
                    }
                }

                UnhousedState::BriefPasserbyExchange {
                    partner_id,
                    partner_pos,
                    compassionate,
                    elapsed_s,
                    duration_s,
                } => {
                    *elapsed_s += dt;
                    let partner_opt = Self::find_citizen(&self.sorted_indices, citizens, *partner_id);
                    if let Some(p) = partner_opt {
                        *partner_pos = p.pos;
                    }
                    let still_close = partner_opt.is_some_and(|p| {
                        p.outdoors && !p.in_vehicle && !p.in_crime && dist(c.pos, p.pos) <= 7.5
                    });

                    out.directives.push(StoryDirective {
                        citizen_id: cid,
                        story_id: routine.story_id,
                        story_kind: StoryKind::UnhousedRoutine,
                        role: StoryRole::UnhousedRest,
                        pose_hint: StoryPoseHint::UnhousedSit,
                        target_pos: routine.home_spot,
                        face_pos: *partner_pos,
                        speed_scale: 0.0,
                        hold_position: true,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: (*elapsed_s / duration_s.max(0.1)).clamp(0.0, 1.0) as f32,
                    });

                    if still_close && !self.busy_citizens.contains(partner_id) {
                        passerby_directive = Some(StoryDirective {
                            citizen_id: *partner_id,
                            story_id: routine.story_id,
                            story_kind: StoryKind::UnhousedRoutine,
                            role: StoryRole::Passerby,
                            pose_hint: StoryPoseHint::None,
                            target_pos: *partner_pos,
                            face_pos: c.pos,
                            speed_scale: if *compassionate { 0.0 } else { 1.08 },
                            hold_position: *compassionate,
                            smoke_phase: 0.0,
                            escalation_level: 0,
                            action_phase: (*elapsed_s / duration_s.max(0.1)).clamp(0.0, 1.0) as f32,
                        });
                    }

                    if *elapsed_s >= *duration_s || !still_close {
                        let dwell = 26.0 + 22.0 * self.draw_story(routine.story_id, time_s as u64, "post_exch");
                        routine.state = UnhousedState::RestingAtSpot {
                            spot_pos: routine.home_spot,
                            seated: true,
                            elapsed_s: 0.0,
                            dwell_s: dwell,
                        };
                    }
                }

                UnhousedState::RestingAtSpot { spot_pos, seated, elapsed_s, dwell_s } => {
                    *elapsed_s += dt;
                    let at_spot = dist(c.pos, *spot_pos) <= 1.0;
                    let pose = if at_spot && *seated {
                        StoryPoseHint::UnhousedSit
                    } else if !at_spot {
                        StoryPoseHint::CartPush
                    } else {
                        StoryPoseHint::None
                    };
                    let face = [spot_pos[0] + c.yaw.sin() * 2.0, spot_pos[1] + c.yaw.cos() * 2.0];
                    out.directives.push(StoryDirective {
                        citizen_id: cid,
                        story_id: routine.story_id,
                        story_kind: StoryKind::UnhousedRoutine,
                        role: StoryRole::UnhousedRest,
                        pose_hint: pose,
                        target_pos: *spot_pos,
                        face_pos: face,
                        speed_scale: if at_spot { 0.0 } else { 0.65 },
                        hold_position: at_spot,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: ((*elapsed_s * 0.2) % 1.0) as f32,
                    });

                    // Occasional brief respectful exchange with nearby outdoor passerby.
                    let mut started_exchange = false;
                    if at_spot && time_s - routine.last_exchange_s >= 22.0 {
                        self.grid.query_radius(c.pos, 4.2, citizens, &mut query);
                        for &p_idx in &query {
                            let p = &citizens[p_idx];
                            if p.id == cid
                                || p.is_unhoused
                                || !p.outdoors
                                || p.in_vehicle
                                || p.in_crime
                                || self.busy_citizens.contains(&p.id)
                                || routine.greeted_partners.contains_key(&p.id)
                            {
                                continue;
                            }
                            let roll = self.draw_pair(cid, p.id, (time_s / 15.0) as u64, "unhoused_pass");
                            if roll < 0.65 {
                                let compassionate =
                                    p.personality.sociability >= 0.45 && p.personality.patience >= 0.38;
                                let dur = if compassionate { 4.2 } else { 1.6 };
                                routine.last_exchange_s = time_s;
                                routine.greeted_partners.insert(p.id, time_s + 90.0);
                                next_state = Some(UnhousedState::BriefPasserbyExchange {
                                    partner_id: p.id,
                                    partner_pos: p.pos,
                                    compassionate,
                                    elapsed_s: 0.0,
                                    duration_s: dur,
                                });
                                out.events.push(StoryEvent::DialogueCue {
                                    speaker_id: if compassionate { p.id } else { cid },
                                    listener_id: Some(if compassionate { cid } else { p.id }),
                                    topic_hint: StoryTopicHint::UnhousedExchange,
                                    emotion_tag: if compassionate {
                                        "sympathetic_calm"
                                    } else {
                                        "polite_hurried"
                                    },
                                    text_context: if compassionate {
                                        "unhoused_compassionate_check_in".to_string()
                                    } else {
                                        "unhoused_hurried_polite_nod".to_string()
                                    },
                                });
                                out.events.push(StoryEvent::RelationshipDelta {
                                    a: cid,
                                    b: p.id,
                                    affinity_delta: if compassionate { 0.07 } else { 0.01 },
                                    familiarity_delta: if compassionate { 0.09 } else { 0.02 },
                                    grievance_delta: 0.0,
                                });
                                started_exchange = true;
                                break;
                            }
                        }
                    }

                    if !started_exchange && *elapsed_s >= *dwell_s {
                        let spot = *spot_pos;
                        let tend_s =
                            12.0 + 10.0 * self.draw_story(routine.story_id, time_s as u64, "tend_s");
                        next_state = Some(UnhousedState::TendingBelongings {
                            spot_pos: spot,
                            elapsed_s: 0.0,
                            dwell_s: tend_s,
                        });
                    }
                }

                UnhousedState::TendingBelongings { spot_pos, elapsed_s, dwell_s } => {
                    *elapsed_s += dt;
                    out.directives.push(StoryDirective {
                        citizen_id: cid,
                        story_id: routine.story_id,
                        story_kind: StoryKind::UnhousedRoutine,
                        role: StoryRole::UnhousedRest,
                        pose_hint: StoryPoseHint::CartPush,
                        target_pos: *spot_pos,
                        face_pos: [spot_pos[0] + 1.0, spot_pos[1]],
                        speed_scale: 0.0,
                        hold_position: true,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: (*elapsed_s / dwell_s.max(0.1)).clamp(0.0, 1.0) as f32,
                    });
                    if *elapsed_s >= *dwell_s {
                        let angle = self.draw_story(routine.story_id, time_s as u64, "reloc_ang")
                            * std::f64::consts::TAU;
                        let step_dist = 8.0 + 7.0 * self.draw_story(routine.story_id, time_s as u64, "reloc_d");
                        let candidate = [c.pos[0] + angle.cos() * step_dist, c.pos[1] + angle.sin() * step_dist];
                        let target_pos = best_anchor_near(
                            ctx.anchors,
                            candidate,
                            18.0,
                            &[AnchorKind::PlazaEdge, AnchorKind::Storefront, AnchorKind::SidewalkCorner],
                        )
                        .map(|a| a.pos)
                        .unwrap_or(candidate);
                        routine.state = UnhousedState::RelocatingWithCart {
                            target_pos,
                            started_s: time_s,
                            max_duration_s: 24.0,
                        };
                    }
                }

                UnhousedState::RelocatingWithCart { target_pos, started_s, max_duration_s } => {
                    let target = *target_pos;
                    let arrived = dist(c.pos, target) <= 1.1 || (time_s - *started_s) >= *max_duration_s;
                    out.directives.push(StoryDirective {
                        citizen_id: cid,
                        story_id: routine.story_id,
                        story_kind: StoryKind::UnhousedRoutine,
                        role: StoryRole::UnhousedRest,
                        pose_hint: StoryPoseHint::CartPush,
                        target_pos: target,
                        face_pos: target,
                        speed_scale: 0.62,
                        hold_position: false,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: ((time_s * 0.6) % 1.0) as f32,
                    });
                    if arrived {
                        routine.home_spot = target;
                        let dwell =
                            32.0 + 24.0 * self.draw_story(routine.story_id, time_s as u64, "rest_dwell");
                        routine.state = UnhousedState::RestingAtSpot {
                            spot_pos: target,
                            seated: true,
                            elapsed_s: 0.0,
                            dwell_s: dwell,
                        };
                    }
                }
            }

            if let Some(ns) = next_state {
                routine.state = ns;
            }
            if let Some(pd) = passerby_directive {
                self.busy_citizens.insert(pd.citizen_id);
                out.directives.push(pd);
            }
            self.unhoused.insert(cid, routine);
        }

        self.query_scratch = query;
    }

    fn pick_rain_shelter_pos(&self, cid: CitizenId, pos: P2, anchors: &[StoryAnchor]) -> P2 {
        // Prefer real awnings and underpasses first, then storefront overhangs, then deterministic nearby cover.
        if let Some(a) = best_anchor_near(
            anchors,
            pos,
            32.0,
            &[AnchorKind::Awning, AnchorKind::Underpass],
        ) {
            return a.pos;
        }
        if let Some(a) = best_anchor_near(anchors, pos, 24.0, &[AnchorKind::Storefront]) {
            return a.pos;
        }
        let ang = self.draw_citizen(cid, "fallback_awning") * std::f64::consts::TAU;
        let d = 4.2 + 2.4 * self.draw_citizen(cid, "fallback_awning_d");
        [pos[0] + ang.cos() * d, pos[1] + ang.sin() * d]
    }

    // -----------------------------------------------------------------------
    // Active Multi-NPC Story Stepping
    // -----------------------------------------------------------------------

    fn step_active_stories(
        &mut self,
        time_s: f64,
        dt: f64,
        rain: f32,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) {
        let mut stories = std::mem::take(&mut self.stories);
        let teardown_r2 = STORY_TEARDOWN_RADIUS_M * STORY_TEARDOWN_RADIUS_M;

        // Pre-pass: active violence (Level 2+ shove/brawl/armed standoff or active snatch/chase)
        // immediately breaks up nearby peaceful stories (<= 16 m) so bystanders can react!
        let mut violent_sites: Vec<P2> = Vec::new();
        for story in &stories {
            match &story.body {
                ActiveStoryBody::NpcFrictionAndBrawl(b)
                    if b.escalation_level >= 2
                        && !matches!(b.stage, BrawlStage::DeescalateWalkOff | BrawlStage::Aftermath) =>
                {
                    violent_sites.push(b.anchor_pos);
                }
                ActiveStoryBody::PettyTheftChase(t)
                    if !matches!(t.stage, TheftStage::EscapeAndAftermath) =>
                {
                    violent_sites.push(t.origin_pos);
                }
                _ => {}
            }
        }
        if !violent_sites.is_empty() {
            let mut kept = Vec::with_capacity(stories.len());
            for story in stories.drain(..) {
                let is_peaceful = matches!(
                    story.kind,
                    StoryKind::CornerHangout
                        | StoryKind::StreetBuskerCluster
                        | StoryKind::JoggerOrDogMeetup
                );
                let disrupted = is_peaceful
                    && violent_sites
                        .iter()
                        .any(|&vp| dist2(story.anchor_pos(), vp) <= 16.0 * 16.0);
                if disrupted {
                    let mut released = BTreeSet::new();
                    story.collect_participants(&mut released);
                    for cid in released {
                        self.busy_citizens.remove(&cid);
                    }
                    self.stats.stories_completed += 1;
                } else {
                    kept.push(story);
                }
            }
            stories = kept;
        }

        let mut survivors = Vec::with_capacity(stories.len());

        for mut story in stories.drain(..) {
            let timed_out = (time_s - story.started_s) >= story.max_duration_s;
            let too_far = dist2(story.anchor_pos(), ctx.focus_pos) > teardown_r2;
            let keep = if timed_out || too_far {
                false
            } else {
                match &mut story.body {
                    ActiveStoryBody::CornerHangout(s) => self.step_corner_hangout(
                        story.id,
                        story.started_s,
                        &mut story.max_duration_s,
                        s,
                        time_s,
                        dt,
                        rain,
                        citizens,
                        out,
                    ),
                    ActiveStoryBody::NpcFrictionAndBrawl(s) => self.step_friction_brawl(
                        story.id,
                        s,
                        time_s,
                        dt,
                        citizens,
                        out,
                    ),
                    ActiveStoryBody::RoadRageSpat(s) => {
                        self.step_road_rage(story.id, s, time_s, dt, citizens, out)
                    }
                    ActiveStoryBody::PettyTheftChase(s) => {
                        self.step_petty_theft(story.id, s, time_s, dt, citizens, out)
                    }
                    ActiveStoryBody::StreetBuskerCluster(s) => self.step_busker_cluster(
                        story.id,
                        s,
                        time_s,
                        dt,
                        rain,
                        citizens,
                        out,
                    ),
                    ActiveStoryBody::JoggerOrDogMeetup(s) => self.step_jogger_meetup(
                        story.id,
                        s,
                        time_s,
                        dt,
                        rain,
                        citizens,
                        out,
                    ),
                }
            };

            if keep {
                survivors.push(story);
            } else {
                self.retire_story(&story, time_s);
            }
        }

        self.stories = survivors;
    }

    fn retire_story(&mut self, story: &ActiveStory, time_s: f64) {
        self.stats.stories_completed += 1;
        let mut ids = BTreeSet::new();
        story.collect_participants(&mut ids);
        let cd = time_s + self.config.citizen_cooldown_s;
        for id in ids {
            self.citizen_cooldowns.insert(id, cd);
        }
        match story.kind {
            StoryKind::NpcFrictionAndBrawl => self.last_brawl_end_s = time_s,
            StoryKind::PettyTheftChase => self.last_theft_end_s = time_s,
            _ => {}
        }
    }

    // ---- CornerHangout ----

    #[allow(clippy::too_many_arguments)]
    fn step_corner_hangout(
        &mut self,
        story_id: StoryId,
        started_s: f64,
        max_duration_s: &mut f64,
        s: &mut CornerHangoutState,
        time_s: f64,
        dt: f64,
        rain: f32,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        // Drop any member who left outdoors, entered vehicle/crime, or wandered far away.
        s.members.retain(|m| {
            Self::find_citizen(&self.sorted_indices, citizens, m.citizen_id).is_some_and(|c| {
                c.outdoors && !c.in_vehicle && !c.in_crime && dist(c.pos, s.anchor_pos) <= 22.0
            })
        });
        if s.members.len() < 2 {
            return false;
        }
        if s.speaker_idx >= s.members.len() {
            s.speaker_idx = 0;
        }

        // Heavy rain gently shortens open-air hangouts when nobody has an umbrella.
        if rain >= 0.45 && !s.rain_shortened {
            let any_umbrella = s.members.iter().any(|m| {
                Self::find_citizen(&self.sorted_indices, citizens, m.citizen_id)
                    .is_some_and(|c| c.has_umbrella)
            });
            if !any_umbrella {
                s.rain_shortened = true;
                *max_duration_s = (*max_duration_s).min((time_s - started_s) + 8.0);
            }
        }

        // Multi-turn jokes / laughs / smoke-break conversation + organic friendship building.
        s.turn_timer_s += dt;
        if s.turn_timer_s >= s.next_turn_s {
            s.turn_timer_s = 0.0;
            s.turn_index += 1;
            s.speaker_idx = (s.speaker_idx + 1) % s.members.len();
            s.next_turn_s =
                3.6 + 2.4 * self.draw_story(story_id, s.turn_index as u64, "hangout_turn_dt");

            let speaker = &s.members[s.speaker_idx];
            let listener = &s.members[(s.speaker_idx + 1) % s.members.len()];
            let is_laugh_turn = s.turn_index % 3 == 0;
            let (topic_hint, emotion_tag, ctx_label) = if speaker.is_smoker && !is_laugh_turn {
                (StoryTopicHint::SmokeBreak, "smoke_chill", "corner_hangout_smoke_break")
            } else if is_laugh_turn {
                (StoryTopicHint::CornerHangout, "relaxed_corner_laugh", "corner_hangout_joke_laugh")
            } else {
                (StoryTopicHint::CornerHangout, "friendly_warm", "corner_hangout_banter")
            };

            out.events.push(StoryEvent::DialogueCue {
                speaker_id: speaker.citizen_id,
                listener_id: Some(listener.citizen_id),
                topic_hint,
                emotion_tag,
                text_context: format!("{ctx_label}_turn_{}", s.turn_index),
            });

            // Grow familiarity and affinity across the group so acquaintances become real friends!
            for i in 0..s.members.len() {
                for j in (i + 1)..s.members.len() {
                    out.events.push(StoryEvent::RelationshipDelta {
                        a: s.members[i].citizen_id,
                        b: s.members[j].citizen_id,
                        affinity_delta: if is_laugh_turn { 0.04 } else { 0.025 },
                        familiarity_delta: 0.045,
                        grievance_delta: 0.0,
                    });
                }
            }
        }

        // Greet passing acquaintances / friendly strangers so they gradually build affinity!
        let mut query = std::mem::take(&mut self.query_scratch);
        self.grid.query_radius(s.anchor_pos, 5.8, citizens, &mut query);
        let member_ids: Vec<CitizenId> = s.members.iter().map(|m| m.citizen_id).collect();
        for &p_idx in &query {
            let p = &citizens[p_idx];
            if !p.outdoors
                || p.in_vehicle
                || p.in_crime
                || p.is_unhoused
                || p.age_group != AgeGroup::Adult
                || member_ids.contains(&p.id)
                || s.greeted_passersby.contains(&p.id)
                || self.busy_citizens.contains(&p.id)
            {
                continue;
            }
            // Skip if passerby is a rival of anyone in the hangout.
            let is_rival = member_ids
                .iter()
                .any(|&mid| p.rival_ids.contains(&mid));
            if is_rival {
                continue;
            }
            let is_friend = member_ids.iter().any(|&mid| p.friend_ids.contains(&mid));
            let greeter_id = s.members[s.speaker_idx].citizen_id;
            let greet_roll = self.draw_pair(greeter_id, p.id, s.turn_index as u64, "corner_greet");
            if is_friend || p.personality.sociability >= 0.35 || greet_roll < 0.55 {
                s.greeted_passersby.insert(p.id);
                out.events.push(StoryEvent::DialogueCue {
                    speaker_id: greeter_id,
                    listener_id: Some(p.id),
                    topic_hint: StoryTopicHint::CornerHangout,
                    emotion_tag: "friendly_warm",
                    text_context: if is_friend {
                        "corner_greet_known_friend".to_string()
                    } else {
                        "corner_greet_passing_acquaintance".to_string()
                    },
                });
                out.events.push(StoryEvent::RelationshipDelta {
                    a: greeter_id,
                    b: p.id,
                    affinity_delta: if is_friend { 0.05 } else { 0.045 },
                    familiarity_delta: 0.08,
                    grievance_delta: 0.0,
                });

                // Optional dynamic join if hangout has room (< 4) and passerby is sociable/known!
                if s.members.len() < 4
                    && !self.is_on_cooldown(p.id, time_s)
                    && (is_friend || (p.personality.sociability >= 0.65 && greet_roll < 0.35))
                {
                    let slot_idx = s.members.len();
                    let slot_pos = hangout_slot_pos(s.anchor_pos, s.anchor_normal, slot_idx);
                    s.members.push(HangoutMember {
                        citizen_id: p.id,
                        slot_pos,
                        is_wall_leaner: false,
                        is_smoker: self.draw_citizen(p.id, "smoker_pref") < 0.38,
                        smoke_period_s: 7.5 + 2.0 * self.draw_citizen(p.id, "smoke_per"),
                        smoke_offset_s: 6.0 * self.draw_citizen(p.id, "smoke_off"),
                        coffee_period_s: 11.0 + 4.0 * self.draw_citizen(p.id, "coffee_per"),
                        coffee_offset_s: 8.0 * self.draw_citizen(p.id, "coffee_off"),
                    });
                    self.busy_citizens.insert(p.id);
                }
            }
        }
        self.query_scratch = query;

        // Compute group center for natural eye contact.
        let mut center = [0.0, 0.0];
        for m in &s.members {
            center[0] += m.slot_pos[0];
            center[1] += m.slot_pos[1];
        }
        let inv = 1.0 / (s.members.len() as f64);
        center[0] *= inv;
        center[1] *= inv;
        let speaker_pos = s.members[s.speaker_idx].slot_pos;

        // Emit per-member directives with smooth smoking inhale/exhale phase and wall-lean/coffee poses.
        for (idx, m) in s.members.iter().enumerate() {
            let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, m.citizen_id) else {
                continue;
            };
            let at_slot = dist(c.pos, m.slot_pos) <= 0.55;
            let is_speaker = idx == s.speaker_idx;
            let face_pos = if is_speaker { center } else { speaker_pos };

            let (role, pose_hint, smoke_phase, action_phase) = if !at_slot {
                (
                    if m.is_smoker { StoryRole::Smoker } else if m.is_wall_leaner { StoryRole::WallLeaner } else { StoryRole::Listener },
                    StoryPoseHint::None,
                    0.0,
                    0.0,
                )
            } else if m.is_smoker {
                let sp = (((time_s + m.smoke_offset_s) / m.smoke_period_s) % 1.0) as f32;
                let sp = if sp < 0.0 { sp + 1.0 } else { sp };
                let role = if is_speaker { StoryRole::Speaker } else { StoryRole::Smoker };
                (role, StoryPoseHint::SmokePuff, sp, sp)
            } else {
                let coffee_t = (time_s + m.coffee_offset_s) % m.coffee_period_s;
                let sipping = coffee_t < 2.6;
                let role = if is_speaker {
                    StoryRole::Speaker
                } else if m.is_wall_leaner {
                    StoryRole::WallLeaner
                } else {
                    StoryRole::Listener
                };
                let pose = if sipping {
                    StoryPoseHint::CoffeeSip
                } else if m.is_wall_leaner {
                    StoryPoseHint::WallLean
                } else {
                    StoryPoseHint::None
                };
                let phase = if sipping {
                    (coffee_t / 2.6) as f32
                } else {
                    ((time_s * 0.25) % 1.0) as f32
                };
                (role, pose, 0.0, phase)
            };

            out.directives.push(StoryDirective {
                citizen_id: m.citizen_id,
                story_id,
                story_kind: StoryKind::CornerHangout,
                role,
                pose_hint,
                target_pos: m.slot_pos,
                face_pos,
                speed_scale: if at_slot { 0.0 } else { 0.82 },
                hold_position: at_slot,
                smoke_phase,
                escalation_level: 0,
                action_phase,
            });
        }

        true
    }

    // ---- NpcFrictionAndBrawl (Escalation Ladder Levels 0..=4) ----

    fn step_friction_brawl(
        &mut self,
        story_id: StoryId,
        s: &mut NpcFrictionBrawlState,
        time_s: f64,
        dt: f64,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        let Some(agg) = Self::find_citizen(&self.sorted_indices, citizens, s.aggressor_id) else {
            return false;
        };
        let Some(def) = Self::find_citizen(&self.sorted_indices, citizens, s.defender_id) else {
            return false;
        };
        if !agg.outdoors || agg.in_vehicle || agg.in_crime || !def.outdoors || def.in_vehicle || def.in_crime {
            return false;
        }

        let axis = safe_unit([def.pos[0] - agg.pos[0], def.pos[1] - agg.pos[1]], [1.0, 0.0]);
        s.stage_elapsed_s += dt;

        // Recruit heterogeneous nearby witnesses once incident reaches shouting/shove (Level 1+).
        if s.escalation_level >= 1 && s.witnesses.len() < 6 {
            self.recruit_brawl_witnesses(story_id, s, time_s, citizens);
        }

        match s.stage {
            BrawlStage::Glare => {
                // Level 0: shoulder brush / dirty look.
                if s.turns_spoken == 0 {
                    s.turns_spoken = 1;
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.aggressor_id,
                        listener_id: Some(s.defender_id),
                        topic_hint: StoryTopicHint::NpcBrawl,
                        emotion_tag: "shove_furious",
                        text_context: "friction_level_0_shoulder_brush_glare".to_string(),
                    });
                    out.events.push(StoryEvent::RelationshipDelta {
                        a: s.aggressor_id,
                        b: s.defender_id,
                        affinity_delta: -0.08,
                        familiarity_delta: 0.05,
                        grievance_delta: 0.20,
                    });
                }
                let p_agg = [s.anchor_pos[0] - axis[0] * 0.72, s.anchor_pos[1] - axis[1] * 0.72];
                let p_def = [s.anchor_pos[0] + axis[0] * 0.72, s.anchor_pos[1] + axis[1] * 0.72];
                let ph = (s.stage_elapsed_s / s.stage_duration_s.max(0.1)).clamp(0.0, 1.0) as f32;
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, StoryPoseHint::None, p_agg, p_def, 0.0, true, 0, ph));
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, StoryPoseHint::None, p_def, p_agg, 0.0, true, 0, ph));

                if s.stage_elapsed_s >= s.stage_duration_s {
                    let rivals = agg.rival_ids.contains(&def.id) || def.rival_ids.contains(&agg.id);
                    let heat = 0.5 * (agg.personality.volatility + def.personality.volatility)
                        + 0.35 * (1.0 - 0.5 * (agg.personality.patience + def.personality.patience));
                    let roll = self.draw_story(story_id, 1, "esc_l1");
                    if rivals || heat >= 0.62 || roll < (heat as f64) {
                        s.stage = BrawlStage::VerbalExchange;
                        s.escalation_level = 1;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 4.8;
                        s.turns_spoken = 0;
                    } else {
                        s.stage = BrawlStage::DeescalateWalkOff;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 3.0;
                    }
                }
            }

            BrawlStage::VerbalExchange => {
                // Level 1: heated shouting match.
                let expected_turns = ((s.stage_elapsed_s / 1.6).floor() as u8).saturating_add(1).min(3);
                if expected_turns > s.turns_spoken {
                    s.turns_spoken = expected_turns;
                    let (spk, lst) = if s.turns_spoken % 2 == 1 {
                        (s.aggressor_id, s.defender_id)
                    } else {
                        (s.defender_id, s.aggressor_id)
                    };
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: spk,
                        listener_id: Some(lst),
                        topic_hint: StoryTopicHint::NpcBrawl,
                        emotion_tag: "shove_furious",
                        text_context: format!("friction_level_1_verbal_turn_{}", s.turns_spoken),
                    });
                    if s.turns_spoken == 1 {
                        out.events.push(StoryEvent::Commotion {
                            pos: s.anchor_pos,
                            severity: 0.45,
                            source_id: s.aggressor_id,
                        });
                        out.events.push(StoryEvent::RelationshipDelta {
                            a: s.aggressor_id,
                            b: s.defender_id,
                            affinity_delta: -0.14,
                            familiarity_delta: 0.06,
                            grievance_delta: 0.28,
                        });
                    }
                }
                let p_agg = [s.anchor_pos[0] - axis[0] * 0.60, s.anchor_pos[1] - axis[1] * 0.60];
                let p_def = [s.anchor_pos[0] + axis[0] * 0.60, s.anchor_pos[1] + axis[1] * 0.60];
                let ph = ((s.stage_elapsed_s * 0.65) % 1.0) as f32;
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, StoryPoseHint::BrawlGuard, p_agg, p_def, 0.0, true, 1, ph));
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, StoryPoseHint::BrawlGuard, p_def, p_agg, 0.0, true, 1, ph));

                if s.stage_elapsed_s >= s.stage_duration_s {
                    let rivals = agg.rival_ids.contains(&def.id) || def.rival_ids.contains(&agg.id);
                    let heat = 0.55 * (agg.personality.volatility + def.personality.volatility)
                        - 0.25 * (agg.personality.patience + def.personality.patience)
                        - 0.12 * (s.interventions as f32);
                    let roll = self.draw_story(story_id, 2, "esc_l2");
                    if rivals || heat >= 0.45 || roll < (heat.clamp(0.1, 0.95) as f64) {
                        s.stage = BrawlStage::Shove;
                        s.escalation_level = 2;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 2.2;
                        s.turns_spoken = 0;
                    } else {
                        s.stage = BrawlStage::DeescalateWalkOff;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 3.2;
                    }
                }
            }

            BrawlStage::Shove => {
                // Level 2: physical chest shove + stumble recovery.
                if s.turns_spoken == 0 {
                    s.turns_spoken = 1;
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.aggressor_id,
                        listener_id: Some(s.defender_id),
                        topic_hint: StoryTopicHint::ShoveEscalation,
                        emotion_tag: "shove_furious",
                        text_context: "friction_level_2_chest_shove".to_string(),
                    });
                    out.events.push(StoryEvent::Commotion {
                        pos: s.anchor_pos,
                        severity: 0.72,
                        source_id: s.aggressor_id,
                    });
                    out.events.push(StoryEvent::RelationshipDelta {
                        a: s.aggressor_id,
                        b: s.defender_id,
                        affinity_delta: -0.22,
                        familiarity_delta: 0.06,
                        grievance_delta: 0.35,
                    });
                }
                let impact_phase = s.stage_elapsed_s < 0.75;
                let (agg_pose, def_pose, phase) = if impact_phase {
                    (StoryPoseHint::BrawlStrike, StoryPoseHint::ShoveRecoil, (s.stage_elapsed_s / 0.75) as f32)
                } else {
                    (StoryPoseHint::BrawlGuard, StoryPoseHint::StumbleBack, ((s.stage_elapsed_s - 0.75) / 1.45).clamp(0.0, 1.0) as f32)
                };
                let p_agg = [s.anchor_pos[0] - axis[0] * 0.45, s.anchor_pos[1] - axis[1] * 0.45];
                let p_def = [s.anchor_pos[0] + axis[0] * 1.15, s.anchor_pos[1] + axis[1] * 1.15];
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, agg_pose, p_agg, p_def, 0.4, impact_phase, 2, phase));
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, def_pose, p_def, p_agg, 0.75, !impact_phase, 2, phase));

                if s.stage_elapsed_s >= s.stage_duration_s {
                    let rivals = agg.rival_ids.contains(&def.id) || def.rival_ids.contains(&agg.id);
                    let extreme_rivals = rivals
                        && agg.personality.volatility >= 0.80
                        && def.personality.volatility >= 0.70;
                    let arm_roll = self.draw_story(story_id, 3, "esc_armed");
                    let fight_roll = self.draw_story(story_id, 4, "esc_fight");
                    let fight_prob = if rivals {
                        0.85
                    } else {
                        ((agg.personality.volatility + def.personality.volatility) * 0.48
                            - 0.15 * (s.interventions as f32))
                            .clamp(0.15, 0.90) as f64
                    };

                    if (extreme_rivals || self.config.armed_standoff_chance >= 0.99)
                        && arm_roll < self.config.armed_standoff_chance
                    {
                        s.stage = BrawlStage::ArmedStandoff;
                        s.escalation_level = 3;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 4.2;
                        s.turns_spoken = 0;
                        self.stats.armed_standoffs_spawned += 1;
                    } else if fight_roll < fight_prob {
                        s.stage = BrawlStage::FistfightBrawl;
                        s.escalation_level = 3;
                        s.stage_elapsed_s = 0.0;
                        s.brawl_rounds_total =
                            3 + ((self.draw_story(story_id, 5, "rounds") * 3.0) as u8).min(2);
                        s.brawl_round = 0;
                        s.aggressor_on_offense = true;
                        s.stage_duration_s = (s.brawl_rounds_total as f64) * 1.50;
                        s.turns_spoken = 0;
                    } else {
                        s.stage = BrawlStage::DeescalateWalkOff;
                        s.escalation_level = 3;
                        s.stage_elapsed_s = 0.0;
                        s.stage_duration_s = 3.5;
                    }
                }
            }

            BrawlStage::FistfightBrawl => {
                // Level 3b: alternating guard -> windup -> strike / stumble rounds.
                let round_len = 1.50;
                let cur_round = (s.stage_elapsed_s / round_len).floor() as u8;
                let in_round = s.stage_elapsed_s - (cur_round as f64) * round_len;
                if cur_round != s.brawl_round {
                    s.brawl_round = cur_round;
                    s.aggressor_on_offense = cur_round % 2 == 0;
                }

                if s.turns_spoken <= cur_round {
                    s.turns_spoken = cur_round + 1;
                    let (spk, lst) = if s.aggressor_on_offense {
                        (s.aggressor_id, s.defender_id)
                    } else {
                        (s.defender_id, s.aggressor_id)
                    };
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: spk,
                        listener_id: Some(lst),
                        topic_hint: StoryTopicHint::NpcBrawl,
                        emotion_tag: "brawl_aggressive",
                        text_context: format!("friction_level_3_fistfight_round_{}", cur_round + 1),
                    });
                    out.events.push(StoryEvent::Commotion {
                        pos: s.anchor_pos,
                        severity: 0.85,
                        source_id: spk,
                    });
                }

                let (atk_pose, rec_pose, ph) = if in_round < 0.55 {
                    (StoryPoseHint::BrawlGuard, StoryPoseHint::BrawlGuard, (in_round / 0.55) as f32)
                } else if in_round < 0.95 {
                    (StoryPoseHint::BrawlWindup, StoryPoseHint::BrawlGuard, ((in_round - 0.55) / 0.40) as f32)
                } else if in_round < 1.25 {
                    (StoryPoseHint::BrawlStrike, StoryPoseHint::ShoveRecoil, ((in_round - 0.95) / 0.30) as f32)
                } else {
                    (StoryPoseHint::BrawlGuard, StoryPoseHint::StumbleBack, ((in_round - 1.25) / 0.25).clamp(0.0, 1.0) as f32)
                };

                let (agg_pose, def_pose) = if s.aggressor_on_offense {
                    (atk_pose, rec_pose)
                } else {
                    (rec_pose, atk_pose)
                };
                let p_agg = [s.anchor_pos[0] - axis[0] * 0.62, s.anchor_pos[1] - axis[1] * 0.62];
                let p_def = [s.anchor_pos[0] + axis[0] * 0.62, s.anchor_pos[1] + axis[1] * 0.62];
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, agg_pose, p_agg, p_def, 0.35, true, 3, ph));
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, def_pose, p_def, p_agg, 0.35, true, 3, ph));

                if s.stage_elapsed_s >= s.stage_duration_s {
                    s.stage = BrawlStage::Aftermath;
                    s.escalation_level = 4;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 4.5;
                }
            }

            BrawlStage::ArmedStandoff => {
                // Level 3c: rare weapon brandish -> high-commotion (1.0) panic scatter!
                if s.turns_spoken == 0 {
                    s.turns_spoken = 1;
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.aggressor_id,
                        listener_id: Some(s.defender_id),
                        topic_hint: StoryTopicHint::NpcBrawl,
                        emotion_tag: "armed_panic",
                        text_context: "friction_level_3_armed_standoff_brandish".to_string(),
                    });
                    out.events.push(StoryEvent::Commotion {
                        pos: s.anchor_pos,
                        severity: 0.95,
                        source_id: s.aggressor_id,
                    });
                    // Convert filming/intervening bystanders into panic scatter!
                    for w in &mut s.witnesses {
                        if matches!(w.role, StoryRole::BystanderFilm | StoryRole::BystanderIntervene) {
                            w.role = StoryRole::BystanderScatter;
                        }
                    }
                }
                if !s.shots_fired_emitted && s.stage_elapsed_s >= 1.5 {
                    s.shots_fired_emitted = true;
                    out.events.push(StoryEvent::Commotion {
                        pos: s.anchor_pos,
                        severity: 1.0,
                        source_id: s.aggressor_id,
                    });
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.defender_id,
                        listener_id: None,
                        topic_hint: StoryTopicHint::NpcBrawl,
                        emotion_tag: "armed_panic",
                        text_context: "friction_level_3_armed_standoff_shots_fired".to_string(),
                    });
                    if !s.gossip_emitted {
                        s.gossip_emitted = true;
                        out.events.push(StoryEvent::GossipSeed {
                            pos: s.anchor_pos,
                            summary_tag: "armed_standoff_shots",
                            source_id: s.aggressor_id,
                        });
                    }
                }
                let p_agg = [s.anchor_pos[0] - axis[0] * 0.9, s.anchor_pos[1] - axis[1] * 0.9];
                let flee_def = [s.anchor_pos[0] + axis[0] * 22.0, s.anchor_pos[1] + axis[1] * 22.0];
                let ph = (s.stage_elapsed_s / s.stage_duration_s.max(0.1)).clamp(0.0, 1.0) as f32;
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, StoryPoseHint::BrandishThreat, p_agg, def.pos, 0.0, true, 3, ph));
                let (def_pose, def_spd, def_hold) = if s.shots_fired_emitted {
                    (StoryPoseHint::None, 1.90, false)
                } else {
                    (StoryPoseHint::PanicCower, 0.0, true)
                };
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, def_pose, flee_def, agg.pos, def_spd, def_hold, 3, ph));

                if s.stage_elapsed_s >= s.stage_duration_s {
                    s.stage = BrawlStage::Aftermath;
                    s.escalation_level = 4;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 4.5;
                }
            }

            BrawlStage::DeescalateWalkOff | BrawlStage::Aftermath => {
                if !s.gossip_emitted && s.escalation_level >= 3 {
                    s.gossip_emitted = true;
                    out.events.push(StoryEvent::GossipSeed {
                        pos: s.anchor_pos,
                        summary_tag: if s.shots_fired_emitted {
                            "armed_standoff_shots"
                        } else {
                            "npc_street_brawl"
                        },
                        source_id: s.aggressor_id,
                    });
                }
                let leave_a = [s.anchor_pos[0] - axis[0] * 14.0, s.anchor_pos[1] - axis[1] * 14.0];
                let leave_b = [s.anchor_pos[0] + axis[0] * 14.0, s.anchor_pos[1] + axis[1] * 14.0];
                let lvl = s.escalation_level;
                out.directives.push(brawl_dir(s.aggressor_id, story_id, StoryRole::Aggressor, StoryPoseHint::None, leave_a, leave_a, 1.25, false, lvl, 1.0));
                out.directives.push(brawl_dir(s.defender_id, story_id, StoryRole::Defender, StoryPoseHint::None, leave_b, leave_b, 1.25, false, lvl, 1.0));
                if s.stage_elapsed_s >= s.stage_duration_s {
                    return false;
                }
            }
        }

        // Step Level 4 heterogeneous witnesses (scatter, film, intervene, dial 911).
        let is_armed = s.stage == BrawlStage::ArmedStandoff || s.shots_fired_emitted;
        let incident_pos = s.anchor_pos;
        let aggressor_id = s.aggressor_id;
        let active_esc = s.escalation_level;

        s.witnesses.retain(|w| {
            Self::find_citizen(&self.sorted_indices, citizens, w.citizen_id)
                .is_some_and(|c| c.outdoors && !c.in_vehicle && !c.in_crime)
        });

        for w in &mut s.witnesses {
            let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, w.citizen_id) else {
                continue;
            };
            w.elapsed_s += dt;
            let witness_lvl = active_esc.max(4);
            match w.role {
                StoryRole::BystanderScatter => {
                    let away = safe_unit([c.pos[0] - incident_pos[0], c.pos[1] - incident_pos[1]], [0.0, 1.0]);
                    let flee_target = [incident_pos[0] + away[0] * 24.0, incident_pos[1] + away[1] * 24.0];
                    let pose = if is_armed && w.elapsed_s < 0.7 {
                        StoryPoseHint::PanicCower
                    } else {
                        StoryPoseHint::None
                    };
                    out.directives.push(brawl_dir(
                        w.citizen_id,
                        story_id,
                        StoryRole::BystanderScatter,
                        pose,
                        flee_target,
                        flee_target,
                        1.75,
                        false,
                        witness_lvl,
                        ((w.elapsed_s * 0.5) % 1.0) as f32,
                    ));
                }
                StoryRole::BystanderFilm => {
                    if !w.spoke_reaction && w.elapsed_s >= 0.8 {
                        w.spoke_reaction = true;
                        out.events.push(StoryEvent::DialogueCue {
                            speaker_id: w.citizen_id,
                            listener_id: None,
                            topic_hint: StoryTopicHint::NpcBrawl,
                            emotion_tag: "bystander_shock",
                            text_context: "bystander_filming_street_brawl".to_string(),
                        });
                    }
                    let at_ring = dist(c.pos, w.anchor_pos) <= 1.2;
                    out.directives.push(brawl_dir(
                        w.citizen_id,
                        story_id,
                        StoryRole::BystanderFilm,
                        StoryPoseHint::FilmPhone,
                        w.anchor_pos,
                        incident_pos,
                        if at_ring { 0.0 } else { 0.9 },
                        at_ring,
                        witness_lvl,
                        ((w.elapsed_s * 0.3) % 1.0) as f32,
                    ));
                }
                StoryRole::BystanderIntervene => {
                    if !w.spoke_reaction && w.elapsed_s >= 0.5 {
                        w.spoke_reaction = true;
                        s.interventions = s.interventions.saturating_add(1);
                        out.events.push(StoryEvent::DialogueCue {
                            speaker_id: w.citizen_id,
                            listener_id: Some(aggressor_id),
                            topic_hint: StoryTopicHint::NpcBrawl,
                            emotion_tag: "bystander_shock",
                            text_context: "bystander_yell_break_it_up".to_string(),
                        });
                    }
                    let at_ring = dist(c.pos, w.anchor_pos) <= 1.1;
                    out.directives.push(brawl_dir(
                        w.citizen_id,
                        story_id,
                        StoryRole::BystanderIntervene,
                        StoryPoseHint::None,
                        w.anchor_pos,
                        incident_pos,
                        if at_ring { 0.0 } else { 1.1 },
                        at_ring,
                        witness_lvl,
                        ((w.elapsed_s * 0.5) % 1.0) as f32,
                    ));
                }
                StoryRole::Bystander911 => {
                    let progress = (w.elapsed_s / w.dial_duration_s.max(0.5)).clamp(0.0, 1.0) as f32;
                    if !w.reported_911 && w.elapsed_s >= w.dial_duration_s {
                        w.reported_911 = true;
                        let (crime_label, severity, gossip_tag) = if is_armed {
                            ("armed_standoff", 1.0, "armed_standoff_shots")
                        } else {
                            ("street_brawl", 0.82, "npc_street_brawl")
                        };
                        out.events.push(StoryEvent::DialogueCue {
                            speaker_id: w.citizen_id,
                            listener_id: None,
                            topic_hint: StoryTopicHint::Witness911Call,
                            emotion_tag: "whispered_911",
                            text_context: format!("witness_911_{crime_label}"),
                        });
                        out.events.push(StoryEvent::Witness911 {
                            caller_id: w.citizen_id,
                            pos: c.pos,
                            incident_pos,
                            crime_label,
                            severity,
                        });
                        out.events.push(StoryEvent::Commotion {
                            pos: incident_pos,
                            severity,
                            source_id: aggressor_id,
                        });
                        out.events.push(StoryEvent::GossipSeed {
                            pos: incident_pos,
                            summary_tag: gossip_tag,
                            source_id: w.citizen_id,
                        });
                        s.gossip_emitted = true;
                    }
                    let at_ring = dist(c.pos, w.anchor_pos) <= 1.4;
                    out.directives.push(brawl_dir(
                        w.citizen_id,
                        story_id,
                        StoryRole::Bystander911,
                        StoryPoseHint::Dial911,
                        w.anchor_pos,
                        incident_pos,
                        if at_ring { 0.0 } else { 1.15 },
                        at_ring,
                        witness_lvl,
                        progress,
                    ));
                }
                _ => {}
            }
        }

        true
    }

    fn recruit_brawl_witnesses(
        &mut self,
        story_id: StoryId,
        s: &mut NpcFrictionBrawlState,
        time_s: f64,
        citizens: &[StoryCitizenInput],
    ) {
        let mut query = std::mem::take(&mut self.query_scratch);
        self.grid.query_radius(s.anchor_pos, 16.5, citizens, &mut query);

        let is_armed = s.stage == BrawlStage::ArmedStandoff || s.shots_fired_emitted;
        for &idx in &query {
            if s.witnesses.len() >= 6 {
                break;
            }
            let c = &citizens[idx];
            if c.id == s.aggressor_id
                || c.id == s.defender_id
                || !c.outdoors
                || c.in_vehicle
                || c.in_crime
                || c.is_unhoused
                || self.busy_citizens.contains(&c.id)
                || s.witnesses.iter().any(|w| w.citizen_id == c.id)
            {
                continue;
            }

            // Guarantee heterogeneous witness coverage across the first 4 recruits!
            let has_911 = s.witnesses.iter().any(|w| w.role == StoryRole::Bystander911);
            let has_film = s.witnesses.iter().any(|w| w.role == StoryRole::BystanderFilm);
            let has_intervene = s.witnesses.iter().any(|w| w.role == StoryRole::BystanderIntervene);
            let has_scatter = s.witnesses.iter().any(|w| w.role == StoryRole::BystanderScatter);

            let role = if c.age_group == AgeGroup::Child {
                StoryRole::BystanderScatter
            } else if is_armed {
                if !has_911 { StoryRole::Bystander911 } else { StoryRole::BystanderScatter }
            } else if !has_911 {
                StoryRole::Bystander911
            } else if !has_intervene && (c.personality.sociability >= 0.40 || s.witnesses.len() <= 2) {
                StoryRole::BystanderIntervene
            } else if !has_film {
                StoryRole::BystanderFilm
            } else if !has_scatter {
                StoryRole::BystanderScatter
            } else {
                let r = self.draw_story(story_id, c.id as u64, "wit_role");
                if r < 0.35 {
                    StoryRole::BystanderScatter
                } else if r < 0.65 {
                    StoryRole::BystanderFilm
                } else if r < 0.85 {
                    StoryRole::BystanderIntervene
                } else {
                    StoryRole::Bystander911
                }
            };

            let away = safe_unit([c.pos[0] - s.anchor_pos[0], c.pos[1] - s.anchor_pos[1]], [1.0, 0.0]);
            let ring_dist = match role {
                StoryRole::BystanderIntervene => 4.2,
                StoryRole::BystanderFilm => 7.5,
                StoryRole::Bystander911 => 9.8,
                _ => 18.0,
            };
            let anchor_pos = [s.anchor_pos[0] + away[0] * ring_dist, s.anchor_pos[1] + away[1] * ring_dist];
            let dial_duration_s = 2.6 + 1.1 * self.draw_story(story_id, c.id as u64, "dial_s");

            s.witnesses.push(BrawlWitness {
                citizen_id: c.id,
                role,
                anchor_pos,
                elapsed_s: 0.0,
                dial_duration_s,
                reported_911: false,
                spoke_reaction: false,
            });
            self.busy_citizens.insert(c.id);
            let _ = time_s;
        }

        self.query_scratch = query;
    }

    // ---- RoadRageSpat ----

    fn step_road_rage(
        &mut self,
        story_id: StoryId,
        s: &mut RoadRageState,
        _time_s: f64,
        dt: f64,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        let Some(drv) = Self::find_citizen(&self.sorted_indices, citizens, s.driver_id) else {
            return false;
        };
        let Some(ped) = Self::find_citizen(&self.sorted_indices, citizens, s.pedestrian_id) else {
            return false;
        };
        if drv.in_crime || ped.in_crime || !ped.outdoors {
            return false;
        }
        s.stage_elapsed_s += dt;
        let axis = safe_unit([ped.pos[0] - drv.pos[0], ped.pos[1] - drv.pos[1]], [0.0, 1.0]);

        match s.stage {
            RoadRageStage::HonkAndHalt => {
                if s.turns_spoken == 0 {
                    s.turns_spoken = 1;
                    out.events.push(StoryEvent::Commotion {
                        pos: s.anchor_pos,
                        severity: 0.55,
                        source_id: s.driver_id,
                    });
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.driver_id,
                        listener_id: Some(s.pedestrian_id),
                        topic_hint: StoryTopicHint::RoadRage,
                        emotion_tag: "road_rage_angry",
                        text_context: "road_rage_honk_halt".to_string(),
                    });
                }
                let p_drv = drv.pos;
                let p_ped = [s.anchor_pos[0] + axis[0] * 1.4, s.anchor_pos[1] + axis[1] * 1.4];
                out.directives.push(StoryDirective {
                    citizen_id: s.driver_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRageDriver,
                    pose_hint: StoryPoseHint::None,
                    target_pos: p_drv,
                    face_pos: p_ped,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 1,
                    action_phase: (s.stage_elapsed_s / s.stage_duration_s.max(0.1)).clamp(0.0, 1.0) as f32,
                });
                out.directives.push(StoryDirective {
                    citizen_id: s.pedestrian_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRagePedestrian,
                    pose_hint: StoryPoseHint::None,
                    target_pos: p_ped,
                    face_pos: p_drv,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 1,
                    action_phase: (s.stage_elapsed_s / s.stage_duration_s.max(0.1)).clamp(0.0, 1.0) as f32,
                });

                if s.stage_elapsed_s >= s.stage_duration_s {
                    s.stage = RoadRageStage::CurbArgument;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 6.0;
                    s.turns_spoken = 0;
                }
            }
            RoadRageStage::CurbArgument => {
                let want = ((s.stage_elapsed_s / 1.9).floor() as u8).saturating_add(1).min(3);
                if want > s.turns_spoken {
                    s.turns_spoken = want;
                    let (spk, lst) = if s.turns_spoken % 2 == 1 {
                        (s.pedestrian_id, s.driver_id)
                    } else {
                        (s.driver_id, s.pedestrian_id)
                    };
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: spk,
                        listener_id: Some(lst),
                        topic_hint: StoryTopicHint::RoadRage,
                        emotion_tag: "road_rage_angry",
                        text_context: format!("road_rage_curb_argument_turn_{}", s.turns_spoken),
                    });
                    if s.turns_spoken == 1 {
                        out.events.push(StoryEvent::RelationshipDelta {
                            a: s.driver_id,
                            b: s.pedestrian_id,
                            affinity_delta: -0.15,
                            familiarity_delta: 0.04,
                            grievance_delta: 0.30,
                        });
                    }
                }
                let p_drv = drv.pos;
                let p_ped = [s.anchor_pos[0] + axis[0] * 1.35, s.anchor_pos[1] + axis[1] * 1.35];
                let ph = ((s.stage_elapsed_s * 0.6) % 1.0) as f32;
                out.directives.push(StoryDirective {
                    citizen_id: s.driver_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRageDriver,
                    pose_hint: StoryPoseHint::BrawlGuard,
                    target_pos: p_drv,
                    face_pos: p_ped,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 1,
                    action_phase: ph,
                });
                out.directives.push(StoryDirective {
                    citizen_id: s.pedestrian_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRagePedestrian,
                    pose_hint: StoryPoseHint::BrawlGuard,
                    target_pos: p_ped,
                    face_pos: p_drv,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 1,
                    action_phase: ph,
                });
                if s.stage_elapsed_s >= s.stage_duration_s {
                    s.stage = RoadRageStage::CoolOffAndResume;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 2.4;
                }
            }
            RoadRageStage::CoolOffAndResume => {
                if !s.gossip_emitted {
                    s.gossip_emitted = true;
                    out.events.push(StoryEvent::GossipSeed {
                        pos: s.anchor_pos,
                        summary_tag: "road_rage_curb_spat",
                        source_id: s.driver_id,
                    });
                }
                let walk_away = [ped.pos[0] + axis[0] * 8.0, ped.pos[1] + axis[1] * 8.0];
                out.directives.push(StoryDirective {
                    citizen_id: s.driver_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRageDriver,
                    pose_hint: StoryPoseHint::None,
                    target_pos: drv.pos,
                    face_pos: drv.pos,
                    speed_scale: 1.0,
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 0,
                    action_phase: 1.0,
                });
                out.directives.push(StoryDirective {
                    citizen_id: s.pedestrian_id,
                    story_id,
                    story_kind: StoryKind::RoadRageSpat,
                    role: StoryRole::RoadRagePedestrian,
                    pose_hint: StoryPoseHint::None,
                    target_pos: walk_away,
                    face_pos: walk_away,
                    speed_scale: 1.15,
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 0,
                    action_phase: 1.0,
                });
                if s.stage_elapsed_s >= s.stage_duration_s {
                    return false;
                }
            }
        }
        true
    }

    // ---- PettyTheftChase ----

    fn step_petty_theft(
        &mut self,
        story_id: StoryId,
        s: &mut PettyTheftState,
        _time_s: f64,
        dt: f64,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        let Some(thief) = Self::find_citizen(&self.sorted_indices, citizens, s.thief_id) else {
            return false;
        };
        let Some(victim) = Self::find_citizen(&self.sorted_indices, citizens, s.victim_id) else {
            return false;
        };
        if !thief.outdoors || thief.in_vehicle || thief.in_crime || !victim.outdoors || victim.in_vehicle {
            return false;
        }
        s.stage_elapsed_s += dt;

        // Recruit up to 3 witnesses around the snatch origin for 911/film/scatter reactions.
        if s.witnesses.len() < 3 {
            let mut query = std::mem::take(&mut self.query_scratch);
            self.grid.query_radius(s.origin_pos, 14.0, citizens, &mut query);
            for &idx in &query {
                if s.witnesses.len() >= 3 {
                    break;
                }
                let c = &citizens[idx];
                if c.id == s.thief_id
                    || c.id == s.victim_id
                    || s.chaser_id == Some(c.id)
                    || !c.outdoors
                    || c.in_vehicle
                    || c.in_crime
                    || c.is_unhoused
                    || self.busy_citizens.contains(&c.id)
                    || s.witnesses.iter().any(|w| w.citizen_id == c.id)
                {
                    continue;
                }
                let has_911 = s.witnesses.iter().any(|w| w.role == StoryRole::Bystander911);
                let role = if !has_911 && c.age_group == AgeGroup::Adult {
                    StoryRole::Bystander911
                } else if s.witnesses.len() == 1 {
                    StoryRole::BystanderFilm
                } else {
                    StoryRole::BystanderScatter
                };
                s.witnesses.push(BrawlWitness {
                    citizen_id: c.id,
                    role,
                    anchor_pos: c.pos,
                    elapsed_s: 0.0,
                    dial_duration_s: 2.8,
                    reported_911: false,
                    spoke_reaction: false,
                });
                self.busy_citizens.insert(c.id);
            }
            self.query_scratch = query;
        }

        match s.stage {
            TheftStage::Snatch => {
                if s.shout_timer_s == 0.0 {
                    s.shout_timer_s = 0.001;
                    out.events.push(StoryEvent::Commotion {
                        pos: s.origin_pos,
                        severity: 0.78,
                        source_id: s.thief_id,
                    });
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.victim_id,
                        listener_id: Some(s.thief_id),
                        topic_hint: StoryTopicHint::PettyTheftChase,
                        emotion_tag: "theft_alarm",
                        text_context: "petty_theft_bag_snatch_alarm".to_string(),
                    });
                    out.events.push(StoryEvent::RelationshipDelta {
                        a: s.thief_id,
                        b: s.victim_id,
                        affinity_delta: -0.40,
                        familiarity_delta: 0.10,
                        grievance_delta: 0.75,
                    });
                }
                let ph = (s.stage_elapsed_s / s.stage_duration_s.max(0.1)).clamp(0.0, 1.0) as f32;
                out.directives.push(StoryDirective {
                    citizen_id: s.thief_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: StoryRole::Thief,
                    pose_hint: StoryPoseHint::BrawlStrike,
                    target_pos: victim.pos,
                    face_pos: victim.pos,
                    speed_scale: 1.45,
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 2,
                    action_phase: ph,
                });
                out.directives.push(StoryDirective {
                    citizen_id: s.victim_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: StoryRole::Victim,
                    pose_hint: StoryPoseHint::ShoveRecoil,
                    target_pos: victim.pos,
                    face_pos: thief.pos,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 2,
                    action_phase: ph,
                });
                if s.stage_elapsed_s >= s.stage_duration_s {
                    s.stage = TheftStage::SprintChase;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 10.5;
                    s.shout_timer_s = 0.0;
                }
            }
            TheftStage::SprintChase => {
                s.shout_timer_s += dt;
                if s.shout_timer_s >= 3.2 {
                    s.shout_timer_s = 0.0;
                    let shouter = s.chaser_id.unwrap_or(s.victim_id);
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: shouter,
                        listener_id: Some(s.thief_id),
                        topic_hint: StoryTopicHint::PettyTheftChase,
                        emotion_tag: "theft_alarm",
                        text_context: "petty_theft_stop_thief_chase".to_string(),
                    });
                }

                let escape_target = [
                    thief.pos[0] + s.escape_dir[0] * 36.0,
                    thief.pos[1] + s.escape_dir[1] * 36.0,
                ];
                out.directives.push(StoryDirective {
                    citizen_id: s.thief_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: StoryRole::Thief,
                    pose_hint: StoryPoseHint::None,
                    target_pos: escape_target,
                    face_pos: escape_target,
                    speed_scale: 1.95,
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 3,
                    action_phase: ((s.stage_elapsed_s * 1.4) % 1.0) as f32,
                });

                // Victim chases briefly (or good-samaritan Chaser pursues alongside).
                out.directives.push(StoryDirective {
                    citizen_id: s.victim_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: if s.chaser_id.is_none() { StoryRole::Chaser } else { StoryRole::Victim },
                    pose_hint: StoryPoseHint::None,
                    target_pos: thief.pos,
                    face_pos: thief.pos,
                    speed_scale: if s.chaser_id.is_none() { 1.62 } else { 1.35 },
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 3,
                    action_phase: ((s.stage_elapsed_s * 1.2) % 1.0) as f32,
                });

                if let Some(chaser_id) = s.chaser_id {
                    if Self::find_citizen(&self.sorted_indices, citizens, chaser_id)
                        .is_some_and(|c| c.outdoors && !c.in_vehicle && !c.in_crime)
                    {
                        out.directives.push(StoryDirective {
                            citizen_id: chaser_id,
                            story_id,
                            story_kind: StoryKind::PettyTheftChase,
                            role: StoryRole::Chaser,
                            pose_hint: StoryPoseHint::None,
                            target_pos: thief.pos,
                            face_pos: thief.pos,
                            speed_scale: 1.72,
                            hold_position: false,
                            smoke_phase: 0.0,
                            escalation_level: 3,
                            action_phase: ((s.stage_elapsed_s * 1.3) % 1.0) as f32,
                        });
                    } else {
                        s.chaser_id = None;
                    }
                }

                let gap = dist(thief.pos, victim.pos);
                if s.stage_elapsed_s >= s.stage_duration_s || gap >= 26.0 {
                    s.stage = TheftStage::EscapeAndAftermath;
                    s.stage_elapsed_s = 0.0;
                    s.stage_duration_s = 3.2;
                }
            }
            TheftStage::EscapeAndAftermath => {
                if !s.gossip_emitted {
                    s.gossip_emitted = true;
                    out.events.push(StoryEvent::GossipSeed {
                        pos: s.origin_pos,
                        summary_tag: "bag_snatch_chase",
                        source_id: s.victim_id,
                    });
                    out.events.push(StoryEvent::DialogueCue {
                        speaker_id: s.victim_id,
                        listener_id: s.chaser_id,
                        topic_hint: StoryTopicHint::CrimeAftermathGossip,
                        emotion_tag: "bystander_shock",
                        text_context: "petty_theft_aftermath_catch_breath".to_string(),
                    });
                }
                let escape_target = [
                    thief.pos[0] + s.escape_dir[0] * 20.0,
                    thief.pos[1] + s.escape_dir[1] * 20.0,
                ];
                out.directives.push(StoryDirective {
                    citizen_id: s.thief_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: StoryRole::Thief,
                    pose_hint: StoryPoseHint::None,
                    target_pos: escape_target,
                    face_pos: escape_target,
                    speed_scale: 1.65,
                    hold_position: false,
                    smoke_phase: 0.0,
                    escalation_level: 4,
                    action_phase: 1.0,
                });
                out.directives.push(StoryDirective {
                    citizen_id: s.victim_id,
                    story_id,
                    story_kind: StoryKind::PettyTheftChase,
                    role: StoryRole::Victim,
                    pose_hint: StoryPoseHint::None,
                    target_pos: victim.pos,
                    face_pos: thief.pos,
                    speed_scale: 0.0,
                    hold_position: true,
                    smoke_phase: 0.0,
                    escalation_level: 4,
                    action_phase: 1.0,
                });
                if s.stage_elapsed_s >= s.stage_duration_s {
                    return false;
                }
            }
        }

        // Step theft witnesses.
        let origin_pos = s.origin_pos;
        s.witnesses.retain(|w| {
            Self::find_citizen(&self.sorted_indices, citizens, w.citizen_id)
                .is_some_and(|c| c.outdoors && !c.in_vehicle && !c.in_crime)
        });
        for w in &mut s.witnesses {
            let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, w.citizen_id) else {
                continue;
            };
            w.elapsed_s += dt;
            match w.role {
                StoryRole::Bystander911 => {
                    let progress = (w.elapsed_s / w.dial_duration_s.max(0.5)).clamp(0.0, 1.0) as f32;
                    if !w.reported_911 && w.elapsed_s >= w.dial_duration_s {
                        w.reported_911 = true;
                        out.events.push(StoryEvent::DialogueCue {
                            speaker_id: w.citizen_id,
                            listener_id: None,
                            topic_hint: StoryTopicHint::Witness911Call,
                            emotion_tag: "whispered_911",
                            text_context: "witness_911_petty_theft_snatch".to_string(),
                        });
                        out.events.push(StoryEvent::Witness911 {
                            caller_id: w.citizen_id,
                            pos: c.pos,
                            incident_pos: origin_pos,
                            crime_label: "petty_theft_snatch",
                            severity: 0.72,
                        });
                        out.events.push(StoryEvent::GossipSeed {
                            pos: origin_pos,
                            summary_tag: "bag_snatch_chase",
                            source_id: w.citizen_id,
                        });
                        s.gossip_emitted = true;
                    }
                    out.directives.push(StoryDirective {
                        citizen_id: w.citizen_id,
                        story_id,
                        story_kind: StoryKind::PettyTheftChase,
                        role: StoryRole::Bystander911,
                        pose_hint: StoryPoseHint::Dial911,
                        target_pos: w.anchor_pos,
                        face_pos: thief.pos,
                        speed_scale: 0.0,
                        hold_position: true,
                        smoke_phase: 0.0,
                        escalation_level: 4,
                        action_phase: progress,
                    });
                }
                StoryRole::BystanderFilm => {
                    out.directives.push(StoryDirective {
                        citizen_id: w.citizen_id,
                        story_id,
                        story_kind: StoryKind::PettyTheftChase,
                        role: StoryRole::BystanderFilm,
                        pose_hint: StoryPoseHint::FilmPhone,
                        target_pos: w.anchor_pos,
                        face_pos: thief.pos,
                        speed_scale: 0.0,
                        hold_position: true,
                        smoke_phase: 0.0,
                        escalation_level: 4,
                        action_phase: ((w.elapsed_s * 0.4) % 1.0) as f32,
                    });
                }
                _ => {
                    let away = safe_unit([c.pos[0] - origin_pos[0], c.pos[1] - origin_pos[1]], [0.0, 1.0]);
                    let target = [c.pos[0] + away[0] * 12.0, c.pos[1] + away[1] * 12.0];
                    out.directives.push(StoryDirective {
                        citizen_id: w.citizen_id,
                        story_id,
                        story_kind: StoryKind::PettyTheftChase,
                        role: StoryRole::BystanderScatter,
                        pose_hint: StoryPoseHint::None,
                        target_pos: target,
                        face_pos: target,
                        speed_scale: 1.45,
                        hold_position: false,
                        smoke_phase: 0.0,
                        escalation_level: 4,
                        action_phase: ((w.elapsed_s * 0.5) % 1.0) as f32,
                    });
                }
            }
        }

        true
    }

    // ---- StreetBuskerCluster ----

    #[allow(clippy::too_many_arguments)]
    fn step_busker_cluster(
        &mut self,
        story_id: StoryId,
        s: &mut BuskerClusterState,
        time_s: f64,
        dt: f64,
        rain: f32,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        let Some(busker) = Self::find_citizen(&self.sorted_indices, citizens, s.busker_id) else {
            return false;
        };
        if !busker.outdoors || busker.in_vehicle || busker.in_crime {
            return false;
        }

        // Clean rain dispersion when rain starts!
        if rain >= self.config.rain_shelter_threshold && !s.dispersing_for_rain {
            s.dispersing_for_rain = true;
            s.disperse_elapsed_s = 0.0;
            out.events.push(StoryEvent::DialogueCue {
                speaker_id: s.busker_id,
                listener_id: s.listeners.first().map(|l| l.citizen_id),
                topic_hint: StoryTopicHint::StreetBusker,
                emotion_tag: "polite_hurried",
                text_context: "busker_pack_up_for_rain".to_string(),
            });
        }

        if s.dispersing_for_rain {
            s.disperse_elapsed_s += dt;
            // Listeners and busker disperse radially away cleanly.
            let away_b = [s.anchor_pos[0] - s.anchor_normal[0] * 6.0, s.anchor_pos[1] - s.anchor_normal[1] * 6.0];
            out.directives.push(StoryDirective {
                citizen_id: s.busker_id,
                story_id,
                story_kind: StoryKind::StreetBuskerCluster,
                role: StoryRole::Busker,
                pose_hint: StoryPoseHint::None,
                target_pos: away_b,
                face_pos: away_b,
                speed_scale: 1.25,
                hold_position: false,
                smoke_phase: 0.0,
                escalation_level: 0,
                action_phase: 1.0,
            });
            for l in &s.listeners {
                if let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, l.citizen_id) {
                    let away = safe_unit([c.pos[0] - s.anchor_pos[0], c.pos[1] - s.anchor_pos[1]], s.anchor_normal);
                    let target = [c.pos[0] + away[0] * 10.0, c.pos[1] + away[1] * 10.0];
                    out.directives.push(StoryDirective {
                        citizen_id: l.citizen_id,
                        story_id,
                        story_kind: StoryKind::StreetBuskerCluster,
                        role: StoryRole::Audience,
                        pose_hint: StoryPoseHint::None,
                        target_pos: target,
                        face_pos: target,
                        speed_scale: 1.30,
                        hold_position: false,
                        smoke_phase: 0.0,
                        escalation_level: 0,
                        action_phase: 1.0,
                    });
                }
            }
            return s.disperse_elapsed_s < 1.5;
        }

        // Prune listeners who left or finished watching.
        s.listeners.retain(|l| {
            (time_s - l.joined_s) < l.max_stay_s
                && Self::find_citizen(&self.sorted_indices, citizens, l.citizen_id).is_some_and(|c| {
                    c.outdoors && !c.in_vehicle && !c.in_crime && dist(c.pos, s.anchor_pos) <= 18.0
                })
        });

        // Draw additional listeners up to 5 if crowd walks by.
        if s.listeners.len() < 5 {
            let mut query = std::mem::take(&mut self.query_scratch);
            self.grid.query_radius(s.anchor_pos, 13.5, citizens, &mut query);
            for &idx in &query {
                if s.listeners.len() >= 5 {
                    break;
                }
                let c = &citizens[idx];
                if c.id == s.busker_id
                    || !c.outdoors
                    || c.in_vehicle
                    || c.in_crime
                    || c.is_unhoused
                    || self.busy_citizens.contains(&c.id)
                    || self.is_on_cooldown(c.id, time_s)
                    || s.listeners.iter().any(|l| l.citizen_id == c.id)
                {
                    continue;
                }
                let slot_idx = s.listeners.len();
                let slot_pos = busker_audience_slot(s.anchor_pos, s.anchor_normal, slot_idx);
                let phase_offset = self.draw_citizen(c.id, "clap_off") as f32;
                let max_stay_s = 28.0 + 24.0 * self.draw_citizen(c.id, "busk_stay");
                s.listeners.push(BuskerListener {
                    citizen_id: c.id,
                    slot_pos,
                    phase_offset,
                    joined_s: time_s,
                    max_stay_s,
                });
                self.busy_citizens.insert(c.id);
            }
            self.query_scratch = query;
        }

        if s.listeners.is_empty() {
            return false;
        }

        // Periodic upbeat music / applause cues & gentle positive mood affinity.
        s.chatter_timer_s += dt;
        if s.chatter_timer_s >= 6.5 {
            s.chatter_timer_s = 0.0;
            s.applause_turn += 1;
            let fan = &s.listeners[(s.applause_turn as usize) % s.listeners.len()];
            out.events.push(StoryEvent::DialogueCue {
                speaker_id: if s.applause_turn % 2 == 1 { s.busker_id } else { fan.citizen_id },
                listener_id: Some(if s.applause_turn % 2 == 1 { fan.citizen_id } else { s.busker_id }),
                topic_hint: StoryTopicHint::StreetBusker,
                emotion_tag: "busker_upbeat",
                text_context: format!("street_busker_set_turn_{}", s.applause_turn),
            });
            out.events.push(StoryEvent::RelationshipDelta {
                a: s.busker_id,
                b: fan.citizen_id,
                affinity_delta: 0.025,
                familiarity_delta: 0.03,
                grievance_delta: 0.0,
            });
        }

        let busker_face = [
            s.anchor_pos[0] + s.anchor_normal[0] * 3.0,
            s.anchor_pos[1] + s.anchor_normal[1] * 3.0,
        ];
        let at_stage = dist(busker.pos, s.anchor_pos) <= 0.7;
        out.directives.push(StoryDirective {
            citizen_id: s.busker_id,
            story_id,
            story_kind: StoryKind::StreetBuskerCluster,
            role: StoryRole::Busker,
            pose_hint: if at_stage { StoryPoseHint::BuskerPlay } else { StoryPoseHint::None },
            target_pos: s.anchor_pos,
            face_pos: busker_face,
            speed_scale: if at_stage { 0.0 } else { 0.85 },
            hold_position: at_stage,
            smoke_phase: 0.0,
            escalation_level: 0,
            action_phase: ((time_s * 0.85) % 1.0) as f32,
        });

        for l in &s.listeners {
            let Some(c) = Self::find_citizen(&self.sorted_indices, citizens, l.citizen_id) else {
                continue;
            };
            let at_slot = dist(c.pos, l.slot_pos) <= 0.65;
            let clap_phase = (((time_s * 1.15) as f32 + l.phase_offset) % 1.0).abs();
            out.directives.push(StoryDirective {
                citizen_id: l.citizen_id,
                story_id,
                story_kind: StoryKind::StreetBuskerCluster,
                role: StoryRole::Audience,
                pose_hint: if at_slot { StoryPoseHint::AudienceClap } else { StoryPoseHint::None },
                target_pos: l.slot_pos,
                face_pos: s.anchor_pos,
                speed_scale: if at_slot { 0.0 } else { 0.85 },
                hold_position: at_slot,
                smoke_phase: 0.0,
                escalation_level: 0,
                action_phase: clap_phase,
            });
        }

        true
    }

    // ---- JoggerOrDogMeetup ----

    #[allow(clippy::too_many_arguments)]
    fn step_jogger_meetup(
        &mut self,
        story_id: StoryId,
        s: &mut MeetupState,
        _time_s: f64,
        dt: f64,
        rain: f32,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) -> bool {
        let Some(ca) = Self::find_citizen(&self.sorted_indices, citizens, s.citizen_a) else {
            return false;
        };
        let Some(cb) = Self::find_citizen(&self.sorted_indices, citizens, s.citizen_b) else {
            return false;
        };
        if !ca.outdoors || ca.in_vehicle || ca.in_crime || !cb.outdoors || cb.in_vehicle || cb.in_crime {
            return false;
        }

        let axis = safe_unit([cb.pos[0] - ca.pos[0], cb.pos[1] - ca.pos[1]], [1.0, 0.0]);
        let slot_a = [s.anchor_pos[0] - axis[0] * 0.72, s.anchor_pos[1] - axis[1] * 0.72];
        let slot_b = [s.anchor_pos[0] + axis[0] * 0.72, s.anchor_pos[1] + axis[1] * 0.72];

        if s.farewell {
            s.farewell_elapsed_s += dt;
            let resume_a = [slot_a[0] - axis[0] * 6.0, slot_a[1] - axis[1] * 6.0];
            let resume_b = [slot_b[0] + axis[0] * 6.0, slot_b[1] + axis[1] * 6.0];
            out.directives.push(StoryDirective {
                citizen_id: s.citizen_a,
                story_id,
                story_kind: StoryKind::JoggerOrDogMeetup,
                role: StoryRole::MeetupPartner,
                pose_hint: StoryPoseHint::None,
                target_pos: resume_a,
                face_pos: resume_a,
                speed_scale: 1.05,
                hold_position: false,
                smoke_phase: 0.0,
                escalation_level: 0,
                action_phase: 1.0,
            });
            out.directives.push(StoryDirective {
                citizen_id: s.citizen_b,
                story_id,
                story_kind: StoryKind::JoggerOrDogMeetup,
                role: StoryRole::MeetupPartner,
                pose_hint: StoryPoseHint::None,
                target_pos: resume_b,
                face_pos: resume_b,
                speed_scale: 1.05,
                hold_position: false,
                smoke_phase: 0.0,
                escalation_level: 0,
                action_phase: 1.0,
            });
            return s.farewell_elapsed_s < 1.4;
        }

        s.turn_timer_s += dt;
        let max_turns = if rain >= self.config.rain_shelter_threshold { 2 } else { 3 };
        if s.turn_index == 0 || s.turn_timer_s >= 3.2 {
            s.turn_timer_s = 0.0;
            s.turn_index += 1;
            let (spk, lst) = if s.turn_index % 2 == 1 {
                (s.citizen_a, s.citizen_b)
            } else {
                (s.citizen_b, s.citizen_a)
            };
            out.events.push(StoryEvent::DialogueCue {
                speaker_id: spk,
                listener_id: Some(lst),
                topic_hint: StoryTopicHint::JoggerMeetup,
                emotion_tag: "friendly_warm",
                text_context: if ca.has_dog || cb.has_dog {
                    format!("dog_walk_meetup_turn_{}", s.turn_index)
                } else {
                    format!("jogger_regulars_meetup_turn_{}", s.turn_index)
                },
            });
            out.events.push(StoryEvent::RelationshipDelta {
                a: s.citizen_a,
                b: s.citizen_b,
                affinity_delta: 0.04,
                familiarity_delta: 0.06,
                grievance_delta: 0.0,
            });
            if s.turn_index >= max_turns {
                s.farewell = true;
                s.farewell_elapsed_s = 0.0;
            }
        }

        let a_at = dist(ca.pos, slot_a) <= 0.65;
        let b_at = dist(cb.pos, slot_b) <= 0.65;
        let a_speaking = s.turn_index % 2 == 1;
        out.directives.push(StoryDirective {
            citizen_id: s.citizen_a,
            story_id,
            story_kind: StoryKind::JoggerOrDogMeetup,
            role: if a_speaking { StoryRole::Speaker } else { StoryRole::Listener },
            pose_hint: StoryPoseHint::None,
            target_pos: slot_a,
            face_pos: slot_b,
            speed_scale: if a_at { 0.0 } else { 0.9 },
            hold_position: a_at,
            smoke_phase: 0.0,
            escalation_level: 0,
            action_phase: (s.turn_timer_s / 3.2).clamp(0.0, 1.0) as f32,
        });
        out.directives.push(StoryDirective {
            citizen_id: s.citizen_b,
            story_id,
            story_kind: StoryKind::JoggerOrDogMeetup,
            role: if !a_speaking { StoryRole::Speaker } else { StoryRole::Listener },
            pose_hint: StoryPoseHint::None,
            target_pos: slot_b,
            face_pos: slot_a,
            speed_scale: if b_at { 0.0 } else { 0.9 },
            hold_position: b_at,
            smoke_phase: 0.0,
            escalation_level: 0,
            action_phase: (s.turn_timer_s / 3.2).clamp(0.0, 1.0) as f32,
        });

        true
    }

    // -----------------------------------------------------------------------
    // Autonomous Multi-NPC Story Spawning (3..=5 concurrent near focus)
    // -----------------------------------------------------------------------

    fn try_spawn_stories(
        &mut self,
        time_s: f64,
        rain: f32,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
        out: &mut StoryStepOutput,
    ) {
        let mut spawned_this_tick = 0usize;
        // Allow up to 2 spawns per evaluation tick so a freshly populated scene comes alive quickly.
        while self.stories.len() < self.config.max_concurrent_stories && spawned_this_tick < 2 {
            let spawned = self.try_spawn_friction_brawl(time_s, ctx, citizens)
                || self.try_spawn_road_rage(time_s, ctx, citizens)
                || self.try_spawn_petty_theft(time_s, ctx, citizens)
                || (rain < self.config.rain_shelter_threshold
                    && self.try_spawn_busker_cluster(time_s, ctx, citizens))
                || self.try_spawn_jogger_meetup(time_s, ctx, citizens)
                || self.try_spawn_corner_hangout(time_s, rain, ctx, citizens);

            if !spawned {
                break;
            }
            spawned_this_tick += 1;
            // Immediately run one zero-dt emit on the newly spawned story so directives appear on the same step!
            if let Some(last) = self.stories.last() {
                last.collect_participants(&mut self.busy_citizens);
            }
        }

        // Emit immediate directives for any stories spawned on this exact tick.
        if spawned_this_tick > 0 {
            let start = self.stories.len().saturating_sub(spawned_this_tick);
            let mut newly = self.stories.split_off(start);
            for story in &mut newly {
                match &mut story.body {
                    ActiveStoryBody::CornerHangout(s) => {
                        let _ = self.step_corner_hangout(
                            story.id,
                            story.started_s,
                            &mut story.max_duration_s,
                            s,
                            time_s,
                            0.0,
                            rain,
                            citizens,
                            out,
                        );
                    }
                    ActiveStoryBody::NpcFrictionAndBrawl(s) => {
                        let _ = self.step_friction_brawl(story.id, s, time_s, 0.0, citizens, out);
                    }
                    ActiveStoryBody::RoadRageSpat(s) => {
                        let _ = self.step_road_rage(story.id, s, time_s, 0.0, citizens, out);
                    }
                    ActiveStoryBody::PettyTheftChase(s) => {
                        let _ = self.step_petty_theft(story.id, s, time_s, 0.0, citizens, out);
                    }
                    ActiveStoryBody::StreetBuskerCluster(s) => {
                        let _ = self.step_busker_cluster(story.id, s, time_s, 0.0, rain, citizens, out);
                    }
                    ActiveStoryBody::JoggerOrDogMeetup(s) => {
                        let _ = self.step_jogger_meetup(story.id, s, time_s, 0.0, rain, citizens, out);
                    }
                }
            }
            self.stories.extend(newly);
        }
    }

    fn try_spawn_friction_brawl(
        &mut self,
        time_s: f64,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::NpcFrictionAndBrawl) >= 1
            || (time_s - self.last_brawl_end_s) < self.config.brawl_global_cooldown_s
        {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let bucket = (time_s / 10.0) as u64;
        let mut chosen: Option<(CitizenId, CitizenId, P2)> = None;

        for &i in &self.sorted_indices {
            let a = &citizens[i];
            if !self.is_story_eligible(a, time_s, ctx.focus_pos) {
                continue;
            }
            self.grid.query_radius(a.pos, 5.5, citizens, &mut query);
            for &j in &query {
                let b = &citizens[j];
                if b.id <= a.id || !self.is_story_eligible(b, time_s, ctx.focus_pos) {
                    continue;
                }
                let rivals = a.rival_ids.contains(&b.id) || b.rival_ids.contains(&a.id);
                let friends = a.friend_ids.contains(&b.id) || b.friend_ids.contains(&a.id);
                if friends {
                    continue;
                }
                let d = dist(a.pos, b.pos);
                let shoulder_friction = d <= 2.4
                    && a.personality.volatility >= 0.72
                    && b.personality.volatility >= 0.65
                    && a.personality.patience <= 0.38
                    && self.draw_pair(a.id, b.id, bucket, "brawl_spark") < 0.35;

                if rivals || shoulder_friction {
                    let (agg, def) = if a.personality.volatility >= b.personality.volatility {
                        (a.id, b.id)
                    } else {
                        (b.id, a.id)
                    };
                    let mid = [(a.pos[0] + b.pos[0]) * 0.5, (a.pos[1] + b.pos[1]) * 0.5];
                    chosen = Some((agg, def, mid));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        self.query_scratch = query;

        let Some((aggressor_id, defender_id, anchor_pos)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::NpcFrictionAndBrawl,
            started_s: time_s,
            max_duration_s: 42.0,
            body: ActiveStoryBody::NpcFrictionAndBrawl(NpcFrictionBrawlState {
                anchor_pos,
                aggressor_id,
                defender_id,
                stage: BrawlStage::Glare,
                escalation_level: 0,
                stage_elapsed_s: 0.0,
                stage_duration_s: 2.2,
                turns_spoken: 0,
                brawl_rounds_total: 3,
                brawl_round: 0,
                aggressor_on_offense: true,
                shots_fired_emitted: false,
                gossip_emitted: false,
                interventions: 0,
                witnesses: Vec::new(),
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.brawls_spawned += 1;
        true
    }

    fn try_spawn_road_rage(
        &mut self,
        time_s: f64,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::RoadRageSpat) >= 1 {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let bucket = (time_s / 15.0) as u64;
        let mut chosen: Option<(CitizenId, CitizenId, P2)> = None;

        for &i in &self.sorted_indices {
            let drv = &citizens[i];
            if !drv.in_vehicle
                || drv.in_crime
                || drv.speed > 1.5
                || self.busy_citizens.contains(&drv.id)
                || self.is_on_cooldown(drv.id, time_s)
                || dist2(drv.pos, ctx.focus_pos) > self.config.focus_radius_m * self.config.focus_radius_m
            {
                continue;
            }
            self.grid.query_radius(drv.pos, 7.5, citizens, &mut query);
            for &j in &query {
                let ped = &citizens[j];
                if ped.id == drv.id
                    || !self.is_story_eligible(ped, time_s, ctx.focus_pos)
                    || drv.friend_ids.contains(&ped.id)
                {
                    continue;
                }
                let impatient = drv.personality.patience <= 0.55
                    || drv.personality.volatility >= 0.50
                    || drv.occupation == Occupation::DeliveryDriver
                    || ped.personality.patience <= 0.45;
                let roll = self.draw_pair(drv.id, ped.id, bucket, "road_rage");
                let threshold = if dist(drv.pos, ped.pos) <= 3.5 { 0.88 } else { 0.70 };
                if impatient && roll < threshold {
                    let mid = [(drv.pos[0] + ped.pos[0]) * 0.5, (drv.pos[1] + ped.pos[1]) * 0.5];
                    chosen = Some((drv.id, ped.id, mid));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        self.query_scratch = query;

        let Some((driver_id, pedestrian_id, anchor_pos)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::RoadRageSpat,
            started_s: time_s,
            max_duration_s: 16.0,
            body: ActiveStoryBody::RoadRageSpat(RoadRageState {
                anchor_pos,
                driver_id,
                pedestrian_id,
                stage: RoadRageStage::HonkAndHalt,
                stage_elapsed_s: 0.0,
                stage_duration_s: 2.0,
                turns_spoken: 0,
                gossip_emitted: false,
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.road_rages_spawned += 1;
        true
    }

    fn try_spawn_petty_theft(
        &mut self,
        time_s: f64,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::PettyTheftChase) >= 1
            || (time_s - self.last_theft_end_s) < self.config.theft_global_cooldown_s
        {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let bucket = (time_s / 20.0) as u64;
        let mut chosen: Option<(CitizenId, CitizenId, Option<CitizenId>, P2, P2)> = None;

        for &i in &self.sorted_indices {
            let thief = &citizens[i];
            if !self.is_story_eligible(thief, time_s, ctx.focus_pos) {
                continue;
            }
            let role = self.street_role(thief);
            let opportunistic = role == StreetRole::Opportunist
                || (thief.personality.volatility >= 0.74 && thief.personality.patience <= 0.30);
            if !opportunistic {
                continue;
            }
            let near_market = best_anchor_near(
                ctx.anchors,
                thief.pos,
                16.0,
                &[AnchorKind::MarketEntrance, AnchorKind::PlazaEdge, AnchorKind::Storefront],
            )
            .is_some();
            if !near_market && !ctx.anchors.is_empty() {
                continue;
            }

            self.grid.query_radius(thief.pos, 4.2, citizens, &mut query);
            for &j in &query {
                let victim = &citizens[j];
                if victim.id == thief.id
                    || !self.is_story_eligible(victim, time_s, ctx.focus_pos)
                    || thief.friend_ids.contains(&victim.id)
                {
                    continue;
                }
                let roll = self.draw_pair(thief.id, victim.id, bucket, "petty_theft");
                if near_market || roll < 0.45 {
                    let origin = victim.pos;
                    let esc_ang = self.draw_pair(thief.id, victim.id, bucket, "esc_dir")
                        * std::f64::consts::TAU;
                    let escape_dir = [esc_ang.cos(), esc_ang.sin()];
                    // Optionally find a brave good-samaritan chaser within 9 m.
                    let mut chaser_id = None;
                    let mut chaser_q = Vec::new();
                    self.grid.query_radius(origin, 9.0, citizens, &mut chaser_q);
                    for &k in &chaser_q {
                        let cand = &citizens[k];
                        if cand.id != thief.id
                            && cand.id != victim.id
                            && self.is_story_eligible(cand, time_s, ctx.focus_pos)
                            && cand.personality.sociability >= 0.55
                        {
                            chaser_id = Some(cand.id);
                            break;
                        }
                    }
                    chosen = Some((thief.id, victim.id, chaser_id, origin, escape_dir));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        self.query_scratch = query;

        let Some((thief_id, victim_id, chaser_id, origin_pos, escape_dir)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::PettyTheftChase,
            started_s: time_s,
            max_duration_s: 20.0,
            body: ActiveStoryBody::PettyTheftChase(PettyTheftState {
                origin_pos,
                escape_dir,
                thief_id,
                victim_id,
                chaser_id,
                stage: TheftStage::Snatch,
                stage_elapsed_s: 0.0,
                stage_duration_s: 1.2,
                shout_timer_s: 0.0,
                gossip_emitted: false,
                witnesses: Vec::new(),
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.petty_thefts_spawned += 1;
        true
    }

    fn try_spawn_busker_cluster(
        &mut self,
        time_s: f64,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::StreetBuskerCluster) >= 1 {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let mut chosen: Option<(CitizenId, P2, P2, Vec<CitizenId>)> = None;

        for &i in &self.sorted_indices {
            let b = &citizens[i];
            if !self.is_story_eligible(b, time_s, ctx.focus_pos) {
                continue;
            }
            let role = self.street_role(b);
            let plaza_edge = best_anchor_near(ctx.anchors, b.pos, 14.0, &[AnchorKind::PlazaEdge]);
            let corner_anchor = if role == StreetRole::StreetBusker {
                best_anchor_near(ctx.anchors, b.pos, 14.0, &[AnchorKind::SidewalkCorner])
            } else {
                None
            };
            let plaza_anchor = plaza_edge.or(corner_anchor);
            let is_busker_candidate = role == StreetRole::StreetBusker
                || (plaza_edge.is_some()
                    && b.personality.sociability >= 0.62
                    && b.friend_ids.is_empty());
            if !is_busker_candidate {
                continue;
            }

            let (anchor_pos, anchor_normal) = plaza_anchor
                .map(|a| (a.pos, a.normal))
                .unwrap_or((b.pos, [b.yaw.sin(), b.yaw.cos()]));

            self.grid.query_radius(anchor_pos, 14.0, citizens, &mut query);
            let mut audience = Vec::new();
            for &j in &query {
                let c = &citizens[j];
                if c.id == b.id
                    || !self.is_story_eligible(c, time_s, ctx.focus_pos)
                    || b.rival_ids.contains(&c.id)
                {
                    continue;
                }
                audience.push(c.id);
                if audience.len() >= 5 {
                    break;
                }
            }
            if audience.len() >= 2 {
                chosen = Some((b.id, anchor_pos, safe_unit(anchor_normal, [0.0, 1.0]), audience));
                break;
            }
        }
        self.query_scratch = query;

        let Some((busker_id, anchor_pos, anchor_normal, audience_ids)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        let mut listeners = Vec::with_capacity(audience_ids.len());
        for (slot_idx, cid) in audience_ids.into_iter().enumerate() {
            listeners.push(BuskerListener {
                citizen_id: cid,
                slot_pos: busker_audience_slot(anchor_pos, anchor_normal, slot_idx),
                phase_offset: self.draw_citizen(cid, "clap_off") as f32,
                joined_s: time_s,
                max_stay_s: 32.0 + 25.0 * self.draw_citizen(cid, "busk_stay"),
            });
        }
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::StreetBuskerCluster,
            started_s: time_s,
            max_duration_s: 95.0,
            body: ActiveStoryBody::StreetBuskerCluster(BuskerClusterState {
                anchor_pos,
                anchor_normal,
                busker_id,
                listeners,
                chatter_timer_s: 4.5,
                dispersing_for_rain: false,
                disperse_elapsed_s: 0.0,
                applause_turn: 0,
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.buskers_spawned += 1;
        true
    }

    fn try_spawn_jogger_meetup(
        &mut self,
        time_s: f64,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::JoggerOrDogMeetup) >= 2 {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let mut chosen: Option<(CitizenId, CitizenId, P2)> = None;

        for &i in &self.sorted_indices {
            let a = &citizens[i];
            if !self.is_story_eligible(a, time_s, ctx.focus_pos) {
                continue;
            }
            let a_active =
                a.has_dog || a.speed >= 2.0 || self.street_role(a) == StreetRole::JoggerOrWalker;
            if !a_active {
                continue;
            }
            self.grid.query_radius(a.pos, 6.2, citizens, &mut query);
            for &j in &query {
                let b = &citizens[j];
                if b.id <= a.id
                    || !self.is_story_eligible(b, time_s, ctx.focus_pos)
                    || a.rival_ids.contains(&b.id)
                    || b.rival_ids.contains(&a.id)
                {
                    continue;
                }
                let b_active = b.has_dog
                    || b.speed >= 2.0
                    || self.street_role(b) == StreetRole::JoggerOrWalker
                    || a.friend_ids.contains(&b.id);
                if b_active {
                    let mid = [(a.pos[0] + b.pos[0]) * 0.5, (a.pos[1] + b.pos[1]) * 0.5];
                    chosen = Some((a.id, b.id, mid));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        self.query_scratch = query;

        let Some((citizen_a, citizen_b, anchor_pos)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::JoggerOrDogMeetup,
            started_s: time_s,
            max_duration_s: 18.0,
            body: ActiveStoryBody::JoggerOrDogMeetup(MeetupState {
                anchor_pos,
                citizen_a,
                citizen_b,
                turn_index: 0,
                turn_timer_s: 0.0,
                farewell: false,
                farewell_elapsed_s: 0.0,
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.meetups_spawned += 1;
        true
    }

    fn try_spawn_corner_hangout(
        &mut self,
        time_s: f64,
        rain: f32,
        ctx: &StoryStepContext<'_>,
        citizens: &[StoryCitizenInput],
    ) -> bool {
        if self.count_kind(StoryKind::CornerHangout) >= 2 || rain >= 0.65 {
            return false;
        }
        let mut query = std::mem::take(&mut self.query_scratch);
        let mut chosen: Option<(P2, P2, Vec<CitizenId>)> = None;

        for &i in &self.sorted_indices {
            let lead = &citizens[i];
            if !self.is_story_eligible(lead, time_s, ctx.focus_pos) {
                continue;
            }
            let role = self.street_role(lead);
            if role != StreetRole::CornerRegular
                && lead.friend_ids.is_empty()
                && lead.personality.sociability < 0.42
            {
                continue;
            }

            self.grid.query_radius(lead.pos, 13.0, citizens, &mut query);
            let mut group = vec![lead.id];
            for &j in &query {
                if group.len() >= 4 {
                    break;
                }
                let c = &citizens[j];
                if c.id == lead.id || !self.is_story_eligible(c, time_s, ctx.focus_pos) {
                    continue;
                }
                let rival = group.iter().any(|&gid| {
                    c.rival_ids.contains(&gid)
                        || Self::find_citizen(&self.sorted_indices, citizens, gid)
                            .is_some_and(|g| g.rival_ids.contains(&c.id))
                });
                if rival {
                    continue;
                }
                let friend = group.iter().any(|&gid| c.friend_ids.contains(&gid));
                if friend || c.personality.sociability >= 0.35 || self.street_role(c) == StreetRole::CornerRegular {
                    group.push(c.id);
                }
            }

            if group.len() >= 2 {
                let (anchor_pos, anchor_normal) = best_anchor_near(
                    ctx.anchors,
                    lead.pos,
                    12.0,
                    &[AnchorKind::SidewalkCorner, AnchorKind::Storefront, AnchorKind::Awning],
                )
                .map(|a| (a.pos, a.normal))
                .unwrap_or((lead.pos, [lead.yaw.sin(), lead.yaw.cos()]));
                chosen = Some((anchor_pos, safe_unit(anchor_normal, [0.0, 1.0]), group));
                break;
            }
        }
        self.query_scratch = query;

        let Some((anchor_pos, anchor_normal, group_ids)) = chosen else {
            return false;
        };
        let id = self.alloc_story_id();
        let mut members = Vec::with_capacity(group_ids.len());
        let mut has_smoker = false;
        for (slot_idx, cid) in group_ids.into_iter().enumerate() {
            let is_wall_leaner = slot_idx < 2;
            let smoker_roll = self.draw_citizen(cid, "smoker_pref");
            let is_smoker = smoker_roll < 0.42 || (!has_smoker && slot_idx == 0);
            if is_smoker {
                has_smoker = true;
            }
            members.push(HangoutMember {
                citizen_id: cid,
                slot_pos: hangout_slot_pos(anchor_pos, anchor_normal, slot_idx),
                is_wall_leaner,
                is_smoker,
                smoke_period_s: 7.5 + 2.0 * self.draw_citizen(cid, "smoke_per"),
                smoke_offset_s: 6.0 * self.draw_citizen(cid, "smoke_off"),
                coffee_period_s: 11.0 + 3.5 * self.draw_citizen(cid, "coffee_per"),
                coffee_offset_s: 7.0 * self.draw_citizen(cid, "coffee_off"),
            });
        }
        let dur = 50.0 + 40.0 * self.draw_story(id, 0, "hangout_dur");
        self.stories.push(ActiveStory {
            id,
            kind: StoryKind::CornerHangout,
            started_s: time_s,
            max_duration_s: dur,
            body: ActiveStoryBody::CornerHangout(CornerHangoutState {
                anchor_pos,
                anchor_normal,
                members,
                speaker_idx: 0,
                turn_index: 0,
                turn_timer_s: 2.5,
                next_turn_s: 3.6,
                greeted_passersby: BTreeSet::new(),
                rain_shortened: false,
            }),
        });
        self.stats.stories_spawned += 1;
        self.stats.hangouts_spawned += 1;
        true
    }
}

// ---------------------------------------------------------------------------
// Pure Geometry & Layout Helpers
// ---------------------------------------------------------------------------

#[inline]
fn dist2(a: P2, b: P2) -> f64 {
    let dx = a[0] - b[0];
    let dz = a[1] - b[1];
    dx * dx + dz * dz
}

#[inline]
fn dist(a: P2, b: P2) -> f64 {
    geom::hypot(a[0] - b[0], a[1] - b[1])
}

#[inline]
fn safe_unit(v: P2, fallback: P2) -> P2 {
    let len = geom::hypot(v[0], v[1]);
    if len > 1e-6 && len.is_finite() {
        [v[0] / len, v[1] / len]
    } else {
        fallback
    }
}

fn best_anchor_near(
    anchors: &[StoryAnchor],
    pos: P2,
    max_radius_m: f64,
    kinds: &[AnchorKind],
) -> Option<StoryAnchor> {
    let mut best: Option<(f64, StoryAnchor)> = None;
    let max_r2 = max_radius_m * max_radius_m;
    for &a in anchors {
        if !kinds.contains(&a.kind) {
            continue;
        }
        let d2 = dist2(pos, a.pos);
        if d2 <= max_r2 && best.is_none_or(|(bd2, _)| d2 < bd2) {
            best = Some((d2, a));
        }
    }
    best.map(|(_, a)| a)
}

/// Arrange 2–4 corner hangout members: first 2 leaning along the wall, next 2 in a semicircle in front.
fn hangout_slot_pos(anchor: P2, normal: P2, slot_idx: usize) -> P2 {
    let n = safe_unit(normal, [0.0, 1.0]);
    let right = [n[1], -n[0]];
    match slot_idx {
        0 => [anchor[0] - right[0] * 0.65 + n[0] * 0.25, anchor[1] - right[1] * 0.65 + n[1] * 0.25],
        1 => [anchor[0] + right[0] * 0.65 + n[0] * 0.25, anchor[1] + right[1] * 0.65 + n[1] * 0.25],
        2 => [anchor[0] - right[0] * 0.55 + n[0] * 1.65, anchor[1] - right[1] * 0.55 + n[1] * 1.65],
        _ => [anchor[0] + right[0] * 0.55 + n[0] * 1.65, anchor[1] + right[1] * 0.55 + n[1] * 1.65],
    }
}

/// Arrange 2–5 busker audience listeners on a natural plaza semicircle 2.8–3.8 m in front of the performer.
fn busker_audience_slot(anchor: P2, normal: P2, slot_idx: usize) -> P2 {
    let n = safe_unit(normal, [0.0, 1.0]);
    let right = [n[1], -n[0]];
    let angles: [f64; 5] = [-0.82, -0.40, 0.0, 0.40, 0.82];
    let radii: [f64; 5] = [3.1, 2.85, 3.0, 2.9, 3.25];
    let idx = slot_idx % angles.len();
    let ang = angles[idx];
    let r = radii[idx];
    let fwd = ang.cos() * r;
    let lat = ang.sin() * r;
    [anchor[0] + n[0] * fwd + right[0] * lat, anchor[1] + n[1] * fwd + right[1] * lat]
}

#[allow(clippy::too_many_arguments)]
fn brawl_dir(
    citizen_id: CitizenId,
    story_id: StoryId,
    role: StoryRole,
    pose_hint: StoryPoseHint,
    target_pos: P2,
    face_pos: P2,
    speed_scale: f32,
    hold_position: bool,
    escalation_level: u8,
    action_phase: f32,
) -> StoryDirective {
    StoryDirective {
        citizen_id,
        story_id,
        story_kind: StoryKind::NpcFrictionAndBrawl,
        role,
        pose_hint,
        target_pos,
        face_pos,
        speed_scale,
        hold_position,
        smoke_phase: 0.0,
        escalation_level,
        action_phase: action_phase.clamp(0.0, 1.0),
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn volatile_personality() -> Personality {
        Personality { sociability: 0.30, patience: 0.12, volatility: 0.92, punctuality: 0.40 }
    }

    fn friendly_personality() -> Personality {
        Personality { sociability: 0.82, patience: 0.78, volatility: 0.15, punctuality: 0.55 }
    }

    fn step_kinematics(citizens: &mut [StoryCitizenInput], out: &StoryStepOutput, dt: f64) {
        for c in citizens.iter_mut() {
            if let Some(d) = out.directive_for(c.id) {
                if !d.hold_position && d.speed_scale > 0.0 {
                    let dx = d.target_pos[0] - c.pos[0];
                    let dz = d.target_pos[1] - c.pos[1];
                    let dist_m = geom::hypot(dx, dz);
                    let step_m = (1.35 * (d.speed_scale as f64) * dt).min(dist_m);
                    if dist_m > 1e-4 {
                        c.pos[0] += (dx / dist_m) * step_m;
                        c.pos[1] += (dz / dist_m) * step_m;
                        c.yaw = dx.atan2(dz);
                    }
                }
            }
        }
    }

    #[test]
    fn off_parity_disabled_returns_empty_zero_cost_output() {
        let mut dir = StoryDirector::default();
        assert!(!dir.is_enabled());
        let mut dir_explicit = StoryDirector::new(42, false);
        assert!(!dir_explicit.is_enabled());

        let citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [1.0, 1.0],
                personality: volatile_personality(),
                rival_ids: vec![2],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [2.0, 1.0],
                personality: volatile_personality(),
                rival_ids: vec![1],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 3,
                pos: [5.0, 2.0],
                is_unhoused: true,
                ..Default::default()
            },
        ];

        for tick in 0..120 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.8,
                hour_of_day: 15.0,
                anchors: &[],
            };
            let out_a = dir.step(&ctx, &citizens);
            let out_b = dir_explicit.step(&ctx, &citizens);
            assert!(out_a.is_empty());
            assert!(out_b.is_empty());
        }
        assert_eq!(dir.stats().stories_spawned, 0);
        assert_eq!(dir.active_story_count(), 0);
    }

    #[test]
    fn determinism_across_identical_seeds_and_shuffled_inputs() {
        let make_crowd = || {
            vec![
                StoryCitizenInput {
                    id: 10,
                    pos: [2.0, 3.0],
                    personality: friendly_personality(),
                    friend_ids: vec![11, 12],
                    ..Default::default()
                },
                StoryCitizenInput {
                    id: 11,
                    pos: [3.2, 3.5],
                    personality: friendly_personality(),
                    friend_ids: vec![10, 12],
                    ..Default::default()
                },
                StoryCitizenInput {
                    id: 12,
                    pos: [2.5, 4.4],
                    personality: friendly_personality(),
                    friend_ids: vec![10, 11],
                    ..Default::default()
                },
                StoryCitizenInput {
                    id: 20,
                    pos: [-12.0, 5.0],
                    personality: volatile_personality(),
                    rival_ids: vec![21],
                    ..Default::default()
                },
                StoryCitizenInput {
                    id: 21,
                    pos: [-10.8, 5.2],
                    personality: volatile_personality(),
                    rival_ids: vec![20],
                    ..Default::default()
                },
                StoryCitizenInput {
                    id: 30,
                    pos: [16.0, -4.0],
                    is_unhoused: true,
                    ..Default::default()
                },
            ]
        };

        let mut d1 = StoryDirector::new(777, true);
        let mut d2 = StoryDirector::new(777, true);
        let mut c1 = make_crowd();
        let mut c2 = make_crowd();
        c2.reverse(); // Reversed input order must yield bit-for-bit identical output!

        let anchors = [
            StoryAnchor::new([2.0, 3.0], [0.0, 1.0], AnchorKind::SidewalkCorner),
            StoryAnchor::new([18.0, -4.0], [1.0, 0.0], AnchorKind::Awning),
        ];

        for tick in 0..80 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: if tick >= 40 { 0.45 } else { 0.0 },
                hour_of_day: 16.0,
                anchors: &anchors,
            };
            let o1 = d1.step(&ctx, &c1);
            let o2 = d2.step(&ctx, &c2);
            assert_eq!(o1, o2, "diverged at tick {tick}");
            step_kinematics(&mut c1, &o1, 0.25);
            step_kinematics(&mut c2, &o2, 0.25);
        }
        assert_eq!(d1.stats(), d2.stats());
        assert!(d1.stats().stories_spawned >= 2);
    }

    #[test]
    fn corner_hangout_forms_smokes_and_builds_friendship_and_greets_passerby() {
        let mut dir = StoryDirector::new(101, true);
        let mut citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.0, 0.0],
                personality: friendly_personality(),
                friend_ids: vec![2],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [1.5, 0.5],
                personality: friendly_personality(),
                friend_ids: vec![1],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 3,
                pos: [0.8, 2.0],
                personality: friendly_personality(),
                ..Default::default()
            },
            // Stranger walking past the corner later.
            StoryCitizenInput {
                id: 99,
                pos: [18.0, 2.0],
                personality: Personality { sociability: 0.50, patience: 0.60, volatility: 0.15, punctuality: 0.50 },
                ..Default::default()
            },
        ];
        let anchors = [StoryAnchor::new([0.0, 0.0], [0.0, 1.0], AnchorKind::SidewalkCorner)];

        let mut saw_hangout = false;
        let mut saw_wall_lean = false;
        let mut saw_coffee_sip = false;
        let mut smoke_phases = Vec::new();
        let mut internal_affinity_sum = 0.0f32;
        let mut passerby_familiarity_sum = 0.0f32;
        let mut saw_hangout_dialogue = false;

        for tick in 0..160 {
            let t = tick as f64 * 0.25;
            // Walk stranger #99 right past the corner around t = 8..16 s.
            if (8.0..=16.0).contains(&t) {
                citizens[3].pos = [2.5, 2.2];
            }
            let ctx = StoryStepContext {
                time_s: t,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 17.5,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                if d.story_kind == StoryKind::CornerHangout {
                    saw_hangout = true;
                    if d.pose_hint == StoryPoseHint::WallLean {
                        saw_wall_lean = true;
                    }
                    if d.pose_hint == StoryPoseHint::CoffeeSip {
                        saw_coffee_sip = true;
                    }
                    if d.pose_hint == StoryPoseHint::SmokePuff {
                        assert!((0.0..1.0).contains(&d.smoke_phase));
                        smoke_phases.push(d.smoke_phase);
                    }
                }
            }
            for ev in &out.events {
                match ev {
                    StoryEvent::DialogueCue { topic_hint, .. }
                        if matches!(topic_hint, StoryTopicHint::CornerHangout | StoryTopicHint::SmokeBreak) =>
                    {
                        saw_hangout_dialogue = true;
                    }
                    StoryEvent::RelationshipDelta { a, b, affinity_delta, familiarity_delta, .. } => {
                        if (*a == 99 || *b == 99) && *familiarity_delta > 0.0 {
                            passerby_familiarity_sum += *familiarity_delta;
                        } else if *affinity_delta > 0.0 {
                            internal_affinity_sum += *affinity_delta;
                        }
                    }
                    _ => {}
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }

        assert!(saw_hangout, "CornerHangout must form");
        assert!(saw_wall_lean, "WallLeaner should lean on corner wall");
        assert!(saw_coffee_sip, "Non-smoker hangout member should sip coffee");
        assert!(saw_hangout_dialogue, "CornerHangout should emit multi-turn dialogue");
        assert!(
            smoke_phases.iter().any(|&p| p < 0.35) && smoke_phases.iter().any(|&p| p > 0.60),
            "Smoker should progress through inhale and exhale smoke_phase: count={}",
            smoke_phases.len()
        );
        assert!(internal_affinity_sum > 0.15, "Friends should gain affinity: {internal_affinity_sum}");
        assert!(passerby_familiarity_sum > 0.05, "Passing stranger should be greeted and gain familiarity");
    }

    #[test]
    fn npc_friction_and_brawl_full_escalation_ladder_and_heterogeneous_witnesses() {
        let mut cfg = StoryConfig::default();
        cfg.armed_standoff_chance = 0.0; // Exercise full FistfightBrawl path deterministically.
        let mut dir = StoryDirector::with_config(202, true, cfg);

        let mut citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.0, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![2],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [1.4, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![1],
                ..Default::default()
            },
            // 4 nearby witnesses to test heterogeneous reaction split!
            StoryCitizenInput::simple(10, 202, [6.0, 2.0]),
            StoryCitizenInput::simple(11, 202, [-6.0, 3.0]),
            StoryCitizenInput::simple(12, 202, [3.0, -7.0]),
            StoryCitizenInput::simple(13, 202, [-4.0, -6.5]),
        ];

        let mut seen_levels = BTreeSet::new();
        let mut seen_poses = BTreeSet::new();
        let mut seen_witness_roles = BTreeSet::new();
        let mut witness_911_count = 0usize;
        let mut gossip_count = 0usize;
        let mut max_commotion = 0.0f32;

        for tick in 0..160 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 20.0,
                anchors: &[],
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                if d.story_kind == StoryKind::NpcFrictionAndBrawl {
                    seen_levels.insert(d.escalation_level);
                    seen_poses.insert(d.pose_hint);
                    if matches!(
                        d.role,
                        StoryRole::Bystander911
                            | StoryRole::BystanderFilm
                            | StoryRole::BystanderIntervene
                            | StoryRole::BystanderScatter
                    ) {
                        seen_witness_roles.insert(d.role);
                    }
                }
            }
            for ev in &out.events {
                match ev {
                    StoryEvent::Witness911 { crime_label, severity, .. } => {
                        assert_eq!(*crime_label, "street_brawl");
                        assert!(*severity >= 0.75);
                        witness_911_count += 1;
                    }
                    StoryEvent::GossipSeed { summary_tag, .. } => {
                        assert_eq!(*summary_tag, "npc_street_brawl");
                        gossip_count += 1;
                    }
                    StoryEvent::Commotion { severity, .. } => {
                        max_commotion = max_commotion.max(*severity);
                    }
                    _ => {}
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }

        for lvl in 0..=4 {
            assert!(seen_levels.contains(&lvl), "missing escalation level {lvl}, got {seen_levels:?}");
        }
        assert!(seen_poses.contains(&StoryPoseHint::BrawlGuard));
        assert!(seen_poses.contains(&StoryPoseHint::BrawlWindup));
        assert!(seen_poses.contains(&StoryPoseHint::BrawlStrike));
        assert!(seen_poses.contains(&StoryPoseHint::ShoveRecoil));
        assert!(seen_poses.contains(&StoryPoseHint::StumbleBack));
        assert!(seen_poses.contains(&StoryPoseHint::Dial911));
        assert!(seen_poses.contains(&StoryPoseHint::FilmPhone));
        assert!(seen_witness_roles.len() >= 3, "expected heterogeneous witness roles, got {seen_witness_roles:?}");
        assert!(witness_911_count >= 1, "expected Witness911 call");
        assert!(gossip_count >= 1, "expected GossipSeed emission");
        assert!(max_commotion >= 0.80, "expected high commotion during brawl");
        assert_eq!(dir.active_story_count(), 0, "brawl must conclude cleanly without deadlock");
    }

    #[test]
    fn rare_armed_standoff_emits_max_commotion_and_scatters_bystanders() {
        let mut cfg = StoryConfig::default();
        cfg.armed_standoff_chance = 1.0; // Force rare branch for verification.
        let mut dir = StoryDirector::with_config(303, true, cfg);

        let mut citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.0, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![2],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [1.5, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![1],
                ..Default::default()
            },
            StoryCitizenInput::simple(10, 303, [5.0, 2.0]),
            StoryCitizenInput::simple(11, 303, [-5.0, 2.0]),
        ];

        let mut saw_max_commotion = false;
        let mut saw_armed_911 = false;
        let mut saw_scatter = false;
        let mut saw_brandish = false;

        for tick in 0..140 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 23.0,
                anchors: &[],
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                if d.pose_hint == StoryPoseHint::BrandishThreat {
                    saw_brandish = true;
                }
                if d.role == StoryRole::BystanderScatter {
                    saw_scatter = true;
                }
            }
            for ev in &out.events {
                if let StoryEvent::Commotion { severity, .. } = ev {
                    if *severity >= 0.999 {
                        saw_max_commotion = true;
                    }
                }
                if let StoryEvent::Witness911 { crime_label, severity, .. } = ev {
                    if *crime_label == "armed_standoff" && *severity >= 0.999 {
                        saw_armed_911 = true;
                    }
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }

        assert!(saw_brandish, "expected BrandishThreat pose");
        assert!(saw_max_commotion, "ArmedStandoff must emit commotion severity 1.0");
        assert!(saw_scatter, "bystanders must scatter on armed standoff");
        assert!(saw_armed_911, "expected 911 report for armed_standoff");
        assert_eq!(dir.stats().armed_standoffs_spawned, 1);
    }

    #[test]
    fn busker_cluster_forms_and_disperses_cleanly_on_rain_onset() {
        let mut dir = StoryDirector::new(404, true);
        let anchors = [StoryAnchor::new([0.0, 0.0], [0.0, 1.0], AnchorKind::PlazaEdge)];
        let mut citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.2, 0.1],
                personality: friendly_personality(),
                occupation: Occupation::Student,
                ..Default::default()
            },
            StoryCitizenInput { id: 2, pos: [1.0, 3.0], personality: friendly_personality(), ..Default::default() },
            StoryCitizenInput { id: 3, pos: [-1.0, 3.2], personality: friendly_personality(), ..Default::default() },
            StoryCitizenInput { id: 4, pos: [2.0, 2.8], personality: friendly_personality(), ..Default::default() },
        ];

        let mut saw_busker_play = false;
        let mut saw_audience_clap = false;

        // Dry weather: busker cluster forms and performs.
        for tick in 0..40 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 13.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                if d.story_kind == StoryKind::StreetBuskerCluster {
                    if d.pose_hint == StoryPoseHint::BuskerPlay {
                        saw_busker_play = true;
                    }
                    if d.pose_hint == StoryPoseHint::AudienceClap {
                        saw_audience_clap = true;
                    }
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }
        assert!(saw_busker_play, "Busker must play in dry plaza");
        assert!(saw_audience_clap, "Audience must clap/sway in dry plaza");
        assert_eq!(dir.count_kind(StoryKind::StreetBuskerCluster), 1);

        // Rain starts (>= 0.25): busker packs up and audience disperses cleanly within 2.5 s!
        let mut saw_rain_packup_dialogue = false;
        for tick in 40..60 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.40,
                hour_of_day: 13.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            for ev in &out.events {
                if let StoryEvent::DialogueCue { text_context, .. } = ev {
                    if text_context.contains("busker_pack_up_for_rain") {
                        saw_rain_packup_dialogue = true;
                    }
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }
        assert!(saw_rain_packup_dialogue, "Busker should announce packing up for rain");
        assert_eq!(
            dir.count_kind(StoryKind::StreetBuskerCluster),
            0,
            "Busker cluster must disperse cleanly in rain"
        );
    }

    #[test]
    fn unhoused_resident_seeks_awning_shelter_in_rain_and_has_respectful_exchange() {
        let mut dir = StoryDirector::new(505, true);
        let awning_pos = [8.0, 2.0];
        let anchors = [
            StoryAnchor::new([0.0, 0.0], [0.0, 1.0], AnchorKind::PlazaEdge),
            StoryAnchor::new(awning_pos, [0.0, 1.0], AnchorKind::Awning),
        ];
        let mut citizens = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.2, 0.2],
                is_unhoused: true,
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [1.8, 0.6],
                personality: friendly_personality(),
                ..Default::default()
            },
        ];

        let mut saw_exchange = false;
        let mut saw_positive_delta = false;

        // Dry phase: rests near plaza and has respectful brief exchange with compassionate passerby.
        for tick in 0..32 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 11.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            for ev in &out.events {
                if let StoryEvent::DialogueCue { topic_hint: StoryTopicHint::UnhousedExchange, .. } = ev {
                    saw_exchange = true;
                }
                if let StoryEvent::RelationshipDelta { affinity_delta, grievance_delta, .. } = ev {
                    if *affinity_delta > 0.0 && *grievance_delta == 0.0 {
                        saw_positive_delta = true;
                    }
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }
        assert!(saw_exchange, "Unhoused resident should have respectful passerby exchange");
        assert!(saw_positive_delta, "Compassionate exchange should yield positive affinity and zero grievance");

        // Rain begins (0.35 >= 0.25): unhoused resident proactively walks to awning and sits sheltered.
        let mut sought_awning = false;
        let mut arrived_sheltered = false;
        for tick in 32..100 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.35,
                hour_of_day: 11.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            if let Some(UnhousedState::SeekingRainShelter { shelter_pos, arrived, .. }) =
                dir.unhoused_state(1)
            {
                if dist(shelter_pos, awning_pos) < 0.05 {
                    sought_awning = true;
                }
                if arrived {
                    arrived_sheltered = true;
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }

        assert!(sought_awning, "Unhoused resident must target nearest Awning anchor in rain");
        assert!(arrived_sheltered, "Unhoused resident must reach awning shelter and rest");
        assert!(dist(citizens[0].pos, awning_pos) < 1.2);
        assert!(dir.stats().unhoused_shelter_seeks >= 1);
    }

    #[test]
    fn petty_theft_chase_and_road_rage_and_jogger_meetup_lifecycle() {
        let mut dir = StoryDirector::new(606, true);
        let anchors = [StoryAnchor::new([0.0, 0.0], [0.0, 1.0], AnchorKind::MarketEntrance)];

        // Scene 1: Petty theft near MarketEntrance + chaser + 911 witness.
        let mut theft_crowd = vec![
            StoryCitizenInput {
                id: 1,
                pos: [0.5, 0.5],
                personality: volatile_personality(),
                occupation: Occupation::Unemployed,
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [1.5, 0.8],
                personality: friendly_personality(),
                ..Default::default()
            },
            StoryCitizenInput {
                id: 3,
                pos: [4.5, 1.0],
                personality: friendly_personality(),
                ..Default::default()
            },
            StoryCitizenInput::simple(4, 606, [-5.0, 2.0]),
        ];

        let mut saw_theft = false;
        let mut saw_chaser = false;
        let mut saw_theft_911 = false;
        for tick in 0..110 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 15.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &theft_crowd);
            for d in &out.directives {
                if d.story_kind == StoryKind::PettyTheftChase {
                    saw_theft = true;
                    if d.role == StoryRole::Chaser {
                        saw_chaser = true;
                    }
                }
            }
            for ev in &out.events {
                if let StoryEvent::Witness911 { crime_label: "petty_theft_snatch", .. } = ev {
                    saw_theft_911 = true;
                }
            }
            step_kinematics(&mut theft_crowd, &out, 0.25);
        }
        assert!(saw_theft, "PettyTheftChase must spawn near market");
        assert!(saw_chaser, "Expected vocal victim or good-samaritan chaser");
        assert!(saw_theft_911, "Expected bystander 911 report for petty theft");
        assert_eq!(dir.count_kind(StoryKind::PettyTheftChase), 0, "PettyTheftChase must terminate cleanly");

        // Scene 2: RoadRageSpat + JoggerOrDogMeetup concurrently.
        let mut dir2 = StoryDirector::new(607, true);
        let mut crowd2 = vec![
            StoryCitizenInput {
                id: 50,
                pos: [0.0, 0.0],
                in_vehicle: true,
                speed: 0.2,
                occupation: Occupation::DeliveryDriver,
                personality: volatile_personality(),
                ..Default::default()
            },
            StoryCitizenInput {
                id: 51,
                pos: [2.5, 0.5],
                personality: Personality { sociability: 0.4, patience: 0.25, volatility: 0.65, punctuality: 0.5 },
                ..Default::default()
            },
            StoryCitizenInput {
                id: 60,
                pos: [20.0, 0.0],
                has_dog: true,
                personality: friendly_personality(),
                ..Default::default()
            },
            StoryCitizenInput {
                id: 61,
                pos: [22.0, 0.5],
                speed: 2.6,
                personality: friendly_personality(),
                ..Default::default()
            },
        ];
        let mut saw_road_rage = false;
        let mut saw_meetup = false;
        for tick in 0..120 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [10.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 9.0,
                anchors: &[],
            };
            let out = dir2.step(&ctx, &crowd2);
            for d in &out.directives {
                if d.story_kind == StoryKind::RoadRageSpat {
                    saw_road_rage = true;
                }
                if d.story_kind == StoryKind::JoggerOrDogMeetup {
                    saw_meetup = true;
                }
            }
            step_kinematics(&mut crowd2, &out, 0.25);
        }
        assert!(saw_road_rage, "RoadRageSpat must spawn");
        assert!(saw_meetup, "JoggerOrDogMeetup must spawn");
        assert_eq!(dir2.active_story_count(), 0, "Both stories must clean up cleanly");
    }

    #[test]
    fn violent_brawl_dissolves_nearby_corner_hangout_into_witnesses() {
        let mut cfg = StoryConfig::default();
        cfg.armed_standoff_chance = 0.0;
        let mut dir = StoryDirector::with_config(808, true, cfg);
        let anchors = [StoryAnchor::new([5.0, 1.0], [0.0, 1.0], AnchorKind::SidewalkCorner)];
        let mut citizens = vec![
            // Hangout trio 5 m away from two rivals.
            StoryCitizenInput {
                id: 1,
                pos: [5.0, 1.0],
                personality: friendly_personality(),
                friend_ids: vec![2, 3],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 2,
                pos: [6.0, 1.2],
                personality: friendly_personality(),
                friend_ids: vec![1, 3],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 3,
                pos: [5.5, 2.2],
                personality: friendly_personality(),
                friend_ids: vec![1, 2],
                ..Default::default()
            },
            // Two volatile rivals nearby.
            StoryCitizenInput {
                id: 20,
                pos: [0.0, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![21],
                ..Default::default()
            },
            StoryCitizenInput {
                id: 21,
                pos: [1.3, 0.0],
                personality: volatile_personality(),
                rival_ids: vec![20],
                ..Default::default()
            },
        ];

        let mut hangout_was_active = false;
        let mut former_hangout_member_witnessed = false;

        for tick in 0..120 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [3.0, 1.0],
                rain_intensity: 0.0,
                hour_of_day: 19.0,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                if d.story_kind == StoryKind::CornerHangout && matches!(d.citizen_id, 1..=3) {
                    hangout_was_active = true;
                }
                if d.story_kind == StoryKind::NpcFrictionAndBrawl
                    && matches!(d.citizen_id, 1..=3)
                    && matches!(
                        d.role,
                        StoryRole::Bystander911
                            | StoryRole::BystanderFilm
                            | StoryRole::BystanderIntervene
                            | StoryRole::BystanderScatter
                    )
                {
                    former_hangout_member_witnessed = true;
                }
            }
            step_kinematics(&mut citizens, &out, 0.25);
        }

        assert!(hangout_was_active, "CornerHangout must initially form");
        assert!(
            former_hangout_member_witnessed,
            "Hangout members must dissolve and react as witnesses when nearby brawl turns physical"
        );
    }

    #[test]
    fn ten_minute_200_citizen_endurance_has_zero_stuck_stories_and_bounded_concurrency() {
        let mut dir = StoryDirector::new(909, true);
        let anchors = [
            StoryAnchor::new([10.0, 10.0], [0.0, 1.0], AnchorKind::SidewalkCorner),
            StoryAnchor::new([-15.0, 12.0], [1.0, 0.0], AnchorKind::PlazaEdge),
            StoryAnchor::new([22.0, -8.0], [0.0, -1.0], AnchorKind::Awning),
            StoryAnchor::new([-20.0, -18.0], [1.0, 0.0], AnchorKind::MarketEntrance),
            StoryAnchor::new([0.0, -25.0], [0.0, 1.0], AnchorKind::Underpass),
        ];

        // 200 diverse San Francisco street citizens around focus.
        let mut citizens = Vec::with_capacity(200);
        for i in 0..200u32 {
            let angle = (i as f64) * 2.399963229728653; // Golden angle spread
            let r = 2.0 + ((i % 40) as f64) * 1.4;
            let mut c = StoryCitizenInput::simple(i + 1, 909, [angle.cos() * r, angle.sin() * r]);
            c.is_unhoused = i % 25 == 0;
            c.in_vehicle = !c.is_unhoused && i % 19 == 0;
            c.speed = if c.in_vehicle { 0.4 } else if i % 11 == 0 { 2.4 } else { 1.25 };
            c.has_dog = !c.is_unhoused && !c.in_vehicle && i % 17 == 0;
            if i % 7 == 0 {
                c.occupation = Occupation::Unemployed;
            } else if i % 7 == 1 {
                c.occupation = Occupation::Student;
            } else if i % 7 == 2 {
                c.occupation = Occupation::DeliveryDriver;
            }
            if i >= 2 && i % 5 == 0 {
                c.friend_ids.push(i);
            }
            if i >= 4 && i % 29 == 0 {
                c.rival_ids.push(i - 1);
            }
            citizens.push(c);
        }

        // Simulate 10 full minutes (600 seconds at 0.25 s step = 2,400 steps) with weather shifts.
        let dt = 0.25;
        let mut max_seen_concurrent = 0usize;
        let mut longest_story_age_s = 0.0f64;

        for tick in 0..2400 {
            let t = tick as f64 * dt;
            // Rain squall between t = 240..330 s.
            let rain = if (240.0..=330.0).contains(&t) { 0.50 } else { 0.0 };
            let ctx = StoryStepContext {
                time_s: t,
                dt_s: dt,
                focus_pos: [0.0, 0.0],
                rain_intensity: rain,
                hour_of_day: 14.0 + (t / 3600.0) as f32,
                anchors: &anchors,
            };
            let out = dir.step(&ctx, &citizens);
            max_seen_concurrent = max_seen_concurrent.max(dir.active_story_count());
            assert!(
                dir.active_story_count() <= MAX_CONCURRENT_STORIES,
                "exceeded max concurrent stories at t={t}"
            );
            for s in &dir.stories {
                let age = t - s.started_s;
                longest_story_age_s = longest_story_age_s.max(age);
                assert!(age <= s.max_duration_s + dt, "stuck story {} age={age}", s.id);
            }
            for d in &out.directives {
                assert!(d.target_pos[0].is_finite() && d.target_pos[1].is_finite());
                assert!(d.face_pos[0].is_finite() && d.face_pos[1].is_finite());
                assert!(d.speed_scale.is_finite() && d.speed_scale >= 0.0);
                assert!(d.smoke_phase.is_finite() && (0.0..1.0).contains(&d.smoke_phase));
            }
            step_kinematics(&mut citizens, &out, dt);
        }

        let stats = dir.stats();
        assert!(max_seen_concurrent >= 3 && max_seen_concurrent <= MAX_CONCURRENT_STORIES);
        assert!(stats.stories_spawned >= 15, "expected lively story turnover, got {}", stats.stories_spawned);
        assert!(
            stats.stories_completed >= stats.stories_spawned.saturating_sub(MAX_CONCURRENT_STORIES as u64),
            "stories must complete cleanly: spawned={} completed={}",
            stats.stories_spawned,
            stats.stories_completed
        );
        assert!(longest_story_age_s < 115.0, "no story may run forever: max age={longest_story_age_s}");
        assert!(stats.unhoused_shelter_seeks >= 1, "unhoused residents must shelter during rain squall");
    }

    #[test]
    fn unhoused_hurried_passerby_and_disable_toggle_and_nan_guard() {
        let mut dir = StoryDirector::new(1111, true);
        let citizens = vec![
            StoryCitizenInput { id: 1, pos: [0.0, 0.0], is_unhoused: true, ..Default::default() },
            // Hurried passerby (low sociability/patience): polite non-blocking pass-by, zero grievance.
            StoryCitizenInput {
                id: 2,
                pos: [1.8, 0.2],
                personality: Personality { sociability: 0.15, patience: 0.20, volatility: 0.30, punctuality: 0.90 },
                ..Default::default()
            },
            // Non-finite position citizen must be safely ignored without NaN propagation.
            StoryCitizenInput { id: 3, pos: [f64::NAN, 1.0], ..Default::default() },
        ];

        let mut saw_hurried_nod = false;
        for tick in 0..24 {
            let ctx = StoryStepContext {
                time_s: tick as f64 * 0.25,
                dt_s: 0.25,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 8.5,
                anchors: &[],
            };
            let out = dir.step(&ctx, &citizens);
            for d in &out.directives {
                assert!(d.citizen_id != 3, "NaN citizen must be filtered out");
                assert!(d.target_pos[0].is_finite() && d.target_pos[1].is_finite());
            }
            for ev in &out.events {
                if let StoryEvent::DialogueCue { emotion_tag: "polite_hurried", .. } = ev {
                    saw_hurried_nod = true;
                }
                if let StoryEvent::RelationshipDelta { grievance_delta, .. } = ev {
                    assert_eq!(*grievance_delta, 0.0, "unhoused exchange must never generate hostility/caricature");
                }
            }
        }
        assert!(saw_hurried_nod, "expected hurried polite pass-by exchange");
        assert!(dir.is_citizen_in_story(1));

        // Toggling disabled clears all active state cleanly and returns zero-cost empty output.
        dir.set_enabled(false);
        assert!(!dir.is_enabled());
        assert!(!dir.is_citizen_in_story(1));
        assert_eq!(dir.active_story_count(), 0);
        assert!(dir.unhoused_state(1).is_none());
        let ctx = StoryStepContext::default();
        assert!(dir.step(&ctx, &citizens).is_empty());
    }

    #[test]
    fn performance_200_citizens_throughput_report() {
        let mut dir_on = StoryDirector::new(1234, true);
        let mut dir_off = StoryDirector::new(1234, false);
        let anchors = [
            StoryAnchor::new([8.0, 8.0], [0.0, 1.0], AnchorKind::SidewalkCorner),
            StoryAnchor::new([-12.0, 10.0], [1.0, 0.0], AnchorKind::PlazaEdge),
            StoryAnchor::new([18.0, -6.0], [0.0, -1.0], AnchorKind::Awning),
            StoryAnchor::new([-16.0, -14.0], [1.0, 0.0], AnchorKind::MarketEntrance),
        ];
        let mut citizens = Vec::with_capacity(200);
        for i in 0..200u32 {
            let a = (i as f64) * 2.399963229728653;
            let r = 2.0 + ((i % 40) as f64) * 1.3;
            let mut c = StoryCitizenInput::simple(i + 1, 1234, [a.cos() * r, a.sin() * r]);
            c.is_unhoused = i % 25 == 0;
            c.in_vehicle = !c.is_unhoused && i % 20 == 0;
            c.speed = if c.in_vehicle { 0.4 } else { 1.2 };
            if i >= 2 && i % 6 == 0 {
                c.friend_ids.push(i);
            }
            if i >= 4 && i % 31 == 0 {
                c.rival_ids.push(i - 1);
            }
            citizens.push(c);
        }

        let steps = 1000usize;
        let t0 = std::time::Instant::now();
        let mut total_directives = 0usize;
        for tick in 0..steps {
            let ctx = StoryStepContext {
                time_s: tick as f64 * (1.0 / 60.0),
                dt_s: 1.0 / 60.0,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 15.0,
                anchors: &anchors,
            };
            let out = dir_on.step(&ctx, &citizens);
            total_directives += out.directives.len();
        }
        let on_us_per_step = t0.elapsed().as_secs_f64() * 1e6 / (steps as f64);

        let t1 = std::time::Instant::now();
        for tick in 0..10_000usize {
            let ctx = StoryStepContext {
                time_s: tick as f64 * (1.0 / 60.0),
                dt_s: 1.0 / 60.0,
                focus_pos: [0.0, 0.0],
                rain_intensity: 0.0,
                hour_of_day: 15.0,
                anchors: &anchors,
            };
            let out = dir_off.step(&ctx, &citizens);
            assert!(out.is_empty());
        }
        let off_ns_per_step = t1.elapsed().as_secs_f64() * 1e9 / 10_000.0;

        eprintln!(
            "StoryDirector 200-citizen bench: ON={on_us_per_step:.2} us/step (directives={total_directives}), OFF={off_ns_per_step:.1} ns/step"
        );
        assert!(total_directives > 0);
    }
}
