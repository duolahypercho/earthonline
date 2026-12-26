//! Macro Citizen Ledger & Micro-Agent Lifecycle Simulation (`LifeSim`).
//!
//! Combines `eo_data::places::PlaceIndex`, `routing` (footway & lane A*),
//! `parking` (`StallRegistry` under `CaStandards`), `venues` (walkable Bay Market
//! & 21 Beaver interiors + FIFO checkout queues), and `social` (sparse
//! relationship graph, vision/hearing cones, friendly chats & angry conflicts)
//! into a single deterministic citywide life simulation.
//!
//! - Outside the focus bubble (> 360 m), citizens advance analytically on the
//!   world clock at O(1) cost per citizen.
//! - Inside the focus bubble (or when pinned / followed continuously), citizens
//!   materialize smoothly with zero teleportation through Home -> Walk to Car ->
//!   Unlock -> Enter -> Drive A* Route obeying signals -> Park in free stall ->
//!   Exit & Lock -> Walk into Venue / Supermarket -> Shop & Checkout -> Return!

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use eo_data::places::{PlaceId, PlaceIndex, PlaceKind};

use crate::behavior::{
    BehaviorDirective, BehaviorEngine, BehaviorStats, CitizenBehaviorInput, CitizenDrives,
    ExtendedPersonality, MemoryEntry, MemoryKind, PLAYER_ACTOR_ID, ReplanAction,
};
use crate::crime::{
    CarjackOutcome, CrimeCitizenInput, CrimeDialogueKind, CrimeDialogueTrigger, CrimeDirective,
    CrimeDirector, CrimeDispatchOrder, CrimeKind, CrimePoseHint, CrimeStats, CrimeVehicleDirective,
    PlayerAction, ShoveEscalationStage,
};
use crate::dialogue::{
    BargeInKind, CrimeDialogueRequest, DialogueActorInput, DialogueDirector, DialogueEvent,
    DialogueRegister, DialogueStats, DialogueTopic, EMOTION_WHISPERED_911, NpcVoiceProfile,
    StoryDialogueRequest, Witness911Request,
};
use crate::stories::{
    AnchorKind, StoryAnchor, StoryCitizenInput, StoryDirective, StoryDirector, StoryEvent,
    StoryKind, StoryPoseHint, StoryRole, StoryStats, StoryStepContext, StoryTopicHint,
};
use crate::consts::*;
use crate::geom::{self, P2, js_clamp, normalize_angle};
use crate::network::{ControlKind, FootwayId, JunctionId, LaneId, NONE, Network};
use crate::output::*;
use crate::stalls::{ParkingDims, StallId, StallRegistry};
use crate::rng::Key;
use crate::routing::{
    DEFAULT_MAX_EXPANSIONS, FootRoute, FootTransition, LaneRoute, find_footway_route,
    find_lane_route, nearest_footway, nearest_lane, resident_footway_route,
};
use crate::signals::{RED, YELLOW};
use crate::social::{
    GrievanceKind, Personality, SocialActorInput, SocialDirective, SocialEngine, SoundImpulse,
};
use crate::vehicles::{Fleet, NO_LINK, TrafficObstacle, cross_corridor_gap};
use crate::venues::{
    BAY_MARKET_BUILDING_ID, SlotId, SmartSlotKind, VenueEvent, VenueId, VenueKind, VenueRegistry,
    bay_market_layout,
};

mod planner;
mod residency;
mod stations;
pub use planner::PlannerStats;

pub type CitizenId = u32;

/// Focus bubble radius for materializing macro citizens, metres.
pub const MATERIALIZE_RADIUS_M: f64 = 360.0;
/// Hysteresis radius for dematerializing unpinned citizens, metres.
pub const DEMATERIALIZE_RADIUS_M: f64 = 420.0;
/// Automatic continuous-follow pinning radius around focus, metres.
pub const FOLLOW_PIN_RADIUS_M: f64 = 65.0;

/// Base ID offset for resident walkers, vehicles & companion dogs so they never collide with ambient pools.
pub const RESIDENT_WALKER_ID_BASE: u32 = 0x4000_0000;
pub const RESIDENT_VEHICLE_ID_BASE: u32 = 0x5000_0000;
pub const RESIDENT_DOG_ID_BASE: u32 = 0x6000_0000;
/// Base ID offset tagged onto ambient crowd walkers currently on a routed sidewalk (`leg.is_none()`),
/// so resident pedestrians still avoid them while resident cars do not phantom-brake for kerb waiters
/// where OSM sidewalk geometry overlaps a tight corner lane.
pub const AMBIENT_SIDEWALK_PED_BASE: u32 = 0x8000_0000;

/// Exact handoff fraction inside `EnterCar` / `ExitCar` so standing walker and seated driver are mutually exclusive.
pub const ENTER_SEAT_FRAC: f32 = 0.65;
pub const EXIT_SEAT_FRAC: f32 = 0.35;

/// District grid cell edge for incremental neighborhood resident streaming, metres.
const DISTRICT_CELL_M: f64 = 360.0;
/// Maximum active resident cohort in the streaming budget.
pub(crate) const MAX_STREAMED_CITIZENS: usize = 220;
/// Baseline resident slots for opt-in café life. Further households can reuse idle slots.
pub(crate) const MAX_RETAINED_CITIZENS: usize = 2 * MAX_STREAMED_CITIZENS;

/// Socioeconomic tier governing housing match, car ownership/body class, and routine habits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WealthTier {
    Affluent,
    #[default]
    MiddleClass,
    WorkingClass,
    StudentBudget,
}

/// Primary daily role governing schedule hours, venues, and props.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Occupation {
    Executive,
    #[default]
    OfficeWorker,
    Cashier,
    BaristaChef,
    DeliveryDriver,
    NightShiftWorker,
    Student,
    Retiree,
    Homemaker,
    Unemployed,
}

/// Life stage (children use child Rocketbox avatars, attend `School`, never own cars).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AgeGroup {
    #[default]
    Adult,
    Child,
}

/// Persistent biographical & household profile for a citizen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CitizenProfile {
    pub wealth: WealthTier,
    pub occupation: Occupation,
    pub age_group: AgeGroup,
    pub household_id: u32,
    pub parent_id: Option<CitizenId>,
    pub child_id: Option<CitizenId>,
    pub school_place: Option<PlaceId>,
    pub favorite_park: Option<PlaceId>,
    pub has_dog: bool,
    /// (`--npc-stories`; false by default) True when this resident follows humane outdoor
    /// unhoused street routines (plazas, storefronts, awning rain shelter, optional cart).
    pub is_unhoused: bool,
}

/// Leashed companion dog accompanying its owner on neighborhood/park walks.
#[derive(Clone, Copy, Debug)]
pub struct CompanionDog {
    pub walker_id: u32,
    pub pos: P2,
    pub yaw: f64,
    pub speed: f64,
    pub gait: f64,
    pub active: bool,
    /// (`LifeSim::enable_dogs`) What the dog is doing and what it is due to do; left at
    /// its default while the dogs are off.
    pub mind: DogMind,
}

/// Moving pedestrian / player / cart disc passed into predictive local steering.
#[derive(Clone, Copy, Debug)]
pub struct PedObstacle {
    pub id: u32,
    pub pos: P2,
    pub vel: P2,
    pub radius: f64,
    pub is_player: bool,
}

/// Outcome of a player stealing or carjacking an NPC vehicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarTheftOutcome {
    pub vehicle_id: u32,
    pub owner_citizen_id: CitizenId,
    pub was_occupied: bool,
    pub owner_confronts: bool,
    pub witnesses_alerted: usize,
}

#[inline]
fn clamp_arc(arc: f64, length: f64) -> f64 {
    let hi = if length.is_finite() && length > 0.0 { length } else { 0.0 };
    if arc.is_finite() { arc.clamp(0.0, hi) } else { 0.0 }
}

/// One scheduled daily block for a citizen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScheduleBlock {
    /// Start hour in `0.0..24.0`.
    pub start_hour: f64,
    pub place_id: PlaceId,
    pub place_kind: PlaceKind,
    /// True if citizen is working a supermarket cashier shift at this venue.
    pub is_cashier_shift: bool,
    /// True if this block is an active dog-walking outing.
    pub is_dog_walk: bool,
}

/// Persistent vehicle owned by a citizen.
#[derive(Clone, Debug)]
pub struct OwnedVehicle {
    pub vehicle_id: u32,
    pub kind: u8,
    pub body_hint: VehicleBodyHint,
    pub len: f64,
    pub wid: f64,
    pub home_stall: Option<StallId>,
    pub current_stall: Option<StallId>,
    pub pos: P2,
    pub heading: f64,
    pub speed: f64,
    pub travelled: f64,
    pub lane: LaneId,
    pub arc: f64,
    pub braking: bool,
    pub turn_side: i8,
    pub driver_door_open: f32,
    pub passenger_door_open: f32,
    pub lock_flash: bool,
    pub parked: bool,
    pub stop_hold_s: f64,
    pub stop_released: bool,
    pub horn_timer_s: f64,
}

/// Purpose of an outdoor walking leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkPurpose {
    ToPlace(PlaceId),
    ToCar { stall_id: StallId, dest_place: PlaceId },
    Stroll,
    /// Temporary avoidance detour waypoint that cleanly resumes walking to `PlaceId` upon arrival.
    DetourPoint(PlaceId),
}

/// Signal / traffic wait state for a routed resident walker at a street crossing.
#[derive(Clone, Copy, Debug)]
pub struct LifeKerbWait {
    pub signal: JunctionId,
    pub from: P2,
    pub to: P2,
    pub elapsed_s: f64,
}

/// Walkable interior activity stage inside a Tier-1 venue (Bay Market, 21 Beaver, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VenueStage {
    EnterVestibule,
    FetchCart,
    BrowseShelf,
    CheckoutQueue,
    CheckoutRegister,
    CashierDuty,
    LeisureSeat,
    HomeRest,
    ExitVenue,
    /// (`cafe.rs`) in at a cafe's door, the line next
    CafeEnter,
    /// ordered, waiting for the cup
    CafeWait,
    /// at the counter for it
    CafePickup,
    /// (`cafe_life.rs`) at the chair: turning round, then sitting down
    CafeSitDown,
    /// at a table with it, `dwell_s` left
    CafeSeated,
    /// (`cafe_life.rs`) getting up
    CafeStandUp,
    /// the barista's shift
    CafeWork,
}

/// Active micro-simulation state of a citizen.
#[derive(Clone, Debug)]
pub enum CitizenLeg {
    /// A visit on the asset's walkable links, including moving floors.
    Visit(crate::activities::Visit),
    /// Analytical macro state (outside focus bubble) or resting indoors at a Tier-2 portal venue.
    InsidePortal {
        place_id: PlaceId,
        place_kind: PlaceKind,
        /// Fractional progress if analytically commuting between places while unmaterialized.
        macro_dest: Option<PlaceId>,
        macro_progress: f64,
    },
    /// Walking along footways & legal crossings (with final approach to door or curb stall).
    Walking {
        goal: P2,
        purpose: WalkPurpose,
        route: Option<FootRoute>,
        step_idx: usize,
        footway: FootwayId,
        arc: f64,
        dir: i8,
        kerb_wait: Option<LifeKerbWait>,
        crossing_leg: Option<(P2, P2, f64, f64)>, // (from, to, progress_m, total_m)
    },
    /// Unlocking owned parked car at curb/lot stall (keyfob chirp + amber flash).
    UnlockCar {
        stall_id: StallId,
        dest_place: PlaceId,
        timer_s: f64,
    },
    /// Opening driver door and entering car cabin (smoothly steps from curb into driver seat).
    EnterCar {
        stall_id: StallId,
        dest_place: PlaceId,
        start_pos: P2,
        timer_s: f64,
        duration_s: f64,
    },
    /// Smoothly pulling out of curb/lot parking stall into active travel lane (yielding to lane traffic).
    PullOutCar {
        dest_place: PlaceId,
        dest_stall: Option<StallId>,
        route: LaneRoute,
        start_pos: P2,
        start_heading: f64,
        target_pos: P2,
        target_heading: f64,
        timer_s: f64,
        duration_s: f64,
        yield_s: f64,
    },
    /// Driving owned car along deterministic A* `LaneRoute` obeying CA signals, crosswalks & traffic.
    Driving {
        dest_place: PlaceId,
        dest_stall: Option<StallId>,
        route: LaneRoute,
        step_idx: usize,
    },
    /// Pulling smoothly from travel lane into reserved curb/lot parking stall.
    ParkingCar {
        dest_place: PlaceId,
        stall_id: StallId,
        start_pos: P2,
        start_heading: f64,
        timer_s: f64,
        duration_s: f64,
    },
    /// Opening driver door and stepping out onto curb standing point.
    ExitCar {
        dest_place: PlaceId,
        stall_id: StallId,
        timer_s: f64,
        duration_s: f64,
    },
    /// Locking car after exiting (amber double-flash + chirp) before walking into destination.
    LockCar {
        dest_place: PlaceId,
        stall_id: StallId,
        timer_s: f64,
    },
    /// Brief doorway pause (unlocking / opening front door of home, school, or office) before entering.
    EnterBuilding {
        place_id: PlaceId,
        place_kind: PlaceKind,
        door_normal: P2,
        timer_s: f64,
    },
    /// Active reaction to car theft / carjacking (confronting/chasing thief or fleeing in panic),
    /// after which the stranded citizen walks home on foot.
    ReactingToCrime {
        thief_pos: P2,
        confront: bool,
        timer_s: f64,
        duration_s: f64,
    },
    /// Physically walking & interacting inside a Tier-1 walkable venue (supermarket, house, cafe).
    InVenue {
        venue_id: VenueId,
        place_id: PlaceId,
        stage: VenueStage,
        nav_path: Vec<[f64; 3]>,
        nav_idx: usize,
        slot_id: Option<SlotId>,
        dwell_s: f64,
        shelves_left: u8,
        checkout_lane: Option<u16>,
    },
}

/// Persistent resident citizen in the Macro Citizen Ledger.
#[derive(Clone, Debug)]
pub struct Citizen {
    pub id: CitizenId,
    pub walker_id: u32,
    pub home_place: PlaceId,
    pub work_place: PlaceId,
    pub favorite_supermarket: PlaceId,
    pub favorite_cafe: PlaceId,
    pub profile: CitizenProfile,
    pub dog: Option<CompanionDog>,
    pub avatar_override: u16,
    pub hero_candidate: bool,
    pub personality: Personality,
    pub cruise_speed: f64,
    pub schedule: Vec<ScheduleBlock>,
    pub active_block: usize,
    pub owned_car: Option<OwnedVehicle>,
    pub leg: CitizenLeg,
    pub materialized: bool,
    pub pos: P2,
    pub y: f64,
    pub yaw: f64,
    pub speed: f64,
    pub gait: f64,
    pub held_prop: HeldPropKind,
    pub last_social: SocialDirective,
    pub audio_events: u32,
    pub car_audio_events: u32,
}

impl Citizen {
    pub(crate) fn can_receive_wave(&self) -> bool {
        self.materialized && self.pos.iter().all(|v| v.is_finite()) && matches!(
            self.leg,
            CitizenLeg::Walking { .. } | CitizenLeg::InVenue { .. } | CitizenLeg::Visit(_)
                | CitizenLeg::EnterBuilding { .. } | CitizenLeg::UnlockCar { .. }
                | CitizenLeg::LockCar { .. }
        )
    }

    pub(crate) fn must_keep_moving(&self) -> bool {
        matches!(self.leg,
            CitizenLeg::Walking { crossing_leg: Some(_), .. }
                | CitizenLeg::Walking { kerb_wait: Some(_), .. }
                | CitizenLeg::InVenue {
                    stage: VenueStage::ExitVenue | VenueStage::CafeStandUp, ..
                }
        )
    }
}

/// Verification and diagnostic counters for `LifeSim`.
#[derive(Clone, Debug, Default)]
pub struct LifeStats {
    pub trips_started: u64,
    pub trips_completed: u64,
    pub drive_legs_started: u64,
    pub drive_legs_completed: u64,
    pub supermarket_checkouts: u64,
    pub red_entries: u64,
    pub starts_outside_walk: u64,
    pub teleports_detected: u64,
    pub friendly_encounters: u64,
    pub hostile_confrontations: u64,
    pub cars_stolen: u64,
    pub player_bumps: u64,
    /// (`LifeSim::enable_dogs`) The companion dogs' actions begun, by `DogAction as usize`.
    pub dog_actions: [u64; 9],
}

/// A camera's own pin is independent of simulation pins and venue membership.
struct Follow {
    id: CitizenId,
    index: usize,
    ground_y: f64,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct FollowedActivity {
    pub cid: CitizenId,
    pub position: [f64; 3],
    pub speed_m_s: f64,
    pub active_block: usize,
    pub purpose: &'static str,
    pub destination: Option<PlaceId>,
    pub indoors: bool,
}

/// Complete citywide NPC daily life, routing, parking, venue, and social simulation.
pub struct LifeSim {
    follow: Option<Follow>,
    // Explicit live clock edits only. Elapsed seconds still come from the simulation.
    resident_hour_offset: Option<f64>,
    registrations: crate::activities::Registrations,
    boarding: HashMap<u64, Option<CitizenId>>,
    former_drivers: HashMap<CitizenId,u64>,
    pub(crate) after_exit: HashMap<CitizenId, (PlaceId, PlaceKind, P2)>,
    pub seed: u32,
    pub places: Arc<PlaceIndex>,
    pub stalls: StallRegistry,
    pub venues: VenueRegistry,
    pub social: SocialEngine,
    pub citizens: Vec<Citizen>,
    pub pinned_citizens: HashSet<CitizenId>,
    pub enable_routines: bool,
    pub enable_vehicles: bool,
    pub enable_social: bool,
    pub enable_supermarket: bool,
    pub enable_district_streaming: bool,
    /// (`--npc-life` dogs; false by default) The companion dogs act: pee at spots
    /// (`set_dog_spots`), poop, bark, crouch, flip in parks, slide down steep park grass
    /// (`set_dog_ground`), and their owners wait for them. Off, they only heel, as before.
    pub enable_dogs: bool,
    /// (`--npc-behavior`; false by default) Predictive episodic memory, persistent player
    /// relationships, 1.5 s kinematic intent prediction, Boltzmann utility reactions,
    /// continuous cues, and dynamic need-driven routine replanning.
    pub enable_behavior: bool,
    planner: Option<Box<planner::ResidentPlanner>>,
    /// (`--npc-stories`; false by default) Autonomous street stories, corner hangouts,
    /// humane unhoused routines, escalating shove-to-brawl, occupied carjacking,
    /// store robbery, and witness 911 police dispatch.
    pub enable_stories: bool,
    /// (`--npc-raw-dialogue`; false by default) Opt-in gritty street register
    /// (`DialogueRegister::RawStreet`) for heated confrontations.
    pub raw_dialogue: bool,
    /// (`--cafe-life`; false by default) What guests do in a walk-in cafe besides queueing and
    /// drinking (`cafe_life.rs`).
    pub enable_cafe_life: bool,
    pub interactions: crate::interaction::Interactions,
    pub(crate) cafe_decisions: crate::cafe::decision::Decisions,
    pub rain_intensity: f32,
    pub player_pos: Option<[f64; 3]>,
    /// Detached camera position for hearing only. Resident reactions and
    /// physical interactions still use the actual player's position.
    dialogue_listener: Option<[f64; 3]>,
    /// Camera / focus look yaw (radians; `NaN` when undirected) used to prevent runtime
    /// district-streaming and macro-to-micro materialization from popping inside the near view cone.
    pub focus_yaw: f64,
    pub stats: LifeStats,
    prev_confrontations: usize,
    prev_encounters: usize,
    pending_sounds: Vec<SoundImpulse>,
    populated_cells: HashSet<(i32, i32)>,
    // Keep the initial population setting across long focus moves.
    district_population: usize,
    roster: residency::Roster,
    dog_spots: DogSpots,
    dog_ground: Option<DogGroundFn>,
    dog_bark_calls: Vec<P2>,
    /// Per-citizen walking/venue stuck timer (seconds with minimal progress toward target),
    /// driving smooth squeeze-over avoidance and doorway arrival without orbiting.
    walk_stuck_s: HashMap<CitizenId, f64>,
    walk_retry_at: HashMap<CitizenId, f64>,
    walk_searches_left: usize,
    /// Per-resident-vehicle cross-traffic stall timer (seconds stopped for cross-corridor cars).
    drive_stall_s: HashMap<u32, f64>,
    /// (`--npc-behavior`) Predictive behavior engine (inert while `enable_behavior == false`).
    pub(crate) behavior: BehaviorEngine,
    /// (`--npc-behavior` / `--npc-stories`) Spoken dialogue director & voice identity manager.
    pub(crate) dialogue: DialogueDirector,
    /// (`--npc-stories`) Autonomous street stories & unhoused resident director (inert while off).
    stories: StoryDirector,
    /// (`--npc-stories`) Player crime, shove escalation, carjacking, robbery & 911 director (inert while off).
    crime: CrimeDirector,
    /// (`--npc-stories`) Pending 911 / silent-alarm emergency dispatch orders drained by `Region`.
    pending_crime_dispatches: Vec<CrimeDispatchOrder>,
    /// Latest per-citizen `StoryDirective` emitted during the most recent step.
    last_story_directives: HashMap<CitizenId, StoryDirective>,
    /// Latest per-citizen `CrimeDirective` emitted during the most recent step.
    last_crime_directives: HashMap<CitizenId, CrimeDirective>,
    /// Active carjacking evasion boosts per `vehicle_id`: `(evade_speed_mps, remaining_s, evade_heading)`.
    carjack_evade_boosts: HashMap<u32, (f32, f32, f64)>,
    /// Registered passengers riding in occupied resident vehicles (`vehicle_id -> Vec<CitizenId>`).
    vehicle_passengers: HashMap<u32, Vec<CitizenId>>,
    /// Carjacking encounters whose vehicle capture/ejection has already been applied.
    applied_carjack_captures: HashSet<u32>,
    /// Per-citizen story dialogue turn counter for multi-turn story banter progression.
    story_dialogue_turns: HashMap<CitizenId, u8>,
    /// Next synthetic incident ID for `StoryEvent::Witness911` dispatches (disjoint from `CrimeDirector`).
    next_story_911_incident_id: u32,
    /// Most recent simulation clock seen by `LifeSim` (used to evaluate prosodic emphasis overlays).
    pub(crate) last_time: f64,
}

impl LifeSim {
    /// Create a `LifeSim` with explicit `PlaceIndex`, `StallRegistry`, and `VenueRegistry`.
    pub fn new(
        seed: u32,
        places: Arc<PlaceIndex>,
        stalls: StallRegistry,
        venues: VenueRegistry,
    ) -> Self {
        Self {
            seed,
            places,
            stalls,
            venues,
            registrations: Default::default(),
            boarding: HashMap::new(),
            former_drivers: HashMap::new(),
            after_exit: HashMap::new(),
            social: SocialEngine::new(seed),
            citizens: Vec::new(),
            pinned_citizens: HashSet::new(),
            follow: None,
            resident_hour_offset: None,
            enable_routines: true,
            enable_vehicles: true,
            enable_social: true,
            enable_supermarket: true,
            enable_district_streaming: false,
            enable_dogs: false,
            enable_behavior: false,
            planner: None,
            enable_stories: false,
            raw_dialogue: false,
            enable_cafe_life: false,
            interactions: Default::default(),
            cafe_decisions: Default::default(),
            rain_intensity: 0.0,
            player_pos: None,
            dialogue_listener: None,
            focus_yaw: f64::NAN,
            stats: LifeStats::default(),
            prev_confrontations: 0,
            prev_encounters: 0,
            pending_sounds: Vec::new(),
            populated_cells: HashSet::new(),
            district_population: 0,
            roster: Default::default(),
            dog_spots: DogSpots::default(),
            dog_ground: None,
            dog_bark_calls: Vec::new(),
            walk_stuck_s: HashMap::new(),
            walk_retry_at: HashMap::new(),
            walk_searches_left: 2,
            drive_stall_s: HashMap::new(),
            behavior: BehaviorEngine::new(seed),
            dialogue: DialogueDirector::new(seed),
            stories: StoryDirector::new(seed, false),
            crime: CrimeDirector::new(seed, false),
            pending_crime_dispatches: Vec::new(),
            last_story_directives: HashMap::new(),
            last_crime_directives: HashMap::new(),
            carjack_evade_boosts: HashMap::new(),
            vehicle_passengers: HashMap::new(),
            applied_carjack_captures: HashSet::new(),
            story_dialogue_turns: HashMap::new(),
            next_story_911_incident_id: 0x0100_0001,
            last_time: 0.0,
        }
    }

    #[inline]
    fn sync_story_switches(&mut self) {
        if self.stories.is_enabled() != self.enable_stories {
            self.stories.set_enabled(self.enable_stories);
            if !self.enable_stories {
                self.last_story_directives.clear();
            }
        }
        if self.crime.is_enabled() != self.enable_stories {
            self.crime.set_enabled(self.enable_stories);
            if !self.enable_stories {
                self.last_crime_directives.clear();
                self.pending_crime_dispatches.clear();
                self.carjack_evade_boosts.clear();
                self.applied_carjack_captures.clear();
            }
        }
        let want_reg = if self.raw_dialogue {
            DialogueRegister::RawStreet
        } else {
            DialogueRegister::Everyday
        };
        if self.dialogue.register() != want_reg {
            self.dialogue.set_register(want_reg);
        }
    }

    /// (`--npc-raw-dialogue`) Toggle gritty street register (`DialogueRegister::RawStreet`)
    /// vs everyday street speech (`DialogueRegister::Everyday`).
    pub fn set_raw_dialogue(&mut self, on: bool) {
        self.raw_dialogue = on;
        self.dialogue.set_register(if on {
            DialogueRegister::RawStreet
        } else {
            DialogueRegister::Everyday
        });
    }

    /// (`--npc-stories`) Drain queued 911 / silent-alarm police & EMS dispatch orders
    /// for forwarding into `EmergencyDirector`.
    pub fn drain_crime_dispatches(&mut self) -> Vec<CrimeDispatchOrder> {
        std::mem::take(&mut self.pending_crime_dispatches)
    }

    /// (`--npc-stories`) Snapshot of autonomous street story diagnostics.
    pub fn story_stats(&self) -> StoryStats {
        self.stories.stats()
    }

    /// (`--npc-stories`) Snapshot of player crime, shove escalation, carjacking, robbery & 911 diagnostics.
    pub fn crime_stats(&self) -> CrimeStats {
        self.crime.stats
    }

    /// (`--npc-stories`) Read-only reference to the embedded `StoryDirector`.
    pub fn story_director(&self) -> &StoryDirector {
        &self.stories
    }

    /// (`--npc-stories`) Read-only reference to the embedded `CrimeDirector`.
    pub fn crime_director(&self) -> &CrimeDirector {
        &self.crime
    }

    /// (`--npc-stories`) Latest active `StoryDirective` for `cid`, if any.
    pub fn active_story_directive(&self, cid: CitizenId) -> Option<StoryDirective> {
        self.last_story_directives.get(&cid).copied()
    }

    /// (`--npc-stories`) Latest active `CrimeDirective` for `cid`, if any.
    pub fn active_crime_directive(&self, cid: CitizenId) -> Option<CrimeDirective> {
        self.last_crime_directives.get(&cid).copied()
    }

    /// (`--npc-stories`) Register passengers currently riding inside an occupied vehicle
    /// so occupied carjacking triggers independent passenger bail/freeze/scream outcomes.
    pub fn set_vehicle_passengers(&mut self, vehicle_id: u32, passengers: Vec<CitizenId>) {
        if passengers.is_empty() {
            self.vehicle_passengers.remove(&vehicle_id);
        } else {
            self.vehicle_passengers.insert(vehicle_id, passengers);
        }
    }

    /// (`--npc-behavior`) Explicitly provide player world position, velocity `[vx, vy, vz]` (m/s),
    /// and horizontal look yaw (`atan2(dx, dz)`, radians) to the 1.5 s kinematic intent predictor.
    /// Also updates `self.player_pos = Some(pos)`. When not called explicitly, velocity is derived
    /// smoothly from consecutive `self.player_pos` updates.
    pub fn set_player_kinematics(&mut self, pos: [f64; 3], vel: [f64; 3], look_yaw: f64) {
        self.player_pos = Some(pos);
        self.behavior.set_player_kinematics(pos, vel, look_yaw);
    }

    pub(crate) fn is_boarding(&self, cid: CitizenId) -> bool {
        self.boarding.values().any(|id| *id == Some(cid))
    }

    /// A wave interrupts an active visit even with ambient behavior disabled.
    /// Café participants and residents using the behavior model remember the encounter.
    pub fn player_wave_at(&mut self, citizen_id: CitizenId, player_pos: [f64; 3], time: f64) {
        let index = self.citizens.iter().position(|c| c.id == citizen_id || c.walker_id == citizen_id);
        self.receive_wave(citizen_id, index, player_pos, time, false);
    }

    /// A directed greeting from the live spectator. A resident clearing
    /// a crossing or doorway answers in passing, without a deferred action.
    pub fn wave_at_followed(&mut self, cid: CitizenId, time: f64) -> bool {
        let Some(eye) = self.observer_gaze(cid) else { return false };
        let Some(follow) = &self.follow else { return false };
        if !self.enable_cafe_life || time < self.last_time || self.resident_interrupted(cid) {
            return false;
        }
        self.receive_wave(cid, Some(follow.index), [eye[0], eye[1] - 1.62, eye[2]], time, true)
    }

    fn receive_wave(
        &mut self, citizen_id: CitizenId, index: Option<usize>, player_pos: [f64; 3],
        time: f64, observer: bool,
    ) -> bool {
        let actor = index.and_then(|i| self.citizens.get(i));
        if self.enable_cafe_life {
            let Some(c) = actor else { return false };
            if !time.is_finite() || !player_pos.iter().all(|v| v.is_finite())
                || !c.can_receive_wave() || self.is_boarding(c.id)
            {
                return false;
            }
        }
        let (cid, pers, place_id) = match actor {
            Some(c) => (c.id, c.personality, c.schedule.get(c.active_block)
                .map_or(c.home_place, |b| b.place_id)),
            // Legacy player events can refer to an actor outside the current roster.
            None => (citizen_id, Personality::for_citizen(citizen_id, self.seed), ID_NONE),
        };
        let passing = self.enable_cafe_life && (actor.is_some_and(Citizen::must_keep_moving)
            || self.cafe_active(cid)
                && self.cafe_decision(cid).is_some_and(|d| d.intent == crate::cafe::CafeIntent::Leave));
        if passing && (time < self.last_time || !self.dialogue.can_acknowledge_wave(cid, time)) {
            return false;
        }
        let paused = !passing && (self.resident_interrupted(cid) || self.interrupt_resident(cid));
        if observer && !passing && !paused {
            return false;
        }
        if !self.enable_behavior && !paused && !self.cafe_active(cid) && !passing {
            self.social.greet(cid, player_pos, time);
            return true;
        }
        let existing_aff = self.social.graph.get(cid, PLAYER_ACTOR_ID)
            .map_or(0.0, |e| e.effective_affinity());
        self.behavior.record_wave(cid, pers, player_pos, place_id, time, &mut self.social, passing);
        if !passing && existing_aff > crate::social::HOSTILE_AFFINITY_THRESHOLD {
            self.social.greet(cid, player_pos, time);
        }
        self.last_time = self.last_time.max(time);
        if let Some(index) = index {
            let inp = self.dialogue_actor_input(&self.citizens[index], time);
            self.dialogue.record_player_wave_response(&inp, player_pos, self.rain_intensity, time);
        }
        true
    }

    /// Only the target of a valid, close observer gaze can receive a
    /// speculative wave preview. This does not initiate a conversation.
    pub fn preview_followed_greeting(&mut self, time: f64) {
        let Some(c) = self.followed_actor() else { return };
        if !c.materialized || self.observer_gaze(c.id).is_none()
            || (!self.enable_behavior && !self.cafe_active(c.id))
            || self.is_boarding(c.id)
            || matches!(c.leg,
                CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. }
                    | CitizenLeg::PullOutCar { .. } | CitizenLeg::ParkingCar { .. }
                    | CitizenLeg::EnterCar { .. } | CitizenLeg::ExitCar { .. })
        {
            return;
        }
        let actor = self.dialogue_actor_input(c, time);
        self.dialogue.preview_player_greeting(&actor, time);
    }

    pub(crate) fn observer_gaze(&self, cid: CitizenId) -> Option<[f64;3]> {
        if self.followed_citizen() != Some(cid) { return None; }
        let eye = self.dialogue_listener?;
        let feet = self.followed_position()?;
        let d = (eye[0]-feet[0]).hypot(eye[2]-feet[2]);
        (d <= 6.5 && (eye[1] - feet[1] - 1.4).abs() <= 2.).then_some(eye)
    }

    pub fn citizen_memory_count(&self, cid: CitizenId) -> usize {
        self.behavior.memory_count(cid)
    }

    /// (`--npc-behavior`) Snapshot of aggregate predictive behavior diagnostics.
    pub fn behavior_stats(&self) -> BehaviorStats {
        self.behavior.stats
    }

    /// Follow or observe from a separate camera without moving the player.
    pub fn set_dialogue_listener(&mut self, pos: Option<[f64; 3]>) {
        self.dialogue_listener = pos.filter(|v| v.iter().all(|n| n.is_finite()));
    }

    /// (`--npc-behavior`) Snapshot of aggregate spoken dialogue diagnostics.
    pub fn dialogue_stats(&self) -> DialogueStats {
        self.dialogue.stats
    }

    /// (`--npc-behavior` / `--npc-stories`) Recent dialogue events, including terminal cuts after the feature is disabled.
    pub fn recent_dialogue_events(&self) -> Vec<DialogueEvent> {
        self.output_dialogue().cloned().collect()
    }

    fn output_dialogue(&self) -> impl Iterator<Item = &DialogueEvent> {
        let enabled = self.enable_behavior || self.enable_stories || self.enable_cafe_life;
        self.dialogue.recent_events().filter(move |event| {
            enabled || (event.exchange && event.interrupt_speaker && event.text.is_empty())
        })
    }

    /// (`--npc-behavior`) Deterministic `NpcVoiceProfile` for `cid`.
    pub fn citizen_voice_profile(&self, cid: CitizenId) -> NpcVoiceProfile {
        if let Some(c) = self.citizens.iter().find(|c| c.id == cid).or_else(|| self.roster.get(cid)) {
            NpcVoiceProfile::for_citizen(
                c.id,
                self.seed,
                c.profile.age_group,
                c.profile.occupation,
                c.personality,
            )
        } else {
            NpcVoiceProfile::from_id(cid, self.seed)
        }
    }

    /// (`--npc-behavior` / `--npc-stories`) Latest computed `NpcBehaviorCue` for `cid` relative to `origin`
    /// (`NpcBehaviorCue::default()` when both `enable_behavior` and `enable_stories` are `false`).
    pub fn citizen_behavior_cue(&self, cid: CitizenId, origin: [f64; 2]) -> NpcBehaviorCue {
        if !self.enable_behavior && !self.enable_stories {
            return NpcBehaviorCue::default();
        }
        let mut cue = if self.enable_behavior {
            self.behavior.cue_for(cid, origin)
        } else {
            NpcBehaviorCue::default()
        };
        let ov = self.dialogue.cue_overlay_for(cid, self.last_time);
        cue.is_speaking = ov.is_speaking;
        cue.speaking_emphasis = ov.speaking_emphasis;
        cue.listening_nod = ov.listening_nod;
        cue.conversation_partner_pos = ov.conversation_partner_pos;
        if self.enable_stories {
            let (pos, is_unhoused, speaking_expr) = self
                .citizens
                .iter()
                .find(|c| c.id == cid)
                .map_or(([0.0, 0.0], false, 0.0), |c| {
                    (c.pos, c.profile.is_unhoused, c.last_social.expression.speaking)
                });
            cue.is_unhoused = is_unhoused;
            if let Some(cd) = self.last_crime_directives.get(&cid) {
                cue.action_cue = crime_pose_to_action_cue(cd.pose_hint);
                cue.action_phase = cd.pose_phase.clamp(0.0, 1.0);
                cue.action_dir_xz = cd.impulse_dir_xz;
                cue.fear_terror = cd.fear_intensity.clamp(0.0, 1.0);
                cue.shove_pain = cd.shove_pain.clamp(0.0, 1.0);
                cue.tension = cue.tension.max(cd.anger_intensity.max(cd.fear_intensity));
                cue.startle = cue.startle.max(cd.shove_pain.max(cd.fear_intensity * 0.6));
            } else if let Some(sd) = self.last_story_directives.get(&cid) {
                cue.action_cue = story_pose_to_action_cue(sd.pose_hint);
                cue.action_phase = sd.action_phase.clamp(0.0, 1.0);
                cue.smoke_phase = if sd.pose_hint == StoryPoseHint::SmokePuff {
                    sd.smoke_phase.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cue.action_dir_xz = dir_xz_between(pos, sd.face_pos);
                if matches!(sd.pose_hint, StoryPoseHint::PanicCower)
                    || sd.role == StoryRole::BystanderScatter
                {
                    cue.fear_terror = cue.fear_terror.max(0.85);
                }
                if matches!(sd.pose_hint, StoryPoseHint::ShoveRecoil | StoryPoseHint::StumbleBack) {
                    cue.shove_pain = cue.shove_pain.max(0.75);
                }
            }
            let speak_open = if cue.is_speaking {
                (0.30 + 0.60 * cue.speaking_emphasis).clamp(0.0, 1.0)
            } else {
                speaking_expr * 0.75
            };
            cue.mouth_open_ao = speak_open
                .max(cue.fear_terror * 0.75)
                .max(cue.shove_pain * 0.65)
                .clamp(0.0, 1.0);
        } else {
            let speak_open = if cue.is_speaking {
                (0.30 + 0.60 * cue.speaking_emphasis).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cue.mouth_open_ao = speak_open;
        }
        cue
    }

    pub(crate) fn interrupt_cafe_dialogue(&mut self, cid: CitizenId, time: f64) {
        self.dialogue.interrupt_exchange(cid, time);
    }

    pub(crate) fn cafe_speaking(&self, cid: CitizenId) -> bool {
        self.dialogue.is_citizen_speaking(cid, self.last_time)
    }

    pub(crate) fn dialogue_actor_input(&self, c: &Citizen, time: f64) -> DialogueActorInput {
        let in_venue = matches!(c.leg, CitizenLeg::InVenue { .. });
        let under_awning = matches!(c.leg, CitizenLeg::EnterBuilding { .. })
            && self.behavior.is_rain_sheltering(c.id);
        let in_portal = matches!(c.leg, CitizenLeg::InsidePortal { .. });
        let in_vehicle = matches!(
            c.leg,
            CitizenLeg::Driving { .. }
                | CitizenLeg::PullOutCar { .. }
                | CitizenLeg::ParkingCar { .. }
                | CitizenLeg::EnterCar { .. }
                | CitizenLeg::ExitCar { .. }
        );
        let visible_on_foot = !in_portal && !in_vehicle;
        let outdoors = visible_on_foot && !in_venue && !under_awning;
        let (waiting_at_kerb, crossing_street) = match &c.leg {
            CitizenLeg::Walking { kerb_wait, crossing_leg, .. } => {
                (kerb_wait.is_some(), crossing_leg.is_some())
            }
            _ => (false, false),
        };
        let cur_place_kind = match c.leg {
            CitizenLeg::InsidePortal { place_kind, .. } => place_kind,
            CitizenLeg::EnterBuilding { place_kind, .. } => place_kind,
            CitizenLeg::InVenue { place_id, .. } => {
                self.places.get(place_id).map_or(PlaceKind::Supermarket, |p| p.kind)
            }
            _ => c
                .schedule
                .get(c.active_block)
                .map_or(PlaceKind::Home, |b| b.place_kind),
        };
        let cue = self.behavior.cue_for(c.id, [0.0, 0.0]);
        let (closing_threat, tail_intensity) = self.behavior.closing_threat_and_tail(c.id);
        let schedule_pressure = self
            .behavior
            .drives_of(c.id)
            .map_or(0.3, |d| d.schedule_pressure);
        let player_affinity = self
            .social
            .graph
            .get(c.id, PLAYER_ACTOR_ID)
            .map_or(0.0, |e| e.effective_affinity());
        let strongest_player_memory = self.behavior.strongest_player_memory(c.id, time);
        let has_umbrella = c.held_prop == HeldPropKind::Umbrella;
        DialogueActorInput {
            citizen_id: c.id,
            pos: c.pos,
            y: crate::cafe_life::head_base(c),
            yaw: c.yaw,
            speed: c.speed,
            cruise_speed: c.cruise_speed,
            personality: c.personality,
            age_group: c.profile.age_group,
            occupation: c.profile.occupation,
            emotion: self.social.emotion(c.id),
            social_state: c.last_social.state,
            social_partner: c.last_social.partner_id,
            reaction: cue.reaction,
            exertion: cue.exertion,
            startle: cue.startle,
            tension: cue.tension,
            closing_threat,
            tail_intensity,
            outdoors,
            has_umbrella,
            is_sheltering: under_awning,
            in_venue,
            waiting_at_kerb,
            crossing_street,
            has_active_dog: c.dog.as_ref().is_some_and(|d| d.active),
            held_prop: c.held_prop,
            current_place_kind: cur_place_kind,
            schedule_pressure,
            strongest_player_memory,
            player_affinity,
        }
    }

    /// (`--npc-behavior`) Snapshot of active episodic memories for `cid`.
    pub fn citizen_memories(&self, cid: CitizenId) -> Vec<MemoryEntry> {
        self.behavior.memories_of(cid)
    }

    /// (`--npc-behavior`) Current continuous motivational drives for `cid`.
    pub fn citizen_drives(&self, cid: CitizenId) -> Option<CitizenDrives> {
        self.behavior.drives_of(cid)
    }

    /// (`--npc-behavior`) Deterministic extended personality (`base`, `courage`, `curiosity`) for `cid`.
    pub fn citizen_extended_personality(&self, cid: CitizenId) -> ExtendedPersonality {
        let base = self
            .citizens
            .iter()
            .find(|c| c.id == cid)
            .map_or_else(|| Personality::for_citizen(cid, self.seed), |c| c.personality);
        ExtendedPersonality::for_citizen(cid, self.seed, base)
    }

    /// (`--npc-behavior`) Explicitly set whether `cid` carries an umbrella when rain starts.
    pub fn set_citizen_umbrella(&mut self, cid: CitizenId, carries: bool) {
        self.behavior.set_carries_umbrella(cid, carries);
        if !carries {
            if let Some(c) = self.citizens.iter_mut().find(|c| c.id == cid) {
                if c.held_prop == HeldPropKind::Umbrella {
                    c.held_prop = HeldPropKind::None;
                }
            }
        }
    }

    /// (`--npc-behavior`) Record an episodic memory directly on `cid` (and synchronize the
    /// persistent `PLAYER_ACTOR_ID` relationship edge when `entry.actor_id == PLAYER_ACTOR_ID`).
    pub fn inject_citizen_memory(&mut self, cid: CitizenId, entry: MemoryEntry) {
        if !self.enable_behavior {
            return;
        }
        self.behavior.record_memory(cid, entry, &mut self.social.graph);
    }

    /// (`--npc-behavior`) Register an observable street commotion/incident for bystander reactions.
    pub fn record_street_commotion(&mut self, pos: [f64; 3], severity: f32, source_actor: u32, time: f64) {
        if !self.enable_behavior {
            return;
        }
        self.behavior.record_commotion(pos, severity, source_actor, time);
    }

    /// (`--npc-life` dogs) The places a dog may pee at: poles, bollards, trees, hydrants, in
    /// the network's plan metres (the frame of `Citizen::pos`). Replaces the previous set.
    pub fn set_dog_spots(&mut self, spots: Vec<[f64; 2]>) {
        self.dog_spots = DogSpots::new(spots);
    }

    /// (`--npc-life` dogs) The number of pee spots set.
    pub fn dog_spot_count(&self) -> usize {
        self.dog_spots.count
    }

    /// (`--npc-life` dogs) The ground the dogs read for SlideDown: height and park grass at a
    /// point in plan metres (`None` where unknown). Without one, no dog slides.
    pub fn set_dog_ground(&mut self, ground: Option<DogGroundFn>) {
        self.dog_ground = ground;
    }

    /// (`--npc-life` dogs) Something startling at `pos` (plan metres; a pigeon flush): every
    /// dog within 6 m that is free to barks on the next step (its cooldown allowing).
    /// Ignored while the dogs are off.
    pub fn notify_bark(&mut self, pos: [f64; 2]) {
        if self.enable_dogs && pos[0].is_finite() && pos[1].is_finite() && self.dog_bark_calls.len() < 64 {
            self.dog_bark_calls.push(pos);
        }
    }

    /// Create a lightweight `LifeSim` from a `Network` alone (synthesizes legal curb stalls
    /// under bundled `CaStandards` and registers Bay Market when `enable_supermarket` is true).
    pub fn standalone_for_network(
        seed: u32,
        net: &Network,
        enable_routines: bool,
        enable_vehicles: bool,
        enable_social: bool,
        enable_supermarket: bool,
    ) -> Self {
        let dims = ParkingDims::bundled().expect("bundled California street standards");
        let mut stalls = StallRegistry::new(dims);
        if enable_vehicles {
            stalls.synthesize_from_network(net, &[]);
        }
        let mut venues = VenueRegistry::new();
        if enable_supermarket {
            let bm = bay_market_layout(eo_data::groundscale::scale(), 0.0);
            venues.register(bm);
        }
        let mut sim = Self::new(seed, Arc::new(PlaceIndex::default()), stalls, venues);
        sim.enable_routines = enable_routines;
        sim.enable_vehicles = enable_vehicles;
        sim.enable_social = enable_social;
        sim.enable_supermarket = enable_supermarket;
        sim
    }

    /// True if `pos` is within `min_open_dist` of `focus` along an unoccluded sightline
    /// (either closer than 32 m in any direction or inside the ±68° forward camera cone).
    pub(crate) fn is_near_in_view(&self, net: &Network, focus: P2, pos: P2, min_open_dist: f64) -> bool {
        let dx = pos[0] - focus[0];
        let dz = pos[1] - focus[1];
        let dist = geom::hypot(dx, dz);
        if dist >= min_open_dist {
            return false;
        }
        if net.occluded_2d(focus, pos) {
            return false;
        }
        if dist < 32.0 {
            return true;
        }
        if self.focus_yaw.is_finite() && dist > 1e-3 {
            let cos_angle = (dx * self.focus_yaw.sin() + dz * self.focus_yaw.cos()) / dist;
            cos_angle >= 68.0_f64.to_radians().cos()
        } else {
            false
        }
    }

    /// Deterministically populate `count` persistent citizens around `focus` from `PlaceIndex`,
    /// assigning homes, wealth tiers, occupations (executives, office workers, cashiers,
    /// baristas, delivery drivers, students, retirees, parents + kids, dog owners), schools,
    /// parks, wealth-matched owned cars + home curb stalls, and relationship edges.
    pub fn populate_near(&mut self, net: &Network, focus: P2, radius_m: f64, count: usize, start_hour: f64) {
        if self.populated_cells.is_empty() {
            self.district_population = count.min(MAX_STREAMED_CITIZENS);
        }
        self.populate_near_inner(net, focus, radius_m, count, start_hour, false);
    }

    fn populate_near_inner(&mut self, net: &Network, focus: P2, radius_m: f64, count: usize, start_hour: f64, respect_view: bool) {
        if self.places.is_empty() || count == 0 {
            return;
        }
        self.populated_cells.insert(district_cell(focus));

        let mut homes = self.places.places_of_kind_in_radius(PlaceKind::Home, focus[0], focus[1], radius_m);
        if homes.is_empty() {
            if self.enable_cafe_life && respect_view {
                return; // Do not import a distant household into an empty district.
            }
            homes = self.places.places_of_kind(PlaceKind::Home).iter().take(count.max(32)).copied().collect();
        }
        let work_radius = if self.enable_cafe_life && respect_view { radius_m } else { radius_m * 2.0 };
        let mut works = self.places.places_of_kind_in_radius(PlaceKind::Workplace, focus[0], focus[1], work_radius);
        if works.is_empty() {
            works = self.places.places_of_kind(PlaceKind::Workplace).iter().take(64).copied().collect();
        }
        let mut markets = self.places.places_of_kind_in_radius(PlaceKind::Supermarket, focus[0], focus[1], radius_m * 3.0);
        if markets.is_empty() {
            markets = self.places.places_of_kind(PlaceKind::Supermarket).to_vec();
        }
        let mut cafes = self.places.places_of_kind_in_radius(PlaceKind::Cafe, focus[0], focus[1], radius_m * 2.0);
        if cafes.is_empty() {
            cafes = self.places.places_of_kind(PlaceKind::Cafe).iter().take(64).copied().collect();
        }
        let mut restaurants = self.places.places_of_kind_in_radius(PlaceKind::Restaurant, focus[0], focus[1], radius_m * 2.5);
        if restaurants.is_empty() {
            restaurants = self.places.places_of_kind(PlaceKind::Restaurant).iter().take(64).copied().collect();
        }
        let mut schools = self.places.places_of_kind_in_radius(PlaceKind::School, focus[0], focus[1], radius_m * 4.0);
        if schools.is_empty() {
            schools = self.places.places_of_kind(PlaceKind::School).iter().take(64).copied().collect();
        }
        let mut parks = self.places.places_of_kind_in_radius(PlaceKind::ParkPlaza, focus[0], focus[1], radius_m * 2.5);
        if parks.is_empty() && !(self.enable_cafe_life && respect_view) {
            parks = self.places.places_of_kind(PlaceKind::ParkPlaza).iter().take(64).copied().collect();
        }
        if homes.is_empty() {
            return;
        }
        if works.is_empty() {
            works = homes.clone();
        }
        if markets.is_empty() {
            markets = works.clone();
        }
        if cafes.is_empty() {
            cafes = works.clone();
        }
        if restaurants.is_empty() {
            restaurants = cafes.clone();
        }
        if schools.is_empty() {
            schools = works.clone();
        }
        // A missing park must not turn a distant restaurant into green
        // space. Keep the resident at home for that block if the district
        // has no park and keep the optional destination explicitly unset.
        let missing_park = parks.is_empty() && self.enable_cafe_life && respect_view;
        if parks.is_empty() && !missing_park {
            parks = cafes.clone();
        }

        // Prefer Bay Market if indexed in `places` and `venues`.
        let bay_market_place = self
            .places
            .by_building(BAY_MARKET_BUILDING_ID)
            .iter()
            .copied()
            .find(|&pid| self.places.get(pid).is_some_and(|p| p.kind == PlaceKind::Supermarket))
            .or_else(|| self.places.by_building(BAY_MARKET_BUILDING_ID).first().copied());

        let has_cashiers_already = self.citizens.iter().any(|c| c.profile.occupation == Occupation::Cashier);
        let mut cashiers_assigned = 0usize;
        let mut roster_for_social: Vec<(u32, u32, u32)> = Vec::with_capacity(count);
        let mut pending_active_trips: Vec<(usize, PlaceId, PlaceKind, P2)> = Vec::new();

        let mut spawned = 0usize;
        let extended = self.enable_cafe_life && respect_view
            && self.citizens.len() + count > MAX_RETAINED_CITIZENS;
        let mut slots = if extended { self.reusable_slots(focus, true, count) } else { Vec::new() };
        let start = if extended {
            let Some(base) = self.roster.reserve(count) else { return };
            base
        } else {
            self.citizens.len() as u32
        };
        let mut household_seq = start;
        while spawned < count {
            let index = slots.pop().unwrap_or(self.citizens.len());
            let cid = start + spawned as u32;
            let hh_id = household_seq;
            household_seq += 1;
            let draw = |salt: &str| Key::new().int(self.seed as u64).str("-cit-").int(cid as u64).sep().str(salt).draw();

            let home_place = homes[(draw("home") * homes.len() as f64) as usize % homes.len()];
            let work_place = works[(draw("work") * works.len() as f64) as usize % works.len()];
            let favorite_supermarket = if let Some(bm) = bay_market_place {
                if spawned % 3 == 0 || markets.is_empty() {
                    bm
                } else {
                    markets[(draw("mkt") * markets.len() as f64) as usize % markets.len()]
                }
            } else {
                markets[(draw("mkt") * markets.len() as f64) as usize % markets.len()]
            };
            let favorite_cafe = cafes[(draw("cafe") * cafes.len() as f64) as usize % cafes.len()];
            let favorite_restaurant = restaurants[(draw("rest") * restaurants.len() as f64) as usize % restaurants.len()];
            let school_place = schools[(draw("sch") * schools.len() as f64) as usize % schools.len()];
            let favorite_park = if missing_park { home_place } else {
                parks[(draw("park") * parks.len() as f64) as usize % parks.len()]
            };
            let personality = Personality::for_citizen(cid, self.seed);

            let is_cashier = self.enable_supermarket
                && bay_market_place.is_some()
                && !has_cashiers_already
                && cashiers_assigned < 3;

            let aff_hint = self.places.get(home_place).map_or(0.5, |p| p.home_affluence_hint());
            let role_roll = draw("role");
            let (occupation, wealth) = if is_cashier {
                (Occupation::Cashier, WealthTier::WorkingClass)
            } else if role_roll < 0.14 {
                (Occupation::Student, if aff_hint > 0.72 { WealthTier::MiddleClass } else { WealthTier::StudentBudget })
            } else if role_roll < 0.30 {
                (Occupation::Executive, WealthTier::Affluent)
            } else if role_roll < 0.56 {
                (
                    Occupation::OfficeWorker,
                    if aff_hint > 0.72 { WealthTier::Affluent } else { WealthTier::MiddleClass },
                )
            } else if role_roll < 0.68 {
                (Occupation::BaristaChef, WealthTier::WorkingClass)
            } else if role_roll < 0.78 {
                (Occupation::DeliveryDriver, WealthTier::WorkingClass)
            } else if role_roll < 0.84 {
                (Occupation::NightShiftWorker, WealthTier::WorkingClass)
            } else if role_roll < 0.90 {
                (Occupation::Retiree, if aff_hint > 0.65 { WealthTier::Affluent } else { WealthTier::MiddleClass })
            } else if role_roll < 0.95 {
                (Occupation::Homemaker, WealthTier::MiddleClass)
            } else {
                (Occupation::Unemployed, WealthTier::WorkingClass)
            };

            let is_unhoused = self.enable_stories
                && !is_cashier
                && occupation == Occupation::Unemployed
                && draw("unhoused") < 0.45;

            let wants_child = !is_cashier
                && !is_unhoused
                && !matches!(occupation, Occupation::Student | Occupation::Retiree)
                && spawned + 1 < count
                && draw("kid") < 0.24;
            let child_cid = wants_child.then_some(cid + 1);
            let has_dog = !is_cashier && !is_unhoused && draw("dog") < 0.26;

            let home_pos = self.places.get(home_place).map_or(focus, |p| p.door.pos);
            let car_prob = match wealth {
                WealthTier::Affluent => 0.82,
                WealthTier::MiddleClass => if wants_child { 0.78 } else { 0.60 },
                WealthTier::WorkingClass => if occupation == Occupation::DeliveryDriver { 0.85 } else { 0.45 },
                WealthTier::StudentBudget => 0.22,
            };
            let mut owned_car = None;
            if self.enable_vehicles && !is_cashier && !is_unhoused && draw("car") < car_prob {
                let (veh_kind, body_hint) = pick_vehicle_for_profile(wealth, occupation, wants_child, draw("vbody"));
                let vlen = f64::from(PRESENTED_LENGTH[veh_kind as usize % PRESENTED_LENGTH.len()]).min(5.2);
                let vwid = f64::from(PRESENTED_WIDTH[veh_kind as usize % PRESENTED_WIDTH.len()]).min(2.05);
                let stall_choice = if respect_view {
                    self.stalls
                        .find_nearest_free_where(home_pos, 160.0, vlen, |st| !self.is_near_in_view(net, focus, st.pos, 75.0))
                        .or_else(|| self.stalls.find_nearest_free(home_pos, 160.0, vlen))
                } else {
                    self.stalls.find_nearest_free(home_pos, 160.0, vlen)
                };
                if let Some(stall_id) = stall_choice {
                    let vehicle_id = RESIDENT_VEHICLE_ID_BASE + cid;
                    if self.stalls.occupy(stall_id, cid, vehicle_id) {
                        let st = self.stalls.street_at(net, stall_id).unwrap().clone();
                        owned_car = Some(OwnedVehicle {
                            vehicle_id,
                            kind: veh_kind,
                            body_hint,
                            len: vlen,
                            wid: vwid,
                            home_stall: Some(stall_id),
                            current_stall: Some(stall_id),
                            pos: st.pos,
                            heading: st.heading,
                            speed: 0.0,
                            travelled: 0.0,
                            lane: st.lane,
                            arc: st.lane_arc,
                            braking: false,
                            turn_side: 0,
                            driver_door_open: 0.0,
                            passenger_door_open: 0.0,
                            lock_flash: false,
                            parked: true,
                            stop_hold_s: 0.0,
                            stop_released: false,
                            horn_timer_s: 0.0,
                        });
                    }
                }
            }

            let wake = 6.75 + (1.0 - f64::from(personality.punctuality)) * 1.15;
            let mut schedule = if is_unhoused {
                build_unhoused_schedule(favorite_park, favorite_supermarket, favorite_cafe)
            } else {
                build_adult_schedule(
                    occupation,
                    wealth,
                    wants_child,
                    has_dog,
                    wake,
                    draw("lunch"),
                    draw("shop"),
                    draw("ret"),
                    home_place,
                    work_place,
                    school_place,
                    favorite_supermarket,
                    bay_market_place,
                    favorite_cafe,
                    favorite_restaurant,
                    favorite_park,
                )
            };

            if missing_park {
                for b in &mut schedule {
                    if b.place_kind == PlaceKind::ParkPlaza {
                        b.place_kind = PlaceKind::Home;
                        b.is_dog_walk = false;
                    }
                }
            }
            let block_idx = active_schedule_block(&schedule, start_hour);
            let cur_block = schedule[block_idx];
            let start_pos = self.places.get(cur_block.place_id).map_or(home_pos, |p| p.door.pos);
            let cruise_speed = pedestrian_cruise_speed(draw("spd"));

            let dog = has_dog.then_some(CompanionDog {
                walker_id: RESIDENT_DOG_ID_BASE + cid,
                pos: [start_pos[0] + 0.55, start_pos[1] + 0.55],
                yaw: 0.0,
                speed: 0.0,
                gait: draw("dgait") * std::f64::consts::TAU,
                active: cur_block.is_dog_walk,
                mind: DogMind::default(),
            });

            let initial_held_prop = if is_unhoused && draw("unhoused_cart") < 0.55 {
                HeldPropKind::ShoppingCart
            } else {
                HeldPropKind::None
            };
            let initial_leg = if is_unhoused {
                CitizenLeg::Walking {
                    goal: start_pos,
                    purpose: WalkPurpose::Stroll,
                    route: None,
                    step_idx: 0,
                    footway: NONE,
                    arc: 0.0,
                    dir: 1,
                    kerb_wait: None,
                    crossing_leg: None,
                }
            } else {
                CitizenLeg::InsidePortal {
                    place_id: cur_block.place_id,
                    place_kind: cur_block.place_kind,
                    macro_dest: None,
                    macro_progress: 0.0,
                }
            };
            let initial_materialized = is_unhoused
                && geom::hypot(start_pos[0] - focus[0], start_pos[1] - focus[1]) <= MATERIALIZE_RADIUS_M;

            let mut citizen = Citizen {
                id: cid,
                walker_id: RESIDENT_WALKER_ID_BASE + cid,
                home_place: if is_unhoused { favorite_park } else { home_place },
                work_place,
                favorite_supermarket,
                favorite_cafe,
                profile: CitizenProfile {
                    wealth,
                    occupation,
                    age_group: AgeGroup::Adult,
                    household_id: hh_id,
                    parent_id: None,
                    child_id: child_cid,
                    school_place: Some(school_place),
                    favorite_park: (!missing_park).then_some(favorite_park),
                    has_dog,
                    is_unhoused,
                },
                dog,
                avatar_override: if cid < 12 { (cid % 4) as u16 } else { AVATAR_DEFAULT },
                hero_candidate: cid < 28,
                personality,
                cruise_speed,
                schedule,
                active_block: block_idx,
                owned_car,
                leg: initial_leg,
                materialized: initial_materialized,
                pos: start_pos,
                y: f64::NAN,
                yaw: 0.0,
                speed: 0.0,
                gait: draw("gait") * std::f64::consts::TAU,
                held_prop: initial_held_prop,
                last_social: SocialDirective::default(),
                audio_events: AUDIO_EVENT_NONE,
                car_audio_events: AUDIO_EVENT_NONE,
            };

            // Seat Bay Market cashiers directly behind their registers when on shift!
            if cur_block.is_cashier_shift && cur_block.place_kind == PlaceKind::Supermarket {
                if let Some(vid) = self.venues.by_building(BAY_MARKET_BUILDING_ID) {
                    if let Some(v) = self.venues.get_mut(vid) {
                        if let Some(slot_id) = v.assign_cashier(cashiers_assigned, cid) {
                            let s = &v.slots[slot_id as usize];
                            citizen.pos = [s.pos[0], s.pos[2]];
                            citizen.y = s.pos[1];
                            citizen.yaw = s.heading;
                            citizen.materialized = true;
                            citizen.leg = CitizenLeg::InVenue {
                                venue_id: vid,
                                place_id: cur_block.place_id,
                                stage: VenueStage::CashierDuty,
                                nav_path: Vec::new(),
                                nav_idx: 0,
                                slot_id: Some(slot_id),
                                dwell_s: 3600.0,
                                shelves_left: 0,
                                checkout_lane: Some(cashiers_assigned as u16),
                            };
                        }
                    }
                }
                cashiers_assigned += 1;
            } else if !is_unhoused && (6.5..22.5).contains(&(((start_hour % 24.0) + 24.0) % 24.0)) && draw("active0") < 0.42 {
                // Start ~42% of daytime neighborhood residents actively heading to an errand,
                // dog walk, car commute, supermarket trip, or returning home so streets feel immediately alive!
                // During runtime district streaming (`respect_view`), avoid hard-popping someone onto a
                // doorstep directly in front of the camera; keep them `InsidePortal` until off-sight or scheduled.
                let block_pop_in = respect_view && self.is_near_in_view(net, focus, home_pos, 80.0);
                if !block_pop_in {
                    let next_idx = (block_idx + 1) % citizen.schedule.len();
                    let target_block = if cur_block.is_dog_walk {
                        cur_block
                    } else {
                        citizen.schedule[next_idx]
                    };
                    if let Some(dest) = self.places.get(target_block.place_id) {
                        citizen.pos = home_pos;
                        citizen.materialized = geom::hypot(home_pos[0] - focus[0], home_pos[1] - focus[1]) <= MATERIALIZE_RADIUS_M;
                        if let Some(d) = &mut citizen.dog {
                            d.active = target_block.is_dog_walk || target_block.place_kind == PlaceKind::ParkPlaza;
                        }
                        pending_active_trips.push((index, target_block.place_id, dest.kind, dest.door.pos));
                    }
                }
            }

            roster_for_social.push((cid, home_place, work_place));
            self.fill_resident_slot(index, citizen);
            spawned += 1;

            // Spawn the linked child household member (attends School, walks with parent, returns home).
            if let Some(kid_id) = child_cid {
                let kdraw = |salt: &str| Key::new().int(self.seed as u64).str("-kid-").int(kid_id as u64).sep().str(salt).draw();
                let kid_pers = Personality::for_citizen(kid_id, self.seed);
                let kid_sched = vec![
                    ScheduleBlock { start_hour: 0.0, place_id: home_place, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false },
                    ScheduleBlock { start_hour: 7.75, place_id: school_place, place_kind: PlaceKind::School, is_cashier_shift: false, is_dog_walk: false },
                    ScheduleBlock { start_hour: 15.25, place_id: favorite_park, place_kind: if missing_park { PlaceKind::Home } else { PlaceKind::ParkPlaza }, is_cashier_shift: false, is_dog_walk: false },
                    ScheduleBlock { start_hour: 18.25, place_id: home_place, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false },
                ];
                let kblock = active_schedule_block(&kid_sched, start_hour);
                let kcur = kid_sched[kblock];
                let kpos = self.places.get(kcur.place_id).map_or(home_pos, |p| p.door.pos);
                let kid = Citizen {
                    id: kid_id,
                    walker_id: RESIDENT_WALKER_ID_BASE + kid_id,
                    home_place,
                    work_place: school_place,
                    favorite_supermarket,
                    favorite_cafe,
                    profile: CitizenProfile {
                        wealth,
                        occupation: Occupation::Student,
                        age_group: AgeGroup::Child,
                        household_id: hh_id,
                        parent_id: Some(cid),
                        child_id: None,
                        school_place: Some(school_place),
                        favorite_park: (!missing_park).then_some(favorite_park),
                        has_dog: false,
                        is_unhoused: false,
                    },
                    dog: None,
                    avatar_override: AVATAR_DEFAULT,
                    hero_candidate: false,
                    personality: kid_pers,
                    cruise_speed: (pedestrian_cruise_speed(kdraw("spd")) * 0.88).clamp(0.95, 1.35),
                    schedule: kid_sched,
                    active_block: kblock,
                    owned_car: None,
                    leg: CitizenLeg::InsidePortal {
                        place_id: kcur.place_id,
                        place_kind: kcur.place_kind,
                        macro_dest: None,
                        macro_progress: 0.0,
                    },
                    materialized: false,
                    pos: kpos,
                    y: f64::NAN,
                    yaw: 0.0,
                    speed: 0.0,
                    gait: kdraw("gait") * std::f64::consts::TAU,
                    held_prop: HeldPropKind::None,
                    last_social: SocialDirective::default(),
                    audio_events: AUDIO_EVENT_NONE,
                    car_audio_events: AUDIO_EVENT_NONE,
                };
                // Seed strong family bond between parent and child!
                self.social.graph.set_edge(
                    cid,
                    kid_id,
                    crate::social::RelationshipEdge {
                        affinity: 0.95,
                        familiarity: 1.0,
                        kind: crate::social::RelationKind::Family,
                        grievance: 0.0,
                        last_interaction_s: f64::NEG_INFINITY,
                    },
                );
                roster_for_social.push((kid_id, home_place, school_place));
                let index = slots.pop().unwrap_or(self.citizens.len());
                self.fill_resident_slot(index, kid);
                spawned += 1;
            }
        }

        self.social.graph.seed_roster(&roster_for_social, self.seed);
        for (idx, dest_place, dest_kind, dest_pos) in pending_active_trips {
            if self.citizens[idx].materialized {
                self.begin_trip_to(net, idx, dest_place, dest_kind, dest_pos);
            }
        }
    }

    /// Called after a batch of removals, before those indices can be reused,
    /// and again after additions. A journey owns its destination and world
    /// position independently of the temporary street graph.
    pub(crate) fn network_changed(&mut self, net: &Network) {
        self.stalls.discard_removed_roads(net);
        let live_footway = |id: FootwayId| net.footways.get(id as usize).is_some_and(|f| f.alive);
        for c in &mut self.citizens {
            if let CitizenLeg::Walking {
                route, step_idx, footway, arc, kerb_wait, ..
            } = &mut c.leg {
                let lost = route.as_ref().is_some_and(|r| {
                    r.steps.iter().skip(*step_idx).any(|s| !live_footway(s.footway))
                }) || *footway != NONE && !live_footway(*footway)
                    || kerb_wait.as_ref().is_some_and(|k| k.signal != NONE
                        && net.junctions.get(k.signal as usize).is_none_or(|j| j.orphan));
                if lost {
                    // An ongoing crossing already has world-space endpoints.
                    // Finish it, then seek a fresh path from the actual feet.
                    *route = None;
                    *step_idx = 0;
                    *footway = NONE;
                    *arc = 0.;
                    *kerb_wait = None;
                }
                if route.is_none() {
                    self.walk_retry_at.remove(&c.id);
                }
            }
            let Some(car) = &mut c.owned_car else { continue };
            if !net.lanes.get(car.lane as usize).is_some_and(|l| l.alive) {
                car.lane = NONE;
            }
            let (route, step_idx, dest, stall, pos, heading) = match &mut c.leg {
                CitizenLeg::Driving { route, step_idx, dest_place, dest_stall } => {
                    (route, Some(step_idx), *dest_place, dest_stall, car.pos, car.heading)
                }
                CitizenLeg::PullOutCar { route, dest_place, dest_stall, target_pos, target_heading, .. } => {
                    (route, None, *dest_place, dest_stall, *target_pos, *target_heading)
                }
                _ => continue,
            };
            let start = step_idx.as_deref().copied().unwrap_or(0);
            let remaining = &route.steps[start.min(route.steps.len())..];
            let invalid = remaining.iter().any(|step| {
                !net.lanes.get(step.lane as usize).is_some_and(|l| l.alive)
            }) || remaining.windows(2).any(|pair| {
                net.lanes[pair[0].lane as usize].links.get(pair[0].next_link as usize)
                    .is_none_or(|link| !link.legal || !link.drivable || link.to != pair[1].lane)
            });
            if invalid {
                route.steps.clear();
                if let Some(step) = step_idx {
                    *step = 0;
                    c.speed = 0.;
                    car.speed = 0.;
                    car.braking = true;
                    car.turn_side = 0;
                }
            }
            if !route.is_empty() || !c.materialized {
                continue;
            }
            // A departure without a reservation can still find a legal
            // destination stall while its original route is disconnected.
            if stall.is_none() && let Some(place) = self.places.get(dest)
                && let Some(id) = self.stalls.find_nearest_free(place.door.pos, 180., car.len)
                && self.stalls.reserve(id, c.id, car.vehicle_id)
            {
                self.stalls.street_at(net, id);
                *stall = Some(id);
            }
            // The previous arc and heading identify the old pose when its
            // tile comes back. A merely nearby road is not a valid restart.
            if car.lane == NONE {
                let Some(lane) = net.tiles_near(pos[0], pos[1], 1.)
                    .flat_map(|tile| tile.lanes.iter().copied())
                    .filter(|&id| {
                        let lane = &net.lanes[id as usize];
                        if !lane.alive || car.arc > lane.length || !lane.fits_vehicle(car.len, car.wid) {
                            return false;
                        }
                        let (x, z, yaw) = lane.vehicle_pose(car.arc, car.len);
                        geom::hypot(x - pos[0], z - pos[1]) < 0.05 && (yaw - heading).cos() > 0.999
                    }).min()
                else { continue };
                car.lane = lane;
            }
            let Some(goal) = stall.and_then(|id| self.stalls.get(id).map(|s| s.pos))
                .or_else(|| self.places.get(dest).map(|p| p.door.pos))
            else { continue };
            if net.tiles_near(goal[0], goal[1], 40.).next().is_none() {
                continue;
            }
            if let Some(end) = nearest_lane(net, goal, 40., car.len, car.wid)
                && let Some(path) = find_lane_route(
                    net, car.lane, car.arc, end.lane, end.arc, car.len, car.wid, DEFAULT_MAX_EXPANSIONS,
                )
            {
                *route = path;
            }
        }
    }

    /// Incrementally populate local residents when the camera/player enters a new SF district.
    pub fn ensure_populated_around(&mut self, net: &Network, focus: P2, hour: f64) {
        if !self.enable_routines || self.places.is_empty() {
            return;
        }
        // The café director can be switched off after a district has
        // streamed out. Its households still own their schedules and slots.
        if self.enable_cafe_life || self.roster.has_streamed_households() {
            self.roster.observe_hour(hour);
            self.restore_nearby(focus);
        }
        if self.populated_cells.contains(&district_cell(focus)) {
            return;
        }
        let residents = self.citizens.iter().filter(|c| !crate::activities::is_visiting(c)).count();
        let mut requested = 24usize;
        let room = if self.enable_cafe_life {
            // A quiet, distant household still owns its citizen IDs, car and memories.
            // Budget it as retained state, not a second fully simulated neighbourhood.
            let mut active = 0;
            let mut nearby = 0;
            for c in &self.citizens {
                if crate::activities::is_visiting(c) {
                    continue;
                }
                if geom::hypot(c.pos[0] - focus[0], c.pos[1] - focus[1]) <= MATERIALIZE_RADIUS_M {
                    nearby += 1;
                    active += 1;
                } else if self.pinned_citizens.contains(&c.id)
                    || self.followed_citizen() == Some(c.id)
                    || c.materialized && !matches!(c.leg, CitizenLeg::InsidePortal { .. })
                {
                    active += 1;
                }
            }
            // Adjacent cells share households. A jump into an empty catchment
            // needs the startup density even if no one crosses another cell.
            requested = requested.max(self.district_population.saturating_sub(nearby));
            // Ongoing trips and pinned actors can temporarily occupy slots.
            // Use a bounded reserve for those actors before declining a new batch.
            let free = if residents + requested > MAX_RETAINED_CITIZENS {
                self.reusable_slots(focus, true, requested).len()
            } else { 0 };
            let capacity = (MAX_RETAINED_CITIZENS + MAX_STREAMED_CITIZENS)
                .saturating_sub(residents) + free;
            MAX_STREAMED_CITIZENS.saturating_sub(active).min(capacity)
        } else {
            MAX_STREAMED_CITIZENS.saturating_sub(residents)
        };
        let batch = room.min(requested);
        if batch >= 4 || self.enable_cafe_life && batch != 0 {
            self.populate_near_inner(net, focus, 380.0, batch, hour, true);
        }
    }

    pub(crate) fn hold_driver(&mut self, key:u64, owner:Option<CitizenId>) {
        self.boarding.insert(key,owner);
    }

    pub(crate) fn land_driver(&mut self, key:u64, feet:[f64;3], player:[f64;3]) {
        let Some(owner) = self.boarding.remove(&key) else { return };
        let pos = [feet[0],feet[2]];
        let yaw = (player[0]-pos[0]).atan2(player[2]-pos[1]);
        if let Some(c) = self.citizens.iter_mut().find(|c| Some(c.id)==owner) {
            self.former_drivers.insert(c.id, key);
            c.pos = pos;
            c.y = f64::NAN;
            c.yaw = yaw;
            c.speed = 0.0;
            return;
        }
        // Passing traffic joins the same ledger as a resident. Keep the
        // source identity for the wardrobe, even after the vehicle is gone.
        let id = self.citizens.len() as u32;
        let home = self.places.nearest_of_kind(PlaceKind::Home,pos[0],pos[1],500.).unwrap_or(ID_NONE);
        let personality = Personality::for_citizen(id,self.seed);
        self.former_drivers.insert(id,key);
        self.citizens.push(Citizen {
            id, walker_id: RESIDENT_WALKER_ID_BASE + id, home_place: home,
            work_place: home, favorite_supermarket: ID_NONE, favorite_cafe: ID_NONE,
            profile: CitizenProfile::default(), dog: None, avatar_override: AVATAR_DEFAULT,
            hero_candidate: false, personality, cruise_speed: 1.4,
            schedule: vec![ScheduleBlock { start_hour: 0.,place_id:home,place_kind:PlaceKind::Home,
                is_cashier_shift:false,is_dog_walk:false }], active_block:0, owned_car: None,
            leg: CitizenLeg::ReactingToCrime {thief_pos:[player[0],player[2]],confront:personality.volatility>0.35,timer_s:0.,duration_s:7.5},
            materialized:true,pos,y:f64::NAN,yaw,speed:0.,gait:0.,held_prop:HeldPropKind::None,
            last_social: SocialDirective::default(), audio_events:AUDIO_EVENT_ARGUE_SHOUT, car_audio_events:0,
        });
    }

    /// Steal or carjack a resident-owned vehicle by `vehicle_id`.
    /// Releases its stall, strips `owned_car`, safely ejects an occupied driver onto the curb,
    /// alerts nearby witnesses, and transitions the owner into `ReactingToCrime` before walking home.
    ///
    /// When `enable_stories` is active and the vehicle is occupied, runs `CrimeDirector::attempt_carjack`
    /// BEFORE removing `owned_car`: on `LockAndPanicDrive`, the driver keeps their car and speeds away
    /// (returning `None`); on `PullOutStruggle`/`ComplyAndBail`, the driver is ejected onto the curb
    /// with active crime choreography, passenger bailouts, and witness 911 escalation.
    pub fn steal_vehicle(
        &mut self,
        vehicle_id: u32,
        player_pos: [f64; 3],
        time: f64,
    ) -> Option<CarTheftOutcome> {
        let idx = self.citizens.iter().position(|c| c.owned_car.as_ref().is_some_and(|v| v.vehicle_id == vehicle_id))?;
        let cid = self.citizens[idx].id;
        let was_occupied = matches!(
            self.citizens[idx].leg,
            CitizenLeg::Driving { .. }
                | CitizenLeg::PullOutCar { .. }
                | CitizenLeg::ParkingCar { .. }
                | CitizenLeg::EnterCar { .. }
                | CitizenLeg::ExitCar { .. }
        );

        if self.enable_stories && was_occupied {
            self.sync_story_switches();
            if let Some(enc_id) = self.start_occupied_carjack(idx, player_pos, false, time) {
                if let Some(enc) = self.crime.carjacking(enc_id).cloned() {
                    if enc.outcome == CarjackOutcome::LockAndPanicDrive {
                        // Driver locks doors, chirps tires, and floors the gas — keep `owned_car`!
                        self.carjack_evade_boosts.insert(
                            vehicle_id,
                            (enc.evade_speed_mps, enc.evade_duration_s, enc.evade_heading),
                        );
                        self.citizens[idx].car_audio_events |=
                            AUDIO_EVENT_TIRE_CHIRP | AUDIO_EVENT_CAR_LOCK_CHIRP | AUDIO_EVENT_HORN_ANGRY;
                        if let Some(car) = &mut self.citizens[idx].owned_car {
                            car.lock_flash = true;
                            car.horn_timer_s = 6.0;
                        }
                        return None;
                    }
                    // For PullOutStruggle / ComplyAndBail via legacy `steal_vehicle`, mark capture applied
                    // so `step_with_world` doesn't double-eject, and bail passengers immediately.
                    self.applied_carjack_captures.insert(enc_id);
                    self.bail_carjack_passengers(&enc, player_pos);
                }
            }
        }

        let car = self.citizens[idx].owned_car.take()?;

        if let Some(sid) = car.current_stall {
            self.stalls.release(sid, cid);
        }
        if let CitizenLeg::Driving { dest_stall: Some(sid), .. }
        | CitizenLeg::PullOutCar { dest_stall: Some(sid), .. }
        | CitizenLeg::ParkingCar { stall_id: sid, .. } = self.citizens[idx].leg
        {
            self.stalls.release(sid, cid);
        }

        let (s, c) = car.heading.sin_cos();
        let eject_side = car.wid * 0.5 + 0.95;
        let eject_pos = [car.pos[0] + c * eject_side, car.pos[1] - s * eject_side];

        let owner_nearby = was_occupied
            || (self.citizens[idx].materialized
                && !matches!(self.citizens[idx].leg, CitizenLeg::InsidePortal { .. })
                && geom::hypot(self.citizens[idx].pos[0] - car.pos[0], self.citizens[idx].pos[1] - car.pos[1]) <= 40.0);

        let pers = self.citizens[idx].personality;
        let is_child = self.citizens[idx].profile.age_group == AgeGroup::Child;
        let owner_confronts = owner_nearby && !is_child && (pers.volatility > 0.35 || !was_occupied);

        if was_occupied {
            self.citizens[idx].pos = eject_pos;
            self.citizens[idx].y = f64::NAN;
            self.citizens[idx].yaw = (player_pos[0] - eject_pos[0]).atan2(player_pos[2] - eject_pos[1]);
            self.citizens[idx].speed = 0.0;
            self.citizens[idx].materialized = true;
            self.pinned_citizens.insert(cid);
        }

        if owner_nearby {
            self.citizens[idx].audio_events |= AUDIO_EVENT_ARGUE_SHOUT;
            self.citizens[idx].car_audio_events |= AUDIO_EVENT_HORN_ANGRY | AUDIO_EVENT_CAR_DOOR_OPEN;
            self.citizens[idx].leg = CitizenLeg::ReactingToCrime {
                thief_pos: [player_pos[0], player_pos[2]],
                confront: owner_confronts,
                timer_s: 0.0,
                duration_s: if owner_confronts { 8.5 } else { 7.5 },
            };
        }

        // Gather materialized witnesses within 22 m of the car theft.
        let witnesses: Vec<u32> = self
            .citizens
            .iter()
            .filter(|o| {
                o.id != cid
                    && o.materialized
                    && !matches!(o.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                    && geom::hypot(o.pos[0] - car.pos[0], o.pos[1] - car.pos[1]) <= 22.0
            })
            .map(|o| o.id)
            .collect();

        if self.enable_behavior {
            // Let behavior engine drive personality-diverse witness reactions (ConfrontThief, PanicFlee,
            // PauseInspectOrFilm, WarySidestep, CrossStreetAvoid, VerbalSnap) instead of hardcoded wid%3 cloning.
            self.social.record_car_theft(
                owner_nearby.then_some(cid),
                owner_confronts,
                &[],
                player_pos,
                time,
            );
            for &wid in &witnesses {
                let em = self.social.emotion_mut(wid);
                em.arousal = em.arousal.max(0.58);
                em.stress = em.stress.max(0.45);
                em.valence = em.valence.min(-0.35);
            }
        } else {
            self.social.record_car_theft(
                owner_nearby.then_some(cid),
                owner_confronts,
                &witnesses,
                player_pos,
                time,
            );
        }
        self.pending_sounds.push(SoundImpulse {
            pos: car.pos,
            y: player_pos[1],
            loudness: 1.35,
            source_citizen: cid,
        });
        if self.enable_behavior {
            let witness_info: Vec<(u32, f64, PlaceId)> = self
                .citizens
                .iter()
                .filter(|o| {
                    o.id != cid
                        && o.materialized
                        && !matches!(o.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                        && geom::hypot(o.pos[0] - car.pos[0], o.pos[1] - car.pos[1]) <= 24.0
                })
                .map(|o| {
                    let d = geom::hypot(o.pos[0] - car.pos[0], o.pos[1] - car.pos[1]);
                    let pid = o.schedule.get(o.active_block).map_or(o.home_place, |b| b.place_id);
                    (o.id, d, pid)
                })
                .collect();
            let v_place = self.citizens[idx]
                .schedule
                .get(self.citizens[idx].active_block)
                .map_or(self.citizens[idx].home_place, |b| b.place_id);
            self.behavior.record_car_theft(
                cid,
                owner_nearby,
                &witness_info,
                player_pos,
                v_place,
                time,
                &mut self.social.graph,
            );
            self.last_time = self.last_time.max(time);
            if owner_nearby {
                let owner_inp = self.dialogue_actor_input(&self.citizens[idx], time);
                let kind = if owner_confronts {
                    BargeInKind::CarTheftVictimConfront
                } else {
                    BargeInKind::CarTheftVictimFlee
                };
                let _ = self
                    .dialogue
                    .trigger_barge_in(&owner_inp, kind, player_pos, self.rain_intensity, time);
            }
            let mut sorted_w = witness_info.clone();
            sorted_w.sort_by(|a, b| {
                let a_sp = self.dialogue.is_citizen_speaking(a.0, time);
                let b_sp = self.dialogue.is_citizen_speaking(b.0, time);
                b_sp.cmp(&a_sp).then(a.1.total_cmp(&b.1)).then(a.0.cmp(&b.0))
            });
            for &(wid, _, _) in sorted_w.iter().take(3) {
                if let Some(wc) = self.citizens.iter().find(|c| c.id == wid).cloned() {
                    let winp = self.dialogue_actor_input(&wc, time);
                    let _ = self.dialogue.trigger_barge_in(
                        &winp,
                        BargeInKind::CarTheftWitness,
                        player_pos,
                        self.rain_intensity,
                        time,
                    );
                }
            }
        }
        self.stats.cars_stolen += 1;

        Some(CarTheftOutcome {
            vehicle_id,
            owner_citizen_id: cid,
            was_occupied,
            owner_confronts,
            witnesses_alerted: witnesses.len(),
        })
    }

    /// React to the player physically bumping/shoving a walker (`walker_id`).
    pub fn bump_walker(&mut self, walker_id: u32, player_pos: [f64; 3], impulse_speed: f32, time: f64) {
        let target_cid = self
            .citizens
            .iter()
            .find(|c| c.walker_id == walker_id || c.id == walker_id)
            .map(|c| c.id)
            .unwrap_or(walker_id);
        if self.enable_cafe_life { self.interrupt_cafe(target_cid); }
        let intensity = (impulse_speed / 4.5).clamp(0.4, 1.0);
        if self.enable_behavior {
            let pers = self
                .citizens
                .iter()
                .find(|c| c.id == target_cid)
                .map_or_else(|| Personality::for_citizen(target_cid, self.seed), |c| c.personality);
            // Smoothly modulate bump escalation by volatility and impatience (zero ceiling saturation).
            let esc_prob = (0.76 * pers.volatility + 0.24 * (1.0 - pers.patience) + 0.08 * (intensity - 0.6))
                .clamp(0.05, 0.96);
            let roll = Key::new()
                .int(self.seed as u64)
                .str("-bump-esc-")
                .int(target_cid as u64)
                .sep()
                .int((time * 2.0) as u64)
                .draw() as f32;
            let state = if roll < esc_prob {
                SocialState::ArgueTalk
            } else if pers.volatility > 0.28 || intensity > 0.70 {
                SocialState::Glare
            } else {
                SocialState::ColdAvoid
            };
            let anger_delta = (0.12 + 0.64 * pers.volatility) * intensity;
            let arousal_delta = (0.30 + 0.36 * pers.volatility) * intensity;
            let stress_delta = (0.28 + 0.28 * (1.0 - pers.patience)) * intensity;
            let valence_delta = -(0.30 + 0.42 * pers.volatility) * intensity;
            self.social.record_player_bump_modulated(
                target_cid,
                player_pos,
                state,
                anger_delta,
                arousal_delta,
                stress_delta,
                valence_delta,
                time,
            );
            if let Some(c) = self.citizens.iter_mut().find(|c| c.id == target_cid) {
                c.audio_events |= match state {
                    SocialState::ArgueTalk => AUDIO_EVENT_ARGUE_SHOUT,
                    SocialState::Glare => AUDIO_EVENT_SCOFF,
                    _ => AUDIO_EVENT_NONE,
                };
            }
            let v_place = self
                .citizens
                .iter()
                .find(|c| c.id == target_cid)
                .map_or(ID_NONE, |c| c.schedule.get(c.active_block).map_or(c.home_place, |b| b.place_id));
            let witness_info: Vec<(u32, f64, PlaceId)> = self
                .citizens
                .iter()
                .filter(|o| {
                    o.id != target_cid
                        && o.materialized
                        && !matches!(o.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                        && geom::hypot(o.pos[0] - player_pos[0], o.pos[1] - player_pos[2]) <= 16.0
                })
                .map(|o| {
                    let d = geom::hypot(o.pos[0] - player_pos[0], o.pos[1] - player_pos[2]);
                    let pid = o.schedule.get(o.active_block).map_or(o.home_place, |b| b.place_id);
                    (o.id, d, pid)
                })
                .collect();
            self.behavior.record_player_bump(
                target_cid,
                &witness_info,
                player_pos,
                intensity,
                v_place,
                time,
                &mut self.social.graph,
            );
            self.last_time = self.last_time.max(time);
            if let Some(vc) = self.citizens.iter().find(|c| c.id == target_cid).cloned() {
                let vinp = self.dialogue_actor_input(&vc, time);
                let _ = self.dialogue.trigger_barge_in(
                    &vinp,
                    BargeInKind::Bump,
                    player_pos,
                    self.rain_intensity,
                    time,
                );
            }
            for &(wid, dist, _) in &witness_info {
                if dist <= 10.0 && self.dialogue.is_citizen_speaking(wid, time) {
                    if let Some(wc) = self.citizens.iter().find(|c| c.id == wid).cloned() {
                        let winp = self.dialogue_actor_input(&wc, time);
                        let _ = self.dialogue.trigger_barge_in(
                            &winp,
                            BargeInKind::Bump,
                            player_pos,
                            self.rain_intensity,
                            time,
                        );
                    }
                }
            }
        } else {
            self.social.record_player_bump(target_cid, player_pos, intensity, time);
            if let Some(c) = self.citizens.iter_mut().find(|c| c.id == target_cid) {
                c.audio_events |= if intensity >= 0.75 { AUDIO_EVENT_ARGUE_SHOUT } else { AUDIO_EVENT_SCOFF };
            }
        }
        if self.enable_stories && impulse_speed >= 2.2 {
            self.sync_story_switches();
            if let Some(target_idx) = self.citizens.iter().position(|c| c.id == target_cid) {
                let target_inp = self.crime_citizen_input(&self.citizens[target_idx]);
                let nearby = self.nearby_crime_witnesses(target_cid, [player_pos[0], player_pos[2]], 24.0);
                if let Some(_stage) = self.crime.record_player_action(
                    &target_inp,
                    PlayerAction::Shove,
                    [player_pos[0], player_pos[2]],
                    false,
                    &nearby,
                    time,
                ) {
                    self.citizens[target_idx].audio_events |= AUDIO_EVENT_SHOVE_IMPACT;
                    self.behavior.record_commotion(player_pos, intensity, target_cid, time);
                }
            }
        }
        self.stats.player_bumps += 1;
    }

    /// Alert nearby on-foot citizens when the player sounds a car horn.
    pub fn player_honk(&mut self, pos: [f64; 3], time: f64) {
        let near: Vec<u32> = self
            .citizens
            .iter()
            .filter(|c| {
                c.materialized
                    && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                    && geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[2]) <= 18.0
            })
            .map(|c| c.id)
            .collect();
        self.social.record_honk_startle(&near, pos, time);
        self.pending_sounds.push(SoundImpulse {
            pos: [pos[0], pos[2]],
            y: pos[1],
            loudness: 1.2,
            source_citizen: ID_NONE,
        });
        if self.enable_behavior {
            let affected: Vec<(u32, f64, PlaceId)> = self
                .citizens
                .iter()
                .filter(|c| {
                    c.materialized
                        && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                        && geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[2]) <= 18.0
                })
                .map(|c| {
                    let d = geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[2]);
                    let pid = c.schedule.get(c.active_block).map_or(c.home_place, |b| b.place_id);
                    (c.id, d, pid)
                })
                .collect();
            self.behavior
                .record_player_honk(&affected, pos, time, &mut self.social.graph);
            self.last_time = self.last_time.max(time);
            let mut honk_targets = affected;
            honk_targets.sort_by(|a, b| {
                let a_sp = self.dialogue.is_citizen_speaking(a.0, time);
                let b_sp = self.dialogue.is_citizen_speaking(b.0, time);
                b_sp.cmp(&a_sp).then(a.1.total_cmp(&b.1)).then(a.0.cmp(&b.0))
            });
            for &(cid, _, _) in honk_targets.iter().take(3) {
                if let Some(hc) = self.citizens.iter().find(|c| c.id == cid).cloned() {
                    let hinp = self.dialogue_actor_input(&hc, time);
                    let _ = self.dialogue.trigger_barge_in(
                        &hinp,
                        BargeInKind::LoudHonk,
                        pos,
                        self.rain_intensity,
                        time,
                    );
                }
            }
        }
    }

    /// (`--npc-stories`) Deliberate player shove on a walker (`walker_id` or `citizen_id`).
    /// Feeds the 25 s decaying shove-to-brawl state machine (`ShoveRecoil` -> `AggressivePushBack`/
    /// `SternWarningHold`/`PanicRetreat` -> `MeleeBrawl`/`PanicFlee`). No-op when `!enable_stories`.
    pub fn player_shove(
        &mut self,
        walker_id: u32,
        player_pos: [f64; 3],
        _player_yaw: f64,
        time: f64,
    ) -> Option<ShoveEscalationStage> {
        if !self.enable_stories {
            return None;
        }
        self.record_player_crime_hit(walker_id, PlayerAction::Shove, player_pos, false, time)
    }

    /// (`--npc-stories`) Deliberate player punch/strike on a walker (`walker_id` or `citizen_id`).
    /// Immediately escalates to `MeleeBrawl` (if `courage >= 0.48` & adult) or `PanicFlee` + witnesses.
    /// No-op when `!enable_stories`.
    pub fn player_strike(
        &mut self,
        walker_id: u32,
        player_pos: [f64; 3],
        _player_yaw: f64,
        time: f64,
    ) -> Option<ShoveEscalationStage> {
        if !self.enable_stories {
            return None;
        }
        self.record_player_crime_hit(walker_id, PlayerAction::Strike, player_pos, false, time)
    }

    /// (`--npc-stories`) Attempt to carjack a resident vehicle (`vehicle_id`).
    /// For occupied vehicles, initiates `CrimeDirector::attempt_carjack` (`LockAndPanicDrive`,
    /// `PullOutStruggle` + `CurbTumble`, or `ComplyAndBail`, plus independent passenger outcomes)
    /// and returns `Some(encounter_id)`. For unoccupied parked cars, delegates to `steal_vehicle`.
    /// No-op when `!enable_stories`.
    pub fn player_attempt_carjack(
        &mut self,
        vehicle_id: u32,
        player_pos: [f64; 3],
        _player_yaw: f64,
        player_armed: bool,
        time: f64,
    ) -> Option<u32> {
        if !self.enable_stories {
            return None;
        }
        self.sync_story_switches();
        let idx = self
            .citizens
            .iter()
            .position(|c| c.owned_car.as_ref().is_some_and(|v| v.vehicle_id == vehicle_id))?;
        let was_occupied = matches!(
            self.citizens[idx].leg,
            CitizenLeg::Driving { .. }
                | CitizenLeg::PullOutCar { .. }
                | CitizenLeg::ParkingCar { .. }
                | CitizenLeg::EnterCar { .. }
                | CitizenLeg::ExitCar { .. }
        );
        if !was_occupied {
            let _ = self.steal_vehicle(vehicle_id, player_pos, time);
            return None;
        }
        self.start_occupied_carjack(idx, player_pos, player_armed, time)
    }

    /// (`--npc-stories`) Initiate a store robbery inside `venue_id` (e.g. Bay Market).
    /// Cashiers branch across `HandsUpComply` -> `OpenRegisterHandCash`, `DuckBehindCounterAlarm`
    /// (1.8 s silent alarm -> police dispatch), or rare `BraveResist`; shoppers split across
    /// `DropToFloorCover`, `BoltForExit`, `HideBehindAisle`, and `CovertDial911`.
    /// No-op when `!enable_stories`.
    pub fn player_rob_store(
        &mut self,
        venue_id: VenueId,
        player_pos: [f64; 3],
        player_armed: bool,
        time: f64,
    ) -> Option<u32> {
        if !self.enable_stories {
            return None;
        }
        self.sync_story_switches();
        let (store_pos, radius_m) = if let Some(v) = self.venues.get(venue_id) {
            ([v.door_center[0], v.door_center[2]], v.radius_m.max(22.0))
        } else if let Some(p) = self.places.get(venue_id) {
            (p.door.pos, 22.0)
        } else {
            ([player_pos[0], player_pos[2]], 22.0)
        };

        let mut cashier_ids = Vec::new();
        let mut shopper_ids = Vec::new();
        let mut profiles = Vec::new();
        for c in &self.citizens {
            if !c.materialized {
                continue;
            }
            let in_this_venue =
                matches!(c.leg, CitizenLeg::InVenue { venue_id: vid, .. } if vid == venue_id);
            let near_store = geom::hypot(c.pos[0] - store_pos[0], c.pos[1] - store_pos[1]) <= radius_m;
            if !in_this_venue && !near_store {
                continue;
            }
            if matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. }) {
                continue;
            }
            profiles.push((c.id, self.crime_citizen_input(c).profile()));
            let is_cashier = matches!(c.leg, CitizenLeg::InVenue { stage: VenueStage::CashierDuty, .. })
                || c.profile.occupation == Occupation::Cashier;
            if is_cashier {
                cashier_ids.push(c.id);
            } else {
                shopper_ids.push(c.id);
            }
        }
        for (cid, prof) in profiles {
            self.crime.register_citizen_profile(cid, prof);
        }
        cashier_ids.sort_unstable();
        shopper_ids.sort_unstable();

        let enc_id = self.crime.trigger_store_robbery(
            venue_id,
            store_pos,
            &cashier_ids,
            &shopper_ids,
            [player_pos[0], player_pos[2]],
            player_armed,
            time,
        )?;

        self.behavior
            .record_commotion(player_pos, if player_armed { 0.98 } else { 0.85 }, PLAYER_ACTOR_ID, time);
        self.pending_sounds.push(SoundImpulse {
            pos: store_pos,
            y: player_pos[1],
            loudness: 1.4,
            source_citizen: ID_NONE,
        });
        Some(enc_id)
    }

    /// (`--npc-stories`) Brandish a weapon / intimidate nearby citizens at `player_pos`,
    /// immediately aborting in-progress witness 911 calls within armed intimidation range.
    /// Returns the sorted list of caller `CitizenId`s whose 911 calls were aborted.
    /// No-op when `!enable_stories`.
    pub fn player_brandish_weapon(
        &mut self,
        player_pos: [f64; 3],
        _player_yaw: f64,
        time: f64,
    ) -> Vec<CitizenId> {
        if !self.enable_stories {
            return Vec::new();
        }
        self.sync_story_switches();
        let p2 = [player_pos[0], player_pos[2]];
        let aborted = self.crime.intimidate_nearby(p2, true, time);
        let nearest = self
            .citizens
            .iter()
            .filter(|c| {
                c.materialized
                    && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                    && geom::hypot(c.pos[0] - p2[0], c.pos[1] - p2[1]) <= 10.0
            })
            .min_by(|a, b| {
                let da = geom::hypot(a.pos[0] - p2[0], a.pos[1] - p2[1]);
                let db = geom::hypot(b.pos[0] - p2[0], b.pos[1] - p2[1]);
                da.total_cmp(&db).then(a.id.cmp(&b.id))
            })
            .map(|c| self.crime_citizen_input(c));
        if let Some(target) = nearest {
            let nearby = self.nearby_crime_witnesses(target.citizen_id, p2, 24.0);
            let _ = self.crime.record_player_action(
                &target,
                PlayerAction::Intimidate,
                p2,
                true,
                &nearby,
                time,
            );
        }
        self.behavior.record_commotion(player_pos, 0.92, PLAYER_ACTOR_ID, time);
        self.pending_sounds.push(SoundImpulse {
            pos: p2,
            y: player_pos[1],
            loudness: 1.3,
            source_citizen: ID_NONE,
        });
        aborted
    }

    fn crime_citizen_input(&self, c: &Citizen) -> CrimeCitizenInput {
        let voice = NpcVoiceProfile::for_citizen(
            c.id,
            self.seed,
            c.profile.age_group,
            c.profile.occupation,
            c.personality,
        );
        let ext = ExtendedPersonality::for_citizen(c.id, self.seed, c.personality);
        let in_vehicle = matches!(
            c.leg,
            CitizenLeg::Driving { .. }
                | CitizenLeg::PullOutCar { .. }
                | CitizenLeg::ParkingCar { .. }
                | CitizenLeg::EnterCar { .. }
                | CitizenLeg::ExitCar { .. }
        );
        let outdoors = !in_vehicle
            && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::InVenue { .. });
        CrimeCitizenInput {
            citizen_id: c.id,
            pos: c.pos,
            yaw: c.yaw,
            personality: ext,
            age_group: c.profile.age_group,
            age_band: voice.age_band,
            occupation: c.profile.occupation,
            outdoors,
            in_vehicle,
        }
    }

    fn nearby_crime_witnesses(
        &self,
        exclude_cid: CitizenId,
        center: P2,
        radius_m: f64,
    ) -> Vec<CrimeCitizenInput> {
        let mut out: Vec<CrimeCitizenInput> = self
            .citizens
            .iter()
            .filter(|o| {
                o.id != exclude_cid
                    && o.materialized
                    && !matches!(o.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. })
                    && geom::hypot(o.pos[0] - center[0], o.pos[1] - center[1]) <= radius_m
            })
            .map(|o| self.crime_citizen_input(o))
            .collect();
        out.sort_unstable_by_key(|w| w.citizen_id);
        out
    }

    fn record_player_crime_hit(
        &mut self,
        walker_id: u32,
        action: PlayerAction,
        player_pos: [f64; 3],
        player_armed: bool,
        time: f64,
    ) -> Option<ShoveEscalationStage> {
        self.sync_story_switches();
        let idx = self
            .citizens
            .iter()
            .position(|c| c.walker_id == walker_id || c.id == walker_id)?;
        let target_cid = self.citizens[idx].id;
        let target_inp = self.crime_citizen_input(&self.citizens[idx]);
        let nearby = self.nearby_crime_witnesses(target_cid, [player_pos[0], player_pos[2]], 24.0);
        let stage = self.crime.record_player_action(
            &target_inp,
            action,
            [player_pos[0], player_pos[2]],
            player_armed,
            &nearby,
            time,
        )?;

        self.citizens[idx].audio_events |= match action {
            PlayerAction::Strike => AUDIO_EVENT_BRAWL_STRIKE | AUDIO_EVENT_ARGUE_SHOUT,
            _ => AUDIO_EVENT_SHOVE_IMPACT | AUDIO_EVENT_ARGUE_SHOUT,
        };
        let em = self.social.emotion_mut(target_cid);
        match stage {
            ShoveEscalationStage::PanicRetreat | ShoveEscalationStage::PanicFlee => {
                em.stress = em.stress.max(0.90);
                em.arousal = em.arousal.max(0.92);
                em.valence = em.valence.min(-0.85);
            }
            ShoveEscalationStage::MeleeBrawl => {
                em.anger = 1.0;
                em.arousal = 1.0;
                em.stress = em.stress.max(0.85);
                em.valence = -1.0;
            }
            _ => {
                em.anger = (em.anger + 0.45).min(1.0);
                em.arousal = (em.arousal + 0.50).min(1.0);
                em.stress = (em.stress + 0.35).min(1.0);
                em.valence = (em.valence - 0.45).max(-1.0);
            }
        }
        let place_id = self.citizens[idx]
            .schedule
            .get(self.citizens[idx].active_block)
            .map_or(self.citizens[idx].home_place, |b| b.place_id);
        self.behavior.record_memory(
            target_cid,
            MemoryEntry {
                time,
                actor_id: PLAYER_ACTOR_ID,
                kind: MemoryKind::BumpedByPlayer,
                place_id,
                salience: if action == PlayerAction::Strike { 0.95 } else { 0.72 },
                valence: if action == PlayerAction::Strike { -0.95 } else { -0.68 },
                confidence: 1.0,
            },
            &mut self.social.graph,
        );
        self.behavior.record_commotion(
            player_pos,
            if action == PlayerAction::Strike { 0.88 } else { 0.55 },
            target_cid,
            time,
        );
        self.pending_sounds.push(SoundImpulse {
            pos: self.citizens[idx].pos,
            y: player_pos[1],
            loudness: if action == PlayerAction::Strike { 1.3 } else { 0.95 },
            source_citizen: target_cid,
        });
        self.stats.player_bumps += 1;
        Some(stage)
    }

    fn start_occupied_carjack(
        &mut self,
        idx: usize,
        player_pos: [f64; 3],
        player_armed: bool,
        time: f64,
    ) -> Option<u32> {
        let car = self.citizens[idx].owned_car.as_ref()?.clone();
        let driver_id = self.citizens[idx].id;
        let driver_inp = self.crime_citizen_input(&self.citizens[idx]);
        self.crime.register_citizen_profile(driver_id, driver_inp.profile());

        let engine_running = !car.parked
            || matches!(
                self.citizens[idx].leg,
                CitizenLeg::Driving { .. }
                    | CitizenLeg::PullOutCar { .. }
                    | CitizenLeg::ParkingCar { .. }
            );
        let blocked_ahead = self.citizens.iter().any(|o| {
            o.id != driver_id
                && o.owned_car.as_ref().is_some_and(|ov| {
                    ov.lane == car.lane
                        && ov.arc > car.arc
                        && (ov.arc - car.arc) < (car.len + ov.len) * 0.5 + 8.0
                })
        });
        let lane_clear_ahead =
            engine_running && !car.parked && !(car.braking && car.speed <= 0.1) && !blocked_ahead;

        let passenger_ids: Vec<CitizenId> = self
            .vehicle_passengers
            .get(&car.vehicle_id)
            .cloned()
            .unwrap_or_default();
        for &pid in &passenger_ids {
            if let Some(pc) = self.citizens.iter().find(|c| c.id == pid) {
                let pinp = self.crime_citizen_input(pc);
                self.crime.register_citizen_profile(pid, pinp.profile());
            }
        }

        let enc_id = self.crime.attempt_carjack(
            car.vehicle_id,
            driver_id,
            &passenger_ids,
            car.pos,
            car.heading,
            lane_clear_ahead,
            engine_running,
            driver_inp.personality,
            player_armed,
            time,
        )?;
        self.behavior.record_commotion(
            player_pos,
            if player_armed { 0.96 } else { 0.85 },
            driver_id,
            time,
        );
        self.pending_sounds.push(SoundImpulse {
            pos: car.pos,
            y: player_pos[1],
            loudness: 1.35,
            source_citizen: driver_id,
        });
        Some(enc_id)
    }

    fn bail_carjack_passengers(&mut self, enc: &crate::crime::CarjackingEncounter, player_pos: [f64; 3]) {
        for p in &enc.passengers {
            if let Some(pc) = self.citizens.iter_mut().find(|c| c.id == p.citizen_id) {
                pc.pos = p.opposite_door_pos;
                pc.y = f64::NAN;
                pc.yaw = (p.opposite_door_pos[0] - player_pos[0])
                    .atan2(p.opposite_door_pos[1] - player_pos[2]);
                pc.speed = 0.0;
                pc.materialized = true;
                self.pinned_citizens.insert(pc.id);
                if matches!(pc.leg, CitizenLeg::InsidePortal { .. }) {
                    pc.leg = CitizenLeg::Walking {
                        goal: p.opposite_door_pos,
                        purpose: WalkPurpose::Stroll,
                        route: None,
                        step_idx: 0,
                        footway: NONE,
                        arc: 0.0,
                        dir: 1,
                        kerb_wait: None,
                        crossing_leg: None,
                    };
                }
            }
        }
        self.vehicle_passengers.remove(&enc.vehicle_id);
    }

    fn apply_carjack_capture(&mut self, vd: CrimeVehicleDirective, player_pos: [f64; 3]) {
        if !self.applied_carjack_captures.insert(vd.encounter_id) {
            return;
        }
        let Some(enc) = self.crime.carjacking(vd.encounter_id).cloned() else {
            return;
        };
        if let Some(idx) = self.citizens.iter().position(|c| {
            c.id == enc.driver_id
                && c.owned_car.as_ref().is_some_and(|v| v.vehicle_id == vd.vehicle_id)
        }) {
            if let Some(car) = self.citizens[idx].owned_car.take() {
                if let Some(sid) = car.current_stall {
                    self.stalls.release(sid, enc.driver_id);
                }
            }
            if let CitizenLeg::Driving { dest_stall: Some(sid), .. }
            | CitizenLeg::PullOutCar { dest_stall: Some(sid), .. }
            | CitizenLeg::ParkingCar { stall_id: sid, .. } = self.citizens[idx].leg
            {
                self.stalls.release(sid, enc.driver_id);
            }
            let eject = enc.curb_eject_pos;
            self.citizens[idx].pos = eject;
            self.citizens[idx].y = f64::NAN;
            self.citizens[idx].yaw = (player_pos[0] - eject[0]).atan2(player_pos[2] - eject[1]);
            self.citizens[idx].speed = 0.0;
            self.citizens[idx].materialized = true;
            self.pinned_citizens.insert(enc.driver_id);
            self.citizens[idx].audio_events |= AUDIO_EVENT_ARGUE_SHOUT;
            self.citizens[idx].leg = CitizenLeg::ReactingToCrime {
                thief_pos: [player_pos[0], player_pos[2]],
                confront: enc.driver_post_confront,
                timer_s: 0.0,
                duration_s: 8.5,
            };
            self.stats.cars_stolen += 1;
        }
        self.bail_carjack_passengers(&enc, player_pos);
    }

    fn dispatch_crime_dialogue(
        &mut self,
        trig: &CrimeDialogueTrigger,
        listener_pos: [f64; 3],
        time: f64,
    ) {
        let Some(speaker) = self.citizens.iter().find(|c| c.id == trig.speaker_id).cloned() else {
            return;
        };
        let actor = self.dialogue_actor_input(&speaker, time);
        if trig.kind == CrimeDialogueKind::Witness911Call {
            let loc = self.location_label_near(trig.pos);
            let crime_kind = if trig.context_hint.contains("store_robbery") {
                "store_robbery"
            } else if trig.context_hint.contains("carjacking") {
                "carjacking"
            } else if trig.context_hint.contains("street_brawl") {
                "street_brawl"
            } else if trig.context_hint.contains("armed") {
                "armed_threat"
            } else {
                "assault_shove"
            };
            let req = Witness911Request {
                crime_kind,
                location_label: loc.as_str(),
                incident_pos: [trig.pos[0], 0.0, trig.pos[1]],
                listener_pos,
                covert_whisper: trig.emotion_tag == EMOTION_WHISPERED_911,
                turn_index: 0,
                severity: 0.88,
                rain_intensity: self.rain_intensity,
            };
            let _ = self.dialogue.emit_911_call(&actor, &req, time);
            return;
        }

        let (topic, stage, secondary, armed) = match trig.kind {
            CrimeDialogueKind::ShoveEscalation => {
                (DialogueTopic::ShoveEscalation, "shove_escalation", false, false)
            }
            CrimeDialogueKind::CarjackingStruggle => {
                (DialogueTopic::CarjackingStruggle, "carjack_pull_out", false, false)
            }
            CrimeDialogueKind::CarjackingComply => {
                (DialogueTopic::CarjackingComply, "carjack_comply", false, true)
            }
            CrimeDialogueKind::CarjackingLockFlee => {
                (DialogueTopic::CarjackingStruggle, "carjack_lock_flee", false, false)
            }
            CrimeDialogueKind::PassengerBailScream => {
                (DialogueTopic::CarjackingStruggle, "passenger_bail", true, false)
            }
            CrimeDialogueKind::StoreRobberyCashierComply => {
                (DialogueTopic::StoreRobberyCashier, "robbery_hands_up", false, true)
            }
            CrimeDialogueKind::StoreRobberyCashierAlarm => {
                (DialogueTopic::StoreRobberyCashier, "robbery_silent_alarm", false, true)
            }
            CrimeDialogueKind::StoreRobberyCashierResist => {
                (DialogueTopic::StoreRobberyCashier, "robbery_brave_resist", true, false)
            }
            CrimeDialogueKind::StoreRobberyCustomer => {
                (DialogueTopic::StoreRobberyCustomer, "robbery_customer", false, true)
            }
            CrimeDialogueKind::WitnessBystanderReact => {
                (DialogueTopic::WitnessGossip, "crime_witness", true, false)
            }
            CrimeDialogueKind::Witness911Call => unreachable!(),
        };
        let req = CrimeDialogueRequest {
            topic,
            crime_stage: stage,
            escalation_level: trig.escalation_turn,
            listener_id: trig.target_id,
            event_pos: [trig.pos[0], 0.0, trig.pos[1]],
            listener_pos,
            is_secondary_role: secondary,
            is_armed_threat: armed,
            emotion_override: Some(trig.emotion_tag),
            rain_intensity: self.rain_intensity,
            recent_memory: None,
        };
        let _ = self.dialogue.emit_crime_line(&actor, &req, time);
    }

    fn dispatch_story_dialogue(
        &mut self,
        speaker_id: CitizenId,
        listener_id: Option<CitizenId>,
        topic_hint: StoryTopicHint,
        emotion_tag: &'static str,
        text_context: &str,
        listener_pos: [f64; 3],
        time: f64,
    ) {
        let Some(speaker) = self.citizens.iter().find(|c| c.id == speaker_id).cloned() else {
            return;
        };
        let actor = self.dialogue_actor_input(&speaker, time);
        if topic_hint == StoryTopicHint::Witness911Call {
            let loc = self.location_label_near(speaker.pos);
            let req = Witness911Request {
                crime_kind: if text_context.contains("armed") { "armed_standoff" } else { "street_brawl" },
                location_label: loc.as_str(),
                incident_pos: [speaker.pos[0], 0.0, speaker.pos[1]],
                listener_pos,
                covert_whisper: emotion_tag == EMOTION_WHISPERED_911,
                turn_index: 0,
                severity: 0.86,
                rain_intensity: self.rain_intensity,
            };
            let _ = self.dialogue.emit_911_call(&actor, &req, time);
            return;
        }

        let partner_pos = listener_id
            .and_then(|lid| self.citizens.iter().find(|c| c.id == lid))
            .map_or([f64::NAN; 3], |p| {
                if crate::cafe_life::on_a_chair(&p.leg) {
                    return crate::cafe_life::partner_eye(p, 0.0);
                }
                let y = if p.y.is_finite() { p.y } else { 0.0 };
                [p.pos[0], y + 1.60, p.pos[1]]
            });
        let relationship = listener_id
            .and_then(|lid| self.social.graph.get(speaker_id, lid))
            .map_or("stranger", |e| match e.kind {
                crate::social::RelationKind::Friend | crate::social::RelationKind::Family => "friend",
                crate::social::RelationKind::Neighbor | crate::social::RelationKind::Coworker => "neighbor",
                crate::social::RelationKind::Rival | crate::social::RelationKind::Enemy => "rival",
                _ => "stranger",
            });
        let sd = self.last_story_directives.get(&speaker_id).copied();
        let escalation_level = sd.map_or(0, |d| d.escalation_level);
        let is_bystander = sd.is_some_and(|d| {
            matches!(
                d.role,
                StoryRole::BystanderFilm
                    | StoryRole::Bystander911
                    | StoryRole::BystanderScatter
                    | StoryRole::BystanderIntervene
                    | StoryRole::Audience
            )
        });
        let turn_entry = self.story_dialogue_turns.entry(speaker_id).or_insert(0);
        let turn_index = *turn_entry;
        *turn_entry = (*turn_entry + 1) % 5;

        let topic = match topic_hint {
            StoryTopicHint::CornerHangout => DialogueTopic::CornerHangout,
            StoryTopicHint::SmokeBreak => DialogueTopic::SmokeBreak,
            StoryTopicHint::NpcBrawl => DialogueTopic::NpcBrawl,
            StoryTopicHint::ShoveEscalation => DialogueTopic::ShoveEscalation,
            StoryTopicHint::RoadRage => DialogueTopic::RoadRage,
            StoryTopicHint::PettyTheftChase => DialogueTopic::NpcBrawl,
            StoryTopicHint::StreetBusker => DialogueTopic::StreetBusker,
            StoryTopicHint::JoggerMeetup => {
                if speaker.dog.as_ref().is_some_and(|d| d.active) {
                    DialogueTopic::DogWalk
                } else {
                    DialogueTopic::FriendlyGreeting
                }
            }
            StoryTopicHint::UnhousedExchange => DialogueTopic::UnhousedExchange,
            StoryTopicHint::CrimeAftermathGossip => DialogueTopic::CrimeAftermathGossip,
            StoryTopicHint::Witness911Call => unreachable!(),
        };
        let req = StoryDialogueRequest {
            topic,
            story_kind: topic_hint.as_str(),
            listener_id,
            partner_pos,
            partner_last_line: None,
            relationship,
            turn_index,
            escalation_level,
            is_bystander,
            emotion_override: Some(emotion_tag),
            interrupt: escalation_level >= 2,
            listener_pos,
            rain_intensity: self.rain_intensity,
            recent_memory: None,
            crime_stage: if topic == DialogueTopic::CrimeAftermathGossip {
                Some("street_incident")
            } else {
                None
            },
        };
        let _ = self.dialogue.emit_story_line(&actor, &req, time);
    }

    fn location_label_near(&self, pos: P2) -> String {
        for v in self.venues.all() {
            if geom::hypot(v.door_center[0] - pos[0], v.door_center[2] - pos[1]) <= v.radius_m + 12.0 {
                return v.name.clone();
            }
        }
        "the corner".to_string()
    }

    fn local_story_anchors(&self, focus: P2) -> Vec<StoryAnchor> {
        let mut ids = self.places.places_in_radius(focus[0], focus[1], 95.0);
        ids.sort_unstable();
        let mut anchors = Vec::with_capacity(ids.len().min(64) * 2);
        for pid in ids.into_iter().take(48) {
            let Some(p) = self.places.get(pid) else {
                continue;
            };
            let n = p.door.normal;
            let pos = p.door.pos;
            let front = [pos[0] + n[0] * 1.1, pos[1] + n[1] * 1.1];
            match p.kind {
                PlaceKind::ParkPlaza | PlaceKind::Landmark => {
                    anchors.push(StoryAnchor::new(front, n, AnchorKind::PlazaEdge));
                }
                PlaceKind::Supermarket | PlaceKind::Convenience => {
                    anchors.push(StoryAnchor::new(front, n, AnchorKind::MarketEntrance));
                    anchors.push(StoryAnchor::new(pos, n, AnchorKind::Awning));
                }
                PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar => {
                    anchors.push(StoryAnchor::new(front, n, AnchorKind::Storefront));
                    anchors.push(StoryAnchor::new(pos, n, AnchorKind::Awning));
                }
                PlaceKind::Workplace | PlaceKind::School => {
                    anchors.push(StoryAnchor::new(front, n, AnchorKind::SidewalkCorner));
                }
                PlaceKind::Home => {
                    anchors.push(StoryAnchor::new(front, n, AnchorKind::CurbStop));
                }
                _ => {}
            }
        }
        anchors
    }

    /// All currently materialized on-foot citizen (and active dog) world capsules so ambient `Fleet`
    /// traffic brakes for resident crosswalk walkers and ambient `Crowd` walkers steer around them.
    pub fn on_foot_obstacles(&self) -> Vec<TrafficObstacle> {
        let mut out = Vec::new();
        let diam = 2.0 * PERSON_CAPSULE_R_M;
        for c in &self.citizens {
            if !c.materialized {
                continue;
            }
            if matches!(
                c.leg,
                CitizenLeg::InsidePortal { .. }
                    | CitizenLeg::Driving { .. }
                    | CitizenLeg::PullOutCar { .. }
                    | CitizenLeg::ParkingCar { .. }
            ) {
                continue;
            }
            if crate::activities::is_visiting(c) { continue; }
            out.push(TrafficObstacle {
                pos: c.pos,
                yaw: c.yaw,
                length: diam,
                width: diam,
                level: 0,
            });
        }
        out
    }

    /// Pin a citizen so they stay continuously materialized wherever they travel across the city.
    pub fn pin_citizen(&mut self, cid: CitizenId) {
        if self.roster.get(cid).is_some() {
            self.activate_citizen(cid);
        }
        self.pinned_citizens.insert(cid);
    }

    /// Pin a resident independently of any ordinary visibility pins. Unknown IDs leave
    /// the existing follow intact. Dropping the camera pin does not release a game pin.
    pub fn follow_citizen(&mut self, cid: Option<CitizenId>) -> bool {
        let Some(id) = cid else {
            self.follow = None;
            return true;
        };
        let Some(index) = self.activate_citizen(id) else { return false };
        let c = &mut self.citizens[index];
        // A dormant drive has a journey position but no road pose until arrival.
        // Keep the follow live while the trip finishes at its reserved stall.
        if !matches!(&c.leg, CitizenLeg::Driving { route, dest_stall: Some(_), .. } if route.is_empty()) {
            c.materialized = true;
        }
        self.follow = Some(Follow { id, index, ground_y: if c.y.is_finite() { c.y } else { 0.0 } });
        true
    }

    pub fn followed_citizen(&self) -> Option<CitizenId> {
        self.follow.as_ref().map(|f| f.id)
    }

    fn followed_actor(&self) -> Option<&Citizen> {
        let f = self.follow.as_ref()?;
        self.citizens.get(f.index).filter(|c| c.id == f.id)
    }

    /// Resolve the terrain sentinel for the camera without replacing the actor's
    /// NaN outdoors marker in the simulation or the agent feed.
    pub fn followed_position(&self) -> Option<[f64; 3]> {
        let c = self.followed_actor()?;
        let y = if c.y.is_finite() { c.y } else { self.follow.as_ref()?.ground_y };
        Some([c.pos[0], y, c.pos[1]])
    }

    pub fn followed_activity(&self) -> Option<FollowedActivity> {
        let c = self.followed_actor()?;
        let (purpose, destination) = match c.leg {
            CitizenLeg::InsidePortal { place_id, macro_dest, .. } => {
                (if macro_dest.is_some() { "commuting" } else { "indoors" }, macro_dest.or(Some(place_id)))
            }
            CitizenLeg::Walking { purpose, crossing_leg, kerb_wait, .. } => {
                let dest = match purpose {
                    WalkPurpose::ToPlace(id) | WalkPurpose::DetourPoint(id) => Some(id),
                    WalkPurpose::ToCar { dest_place, .. } => Some(dest_place),
                    WalkPurpose::Stroll => None,
                };
                let action = if crossing_leg.is_some() { "crossing" } else if kerb_wait.is_some() { "waiting_at_kerb" }
                    else if matches!(purpose, WalkPurpose::ToCar { .. }) { "walking_to_car" }
                    else if matches!(purpose, WalkPurpose::DetourPoint(_)) { "detour" }
                    else { "walking" };
                (action, dest)
            }
            CitizenLeg::UnlockCar { dest_place, .. } | CitizenLeg::EnterCar { dest_place, .. } => ("entering_car", Some(dest_place)),
            CitizenLeg::PullOutCar { dest_place, .. } | CitizenLeg::Driving { dest_place, .. } => ("driving", Some(dest_place)),
            CitizenLeg::ParkingCar { dest_place, .. } | CitizenLeg::ExitCar { dest_place, .. } | CitizenLeg::LockCar { dest_place, .. } => ("parking", Some(dest_place)),
            CitizenLeg::EnterBuilding { place_id, .. } => ("entering_building", Some(place_id)),
            CitizenLeg::ReactingToCrime { .. } => ("reacting", None),
            CitizenLeg::InVenue { place_id, .. } => ("in_venue", Some(place_id)),
            CitizenLeg::Visit(_) => ("visiting", None),
        };
        Some(FollowedActivity {
            cid: c.id, position: self.followed_position()?, speed_m_s: c.speed,
            active_block: c.active_block, purpose, destination,
            indoors: matches!(c.leg, CitizenLeg::InsidePortal { macro_dest: None, .. } | CitizenLeg::InVenue { .. }),
        })
    }

    /// Force-start a trip for a specific citizen to `dest_place` (driving own car if owned & enabled).
    pub fn dispatch_citizen_to(&mut self, net: &Network, cid: CitizenId, dest_place: PlaceId) -> bool {
        let Some(dest) = self.places.get(dest_place).cloned() else { return false };
        let Some(idx) = self.activate_citizen(cid) else { return false };
        if !self.citizens[idx].materialized && matches!(self.citizens[idx].leg, CitizenLeg::Driving { .. }) {
            return false;
        }
        self.citizens[idx].materialized = true;
        self.pinned_citizens.insert(cid);
        if self.enable_cafe_life && dest.kind == PlaceKind::Cafe {
            self.dispatch_cafe_guest(idx, dest_place);
        }
        self.begin_trip_to(net, idx, dest_place, dest.kind, dest.door.pos);
        true
    }

    pub(crate) fn activate_opening_worker(&mut self, cid: CitizenId) -> Option<usize> {
        self.activate_citizen(cid)
    }

    /// Directly spawn or insert a custom citizen (used by showcase scenes & deterministic tests).
    pub fn add_citizen(&mut self, citizen: Citizen) -> CitizenId {
        let id = citizen.id;
        self.citizens.push(citizen);
        id
    }

    /// Look up a citizen's current world position `[x, y, z]`.
    pub fn citizen_pos(&self, cid: CitizenId) -> Option<[f64; 3]> {
        if let Some(c) = self.citizens.iter().find(|c| c.id == cid) {
            let y = if c.y.is_finite() { c.y } else { 0.0 };
            return Some([c.pos[0], y, c.pos[1]]);
        }
        let c = self.roster.get(cid)?;
        let pos = self.roster.position(cid, &self.places)?;
        let y = if pos == c.pos && c.y.is_finite() { c.y } else { 0. };
        Some([pos[0], y, pos[1]])
    }

    /// Current sliding-door open fraction `[0, 1]` for a walkable venue (e.g. Bay Market).
    pub fn venue_door_open(&self, building_id: &str) -> f32 {
        self.venues
            .by_building(building_id)
            .and_then(|vid| self.venues.get(vid))
            .map_or(0.0, |v| v.door_open)
    }

    /// Re-anchor the residents' day without resetting the simulation or changing traffic.
    pub fn set_resident_hour(&mut self, hour: f64, time: f64) {
        if (0.0..24.0).contains(&hour) && time.is_finite() {
            self.resident_hour_offset = Some(hour - time / 3600.0);
            if self.enable_cafe_life {
                self.roster.observe_hour(hour);
            }
        }
    }

    /// The same hour drives schedules, venue hours and diagnostics. Preserve the
    /// original step input when the feature is off or no explicit edit was made.
    pub fn resident_hour(&self, hour: f64, time: f64) -> f64 {
        match self.resident_hour_offset {
            Some(offset) if self.enable_cafe_life => (offset + time / 3600.0).rem_euclid(24.0),
            _ => hour,
        }
    }

    /// One fixed simulation step of the Macro/Micro life simulation, venues, and social engine.
    pub fn step(
        &mut self,
        net: &Network,
        fleet: &Fleet,
        focus: P2,
        hour: f64,
        time: f64,
        dt: f64,
        ambient_actors: &[SocialActorInput],
    ) -> HashMap<u32, SocialDirective> {
        self.step_with_world(net, fleet, focus, hour, time, dt, ambient_actors, &[], None)
    }

    /// Full fixed simulation step with unified ambient/player pedestrian obstacles (`extra_peds`)
    /// and player vehicle obstacle (`player_vehicle`) for real anti-overlap steering and yielding.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_world(
        &mut self,
        net: &Network,
        fleet: &Fleet,
        focus: P2,
        hour: f64,
        time: f64,
        dt: f64,
        ambient_actors: &[SocialActorInput],
        extra_peds: &[PedObstacle],
        player_vehicle: Option<TrafficObstacle>,
    ) -> HashMap<u32, SocialDirective> {
        let hour = self.resident_hour(hour, time);
        self.walk_searches_left = 2;
        if !self.walk_retry_at.is_empty() && time.floor() != (time - dt).floor() {
            self.walk_retry_at.retain(|_, retry| *retry > time);
        }
        // Lazily populate local residents when player/focus visits a new SF district.
        if self.enable_district_streaming && !self.places.is_empty() {
            self.ensure_populated_around(net, focus, hour);
        }

        self.social.respect_floors = net.walk_map.is_some();
        if let Some(map) = &net.walk_map {
            self.registrations.sync(&map.activities, &mut self.citizens, &mut self.social, self.seed, focus, hour);
        }
        let mut sounds = std::mem::take(&mut self.pending_sounds);
        for c in &mut self.citizens {
            c.audio_events = AUDIO_EVENT_NONE;
            c.car_audio_events = AUDIO_EVENT_NONE;
        }

        self.sync_cafe_mode(time);
        if !self.enable_cafe_life && !self.enable_behavior && !self.enable_stories {
            // A final cut still has to reach the voice and pose consumers.
            // Advance only retention while the director itself is disabled.
            self.dialogue.prune_expired(time);
        }
        self.release_attention(time);
        // 1. Update schedule transitions & Macro-to-Micro materialization bubble.
        if self.enable_routines {
            let n = self.citizens.len();
            // Do not activate a whole retained district on top of ongoing trips.
            // Never take a body away from an active trip or an explicit pin.
            let streamed = self.enable_district_streaming
                && (self.enable_cafe_life || self.roster.has_streamed_households());
            let mut available = if streamed && n > MAX_STREAMED_CITIZENS {
                let active = self.citizens.iter().filter(|c| c.materialized && !crate::activities::is_visiting(c)).count();
                MAX_STREAMED_CITIZENS.saturating_sub(active)
            } else {
                usize::MAX
            };
            for i in 0..n {
                if crate::activities::is_visiting(&self.citizens[i]) { continue; }
                let cid = self.citizens[i].id;
                let dist_focus = geom::hypot(self.citizens[i].pos[0] - focus[0], self.citizens[i].pos[1] - focus[1]);
                // A nearby camera is temporary. Only an explicit pin should keep
                // an indoor resident active after moving on to another district.
                if !streamed && dist_focus <= FOLLOW_PIN_RADIUS_M && self.citizens[i].materialized {
                    self.pinned_citizens.insert(cid);
                }
                let pinned = self.pinned_citizens.contains(&cid) || self.followed_citizen() == Some(cid);
                let pending_drive = self.enable_district_streaming
                    && matches!(&self.citizens[i].leg,
                        CitizenLeg::Driving { route, dest_stall: Some(_), .. } if route.is_empty());
                if !self.citizens[i].materialized
                    && !pending_drive && (pinned || available > 0 && dist_focus <= MATERIALIZE_RADIUS_M)
                {
                    let is_indoor = matches!(self.citizens[i].leg, CitizenLeg::InsidePortal { .. });
                    if pinned || is_indoor || !self.is_near_in_view(net, focus, self.citizens[i].pos, 80.0) {
                        self.citizens[i].materialized = true;
                        available = available.saturating_sub(1);
                    }
                } else if self.citizens[i].materialized && !pinned && dist_focus > DEMATERIALIZE_RADIUS_M {
                    // Only an offscreen trip with a real reserved stall can
                    // finish analytically after its driving graph disappears.
                    if pending_drive || matches!(self.citizens[i].leg, CitizenLeg::InsidePortal { .. }) {
                        self.citizens[i].materialized = false;
                        available = available.saturating_add(1);
                    }
                }

                // Check daily schedule block transitions (never interrupt active crime reactions,
                // in-progress vehicle maneuvers that would abandon an unparked car in traffic,
                // or active street crossings).
                if matches!(
                    self.citizens[i].leg,
                    CitizenLeg::ReactingToCrime { .. }
                        | CitizenLeg::UnlockCar { .. }
                        | CitizenLeg::EnterCar { .. }
                        | CitizenLeg::PullOutCar { .. }
                        | CitizenLeg::Driving { .. }
                        | CitizenLeg::ParkingCar { .. }
                        | CitizenLeg::ExitCar { .. }
                        | CitizenLeg::Walking { crossing_leg: Some(_), .. }
                ) {
                    continue;
                }
                if self.cafe_active(cid) && self.cafe_decision(cid).is_some_and(|d| d.staff) {
                    continue;
                }
                let desired_block = active_schedule_block(&self.citizens[i].schedule, hour);
                if desired_block != self.citizens[i].active_block {
                    let block = self.citizens[i].schedule[desired_block];
                    let mut target_place = self.resolve_weather_place(block.place_id, block.place_kind);
                    if let Some(map) = &net.walk_map
                        && !block.is_cashier_shift
                        && let Some(place) = self.places.get(target_place)
                        && matches!(place.kind, PlaceKind::Supermarket | PlaceKind::Convenience | PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar)
                    {
                        // A schedule supplies the errand. Pick a usable door from
                        // today's map, including newly registered businesses.
                        target_place = map.open_destination(place.kind, self.citizens[i].pos, hour)
                            .unwrap_or(self.citizens[i].home_place);
                    }
                    let target_kind = self.places.get(target_place).map_or(block.place_kind, |p| p.kind);
                    let target_pos = self.places.get(target_place).map_or(self.citizens[i].pos, |p| p.door.pos);
                    self.citizens[i].active_block = desired_block;
                    if let Some(d) = &mut self.citizens[i].dog {
                        d.active = block.is_dog_walk || block.place_kind == PlaceKind::ParkPlaza;
                    }

                    if self.citizens[i].materialized {
                        self.begin_trip_to(net, i, target_place, target_kind, target_pos);
                    } else {
                        // Analytical macro transition without spawning A* path.
                        let cur_place = match self.citizens[i].leg {
                            CitizenLeg::InsidePortal { place_id, .. } => place_id,
                            _ => self.citizens[i].home_place,
                        };
                        self.citizens[i].leg = CitizenLeg::InsidePortal {
                            place_id: cur_place,
                            place_kind: block.place_kind,
                            macro_dest: Some(target_place),
                            macro_progress: 0.0,
                        };
                    }
                }
            }
        }

        // (`cafe.rs`) staff and guests of the walk-in cafes near the focus.
        if self.venues.all().iter().any(|v| v.counter.is_some()) {
            self.tend_cafes(net, focus, hour, time, dt);
        }

        // 2. Step walkable Tier-1 venues (sliding doors, checkout queues, scanning beeps).
        let mut venue_events = Vec::new();
        if !self.venues.is_empty() {
            let mut actor_pts: Vec<P2> = self
                .citizens
                .iter()
                .filter(|c| c.materialized)
                .map(|c| c.pos)
                .collect();
            if let Some(p) = self.player_pos {
                actor_pts.push([p[0], p[2]]);
            }
            for v in self.venues.all_mut() {
                v.step(dt, &actor_pts, &mut venue_events);
            }
            // Spontaneous rude queue cutting when an impatient, volatile shopper loses patience.
            let mut extra_cuts = Vec::new();
            for ev in &venue_events {
                if let VenueEvent::QueueImpatient { venue_id, lane, citizen_id } = *ev {
                    if let Some(c) = self.citizens.iter().find(|c| c.id == citizen_id) {
                        if c.personality.volatility > 0.68 && c.personality.patience < 0.35 {
                            if let Some(v) = self.venues.get_mut(venue_id) {
                                if let Some((_, cut_ev)) = v.cut_checkout_queue(lane as usize, citizen_id) {
                                    extra_cuts.push(cut_ev);
                                }
                            }
                        }
                    }
                }
            }
            venue_events.extend(extra_cuts);

            for ev in &venue_events {
                match *ev {
                    VenueEvent::ItemScanned { shopper_id, pos, .. } => {
                        if let Some(c) = self.citizens.iter_mut().find(|c| c.id == shopper_id) {
                            c.audio_events |= AUDIO_EVENT_CHECKOUT_BEEP;
                        }
                        sounds.push(SoundImpulse { pos: [pos[0], pos[2]], y: pos[1], loudness: 0.4, source_citizen: shopper_id });
                    }
                    VenueEvent::ShopperCheckoutComplete { venue_id, shopper_id, .. } => {
                        self.stats.supermarket_checkouts += 1;
                        if let Some(c) = self.citizens.iter_mut().find(|c| c.id == shopper_id) {
                            c.held_prop = HeldPropKind::GroceryBag;
                            if let CitizenLeg::InVenue { stage, nav_path, nav_idx, slot_id, checkout_lane, .. } = &mut c.leg {
                                *stage = VenueStage::ExitVenue;
                                *slot_id = None;
                                *checkout_lane = None;
                                if let Some(v) = self.venues.get(venue_id) {
                                    *nav_path = v.find_path([c.pos[0], v.floor_y, c.pos[1]], v.entrance_outside);
                                    *nav_idx = 0;
                                }
                            }
                        }
                    }
                    VenueEvent::QueueImpatient { citizen_id, .. } => {
                        let em = self.social.emotion_mut(citizen_id);
                        em.stress = (em.stress + 0.25).min(1.0);
                        em.anger = (em.anger + 0.20).min(1.0);
                    }
                    VenueEvent::QueueCut { victim_id, offender_id, .. } => {
                        self.social.trigger_grievance(victim_id, offender_id, GrievanceKind::QueueCut);
                    }
                    VenueEvent::SlidingDoorOpened { pos, .. } => {
                        sounds.push(SoundImpulse { pos: [pos[0], pos[2]], y: pos[1], loudness: 0.45, source_citizen: ID_NONE });
                    }
                }
            }
        }

        // 3. Step social perception & encounters (materialized on-foot citizens + ambient walkers).
        let mut social_directives: HashMap<u32, SocialDirective> = HashMap::new();
        if self.enable_social {
            let mut inputs: Vec<SocialActorInput> = Vec::with_capacity(self.citizens.len() + ambient_actors.len());
            for c in &self.citizens {
                if !c.materialized {
                    continue;
                }
                if matches!(c.leg, CitizenLeg::InsidePortal { .. }) {
                    continue;
                }
                let busy_in_vehicle = matches!(
                    c.leg,
                    CitizenLeg::Driving { .. }
                        | CitizenLeg::PullOutCar { .. }
                        | CitizenLeg::ParkingCar { .. }
                        | CitizenLeg::EnterCar { .. }
                        | CitizenLeg::ExitCar { .. }
                );
                inputs.push(SocialActorInput {
                    citizen_id: c.id,
                    pos: c.pos,
                    y: if c.y.is_finite() {
                        c.y
                    } else {
                        net.walk_map.as_ref().map_or(0., |m| m.social_height(c.pos))
                    },
                    yaw: c.yaw,
                    busy_in_vehicle: busy_in_vehicle
                        || self.enable_cafe_life && crate::cafe_life::on_a_chair(&c.leg)
                        || matches!(&c.leg, CitizenLeg::Visit(v)
                        if v.performance.moving.is_some() || v.performance.pose.anchored() || v.performance.entrance),
                    personality: c.personality,
                });
            }
            inputs.extend_from_slice(ambient_actors);
            social_directives = self.social.step(time, dt, &inputs, &sounds, self.player_pos);

            let enc_now = self.social.active_encounter_count();
            let conf_now = self.social.active_confrontation_count();
            if enc_now > self.prev_encounters {
                self.stats.friendly_encounters += (enc_now - self.prev_encounters) as u64;
            }
            if conf_now > self.prev_confrontations {
                self.stats.hostile_confrontations += (conf_now - self.prev_confrontations) as u64;
            }
            self.prev_encounters = enc_now;
            self.prev_confrontations = conf_now;

            for c in &mut self.citizens {
                if let Some(&dir) = social_directives.get(&c.id) {
                    c.last_social = dir;
                    c.audio_events |= dir.audio_events;
                    if dir.audio_events & AUDIO_EVENT_ARGUE_SHOUT != 0 {
                        self.pending_sounds.push(SoundImpulse {
                            pos: c.pos,
                            y: if c.y.is_finite() {
                                c.y
                            } else {
                                net.walk_map.as_ref().map_or(0., |m| m.social_height(c.pos))
                            },
                            loudness: 1.0,
                            source_citizen: c.id,
                        });
                    }
                } else {
                    c.last_social = SocialDirective::default();
                }
            }
        }

        // 3.5 (`--npc-behavior`) Predictive memory, kinematic intent, Boltzmann utility & dynamic replanning.
        if self.enable_behavior {
            self.last_time = time;
            self.behavior.sync_player_pos(self.player_pos, time, dt);
            let mut b_inputs = Vec::with_capacity(self.citizens.len());
            for c in &self.citizens {
                if !c.materialized || self.boarding.values().any(|id| *id == Some(c.id)) {
                    continue;
                }
                let in_vehicle = matches!(
                    c.leg,
                    CitizenLeg::Driving { .. }
                        | CitizenLeg::PullOutCar { .. }
                        | CitizenLeg::ParkingCar { .. }
                        | CitizenLeg::EnterCar { .. }
                        | CitizenLeg::ExitCar { .. }
                );
                let in_portal = matches!(c.leg, CitizenLeg::InsidePortal { .. });
                let in_venue = matches!(c.leg, CitizenLeg::InVenue { .. });
                let under_awning = matches!(c.leg, CitizenLeg::EnterBuilding { .. })
                    && self.behavior.is_rain_sheltering(c.id);
                let visible_on_foot = !in_portal && !in_vehicle;
                let outdoors = visible_on_foot && !in_venue && !under_awning;
                let on_foot_walking = matches!(c.leg, CitizenLeg::Walking { .. });
                let active_crossing = matches!(c.leg, CitizenLeg::Walking { crossing_leg: Some(_), .. });
                let is_visiting = crate::activities::is_visiting(c);
                let blk = c.schedule.get(c.active_block).copied();
                let is_cashier_shift = blk.is_some_and(|b| b.is_cashier_shift);
                let can_replan = on_foot_walking && !active_crossing && !is_visiting && !is_cashier_shift;
                let cur_place_kind = match c.leg {
                    CitizenLeg::InsidePortal { place_kind, .. } => place_kind,
                    CitizenLeg::EnterBuilding { place_kind, .. } => place_kind,
                    CitizenLeg::InVenue { place_id, .. } => {
                        self.places.get(place_id).map_or(PlaceKind::Supermarket, |p| p.kind)
                    }
                    _ => blk.map_or(PlaceKind::Home, |b| b.place_kind),
                };
                let scheduled_place_id = blk.map_or(c.home_place, |b| b.place_id);
                let is_work_or_shift = is_cashier_shift
                    || matches!(cur_place_kind, PlaceKind::Workplace | PlaceKind::School);
                b_inputs.push(CitizenBehaviorInput {
                    citizen_id: c.id,
                    pos: c.pos,
                    y: c.y,
                    yaw: c.yaw,
                    speed: c.speed,
                    cruise_speed: c.cruise_speed,
                    personality: c.personality,
                    emotion: self.social.emotion(c.id),
                    social_state: c.last_social.state,
                    social_partner: c.last_social.partner_id,
                    visible_on_foot,
                    outdoors,
                    on_foot_walking,
                    can_replan,
                    in_venue_or_indoor: in_portal || in_venue || under_awning,
                    current_place_kind: cur_place_kind,
                    scheduled_place_id,
                    home_place: c.home_place,
                    favorite_cafe: c.favorite_cafe,
                    is_work_or_shift,
                    held_prop: c.held_prop,
                });
            }
            let nearby_sites: Vec<crate::activities::Site> = net
                .walk_map
                .as_ref()
                .map(|m| {
                    m.activities
                        .nearby(focus, hour)
                        .into_iter()
                        .map(|s| (*s).clone())
                        .collect()
                })
                .unwrap_or_default();
            self.behavior.step(
                &b_inputs,
                &self.places,
                &nearby_sites,
                &mut self.social,
                self.rain_intensity,
                hour,
                time,
                dt,
            );
        }

        // 3.55 (`--npc-stories`) CrimeDirector (priority 1) & StoryDirector (priority 2).
        if self.enable_stories {
            self.sync_story_switches();
            self.last_time = self.last_time.max(time);

            // Decay active carjacking panic-evasion speed boosts.
            self.carjack_evade_boosts.retain(|_, (_, rem, _)| {
                *rem -= dt as f32;
                *rem > 0.0
            });

            let listener_pos = self.player_pos.unwrap_or([focus[0], 0.0, focus[1]]);
            let player_p2 = self.player_pos.map_or(focus, |p| [p[0], p[2]]);

            // 3.55a: Step CrimeDirector.
            let mut crime_inputs = Vec::with_capacity(self.citizens.len());
            for c in &self.citizens {
                if !c.materialized || self.boarding.values().any(|id| *id == Some(c.id)) {
                    continue;
                }
                if matches!(c.leg, CitizenLeg::InsidePortal { .. }) {
                    continue;
                }
                crime_inputs.push(self.crime_citizen_input(c));
            }
            let crime_out = self.crime.step(&crime_inputs, player_p2, false, dt, time);

            self.last_crime_directives.clear();
            for cd in crime_out.directives {
                self.last_crime_directives.insert(cd.citizen_id, cd);
                let em = self.social.emotion_mut(cd.citizen_id);
                em.anger = em.anger.max(cd.anger_intensity);
                em.stress = em.stress.max(cd.fear_intensity);
                em.arousal = em.arousal.max(cd.anger_intensity.max(cd.fear_intensity));
                if cd.fear_intensity > 0.45 || cd.anger_intensity > 0.45 {
                    em.valence = em.valence.min(-0.45);
                }
                if let Some(c) = self.citizens.iter_mut().find(|c| c.id == cd.citizen_id) {
                    match cd.pose_hint {
                        CrimePoseHint::ShoveRecoil => c.audio_events |= AUDIO_EVENT_SHOVE_IMPACT,
                        CrimePoseHint::BrawlStrike => c.audio_events |= AUDIO_EVENT_BRAWL_STRIKE,
                        CrimePoseHint::Dial911 => c.audio_events |= AUDIO_EVENT_DIAL_911,
                        CrimePoseHint::CarDoorStruggle => c.audio_events |= AUDIO_EVENT_CAR_DOOR_STRUGGLE,
                        _ => {}
                    }
                }
            }

            for vd in crime_out.vehicle_directives {
                if let Some(c) = self.citizens.iter_mut().find(|c| {
                    c.owned_car.as_ref().is_some_and(|v| v.vehicle_id == vd.vehicle_id)
                }) {
                    if let Some(car) = &mut c.owned_car {
                        car.driver_door_open = if vd.driver_door_open { 0.85 } else { 0.0 };
                        car.passenger_door_open = if vd.passenger_door_open { 0.85 } else { 0.0 };
                        car.lock_flash = vd.doors_locked;
                    }
                    if vd.tires_chirp {
                        c.car_audio_events |= AUDIO_EVENT_TIRE_CHIRP | AUDIO_EVENT_HORN_ANGRY;
                    }
                    if vd.driver_door_open {
                        c.car_audio_events |= AUDIO_EVENT_CAR_DOOR_OPEN;
                    }
                }
                if vd.evade_speed_mps > 0.0 {
                    self.carjack_evade_boosts.insert(
                        vd.vehicle_id,
                        (vd.evade_speed_mps, vd.evade_duration_s.max(0.5), vd.evade_heading),
                    );
                }
                if vd.vehicle_captured {
                    self.apply_carjack_capture(vd, listener_pos);
                }
            }

            for trig in &crime_out.dialogue_triggers {
                self.dispatch_crime_dialogue(trig, listener_pos, time);
            }

            for cm in crime_out.commotions {
                sounds.push(SoundImpulse {
                    pos: cm.pos,
                    y: 0.0,
                    loudness: 0.65 + f64::from(cm.severity) * 0.80,
                    source_citizen: cm.source_id,
                });
                self.behavior
                    .record_commotion([cm.pos[0], 0.0, cm.pos[1]], cm.severity, cm.source_id, cm.time);
            }

            for rep in crime_out.gossip_reports {
                let recipients: Vec<(CitizenId, PlaceId)> = self
                    .citizens
                    .iter()
                    .filter(|c| {
                        c.materialized
                            && !matches!(c.leg, CitizenLeg::InsidePortal { .. })
                            && (c.id == rep.reporter_id
                                || geom::hypot(c.pos[0] - rep.pos[0], c.pos[1] - rep.pos[1]) <= 28.0)
                    })
                    .map(|c| {
                        let pid = c
                            .schedule
                            .get(c.active_block)
                            .map_or(c.home_place, |b| b.place_id);
                        (c.id, pid)
                    })
                    .collect();
                for (rid, pid) in recipients {
                    let sev = rep.severity.clamp(0.35, 1.0);
                    self.behavior.record_memory(
                        rid,
                        MemoryEntry {
                            time: rep.reported_at_s,
                            actor_id: PLAYER_ACTOR_ID,
                            kind: MemoryKind::WitnessedCrime,
                            place_id: pid,
                            salience: sev,
                            valence: -0.78 * sev,
                            confidence: if rid == rep.reporter_id { 0.95 } else { 0.78 },
                        },
                        &mut self.social.graph,
                    );
                }
            }

            for order in crime_out.dispatch_orders {
                if order.crime_kind == CrimeKind::StoreRobbery
                    && order.suspect_desc.starts_with("Silent alarm")
                {
                    for c in &mut self.citizens {
                        if c.materialized
                            && geom::hypot(c.pos[0] - order.incident_pos[0], c.pos[1] - order.incident_pos[1])
                                <= 24.0
                        {
                            c.audio_events |= AUDIO_EVENT_SILENT_ALARM;
                        }
                    }
                }
                self.pending_crime_dispatches.push(order);
            }

            // 3.55b: Step StoryDirector (skipping citizens currently engaged in crime).
            let mut near_ids: Vec<CitizenId> = self
                .citizens
                .iter()
                .filter(|c| {
                    c.materialized
                        && geom::hypot(c.pos[0] - focus[0], c.pos[1] - focus[1]) <= 80.0
                })
                .map(|c| c.id)
                .collect();
            near_ids.sort_unstable();

            let mut story_inputs = Vec::with_capacity(near_ids.len());
            for c in &self.citizens {
                if !c.materialized || self.boarding.values().any(|id| *id == Some(c.id)) {
                    continue;
                }
                if geom::hypot(c.pos[0] - focus[0], c.pos[1] - focus[1]) > 80.0 {
                    continue;
                }
                let in_vehicle = matches!(
                    c.leg,
                    CitizenLeg::Driving { .. }
                        | CitizenLeg::PullOutCar { .. }
                        | CitizenLeg::ParkingCar { .. }
                        | CitizenLeg::EnterCar { .. }
                        | CitizenLeg::ExitCar { .. }
                );
                let outdoors = !in_vehicle
                    && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::InVenue { .. });
                let mut friend_ids = Vec::new();
                let mut rival_ids = Vec::new();
                for &oid in &near_ids {
                    if oid == c.id {
                        continue;
                    }
                    if let Some(edge) = self.social.graph.get(c.id, oid) {
                        let eff = edge.effective_affinity();
                        if eff >= crate::social::FRIENDLY_AFFINITY_THRESHOLD {
                            friend_ids.push(oid);
                        } else if eff <= crate::social::HOSTILE_AFFINITY_THRESHOLD {
                            rival_ids.push(oid);
                        }
                    }
                }
                story_inputs.push(StoryCitizenInput {
                    id: c.id,
                    pos: c.pos,
                    yaw: c.yaw,
                    speed: c.speed,
                    personality: c.personality,
                    age_group: c.profile.age_group,
                    occupation: c.profile.occupation,
                    is_unhoused: c.profile.is_unhoused,
                    outdoors,
                    in_vehicle,
                    in_crime: self.crime.is_citizen_in_crime(c.id),
                    friend_ids,
                    rival_ids,
                    has_umbrella: c.held_prop == HeldPropKind::Umbrella,
                    has_dog: c.dog.as_ref().is_some_and(|d| d.active),
                });
            }

            let local_anchors = self.local_story_anchors(focus);
            let sctx = StoryStepContext {
                time_s: time,
                dt_s: dt,
                focus_pos: focus,
                rain_intensity: self.rain_intensity,
                hour_of_day: hour.rem_euclid(24.0) as f32,
                anchors: &local_anchors,
            };
            let story_out = self.stories.step(&sctx, &story_inputs);

            self.last_story_directives.clear();
            for sd in story_out.directives {
                if self.last_crime_directives.contains_key(&sd.citizen_id) {
                    continue;
                }
                self.last_story_directives.insert(sd.citizen_id, sd);
                if let Some(c) = self.citizens.iter_mut().find(|c| c.id == sd.citizen_id) {
                    match sd.pose_hint {
                        StoryPoseHint::BuskerPlay => c.audio_events |= AUDIO_EVENT_BUSKER_MUSIC,
                        StoryPoseHint::BrawlStrike => c.audio_events |= AUDIO_EVENT_BRAWL_STRIKE,
                        StoryPoseHint::ShoveRecoil => c.audio_events |= AUDIO_EVENT_SHOVE_IMPACT,
                        StoryPoseHint::Dial911 => c.audio_events |= AUDIO_EVENT_DIAL_911,
                        _ => {}
                    }
                }
            }

            for ev in story_out.events {
                match ev {
                    StoryEvent::DialogueCue {
                        speaker_id,
                        listener_id,
                        topic_hint,
                        emotion_tag,
                        text_context,
                    } => {
                        self.dispatch_story_dialogue(
                            speaker_id,
                            listener_id,
                            topic_hint,
                            emotion_tag,
                            &text_context,
                            listener_pos,
                            time,
                        );
                    }
                    StoryEvent::Commotion { pos, severity, source_id } => {
                        sounds.push(SoundImpulse {
                            pos,
                            y: 0.0,
                            loudness: 0.65 + f64::from(severity) * 0.85,
                            source_citizen: source_id,
                        });
                        self.behavior
                            .record_commotion([pos[0], 0.0, pos[1]], severity, source_id, time);
                    }
                    StoryEvent::RelationshipDelta {
                        a,
                        b,
                        affinity_delta,
                        familiarity_delta,
                        grievance_delta,
                    } => {
                        let mut edge = self.social.graph.get(a, b).copied().unwrap_or(
                            crate::social::RelationshipEdge {
                                affinity: 0.0,
                                familiarity: 0.10,
                                kind: crate::social::RelationKind::Acquaintance,
                                grievance: 0.0,
                                last_interaction_s: time,
                            },
                        );
                        edge.affinity = (edge.affinity + affinity_delta).clamp(-1.0, 1.0);
                        edge.familiarity = (edge.familiarity + familiarity_delta).clamp(0.0, 1.0);
                        edge.grievance = (edge.grievance + grievance_delta).clamp(0.0, 1.0);
                        edge.last_interaction_s = time;
                        let eff = edge.effective_affinity();
                        if eff >= crate::social::FRIENDLY_AFFINITY_THRESHOLD
                            && edge.familiarity >= 0.45
                            && matches!(
                                edge.kind,
                                crate::social::RelationKind::Stranger
                                    | crate::social::RelationKind::Acquaintance
                            )
                        {
                            edge.kind = crate::social::RelationKind::Friend;
                        } else if eff <= crate::social::HOSTILE_AFFINITY_THRESHOLD {
                            edge.kind = if eff <= -0.65 {
                                crate::social::RelationKind::Enemy
                            } else {
                                crate::social::RelationKind::Rival
                            };
                        }
                        self.social.graph.set_edge(a, b, edge);
                    }
                    StoryEvent::Witness911 {
                        caller_id,
                        pos: _,
                        incident_pos,
                        crime_label,
                        severity,
                    } => {
                        if let Some(caller) = self.citizens.iter().find(|c| c.id == caller_id).cloned() {
                            let actor = self.dialogue_actor_input(&caller, time);
                            let loc = self.location_label_near(incident_pos);
                            let req = Witness911Request {
                                crime_kind: crime_label,
                                location_label: loc.as_str(),
                                incident_pos: [incident_pos[0], 0.0, incident_pos[1]],
                                listener_pos,
                                covert_whisper: false,
                                turn_index: 0,
                                severity,
                                rain_intensity: self.rain_intensity,
                            };
                            let _ = self.dialogue.emit_911_call(&actor, &req, time);
                        }
                        let inc_id = self.next_story_911_incident_id;
                        self.next_story_911_incident_id =
                            self.next_story_911_incident_id.wrapping_add(1).max(0x0100_0001);
                        let (crime_kind, units, ems) = match crime_label {
                            "armed_standoff" | "shots_fired" => (CrimeKind::ArmedThreat, 3, true),
                            "petty_theft" => (CrimeKind::AssaultShove, 1, false),
                            _ => (
                                CrimeKind::StreetBrawl,
                                if severity >= 0.80 { 2 } else { 1 },
                                severity >= 0.75,
                            ),
                        };
                        self.pending_crime_dispatches.push(CrimeDispatchOrder {
                            incident_id: inc_id,
                            incident_pos,
                            crime_kind,
                            severity: severity.clamp(0.0, 1.0),
                            police_units_needed: units,
                            ems_needed: ems,
                            suspect_desc: format!("Witness 911 report ({crime_label})"),
                            reported_at_s: time,
                        });
                    }
                    StoryEvent::GossipSeed { pos, summary_tag: _, source_id } => {
                        let recipients: Vec<(CitizenId, PlaceId)> = self
                            .citizens
                            .iter()
                            .filter(|c| {
                                c.materialized
                                    && !matches!(c.leg, CitizenLeg::InsidePortal { .. })
                                    && geom::hypot(c.pos[0] - pos[0], c.pos[1] - pos[1]) <= 26.0
                            })
                            .map(|c| {
                                let pid = c
                                    .schedule
                                    .get(c.active_block)
                                    .map_or(c.home_place, |b| b.place_id);
                                (c.id, pid)
                            })
                            .collect();
                        for (rid, pid) in recipients {
                            self.behavior.record_memory(
                                rid,
                                MemoryEntry {
                                    time,
                                    actor_id: source_id,
                                    kind: MemoryKind::WitnessedArgument,
                                    place_id: pid,
                                    salience: 0.72,
                                    valence: -0.55,
                                    confidence: 0.78,
                                },
                                &mut self.social.graph,
                            );
                        }
                    }
                }
            }
        }

        // 3.6 (`--npc-behavior`) Spoken dialogue director, lookahead pre-buffering & multi-turn speech.
        if self.enable_behavior || self.enable_cafe_life {
            self.last_time = time;
            let mut d_inputs = Vec::with_capacity(self.citizens.len());
            for c in &self.citizens {
                if !self.enable_behavior && !self.cafe_active(c.id) { continue; }
                if !c.materialized || self.boarding.values().any(|id| *id == Some(c.id)) {
                    continue;
                }
                if self.enable_stories
                    && (self.last_crime_directives.contains_key(&c.id)
                        || self.last_story_directives.contains_key(&c.id))
                {
                    continue;
                }
                if matches!(
                    c.leg,
                    CitizenLeg::InsidePortal { .. }
                        | CitizenLeg::Driving { .. }
                        | CitizenLeg::PullOutCar { .. }
                        | CitizenLeg::ParkingCar { .. }
                        | CitizenLeg::EnterCar { .. }
                        | CitizenLeg::ExitCar { .. }
                ) {
                    continue;
                }
                d_inputs.push(self.dialogue_actor_input(c, time));
            }
            let cursor = self.dialogue.transcript_cursor();
            let listener_pos = self.dialogue_listener.or(self.player_pos).unwrap_or([focus[0], 0.0, focus[1]]);
            if self.enable_cafe_life {
                for line in self.cafe_decisions.take_exchanges() {
                    let Some(speaker) = d_inputs.iter().find(|a| a.citizen_id == line.speaker) else { continue };
                    let Some(listener) = d_inputs.iter().find(|a| a.citizen_id == line.listener) else { continue };
                    let topic = line.topic;
                    let item = line.item.map_or("", |i| i.name());
                    if let Some(revision) = line.revision {
                        self.dialogue.offer_exchange(crate::dialogue::ExchangeTurn {
                            speaker, listener, topic, item, revision,
                        }, time);
                    } else {
                        self.dialogue.prepare_exchange(speaker, listener, topic, item, listener_pos, time);
                    }
                }
                self.dialogue.retain_social_pairs(time, |a,b| self.cafe_decisions.talking_together(a,b));
            }
            if self.enable_behavior {
                let encounters = self.social.active_encounters();
                let gossip_transfers = self.behavior.last_gossip_transfers().to_vec();
                self.dialogue.step(
                    &d_inputs,
                    &encounters,
                    &gossip_transfers,
                    &self.social.graph,
                    listener_pos,
                    self.player_pos,
                    self.rain_intensity,
                    hour,
                    time,
                    dt,
                );
            } else {
                self.dialogue.step_exchange_only(&d_inputs, listener_pos, time);
            }
            if self.enable_cafe_life {
                for (speaker, listener, spoken_at) in self.dialogue.social_lines_since(cursor) {
                    self.remember_cafe_conversation(speaker, listener, spoken_at);
                }
            }

            // Apply deadlock-free dynamic routine replans from current position (zero teleports).
            let n_cit = self.citizens.len();
            for i in 0..n_cit {
                if !self.citizens[i].materialized || crate::activities::is_visiting(&self.citizens[i]) {
                    continue;
                }
                let cid = self.citizens[i].id;
                if self.enable_stories
                    && (self.last_crime_directives.contains_key(&cid)
                        || self.last_story_directives.contains_key(&cid))
                {
                    continue;
                }
                if self.enable_cafe_life && self.cafe_active(cid) { continue; }
                let dir = self.behavior.directive_for(cid);
                match dir.replan {
                    ReplanAction::None => {}
                    ReplanAction::DetourToPlace { kind, place_id } => {
                        if let Some(p) = self.places.get(place_id).cloned() {
                            let already_going = matches!(
                                self.citizens[i].leg,
                                CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(pid), .. } if pid == place_id
                            );
                            if !already_going {
                                let dest_pt = if kind == crate::behavior::DetourKind::RainShelter {
                                    pick_spaced_shelter_slot(&self.citizens, i, p.door.pos, p.door.normal)
                                } else {
                                    p.door.pos
                                };
                                self.start_walk_leg(net, i, dest_pt, WalkPurpose::ToPlace(place_id));
                            }
                        }
                    }
                    ReplanAction::AvoidWaypoint { threat_pos } => {
                        let resume_place = self.citizens[i]
                            .schedule
                            .get(self.citizens[i].active_block)
                            .map_or(self.citizens[i].home_place, |b| b.place_id);
                        let safe_goal = safe_avoid_goal_on_network(net, self.citizens[i].pos, threat_pos);
                        self.start_walk_leg(net, i, safe_goal, WalkPurpose::DetourPoint(resume_place));
                    }
                    ReplanAction::ResumeSchedule => {
                        if let Some(blk) = self.citizens[i].schedule.get(self.citizens[i].active_block).copied() {
                            let target_place = self.resolve_weather_place(blk.place_id, blk.place_kind);
                            let already_there = match self.citizens[i].leg {
                                CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } => place_id == target_place,
                                CitizenLeg::InVenue { place_id, .. } => place_id == target_place,
                                CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(pid), .. } => pid == target_place,
                                _ => false,
                            };
                            if !already_there {
                                let Some(p) = self.places.get(target_place) else { continue };
                                self.begin_trip_to(net, i, target_place, p.kind, p.door.pos);
                            }
                            self.behavior.schedule_resumed(cid, time);
                        }
                    }
                }
            }
        }

        // A model can suggest a detour or a line only after the simulation's
        // crossings, dialogue and higher-priority reactions have had their turn.
        if let Some(mut planner) = self.planner.take() {
            planner.step(self, net, focus, hour, time);
            self.planner = Some(planner);
        }

        // 4. Snapshot resident vehicles & unified pedestrian/cart/player obstacles for steering & yielding.
        let other_cars: Vec<(u32, LaneId, f64, P2, f64, f64, f64)> = self
            .citizens
            .iter()
            .filter_map(|c| {
                let v = c.owned_car.as_ref()?;
                if !c.materialized || v.parked {
                    return None;
                }
                Some((v.vehicle_id, v.lane, v.arc, v.pos, v.heading, v.len, v.speed))
            })
            .collect();

        let mut all_peds: Vec<PedObstacle> = Vec::with_capacity(extra_peds.len() + self.citizens.len() * 2 + 1);
        all_peds.extend_from_slice(extra_peds);
        if let Some(p) = self.player_pos {
            all_peds.push(PedObstacle {
                id: PLAYER_ACTOR_ID,
                pos: [p[0], p[2]],
                vel: if self.enable_behavior { self.behavior.player_vel_xz() } else { [0.0, 0.0] },
                radius: 0.42,
                is_player: true,
            });
        }
        for c in &self.citizens {
            if !c.materialized {
                continue;
            }
            if matches!(
                c.leg,
                CitizenLeg::InsidePortal { .. }
                    | CitizenLeg::Driving { .. }
                    | CitizenLeg::PullOutCar { .. }
                    | CitizenLeg::ParkingCar { .. }
            ) {
                continue;
            }
            if crate::activities::is_visiting(c) && net.walk_map.as_ref().and_then(|m|m.elevation.as_ref()).is_some_and(|f|(f(c.pos)-c.y).abs()>0.85) {continue;}
            let (s, cs) = c.yaw.sin_cos();
            let vel = [s * c.speed, cs * c.speed];
            let radius = if c.profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
            all_peds.push(PedObstacle { id: c.walker_id, pos: c.pos, vel, radius, is_player: false });
            // Physical forward footprint for pushed shopping carts so shoppers don't clip carts through each other!
            if c.held_prop == HeldPropKind::ShoppingCart {
                all_peds.push(PedObstacle {
                    id: c.walker_id,
                    pos: [c.pos[0] + s * 0.78, c.pos[1] + cs * 0.78],
                    vel,
                    radius: 0.44,
                    is_player: false,
                });
            }
            if let Some(d) = &c.dog {
                if d.active {
                    let (ds, dc) = d.yaw.sin_cos();
                    all_peds.push(PedObstacle {
                        id: d.walker_id,
                        pos: d.pos,
                        vel: [ds * d.speed, dc * d.speed],
                        radius: 0.28,
                        is_player: false,
                    });
                }
            }
        }

        // (`--npc-life` dogs) where every walking dog is, the calls to bark, the player.
        let (dog_snapshot, bark_calls) = if self.enable_dogs {
            let dogs: Vec<(u32, P2)> = self
                .citizens
                .iter()
                .filter(|c| c.materialized && dog_owner_on_foot(&c.leg))
                .filter_map(|c| c.dog.as_ref().filter(|d| d.active).map(|d| (d.walker_id, d.pos)))
                .collect();
            (dogs, std::mem::take(&mut self.dog_bark_calls))
        } else {
            (Vec::new(), Vec::new())
        };
        let player_ground = self.player_pos.map(|p| [p[0], p[2]]);

        let nearby: Vec<_> = if net.walk_map.is_some() {
            self.citizens.iter().filter(|c| c.materialized && !matches!(c.leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::Driving { .. }))
                .map(|c| (c.walker_id,[c.pos[0],c.y,c.pos[1]])).collect()
        } else { Vec::new() };
        // 5. Step every citizen's current leg deterministically in index order.
        let n = self.citizens.len();
        for i in 0..n {
            if self.boarding.values().any(|id| *id == Some(self.citizens[i].id)) {continue;}
            if crate::activities::is_visiting(&self.citizens[i]) {
                if self.enable_cafe_life && self.pause_for_player(i, time, dt) {
                    continue;
                }
                let c = &mut self.citizens[i];
                if !c.materialized { continue; }
                let leg = std::mem::replace(&mut c.leg, CitizenLeg::InsidePortal {
                    place_id: ID_NONE, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
                });
                if let CitizenLeg::Visit(mut visit) = leg {
                    visit.step(c, self.player_pos, &nearby, hour, dt);
                    visit.update_companion(c);
                    c.leg = CitizenLeg::Visit(visit);
                }
                continue;
            }
            let prev_pos = self.citizens[i].pos;
            let was_materialized = self.citizens[i].materialized;
            self.step_citizen(net, fleet, &other_cars, &all_peds, player_vehicle, i, time, dt);
            if let Some(map) = &net.walk_map
                && was_materialized
                && matches!(self.citizens[i].leg, CitizenLeg::ReactingToCrime { .. } | CitizenLeg::Walking { .. })
            {
                let c = &mut self.citizens[i];
                c.pos = map.constrain(prev_pos, c.pos, (c.cruise_speed * 2.).max(c.speed) * dt);
            }
            // Update companion dog smoothly alongside walking owner.
            if self.citizens[i].materialized {
                if self.enable_dogs {
                    let world = DogWorld {
                        seed: self.seed,
                        places: &self.places,
                        spots: &self.dog_spots,
                        ground: self.dog_ground.as_ref(),
                        dogs: &dog_snapshot,
                        calls: &bark_calls,
                        player: player_ground,
                    };
                    step_companion_dog(&mut self.citizens[i], &world, &mut self.stats.dog_actions, time, dt);
                } else {
                    update_companion_dog(&mut self.citizens[i], dt);
                }
            }
            // Continuous-follow anti-teleport invariant check on materialized active legs.
            if was_materialized
                && self.citizens[i].materialized
                && !matches!(self.citizens[i].leg, CitizenLeg::InsidePortal { .. } | CitizenLeg::ReactingToCrime { .. })
            {
                let jump = geom::hypot(self.citizens[i].pos[0] - prev_pos[0], self.citizens[i].pos[1] - prev_pos[1]);
                if jump > 12.0 {
                    self.stats.teleports_detected += 1;
                }
            }
        }

        self.update_future_offsets(net);

        if self.enable_cafe_life && !self.venues.is_empty() {
            self.sync_interactions(dt);
        }

        if let Some(f) = &mut self.follow {
            if let Some(c) = self.citizens.get(f.index).filter(|c| c.id == f.id) {
                if !c.y.is_finite()
                    && let Some(elevation) = net.walk_map.as_ref().and_then(|m| m.elevation.as_ref())
                {
                    let y = elevation(c.pos);
                    if y.is_finite() { f.ground_y = y; }
                }
            } else {
                self.follow = None;
            }
        }
        social_directives
    }

    /// The motion matcher needs the same route samples even when the
    /// resident is navigating a venue without the optional behavior layer.
    fn update_future_offsets(&mut self, net: &Network) {
        if !self.enable_behavior && !self.enable_cafe_life {
            return;
        }
        for c in &self.citizens {
            if !c.materialized || !self.enable_behavior && !self.cafe_active(c.id) {
                continue;
            }
            let sidestep = if self.enable_behavior {
                self.behavior.cue_for(c.id, [0.; 2]).sidestep_bias
            } else {
                0.
            };
            let offsets = compute_future_offsets(net, c, sidestep);
            self.behavior.set_future_offsets(c.id, offsets);
        }
    }

    fn resolve_weather_place(&self, place_id: PlaceId, kind: PlaceKind) -> PlaceId {
        if self.rain_intensity > 0.25 && matches!(kind, PlaceKind::ParkPlaza | PlaceKind::Landmark) {
            if let Some(p) = self.places.get(place_id) {
                if let Some(indoor) = self.places.nearest_of_kind(PlaceKind::Cafe, p.door.pos[0], p.door.pos[1], 600.0) {
                    return indoor;
                }
            }
        }
        place_id
    }

    /// Initiate a trip for citizen `idx` toward `dest_place` (car or walk).
    pub(crate) fn begin_trip_to(&mut self, net: &Network, idx: usize, dest_place: PlaceId, dest_kind: PlaceKind, dest_pos: P2) {
        let cid = self.citizens[idx].id;

        // Cleanly release any interior venue slot/checkout queue before leaving.
        if let CitizenLeg::InVenue { venue_id, slot_id, .. } = self.citizens[idx].leg {
            if let Some(v) = self.venues.get_mut(venue_id) {
                // A seated resident keeps their claim through the standing motion.
                let rising = self.enable_cafe_life && crate::cafe_life::rise(&mut self.citizens[idx].leg);
                if let Some(sid) = slot_id && !rising {
                    v.release_slot(sid, cid);
                }
                v.leave_checkout(cid);
                if let Some(c) = &mut v.counter {
                    self.cafe_decisions.forget_guest(c, cid);
                }
                if net.walk_map.is_some() || self.enable_cafe_life && (v.counter.is_some() || matches!(v.kind, VenueKind::House | VenueKind::Office | VenueKind::Cafe)) {
                    // The schedule changed while shopping. Walk to the door before
                    // planning the outside trip, even when the next stop is urgent.
                    let c = &mut self.citizens[idx];
                    let start = [c.pos[0], v.floor_y, c.pos[1]];
                    if rising {
                        if v.counter.is_some() {
                            self.cafe_decisions.leaving_seat(cid);
                        }
                    } else if let CitizenLeg::InVenue { stage, nav_path, nav_idx, slot_id, .. } = &mut c.leg {
                        *slot_id = None;
                        *stage = VenueStage::ExitVenue;
                        *nav_path = v.find_path(start, v.entrance_outside);
                        *nav_idx = 0;
                    }
                    self.after_exit.insert(cid, (dest_place, dest_kind, dest_pos));
                    return;
                }
                self.citizens[idx].pos = [v.entrance_outside[0], v.entrance_outside[2]];
                self.citizens[idx].y = f64::NAN;
            }
        }

        self.stats.trips_started += 1;
        let cur_pos = self.citizens[idx].pos;
        let dist = geom::hypot(dest_pos[0] - cur_pos[0], dest_pos[1] - cur_pos[1]);

        // Decide driving vs walking: use owned car if parked nearby (< 200 m) and trip is > 120 m (or explicitly parked).
        // A discretionary stop reserves a walking approach and the prior
        // destination. Ordinary scheduled drives keep their vehicle policy.
        let optional_stop = self.enable_cafe_life && dest_kind == PlaceKind::Cafe
            && self.cafe_active(cid) && self.after_exit.contains_key(&cid);
        let use_car = if self.enable_vehicles && !optional_stop {
            self.citizens[idx].owned_car.as_ref().and_then(|car| {
                if !car.parked {
                    return None;
                }
                let stall_id = car.current_stall?;
                let to_car = geom::hypot(car.pos[0] - cur_pos[0], car.pos[1] - cur_pos[1]);
                if to_car <= 220.0 && dist >= 45.0 {
                    Some((stall_id, car.pos, car.wid))
                } else {
                    None
                }
            })
        } else {
            None
        };

        // Equip contextual handheld prop when leaving.
        let rain = self.rain_intensity > 0.15;
        let has_umbrella = !self.enable_behavior || self.behavior.carries_umbrella(cid);
        let prev_prop = self.citizens[idx].held_prop;
        let bag = self.cafe_bag(&self.citizens[idx]);
        let bringing_bag = self.enable_cafe_life && dest_kind == PlaceKind::Cafe
            && matches!(prev_prop, HeldPropKind::Briefcase | HeldPropKind::GroceryBag);
        self.citizens[idx].held_prop = if bringing_bag || bag.is_some() {
            prev_prop
        } else if rain && has_umbrella {
            HeldPropKind::Umbrella
        } else if prev_prop == HeldPropKind::GroceryBag {
            HeldPropKind::GroceryBag
        } else if self.enable_cafe_life && prev_prop == HeldPropKind::CoffeeCup {
            HeldPropKind::CoffeeCup // to go
        } else if dest_kind == PlaceKind::Workplace {
            HeldPropKind::Briefcase
        } else {
            HeldPropKind::None
        };

        if let Some((stall_id, car_pos, car_wid)) = use_car {
            let stand_pt = self
                .stalls
                .get(stall_id)
                .map_or(car_pos, |s| s.driver_door_stand_point(car_wid));
            self.start_walk_leg(net, idx, stand_pt, WalkPurpose::ToCar { stall_id, dest_place });
        } else {
            self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
        }
    }

    /// Use the same physical approach for route planning, the last few steps
    /// and a room that streams in after the trip was planned.
    fn fitted_entrance(&self, place: PlaceId) -> Option<P2> {
        let v = self.fitted_cafe(place)?;
        let mark = if self.interactions.door_leaf(v.id).is_some() { v.entrance_outside } else { v.door_center };
        Some([mark[0], mark[2]])
    }

    /// Residents crossing streamed districts must keep a route on the
    /// sidewalk graph. In a synthetic town with no sidewalks, direct
    /// motion is still the intended behavior.
    fn routed_walk(&self, net: &Network, purpose: WalkPurpose) -> bool {
        self.enable_cafe_life
            && matches!(purpose, WalkPurpose::ToPlace(_) | WalkPurpose::DetourPoint(_))
            && net.walk_map.as_ref().is_some_and(|m| m.pavement.is_some() || !net.footways.is_empty())
    }

    fn replan_walk(&mut self, net: &Network, idx: usize, goal: P2, time: f64) -> Option<FootRoute> {
        let c = &self.citizens[idx];
        if self.walk_searches_left == 0 || self.walk_retry_at.get(&c.id).is_some_and(|&next| time < next) {
            return None;
        }
        self.walk_searches_left -= 1;
        // A missing tile may load later. Bound unsuccessful searches as
        // well as the number of residents searching on this fixed step.
        self.walk_retry_at.insert(c.id, time + 2.0);
        let route = resident_footway_route(net, c.pos, goal, 512)?;
        if route.total_length_m <= 0.35 && geom::hypot(goal[0] - c.pos[0], goal[1] - c.pos[1]) > 6.0 {
            return None;
        }
        self.walk_stuck_s.remove(&c.id);
        Some(route)
    }

    fn start_walk_leg(&mut self, net: &Network, idx: usize, goal: P2, purpose: WalkPurpose) {
        let goal = match purpose {
            WalkPurpose::ToPlace(id) => self.fitted_entrance(id).unwrap_or(goal),
            _ => goal,
        };
        let cur = self.citizens[idx].pos;
        self.walk_retry_at.remove(&self.citizens[idx].id);
        if self.routed_walk(net, purpose) {
            let route = self.replan_walk(net, idx, goal, self.last_time);
            self.install_walk_leg(idx, goal, purpose, route);
            return;
        }
        let start_fw = nearest_footway(net, cur, 48.0);
        let goal_fw = nearest_footway(net, goal, 48.0).or_else(|| {
            // Goal lies outside currently loaded tiles: route along real sidewalks toward the
            // closest loaded boundary footway point that makes genuine progress toward `goal`.
            let d_cur = geom::hypot(goal[0] - cur[0], goal[1] - cur[1]);
            nearest_footway(net, goal, f64::INFINITY)
                .filter(|fp| geom::hypot(goal[0] - fp.pos[0], goal[1] - fp.pos[1]) + 20.0 < d_cur)
        });
        let route = match (start_fw, goal_fw) {
            (Some(s), Some(g)) => find_footway_route(net, s.footway, s.arc, g.footway, g.arc, DEFAULT_MAX_EXPANSIONS),
            _ => None,
        };
        self.install_walk_leg(idx, goal, purpose, route);
    }

    fn install_walk_leg(&mut self, idx: usize, goal: P2, purpose: WalkPurpose, route: Option<FootRoute>) {
        self.walk_stuck_s.remove(&self.citizens[idx].id);
        let (footway, arc, dir) = match &route {
            Some(r) if !r.steps.is_empty() => (r.steps[0].footway, r.steps[0].enter_arc, r.steps[0].dir),
            _ => (NONE, 0.0, 1),
        };
        self.citizens[idx].y = f64::NAN;
        self.citizens[idx].leg = CitizenLeg::Walking {
            goal,
            purpose,
            route,
            step_idx: 0,
            footway,
            arc,
            dir,
            kerb_wait: None,
            crossing_leg: None,
        };
    }

    #[allow(clippy::too_many_arguments)]
    fn step_citizen(
        &mut self,
        net: &Network,
        fleet: &Fleet,
        other_cars: &[(u32, LaneId, f64, P2, f64, f64, f64)],
        all_peds: &[PedObstacle],
        player_vehicle: Option<TrafficObstacle>,
        idx: usize,
        time: f64,
        dt: f64,
    ) {
        // Analytical O(1) macro advance when unmaterialized.
        if !self.citizens[idx].materialized {
            let followed = self.followed_citizen() == Some(self.citizens[idx].id);
            let cit = &mut self.citizens[idx];
            if let CitizenLeg::Driving { dest_place, dest_stall: Some(stall_id), ref route, .. } = cit.leg
                && route.is_empty()
                && let Some(car) = &mut cit.owned_car
                && let Some(stall) = self.stalls.get(stall_id)
            {
                // Only the ledger position interpolates. The last physical
                // vehicle pose stays on its own road until legal parking.
                let delta = [stall.pos[0] - cit.pos[0], stall.pos[1] - cit.pos[1]];
                let distance = delta[0].hypot(delta[1]);
                let step = (9. * dt).min(distance);
                if step < distance {
                    for (axis, value) in cit.pos.iter_mut().enumerate() {
                        *value += delta[axis] * step / distance;
                    }
                    car.travelled += step;
                } else if self.stalls.occupy(stall_id, cit.id, car.vehicle_id) {
                    let stall = self.stalls.street_at(net, stall_id).unwrap();
                    car.pos = stall.pos;
                    car.heading = stall.heading;
                    car.travelled += step;
                    car.current_stall = Some(stall_id);
                    car.parked = true;
                    car.braking = false;
                    car.lane = stall.lane;
                    car.arc = stall.lane_arc;
                    self.drive_stall_s.remove(&car.vehicle_id);
                    self.stats.drive_legs_completed += 1;
                    if followed {
                        // A camera that joined the trip can see the normal
                        // exit and walk from the stall to the building.
                        cit.materialized = true;
                        cit.pos = car.pos;
                        cit.yaw = car.heading;
                        cit.leg = CitizenLeg::ExitCar { dest_place, stall_id, timer_s: 0., duration_s: 2.4 };
                    } else {
                        let place = self.places.get(dest_place);
                        cit.pos = place.map_or(car.pos, |p| p.door.pos);
                        cit.leg = CitizenLeg::InsidePortal {
                            place_id: dest_place,
                            place_kind: place.map_or(PlaceKind::Home, |p| p.kind),
                            macro_dest: None,
                            macro_progress: 0.,
                        };
                        self.stats.trips_completed += 1;
                    }
                }
                return;
            }
            if let CitizenLeg::InsidePortal { place_id, macro_dest, macro_progress, .. } = &mut cit.leg {
                if let Some(dest) = *macro_dest {
                    let from_p = self.places.get(*place_id).map_or(cit.pos, |p| p.door.pos);
                    let to_p = self.places.get(dest).map_or(from_p, |p| p.door.pos);
                    let dist = geom::hypot(to_p[0] - from_p[0], to_p[1] - from_p[1]).max(1.0);
                    let macro_speed = if cit.owned_car.is_some() { 9.0 } else { cit.cruise_speed };
                    *macro_progress = (*macro_progress + (macro_speed * dt) / dist).min(1.0);
                    cit.pos = [
                        from_p[0] + (to_p[0] - from_p[0]) * *macro_progress,
                        from_p[1] + (to_p[1] - from_p[1]) * *macro_progress,
                    ];
                    if *macro_progress >= 1.0 {
                        *place_id = dest;
                        *macro_dest = None;
                        *macro_progress = 0.0;
                        self.stats.trips_completed += 1;
                    }
                }
            }
            return;
        }

        if self.enable_cafe_life && self.pause_for_player(idx, time, dt) { return; }

        // Materialized citizen stepping.
        let social = self.citizens[idx].last_social;
        let cid_for_umb = self.citizens[idx].id;
        let allow_umbrella = (!self.enable_behavior || self.behavior.carries_umbrella(cid_for_umb))
            && !(self.enable_stories && self.citizens[idx].profile.is_unhoused);
        if self.rain_intensity > 0.15
            && allow_umbrella
            && matches!(self.citizens[idx].leg, CitizenLeg::Walking { .. })
            && self.citizens[idx].held_prop != HeldPropKind::ShoppingCart
            && self.cafe_bag(&self.citizens[idx]).is_none()
        {
            self.citizens[idx].held_prop = HeldPropKind::Umbrella;
        } else if (self.rain_intensity <= 0.15 || !allow_umbrella)
            && self.citizens[idx].held_prop == HeldPropKind::Umbrella
        {
            self.citizens[idx].held_prop = HeldPropKind::None;
        }

        let home_place = self.citizens[idx].home_place;
        let leg = std::mem::replace(
            &mut self.citizens[idx].leg,
            CitizenLeg::InsidePortal {
                place_id: home_place,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.0,
            },
        );

        match leg {
            CitizenLeg::Visit(_) => unreachable!("visits step with their floor and neighbours"),
            CitizenLeg::InsidePortal { place_id, place_kind, macro_dest, macro_progress } => {
                if let Some(dest) = macro_dest {
                    let dest_kind = self.places.get(dest).map_or(place_kind, |p| p.kind);
                    let dest_pos = self.places.get(dest).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.begin_trip_to(net, idx, dest, dest_kind, dest_pos);
                } else {
                    self.citizens[idx].speed = 0.0;
                    self.citizens[idx].leg = CitizenLeg::InsidePortal { place_id, place_kind, macro_dest: None, macro_progress };
                }
            }
            CitizenLeg::Walking { goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg } => {
                self.step_walking(
                    net, fleet, all_peds, player_vehicle, idx, time, dt, social, goal, purpose, route, step_idx,
                    footway, arc, dir, kerb_wait, crossing_leg,
                );
            }
            CitizenLeg::UnlockCar { stall_id, dest_place, mut timer_s } => {
                timer_s += dt;
                let cit = &mut self.citizens[idx];
                cit.speed = 0.0;
                if let Some(car) = &mut cit.owned_car {
                    car.lock_flash = (timer_s < 0.22) || (timer_s > 0.36 && timer_s < 0.58);
                    if timer_s <= dt * 1.5 {
                        cit.car_audio_events |= AUDIO_EVENT_CAR_LOCK_CHIRP;
                    }
                    cit.yaw = (car.pos[0] - cit.pos[0]).atan2(car.pos[1] - cit.pos[1]);
                } else {
                    let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
                    return;
                }
                if timer_s >= 0.7 {
                    let start_pos = cit.pos;
                    if let Some(car) = &mut cit.owned_car {
                        car.lock_flash = false;
                    }
                    cit.car_audio_events |= AUDIO_EVENT_CAR_DOOR_OPEN;
                    cit.leg = CitizenLeg::EnterCar {
                        stall_id,
                        dest_place,
                        start_pos,
                        timer_s: 0.0,
                        duration_s: 2.4,
                    };
                } else {
                    cit.leg = CitizenLeg::UnlockCar { stall_id, dest_place, timer_s };
                }
            }
            CitizenLeg::EnterCar { stall_id, dest_place, start_pos, mut timer_s, duration_s } => {
                timer_s += dt;
                let frac = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32;
                let door = if frac < 0.35 {
                    frac / 0.35
                } else if frac < 0.75 {
                    1.0
                } else {
                    1.0 - (frac - 0.75) / 0.25
                };
                if self.citizens[idx].owned_car.is_none() {
                    let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
                    return;
                }
                {
                    let cit = &mut self.citizens[idx];
                    cit.speed = 0.0;
                    cit.held_prop = HeldPropKind::None;
                    if let Some(car) = &mut cit.owned_car {
                        let prev_door = car.driver_door_open;
                        car.driver_door_open = door.clamp(0.0, 1.0);
                        if prev_door > 0.15 && car.driver_door_open <= 0.15 {
                            cit.car_audio_events |= AUDIO_EVENT_CAR_DOOR_CLOSE;
                        }
                        // Smoothly step from curb standing point into driver seat before seated handoff!
                        let (s, c) = car.heading.sin_cos();
                        let seat_pos = [car.pos[0] + c * 0.28, car.pos[1] - s * 0.28];
                        let move_t = ((f64::from(frac) - 0.18) / (f64::from(ENTER_SEAT_FRAC) - 0.18)).clamp(0.0, 1.0);
                        let smooth = move_t * move_t * (3.0 - 2.0 * move_t);
                        cit.pos = [
                            start_pos[0] + (seat_pos[0] - start_pos[0]) * smooth,
                            start_pos[1] + (seat_pos[1] - start_pos[1]) * smooth,
                        ];
                        let dyaw = normalize_angle(car.heading - cit.yaw);
                        cit.yaw = normalize_angle(cit.yaw + dyaw * (dt * 6.0).min(1.0));
                    }
                }
                if timer_s >= duration_s {
                    self.start_driving_from_stall(net, idx, stall_id, dest_place);
                } else {
                    self.citizens[idx].leg = CitizenLeg::EnterCar {
                        stall_id,
                        dest_place,
                        start_pos,
                        timer_s,
                        duration_s,
                    };
                }
            }
            CitizenLeg::PullOutCar {
                dest_place,
                dest_stall,
                route,
                start_pos,
                start_heading,
                target_pos,
                target_heading,
                mut timer_s,
                duration_s,
                mut yield_s,
            } => {
                if self.citizens[idx].owned_car.is_none() {
                    let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
                    return;
                }
                let my_vid = self.citizens[idx].owned_car.as_ref().map_or(0, |c| c.vehicle_id);

                // Before leaving the curb, yield to oncoming vehicles already occupying the target travel lane.
                let mut lane_blocked = false;
                if timer_s < 0.05 && yield_s < 4.5 {
                    let (fx, fz) = target_heading.sin_cos();
                    for (fi, fc) in fleet.cars.iter().enumerate() {
                        if fleet.level[fi] != 0 || fc.speed < 0.5 {
                            continue;
                        }
                        let dx = fleet.x[fi] - target_pos[0];
                        let dz = fleet.z[fi] - target_pos[1];
                        let lon = dx * fx + dz * fz;
                        let lat = (dx * fz - dz * fx).abs();
                        if (-16.0..=5.5).contains(&lon) && lat < 2.2 {
                            lane_blocked = true;
                            break;
                        }
                    }
                    if !lane_blocked {
                        for &(oid, _, _, opos, _, _, ospd) in other_cars {
                            if oid == my_vid || ospd < 0.4 {
                                continue;
                            }
                            let dx = opos[0] - target_pos[0];
                            let dz = opos[1] - target_pos[1];
                            let lon = dx * fx + dz * fz;
                            let lat = (dx * fz - dz * fx).abs();
                            if (-16.0..=5.5).contains(&lon) && lat < 2.2 {
                                lane_blocked = true;
                                break;
                            }
                        }
                    }
                    if !lane_blocked {
                        if let Some(pv) = player_vehicle {
                            let dx = pv.pos[0] - target_pos[0];
                            let dz = pv.pos[1] - target_pos[1];
                            let lon = dx * fx + dz * fz;
                            let lat = (dx * fz - dz * fx).abs();
                            if (-16.0..=5.5).contains(&lon) && lat < 2.4 {
                                lane_blocked = true;
                            }
                        }
                    }
                }

                if lane_blocked {
                    yield_s += dt;
                    let cit = &mut self.citizens[idx];
                    if let Some(car) = &mut cit.owned_car {
                        car.speed = 0.0;
                        car.braking = true;
                        car.turn_side = 1;
                    }
                    cit.leg = CitizenLeg::PullOutCar {
                        dest_place,
                        dest_stall,
                        route,
                        start_pos,
                        start_heading,
                        target_pos,
                        target_heading,
                        timer_s,
                        duration_s,
                        yield_s,
                    };
                    return;
                }

                timer_s += dt;
                let t = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                let pull_dist = geom::hypot(target_pos[0] - start_pos[0], target_pos[1] - start_pos[1]);
                {
                    let cit = &mut self.citizens[idx];
                    if let Some(car) = &mut cit.owned_car {
                        car.pos = [
                            start_pos[0] + (target_pos[0] - start_pos[0]) * smooth,
                            start_pos[1] + (target_pos[1] - start_pos[1]) * smooth,
                        ];
                        let dh = normalize_angle(target_heading - start_heading);
                        car.heading = normalize_angle(start_heading + dh * smooth);
                        car.speed = (pull_dist / duration_s.max(0.5)).clamp(1.2, 4.2) * (0.4 + 0.6 * t);
                        car.travelled += car.speed * dt;
                        car.braking = false;
                        car.turn_side = 1;
                        cit.pos = car.pos;
                        cit.yaw = car.heading;
                        cit.speed = car.speed;
                    }
                }
                if timer_s >= duration_s {
                    if let Some(car) = &mut self.citizens[idx].owned_car {
                        car.turn_side = 0;
                        car.pos = target_pos;
                        car.heading = target_heading;
                    }
                    self.citizens[idx].leg = CitizenLeg::Driving {
                        dest_place,
                        dest_stall,
                        route,
                        step_idx: 0,
                    };
                } else {
                    self.citizens[idx].leg = CitizenLeg::PullOutCar {
                        dest_place,
                        dest_stall,
                        route,
                        start_pos,
                        start_heading,
                        target_pos,
                        target_heading,
                        timer_s,
                        duration_s,
                        yield_s,
                    };
                }
            }
            CitizenLeg::Driving { dest_place, dest_stall, route, step_idx } => {
                self.step_driving(
                    net, fleet, other_cars, all_peds, player_vehicle, idx, time, dt, dest_place, dest_stall, route,
                    step_idx,
                );
            }
            CitizenLeg::ParkingCar { dest_place, stall_id, start_pos, start_heading, mut timer_s, duration_s } => {
                timer_s += dt;
                let t = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                let st = self.stalls.get(stall_id).cloned();
                {
                    let cit = &mut self.citizens[idx];
                    if let (Some(car), Some(st)) = (&mut cit.owned_car, st) {
                        car.pos = [
                            start_pos[0] + (st.pos[0] - start_pos[0]) * smooth,
                            start_pos[1] + (st.pos[1] - start_pos[1]) * smooth,
                        ];
                        let dh = normalize_angle(st.heading - start_heading);
                        car.heading = normalize_angle(start_heading + dh * smooth);
                        car.speed = (1.0 - smooth) * 2.0;
                        car.braking = t > 0.65;
                        car.turn_side = if dh > 0.05 { 1 } else if dh < -0.05 { -1 } else { 0 };
                        cit.pos = car.pos;
                        cit.yaw = car.heading;
                    }
                }
                if timer_s >= duration_s {
                    let cid = self.citizens[idx].id;
                    if let Some(car) = &mut self.citizens[idx].owned_car {
                        let vid = car.vehicle_id;
                        self.stalls.occupy(stall_id, cid, vid);
                        car.current_stall = Some(stall_id);
                        car.parked = true;
                        car.speed = 0.0;
                        car.braking = false;
                        car.turn_side = 0;
                    }
                    self.stats.drive_legs_completed += 1;
                    self.citizens[idx].car_audio_events |= AUDIO_EVENT_CAR_DOOR_OPEN;
                    self.citizens[idx].leg = CitizenLeg::ExitCar {
                        dest_place,
                        stall_id,
                        timer_s: 0.0,
                        duration_s: 2.4,
                    };
                } else {
                    self.citizens[idx].leg = CitizenLeg::ParkingCar {
                        dest_place,
                        stall_id,
                        start_pos,
                        start_heading,
                        timer_s,
                        duration_s,
                    };
                }
            }
            CitizenLeg::ExitCar { dest_place, stall_id, mut timer_s, duration_s } => {
                timer_s += dt;
                let frac = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32;
                let door = if frac < 0.30 {
                    frac / 0.30
                } else if frac < 0.72 {
                    1.0
                } else {
                    1.0 - (frac - 0.72) / 0.28
                };
                let stand = self.stalls.get(stall_id).and_then(|st| {
                    self.citizens[idx].owned_car.as_ref().map(|c| st.driver_door_stand_point(c.wid))
                });
                {
                    let cit = &mut self.citizens[idx];
                    if let Some(car) = &mut cit.owned_car {
                        let prev_door = car.driver_door_open;
                        car.driver_door_open = door.clamp(0.0, 1.0);
                        if prev_door > 0.15 && car.driver_door_open <= 0.15 {
                            cit.car_audio_events |= AUDIO_EVENT_CAR_DOOR_CLOSE;
                        }
                        if let Some(stand) = stand {
                            let move_t = ((f64::from(frac) - f64::from(EXIT_SEAT_FRAC)) / (0.80 - f64::from(EXIT_SEAT_FRAC))).clamp(0.0, 1.0);
                            let smooth = move_t * move_t * (3.0 - 2.0 * move_t);
                            cit.pos = [
                                car.pos[0] + (stand[0] - car.pos[0]) * smooth,
                                car.pos[1] + (stand[1] - car.pos[1]) * smooth,
                            ];
                            cit.yaw = car.heading;
                        }
                    }
                }
                if timer_s >= duration_s {
                    let cit = &mut self.citizens[idx];
                    if let Some(car) = &mut cit.owned_car {
                        car.driver_door_open = 0.0;
                    }
                    cit.car_audio_events |= AUDIO_EVENT_CAR_LOCK_CHIRP;
                    cit.leg = CitizenLeg::LockCar {
                        dest_place,
                        stall_id,
                        timer_s: 0.0,
                    };
                } else {
                    self.citizens[idx].leg = CitizenLeg::ExitCar { dest_place, stall_id, timer_s, duration_s };
                }
            }
            CitizenLeg::LockCar { dest_place, stall_id, mut timer_s } => {
                timer_s += dt;
                if let Some(car) = &mut self.citizens[idx].owned_car {
                    car.lock_flash = (timer_s < 0.20) || (timer_s > 0.32 && timer_s < 0.52);
                }
                if timer_s >= 0.6 {
                    if let Some(car) = &mut self.citizens[idx].owned_car {
                        car.lock_flash = false;
                    }
                    let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
                } else {
                    self.citizens[idx].leg = CitizenLeg::LockCar { dest_place, stall_id, timer_s };
                }
            }
            CitizenLeg::EnterBuilding { place_id, place_kind, door_normal, mut timer_s } => {
                timer_s += dt;
                let cid = self.citizens[idx].id;
                let shelter_hold = self.enable_behavior
                    && self.behavior.is_rain_sheltering(cid)
                    && self.rain_intensity >= 0.15;
                if self.enable_cafe_life && !shelter_hold && timer_s >= 0.80 && place_kind != PlaceKind::Cafe {
                    self.finish_bag_trip(cid);
                }
                let cit = &mut self.citizens[idx];
                cit.speed = 0.0;
                // Citizens waiting under a rain awning face OUTWARD toward the street/rain rather than into the wall!
                let face_yaw = if shelter_hold {
                    door_normal[0].atan2(door_normal[1])
                } else {
                    (-door_normal[0]).atan2(-door_normal[1])
                };
                let dyaw = normalize_angle(face_yaw - cit.yaw);
                cit.yaw = normalize_angle(cit.yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt));
                if shelter_hold {
                    cit.leg = CitizenLeg::EnterBuilding { place_id, place_kind, door_normal, timer_s };
                } else if timer_s >= 0.80 {
                    cit.held_prop = if place_kind == PlaceKind::Supermarket {
                        HeldPropKind::GroceryBag
                    } else if place_kind == PlaceKind::Cafe {
                        HeldPropKind::CoffeeCup
                    } else {
                        HeldPropKind::None
                    };
                    cit.leg = CitizenLeg::InsidePortal {
                        place_id,
                        place_kind,
                        macro_dest: None,
                        macro_progress: 0.0,
                    };
                } else {
                    cit.leg = CitizenLeg::EnterBuilding { place_id, place_kind, door_normal, timer_s };
                }
            }
            CitizenLeg::ReactingToCrime { thief_pos, confront, mut timer_s, duration_s } => {
                timer_s += dt;
                let cur = self.citizens[idx].pos;
                let own_id = self.citizens[idx].walker_id;
                let dog_id = self.citizens[idx].dog.as_ref().map(|d| d.walker_id);
                let own_r = if self.citizens[idx].profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
                let dx = thief_pos[0] - cur[0];
                let dz = thief_pos[1] - cur[1];
                let d = dx.hypot(dz);

                let cdir_crime = self
                    .enable_stories
                    .then(|| self.last_crime_directives.get(&self.citizens[idx].id).copied())
                    .flatten();
                if let Some(cd) = cdir_crime {
                    if cd.held_prop != HeldPropKind::None {
                        self.citizens[idx].held_prop = cd.held_prop;
                    }
                }
                let bdir_crime = if self.enable_behavior {
                    Some(self.behavior.directive_for(self.citizens[idx].id))
                } else {
                    None
                };
                let effective_confront = if let Some(cd) = cdir_crime {
                    cd.social_state == SocialState::ConfrontThief
                } else if let Some(bd) = bdir_crime {
                    if bd.retreat_from.is_some() {
                        false
                    } else {
                        confront
                    }
                } else {
                    confront
                };
                let hold_crime = cdir_crime.is_some_and(|cd| cd.hold_position)
                    || bdir_crime.is_some_and(|bd| bd.hold_position && bd.retreat_from.is_none());

                if hold_crime {
                    self.citizens[idx].speed = (self.citizens[idx].speed - 5.5 * dt).max(0.0);
                    self.citizens[idx].yaw = dx.atan2(dz);
                } else if effective_confront {
                    let prev_tick = ((timer_s - dt).max(0.0) / 2.2) as u32;
                    let cur_tick = (timer_s / 2.2) as u32;
                    if cur_tick > prev_tick || timer_s <= dt * 1.5 {
                        self.citizens[idx].audio_events |= AUDIO_EVENT_ARGUE_SHOUT;
                    }
                    if d > 2.4 {
                        let chase_spd = (self.citizens[idx].cruise_speed * 1.48).min(3.4);
                        let desired = [dx / d * chase_spd, dz / d * chase_spd];
                        let (vel, next_pos) = steer_local_avoidance(cur, desired, chase_spd, own_id, dog_id, own_r, all_peds, dt);
                        let spd = vel[0].hypot(vel[1]);
                        self.citizens[idx].pos = next_pos;
                        self.citizens[idx].speed = spd;
                        self.citizens[idx].yaw = dx.atan2(dz);
                        self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(spd) * dt;
                    } else {
                        self.citizens[idx].speed = 0.0;
                        self.citizens[idx].yaw = dx.atan2(dz);
                    }
                } else {
                    // Panic sprint away from thief!
                    let flee_spd = (self.citizens[idx].cruise_speed * 1.85).min(4.2);
                    let (fx, fz) = if d > 1e-3 { (-dx / d, -dz / d) } else { (1.0, 0.0) };
                    let desired = [fx * flee_spd, fz * flee_spd];
                    let (vel, mut next_pos) = steer_local_avoidance(cur, desired, flee_spd, own_id, dog_id, own_r, all_peds, dt);
                    if self.enable_behavior {
                        next_pos = clamp_sidewalk_and_walls(net, cur, next_pos, None, Some(thief_pos), None);
                    }
                    let spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                    self.citizens[idx].pos = next_pos;
                    self.citizens[idx].speed = spd;
                    if spd > 0.08 {
                        let move_yaw = (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1]);
                        let dyaw = normalize_angle(move_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                    let _ = vel;
                    self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(spd) * dt;
                }

                if timer_s >= duration_s && cdir_crime.is_none() {
                    let home = self.citizens[idx].home_place;
                    let home_pos = self.places.get(home).map_or(self.citizens[idx].pos, |p| p.door.pos);
                    self.begin_trip_to(net, idx, home, PlaceKind::Home, home_pos);
                } else {
                    self.citizens[idx].leg = CitizenLeg::ReactingToCrime {
                        thief_pos,
                        confront,
                        timer_s,
                        duration_s,
                    };
                }
            }
            CitizenLeg::InVenue { venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane } => {
                self.step_in_venue(
                    net, all_peds, idx, dt, venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s,
                    shelves_left, checkout_lane,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_walking(
        &mut self,
        net: &Network,
        fleet: &Fleet,
        all_peds: &[PedObstacle],
        player_vehicle: Option<TrafficObstacle>,
        idx: usize,
        time: f64,
        dt: f64,
        social: SocialDirective,
        goal: P2,
        purpose: WalkPurpose,
        route: Option<FootRoute>,
        mut step_idx: usize,
        mut footway: FootwayId,
        mut arc: f64,
        mut dir: i8,
        mut kerb_wait: Option<LifeKerbWait>,
        mut crossing_leg: Option<(P2, P2, f64, f64)>,
    ) {
        let cid = self.citizens[idx].id;
        let pos = self.citizens[idx].pos;
        let entrance = match purpose {
            WalkPurpose::ToPlace(id) if self.enable_cafe_life
                && crossing_leg.is_none() && kerb_wait.is_none()
                && geom::hypot(goal[0] - pos[0], goal[1] - pos[1]) <= 6.0 =>
            {
                self.fitted_entrance(id)
            }
            _ => None,
        };
        // A streamed room can move the destination away from the surveyed
        // storefront. Replan through the street graph before following a
        // different approach. The leaf's own two marks share one approach.
        if let Some(target) = entrance
            && geom::hypot(target[0] - goal[0], target[1] - goal[1]) > 1.25
        {
            self.start_walk_leg(net, idx, target, purpose);
            return;
        }
        let goal = entrance.unwrap_or(goal);
        let cdir = self
            .enable_stories
            .then(|| self.last_crime_directives.get(&cid).copied())
            .flatten();
        let sdir = self
            .enable_stories
            .then(|| self.last_story_directives.get(&cid).copied())
            .flatten();
        let bdir = if self.enable_behavior {
            self.behavior.directive_for(cid)
        } else {
            BehaviorDirective::default()
        };
        if self.enable_behavior && self.cafe_bag(&self.citizens[idx]).is_none() {
            if let Some(prop) = bdir.held_prop_override {
                self.citizens[idx].held_prop = prop;
            } else if self.citizens[idx].held_prop == HeldPropKind::Phone {
                self.citizens[idx].held_prop = HeldPropKind::None;
            }
        }

        // Priority 1 (`--npc-stories`): Active `CrimeDirective` overrides walking movement & pose (never mid-crosswalk).
        if let Some(cd) = cdir {
            if cd.held_prop != HeldPropKind::None {
                self.citizens[idx].held_prop = cd.held_prop;
            }
            if crossing_leg.is_none() {
                let cur = self.citizens[idx].pos;
                let face_yaw = (cd.face_pos[0] - cur[0]).atan2(cd.face_pos[1] - cur[1]);
                if cd.hold_position || cd.target_pos.is_none() || cd.speed_scale <= 0.05 {
                    self.citizens[idx].speed = (self.citizens[idx].speed - 6.0 * dt).max(0.0);
                    if face_yaw.is_finite() {
                        let diff = normalize_angle(face_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw
                                + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                    self.citizens[idx].leg = CitizenLeg::Walking {
                        goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
                    };
                    return;
                }
                if let Some(tpos) = cd.target_pos {
                    let dx = tpos[0] - cur[0];
                    let dz = tpos[1] - cur[1];
                    let d = dx.hypot(dz);
                    if d > 0.28 {
                        let spd = (self.citizens[idx].cruise_speed * f64::from(cd.speed_scale)).clamp(0.45, 4.4);
                        let own_id = self.citizens[idx].walker_id;
                        let dog_id = self.citizens[idx].dog.as_ref().map(|dg| dg.walker_id);
                        let own_r = if self.citizens[idx].profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
                        let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);
                        let desired = [dx / d * spd, dz / d * spd];
                        let (_, mut next_pos) = steer_local_avoidance_squeeze(
                            cur, desired, spd, own_id, dog_id, own_r, all_peds, stuck_s, dt,
                        );
                        if let Some(map) = &net.walk_map {
                            next_pos = map.constrain(cur, next_pos, spd * dt);
                        }
                        let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                        self.citizens[idx].pos = next_pos;
                        self.citizens[idx].speed = actual_spd;
                        let move_yaw = if actual_spd > 0.08 {
                            (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1])
                        } else {
                            face_yaw
                        };
                        if move_yaw.is_finite() {
                            let diff = normalize_angle(move_yaw - self.citizens[idx].yaw);
                            self.citizens[idx].yaw = normalize_angle(
                                self.citizens[idx].yaw
                                    + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                            );
                        }
                        self.citizens[idx].gait +=
                            std::f64::consts::PI * crate::pedestrians::cadence_for_speed(actual_spd) * dt;
                    } else {
                        self.citizens[idx].speed = (self.citizens[idx].speed - 6.0 * dt).max(0.0);
                        if face_yaw.is_finite() {
                            let diff = normalize_angle(face_yaw - self.citizens[idx].yaw);
                            self.citizens[idx].yaw = normalize_angle(
                                self.citizens[idx].yaw
                                    + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                            );
                        }
                    }
                    self.citizens[idx].leg = CitizenLeg::Walking {
                        goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
                    };
                    return;
                }
            }
        }

        // Priority 2 (`--npc-stories`): Active `StoryDirective` (hangouts, unhoused shelter, busker, NPC brawl).
        if let Some(sd) = sdir {
            match sd.pose_hint {
                StoryPoseHint::Dial911 | StoryPoseHint::FilmPhone => {
                    self.citizens[idx].held_prop = HeldPropKind::Phone;
                }
                StoryPoseHint::CartPush => {
                    self.citizens[idx].held_prop = HeldPropKind::ShoppingCart;
                }
                StoryPoseHint::CoffeeSip => {
                    self.citizens[idx].held_prop = HeldPropKind::CoffeeCup;
                }
                _ => {}
            }
            if crossing_leg.is_none() {
                let cur = self.citizens[idx].pos;
                let dx = sd.target_pos[0] - cur[0];
                let dz = sd.target_pos[1] - cur[1];
                let d = dx.hypot(dz);
                let face_yaw = (sd.face_pos[0] - cur[0]).atan2(sd.face_pos[1] - cur[1]);
                if (sd.hold_position && d <= 0.85) || sd.speed_scale <= 0.05 || d <= 0.25 {
                    self.citizens[idx].speed = (self.citizens[idx].speed - 5.5 * dt).max(0.0);
                    if face_yaw.is_finite() {
                        let diff = normalize_angle(face_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw
                                + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                } else {
                    let spd = (self.citizens[idx].cruise_speed * f64::from(sd.speed_scale).max(0.75))
                        .clamp(0.45, 4.3);
                    let own_id = self.citizens[idx].walker_id;
                    let dog_id = self.citizens[idx].dog.as_ref().map(|dg| dg.walker_id);
                    let own_r = if self.citizens[idx].profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
                    let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);
                    let desired = [dx / d * spd, dz / d * spd];
                    let (_, mut next_pos) = steer_local_avoidance_squeeze(
                        cur, desired, spd, own_id, dog_id, own_r, all_peds, stuck_s, dt,
                    );
                    if let Some(map) = &net.walk_map {
                        next_pos = map.constrain(cur, next_pos, spd * dt);
                    }
                    let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                    self.citizens[idx].pos = next_pos;
                    self.citizens[idx].speed = actual_spd;
                    if actual_spd > 0.08 {
                        let move_yaw = (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1]);
                        let diff = normalize_angle(move_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw
                                + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                    self.citizens[idx].gait +=
                        std::f64::consts::PI * crate::pedestrians::cadence_for_speed(actual_spd) * dt;
                }
                self.citizens[idx].leg = CitizenLeg::Walking {
                    goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
                };
                return;
            }
        }

        // Hold position during F-formation chat, confrontation, player glare, or behavior pause (never mid-crosswalk).
        if social.hold_position && (!self.enable_cafe_life || crossing_leg.is_none())
            || self.enable_behavior && bdir.hold_position && crossing_leg.is_none()
        {
            self.citizens[idx].speed = (self.citizens[idx].speed - 5.5 * dt).max(0.0);
            let target_yaw = if social.hold_position && social.desired_yaw.is_finite() {
                social.desired_yaw
            } else if self.enable_behavior && bdir.desired_yaw.is_finite() {
                bdir.desired_yaw
            } else {
                f64::NAN
            };
            if target_yaw.is_finite() {
                let diff = normalize_angle(target_yaw - self.citizens[idx].yaw);
                self.citizens[idx].yaw = normalize_angle(
                    self.citizens[idx].yaw + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                );
            }
            self.citizens[idx].leg = CitizenLeg::Walking {
                goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
            };
            return;
        }
        // (`--npc-life` dogs) Wait while the dog pees, poops or slides, and at the park.
        if self.enable_dogs && self.citizens[idx].dog.as_ref().is_some_and(|d| d.active && d.mind.owner_hold) {
            self.citizens[idx].speed = (self.citizens[idx].speed - 5.5 * dt).max(0.0);
            self.citizens[idx].leg = CitizenLeg::Walking {
                goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
            };
            return;
        }

        let walk_speed = if self.enable_behavior {
            (self.citizens[idx].cruise_speed * social.speed_scale * bdir.speed_scale).clamp(0.45, 4.2)
        } else {
            self.citizens[idx].cruise_speed * social.speed_scale
        };
        let behavior_lat_shift = if self.enable_behavior { bdir.lateral_shift_m } else { 0.0 };
        let own_id = self.citizens[idx].walker_id;
        let dog_id = self.citizens[idx].dog.as_ref().map(|d| d.walker_id);
        let own_r = if self.citizens[idx].profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
        let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);

        // 1. Handle active kerb wait before crossing (obeys pedestrian WALK indication + fleet + player vehicle!).
        if let Some(mut kw) = kerb_wait {
            kw.elapsed_s += dt;
            let len = geom::hypot(kw.to[0] - kw.from[0], kw.to[1] - kw.from[1]).max(1.0);
            let crossing_s = len / walk_speed.max(0.5);
            let player_clear = crosswalk_clear_of_player_vehicle(player_vehicle, kw.from, kw.to, crossing_s);
            let may_start = player_clear
                && if kw.signal != NONE {
                    let j = &net.junctions[kw.signal as usize];
                    let bearing = (kw.to[1] - kw.from[1]).atan2(kw.to[0] - kw.from[0]);
                    if let Some(axis) = j.crossing_axis(bearing) {
                        let crosswalk = j.ped_crossing_length(axis, len);
                        let clearance = crosswalk / net.timing.ped_speed_mps;
                        let own = if len > crosswalk && len > 0.0 {
                            crossing_s * (crosswalk / len)
                        } else {
                            crossing_s
                        };
                        let ind = crate::signals::ped_indication(j, axis, time, crosswalk, &net.timing);
                        let rem = j.ped_remaining(axis, time);
                        ind == 3 && rem >= clearance.max(own) + net.timing.ped_buffer_s
                    } else {
                        crosswalk_clear_of_fleet(fleet, kw.from, kw.to, crossing_s)
                    }
                } else if kw.elapsed_s >= net.kerb_wait_max_s {
                    crosswalk_clear_of_imminent_fleet(fleet, kw.from, kw.to)
                } else {
                    crosswalk_clear_of_fleet(fleet, kw.from, kw.to, crossing_s)
                };

            if may_start {
                if kw.signal != NONE {
                    let j = &net.junctions[kw.signal as usize];
                    let bearing = (kw.to[1] - kw.from[1]).atan2(kw.to[0] - kw.from[0]);
                    if let Some(axis) = j.crossing_axis(bearing) {
                        let crosswalk = j.ped_crossing_length(axis, len);
                        if crate::signals::ped_indication(j, axis, time, crosswalk, &net.timing) != 3 {
                            self.stats.starts_outside_walk += 1;
                        }
                    }
                }
                self.walk_stuck_s.remove(&cid);
                kerb_wait = None;
                crossing_leg = Some((kw.from, kw.to, 0.0, len));
            } else {
                self.citizens[idx].speed = (self.citizens[idx].speed - 5.5 * dt).max(0.0);
                let face = (kw.to[0] - kw.from[0]).atan2(kw.to[1] - kw.from[1]);
                let dyaw = normalize_angle(face - self.citizens[idx].yaw);
                self.citizens[idx].yaw = normalize_angle(
                    self.citizens[idx].yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                );
                self.citizens[idx].leg = CitizenLeg::Walking {
                    goal, purpose, route, step_idx, footway, arc, dir, kerb_wait: Some(kw), crossing_leg: None,
                };
                return;
            }
        }

        // 2. Handle active street-crossing leg with anti-overlap sidestepping.
        if let Some((from, to, mut prog, total)) = crossing_leg {
            let cur = self.citizens[idx].pos;
            let look_t = ((prog + 1.6) / total.max(1e-3)).clamp(0.0, 1.0);
            let target = [from[0] + (to[0] - from[0]) * look_t, from[1] + (to[1] - from[1]) * look_t];
            let abort_for_retreat = self.enable_behavior
                && bdir.retreat_from.is_some_and(|tp| {
                    geom::hypot(target[0] - tp[0], target[1] - tp[1]) + 0.05
                        < geom::hypot(cur[0] - tp[0], cur[1] - tp[1])
                });
            if abort_for_retreat {
                crossing_leg = None;
            } else {
            let tdx = target[0] - cur[0];
            let tdz = target[1] - cur[1];
            let td = tdx.hypot(tdz).max(1e-4);
            let desired = [tdx / td * walk_speed, tdz / td * walk_speed];
            let (vel, next_pos) =
                steer_local_avoidance_squeeze(cur, desired, walk_speed, own_id, dog_id, own_r, all_peds, stuck_s, dt);
            let cdx = (to[0] - from[0]) / total.max(1e-3);
            let cdz = (to[1] - from[1]) / total.max(1e-3);
            let step_along = ((next_pos[0] - from[0]) * cdx + (next_pos[1] - from[1]) * cdz).max(prog);
            let made = step_along - prog;
            prog = step_along.min(total);
            let next_stuck = if made < 0.15 * walk_speed * dt {
                (stuck_s + dt).min(10.0)
            } else {
                (stuck_s - 2.0 * dt).max(0.0)
            };
            self.walk_stuck_s.insert(cid, next_stuck);
            let spd = vel[0].hypot(vel[1]);
            self.citizens[idx].pos = next_pos;
            if spd > 0.08 {
                let dyaw = normalize_angle(vel[0].atan2(vel[1]) - self.citizens[idx].yaw);
                self.citizens[idx].yaw = normalize_angle(
                    self.citizens[idx].yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                );
            }
            self.citizens[idx].speed = spd;
            self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(spd) * dt;
            if prog >= total - 0.15 {
                if net.walk_map.is_none() {self.citizens[idx].pos = to;}
                self.walk_stuck_s.remove(&cid);
                crossing_leg = None;
            } else {
                self.citizens[idx].leg = CitizenLeg::Walking {
                    goal, purpose, route, step_idx, footway, arc, dir, kerb_wait: None, crossing_leg: Some((from, to, prog, total)),
                };
                return;
            }
            }
        }

        // 3. Follow A* `FootRoute` steps along sidewalks with predictive anti-overlap steering.
        let mut arrived = false;
        let mut route = route;
        let routed = self.routed_walk(net, purpose);
        if routed && bdir.retreat_from.is_none()
            && self.walk_stuck_s.get(&cid).is_some_and(|&s| s >= 2.0)
            && geom::hypot(goal[0] - pos[0], goal[1] - pos[1]) > 6.0
        {
            route = None;
        }
        if let Some(ref r) = route {
            if let Some(step) = r.steps.get(step_idx) {
                footway = step.footway;
                dir = step.dir;
                if let Some(fw) = net.footways.get(footway as usize).filter(|f| f.alive && f.pts.len() >= 2) {
                    let target_arc = step.exit_arc;
                    let rem = (target_arc - arc) * f64::from(dir);
                    let cur = self.citizens[idx].pos;
                    let look_arc = arc + f64::from(dir) * rem.clamp(0.0, 2.0);
                    let (mut tx, mut tz, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(look_arc, fw.length));
                    if social.avoidance_shift_m.abs() > 1e-4 {
                        let shift = social.avoidance_shift_m.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M);
                        tx += -dz * shift;
                        tz += dx * shift;
                    }
                    if self.enable_behavior {
                        let (wdir_x, wdir_z) = footway_wall_dir(fw);
                        let curb_x = -wdir_x;
                        let curb_z = -wdir_z;
                        // Strictly threat-away retreat when escaping an incident/threat (never march inward!).
                        if let Some(tp) = bdir.retreat_from {
                            let away_x = cur[0] - tp[0];
                            let away_z = cur[1] - tp[1];
                            let fwd_x = dx * f64::from(dir);
                            let fwd_z = dz * f64::from(dir);
                            let away_along = away_x * fwd_x + away_z * fwd_z;
                            let curb_away = away_x * curb_x + away_z * curb_z;
                            let curb_nudge = if curb_away >= 0.0 { 0.55 } else { 0.0 };
                            if away_along < 0.0 {
                                tx = cur[0] - fwd_x * 2.5 + curb_x * curb_nudge;
                                tz = cur[1] - fwd_z * 2.5 + curb_z * curb_nudge;
                            } else {
                                tx = cur[0] + fwd_x * 2.5 + curb_x * curb_nudge;
                                tz = cur[1] + fwd_z * 2.5 + curb_z * curb_nudge;
                            }
                        } else if behavior_lat_shift.abs() > 1e-4 {
                            let (fs, fc) = self.citizens[idx].yaw.sin_cos();
                            let mut shift_mag = behavior_lat_shift.clamp(-1.45, 1.45);
                            // For WarySidestep passing a stopped/close actor, widen pass-around to >= 1.35 m.
                            if bdir.reaction == NpcReactionKind::WarySidestep {
                                if let Some(tp) = bdir.threat_pos {
                                    if geom::hypot(tp[0] - cur[0], tp[1] - cur[1]) < 4.2 {
                                        shift_mag = shift_mag.signum() * shift_mag.abs().max(1.38);
                                    }
                                }
                            }
                            let mut sx = -fc * shift_mag;
                            let mut sz = fs * shift_mag;
                            // Never shift into the building wall behind the sidewalk; redirect toward curb!
                            let into_wall = sx * wdir_x + sz * wdir_z;
                            if into_wall > 0.25 {
                                sx = curb_x * shift_mag.abs().min(1.35);
                                sz = curb_z * shift_mag.abs().min(1.35);
                            }
                            tx += sx;
                            tz += sz;
                        }
                    }
                    if let Some(map) = &net.walk_map {
                        [tx,tz] = map.steer(cur, [tx,tz]);
                    }
                    let ddx = tx - cur[0];
                    let ddz = tz - cur[1];
                    let dd = ddx.hypot(ddz).max(1e-4);
                    let desired = [ddx / dd * walk_speed, ddz / dd * walk_speed];
                    let (vel, mut next_pos) = steer_local_avoidance_squeeze(
                        cur, desired, walk_speed, own_id, dog_id, own_r, all_peds, stuck_s, dt,
                    );
                    if self.enable_behavior {
                        next_pos = clamp_sidewalk_and_walls(net, cur, next_pos, Some(footway), bdir.retreat_from, None);
                    }

                    // Project motion along footway so `arc` progresses smoothly while capping sidewalk lateral offset.
                    let (rx, rz, fdx, fdz, _) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(arc, fw.length));
                    let fwd_x = fdx * f64::from(dir);
                    let fwd_z = fdz * f64::from(dir);
                    let delta_along = (next_pos[0] - rx) * fwd_x + (next_pos[1] - rz) * fwd_z;
                    let provisional = if delta_along > 0.0 {
                        delta_along.min(rem.max(0.0))
                    } else {
                        ((vel[0] * fwd_x + vel[1] * fwd_z).max(0.0) * dt).min(rem.max(0.0))
                    };
                    let estimate = arc + f64::from(dir) * provisional;

                    let next_stuck = if provisional < 0.15 * walk_speed * dt && rem > 0.35 {
                        (stuck_s + dt).min(10.0)
                    } else {
                        (stuck_s - 2.0 * dt).max(0.0)
                    };


                    let (cx, cz, cdx, cdz, _) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(estimate, fw.length));
                    let lat_x = -cdz;
                    let lat_z = cdx;
                    let lat_off = (next_pos[0] - cx) * lat_x + (next_pos[1] - cz) * lat_z;
                    let lat_lim = if next_stuck > 1.5 { 1.80 } else { 1.35 };
                    let clamped_lat = lat_off.clamp(-lat_lim, lat_lim);
                    if (lat_off - clamped_lat).abs() > 1e-4 {
                        // Gently steer back toward sidewalk corridor without snapping from doorways,
                        // and NEVER pull an actively avoiding/fleeing citizen closer to their threat!
                        let pull = js_clamp(clamped_lat - lat_off, -walk_speed * dt, walk_speed * dt);
                        let cand = [next_pos[0] + lat_x * pull, next_pos[1] + lat_z * pull];
                        let pulls_closer = self.enable_behavior
                            && bdir.retreat_from.is_some_and(|tp| {
                                geom::hypot(cand[0] - tp[0], cand[1] - tp[1]) + 1e-4
                                    < geom::hypot(cur[0] - tp[0], cur[1] - tp[1])
                            });
                        if !pulls_closer {
                            next_pos = cand;
                        }
                    }
                    if self.enable_behavior {
                        if let Some(tp) = bdir.retreat_from {
                            let d_cur = geom::hypot(cur[0] - tp[0], cur[1] - tp[1]);
                            let d_next = geom::hypot(next_pos[0] - tp[0], next_pos[1] - tp[1]);
                            if d_next < d_cur {
                                // Project strictly onto the threat-away tangent/outward step so avoid/flee
                                // citizens NEVER step inward toward an active incident!
                                let step = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]).min(walk_speed * dt);
                                if d_cur > 1e-4 && step > 1e-5 {
                                    let ax = (cur[0] - tp[0]) / d_cur;
                                    let az = (cur[1] - tp[1]) / d_cur;
                                    let out = [cur[0] + ax * step, cur[1] + az * step];
                                    next_pos = if !net.has_occluders() || !net.occluded_2d(cur, out) {
                                        out
                                    } else {
                                        cur
                                    };
                                } else {
                                    next_pos = cur;
                                }
                            }
                        }
                    }

                    if let Some(map) = &net.walk_map {
                        next_pos = map.constrain(cur,next_pos,walk_speed * dt);
                    }
                    // Never consume a crossing or a corner on the strength
                    // of a steering request that a wall subsequently rejected.
                    let adv = if routed {
                        let moved = (next_pos[0] - cur[0]) * fwd_x + (next_pos[1] - cur[1]) * fwd_z;
                        moved.clamp(0.0, rem.max(0.0))
                    } else {
                        provisional
                    };
                    arc += f64::from(dir) * adv;
                    let next_stuck = if adv < 0.15 * walk_speed * dt && rem > 0.35 {
                        (stuck_s + dt).min(10.0)
                    } else {
                        (stuck_s - 2.0 * dt).max(0.0)
                    };
                    self.walk_stuck_s.insert(cid, next_stuck);
                    let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                    let prev_spd = self.citizens[idx].speed;
                    let max_dv = if actual_spd > prev_spd { 3.5 * dt } else { 6.0 * dt };
                    let smooth_spd = prev_spd + js_clamp(actual_spd - prev_spd, -max_dv, max_dv);
                    self.citizens[idx].pos = next_pos;
                    if actual_spd > 0.08 {
                        let move_yaw = (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1]);
                        let dyaw = normalize_angle(move_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                    self.citizens[idx].speed = smooth_spd;
                    self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(smooth_spd) * dt;

                    let new_rem = (target_arc - arc) * f64::from(dir);
                    if new_rem <= 0.35 || rem <= adv + 1e-3 {
                        step_idx += 1;
                        if let Some(next_step) = r.steps.get(step_idx) {
                            if let Some(next_fw) = net.footways.get(next_step.footway as usize).filter(|f| f.alive && f.pts.len() >= 2) {
                                let (nx, nz, _, _, _) = geom::at_arc(&next_fw.pts, &next_fw.cum, clamp_arc(next_step.enter_arc, next_fw.length));
                                if next_step.transition == FootTransition::Cross {
                                    let end_idx = step.exit_end.min(1) as usize;
                                    let node_id = fw.ends[end_idx].node;
                                    let signal = if node_id != NONE { net.foot_nodes[node_id as usize].signal } else { NONE };
                                    kerb_wait = Some(LifeKerbWait { signal, from: next_pos, to: [nx, nz], elapsed_s: 0.0 });
                                }
                                footway = next_step.footway;
                                arc = next_step.enter_arc;
                                dir = next_step.dir;
                            } else {
                                step_idx = r.steps.len();
                            }
                        }
                    }
                } else {
                    step_idx = r.steps.len();
                }
            }
            if step_idx >= r.steps.len() && routed {
                // Drop an exhausted route once. An absent tile must not
                // turn the same A* search into a per-step expense.
                route = None;
            } else if step_idx >= r.steps.len() {
                // If we finished a boundary-clamped route and new tiles have streamed closer to `goal`, re-route along sidewalks.
                let cur = self.citizens[idx].pos;
                let d_goal = geom::hypot(goal[0] - cur[0], goal[1] - cur[1]);
                let mut rerouted = false;
                if d_goal > 55.0 {
                    if let (Some(sf), Some(gf)) = (
                        nearest_footway(net, cur, 32.0),
                        nearest_footway(net, goal, 48.0).or_else(|| {
                            nearest_footway(net, goal, f64::INFINITY)
                                .filter(|fp| geom::hypot(goal[0] - fp.pos[0], goal[1] - fp.pos[1]) + 25.0 < d_goal)
                        }),
                    ) {
                        if let Some(nr) = find_footway_route(net, sf.footway, sf.arc, gf.footway, gf.arc, DEFAULT_MAX_EXPANSIONS) {
                            if !nr.steps.is_empty() {
                                footway = nr.steps[0].footway;
                                arc = nr.steps[0].enter_arc;
                                dir = nr.steps[0].dir;
                                step_idx = 0;
                                route = Some(nr);
                                rerouted = true;
                            }
                        }
                    }
                }
                if !rerouted {
                    arrived = self.advance_direct_walk(net, idx, goal, purpose, entrance, walk_speed, bdir, all_peds, dt);
                }
            }
        } else if !routed {
            arrived = self.advance_direct_walk(net, idx, goal, purpose, entrance, walk_speed, bdir, all_peds, dt);
        }

        if routed && route.is_none() {
            let cur = self.citizens[idx].pos;
            let remaining = geom::hypot(goal[0] - cur[0], goal[1] - cur[1]);
            if remaining <= 0.30 || remaining <= 6.0 && step_idx > 0 {
                arrived = self.advance_direct_walk(net, idx, goal, purpose, entrance, walk_speed, bdir, all_peds, dt);
            } else {
                route = self.replan_walk(net, idx, goal, time);
                step_idx = 0;
                self.citizens[idx].speed = 0.0;
                if let Some(step) = route.as_ref().and_then(|r| r.steps.first()) {
                    footway = step.footway;
                    arc = step.enter_arc;
                    dir = step.dir;
                } else {
                    footway = NONE;
                    arc = 0.0;
                    *self.walk_stuck_s.entry(cid).or_default() += dt;
                }
            }
        }

        // Both a missing route and a blocked final approach can keep a
        // visitor outside. Never abandon a crossing or a worker's shift.
        if !arrived && self.enable_cafe_life && route.is_none()
            && let Some(&elapsed) = self.walk_stuck_s.get(&cid)
            && elapsed > 10.0 && self.abandon_blocked_approach(net, idx, elapsed)
        {
            return;
        }
        if arrived {
            self.walk_stuck_s.remove(&cid);
            self.walk_retry_at.remove(&cid);
            self.finish_walk_leg(net, idx, purpose);
        } else {
            self.citizens[idx].leg = CitizenLeg::Walking {
                goal, purpose, route, step_idx, footway, arc, dir, kerb_wait, crossing_leg,
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_direct_walk(
        &mut self,
        net: &Network,
        idx: usize,
        goal: P2,
        purpose: WalkPurpose,
        entrance: Option<P2>,
        walk_speed: f64,
        bdir: BehaviorDirective,
        all_peds: &[PedObstacle],
        dt: f64,
    ) -> bool {
        let cid = self.citizens[idx].id;
        let cur = self.citizens[idx].pos;
        let dx = goal[0] - cur[0];
        let dz = goal[1] - cur[1];
        let d = dx.hypot(dz);
        let step = walk_speed * dt;
        let own_id = self.citizens[idx].walker_id;
        let dog_id = self.citizens[idx].dog.as_ref().map(|d| d.walker_id);
        let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);
        let goal_occupied = all_peds.iter().any(|p| {
            p.id != own_id
                && dog_id != Some(p.id)
                && geom::hypot(p.pos[0] - goal[0], p.pos[1] - goal[1]) < 0.85
        });
        // The sidewalk route has ended. A fitted entrance can lie beyond the
        // ordinary lateral band. Only allow the short, clear final approach
        // to that exact doorway, never a general exemption for walking indoors.
        let clear = entrance.is_none_or(|p| {
            !net.occluded_2d(cur, p) && net.walk_map.as_ref().is_none_or(|map| map.clear(cur, p))
        });
        let blocked_arrive_r = match purpose {
            WalkPurpose::ToCar { .. } => 0.88,
            WalkPurpose::ToPlace(_) | WalkPurpose::Stroll | WalkPurpose::DetourPoint(_) => 1.25,
        };
        if clear && !(self.enable_behavior && bdir.retreat_from.is_some())
            && (d <= step.max(0.30) || (d <= blocked_arrive_r && (goal_occupied || stuck_s >= 1.2)))
        {
            if !goal_occupied && (net.walk_map.is_none() || d <= step) {
                self.citizens[idx].pos = goal;
            }
            self.citizens[idx].speed = 0.0;
            self.walk_stuck_s.remove(&cid);
            return true;
        }
        let own_r = if self.citizens[idx].profile.age_group == AgeGroup::Child { 0.30 } else { 0.36 };
        let mut aim = net.walk_map.as_ref().map_or(goal, |map| map.steer(cur, goal));
        if self.enable_behavior {
            let near_fw = nearest_footway(net, cur, 6.0);
            if let Some(tp) = bdir.retreat_from {
                // Strictly move AWAY from active threat along walkable corridor or open radial direction!
                let away_x = cur[0] - tp[0];
                let away_z = cur[1] - tp[1];
                let ad = away_x.hypot(away_z);
                let (ux, uz) = if ad > 1e-4 {
                    (away_x / ad, away_z / ad)
                } else {
                    let (fs, fc) = self.citizens[idx].yaw.sin_cos();
                    (-fs, -fc)
                };
                if let Some(fp) = near_fw {
                    let fw = &net.footways[fp.footway as usize];
                    let (_, _, tdx, tdz, _) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(fp.arc, fw.length));
                    let (wdir_x, wdir_z) = footway_wall_dir(fw);
                    let along = if ux * tdx + uz * tdz >= 0.0 { 1.0 } else { -1.0 };
                    let curb_away = ux * (-wdir_x) + uz * (-wdir_z);
                    let curb_nudge = if curb_away >= 0.0 { 0.55 } else { 0.0 };
                    aim = [
                        cur[0] + tdx * along * 4.0 - wdir_x * curb_nudge,
                        cur[1] + tdz * along * 4.0 - wdir_z * curb_nudge,
                    ];
                } else {
                    aim = [cur[0] + ux * 4.0, cur[1] + uz * 4.0];
                }
            } else if bdir.lateral_shift_m.abs() > 1e-4 && d > 1.2 {
                let (fs, fc) = self.citizens[idx].yaw.sin_cos();
                let mut shift_mag = bdir.lateral_shift_m.clamp(-1.45, 1.45);
                if bdir.reaction == NpcReactionKind::WarySidestep {
                    if let Some(tp) = bdir.threat_pos {
                        if geom::hypot(tp[0] - cur[0], tp[1] - cur[1]) < 4.2 {
                            shift_mag = shift_mag.signum() * shift_mag.abs().max(1.38);
                        }
                    }
                }
                let mut sx = -fc * shift_mag;
                let mut sz = fs * shift_mag;
                if let Some(fp) = near_fw {
                    let fw = &net.footways[fp.footway as usize];
                    let (wdir_x, wdir_z) = footway_wall_dir(fw);
                    if sx * wdir_x + sz * wdir_z > 0.25 {
                        sx = -wdir_x * shift_mag.abs().min(1.35);
                        sz = -wdir_z * shift_mag.abs().min(1.35);
                    }
                }
                aim[0] += sx;
                aim[1] += sz;
            }
        }
        let len = (aim[0]-cur[0]).hypot(aim[1]-cur[1]).max(1e-6);
        let desired = [(aim[0]-cur[0]) / len * walk_speed, (aim[1]-cur[1]) / len * walk_speed];
        let (_, mut next_pos) =
            steer_local_avoidance_squeeze(cur, desired, walk_speed, own_id, dog_id, own_r, all_peds, stuck_s, dt);
        if self.enable_behavior {
            let approach = entrance.filter(|_| clear && bdir.retreat_from.is_none());
            next_pos = clamp_sidewalk_and_walls(net, cur, next_pos, None, bdir.retreat_from, approach);
        }
        if let Some(map) = &net.walk_map {
            next_pos = map.constrain(cur, next_pos, step);
            if entrance.is_some() && bdir.retreat_from.is_none()
                && (map.blocked.as_ref().is_some_and(|blocked| blocked(next_pos))
                    || map.pavement.as_ref().is_some_and(|paved| !paved(next_pos)))
            {
                next_pos = cur;
            }
        }
        let new_d = geom::hypot(goal[0] - next_pos[0], goal[1] - next_pos[1]);
        let progress = d - new_d;
        let next_stuck = if progress < 0.15 * walk_speed * dt {
            // The usual steering cap is shorter than a visitor's patience.
            // Keep the actual delay at a fitted door for the trip decision.
            if entrance.is_some() { stuck_s + dt } else { (stuck_s + dt).min(10.0) }
        } else {
            (stuck_s - 2.0 * dt).max(0.0)
        };
        self.walk_stuck_s.insert(cid, next_stuck);
        let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
        let prev_spd = self.citizens[idx].speed;
        let max_dv = if actual_spd > prev_spd { 3.5 * dt } else { 6.0 * dt };
        let smooth_spd = prev_spd + js_clamp(actual_spd - prev_spd, -max_dv, max_dv);
        self.citizens[idx].pos = next_pos;
        if actual_spd > 0.08 {
            let move_yaw = (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1]);
            let dyaw = normalize_angle(move_yaw - self.citizens[idx].yaw);
            self.citizens[idx].yaw = normalize_angle(
                self.citizens[idx].yaw + js_clamp(dyaw, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
            );
        }
        self.citizens[idx].speed = smooth_spd;
        self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(smooth_spd) * dt;
        false
    }

    fn finish_walk_leg(&mut self, net: &Network, idx: usize, purpose: WalkPurpose) {
        let cid = self.citizens[idx].id;
        if self.enable_stories && self.citizens[idx].profile.is_unhoused {
            // Unhoused street residents remain outdoors near plazas/storefronts/awnings
            // instead of disappearing into a private residential `InsidePortal`.
            let stay_pos = self.citizens[idx].pos;
            self.citizens[idx].speed = 0.0;
            self.citizens[idx].leg = CitizenLeg::Walking {
                goal: stay_pos,
                purpose: WalkPurpose::Stroll,
                route: None,
                step_idx: 0,
                footway: NONE,
                arc: 0.0,
                dir: 1,
                kerb_wait: None,
                crossing_leg: None,
            };
            return;
        }
        match purpose {
            WalkPurpose::ToCar { stall_id, dest_place } => {
                self.citizens[idx].leg = CitizenLeg::UnlockCar { stall_id, dest_place, timer_s: 0.0 };
            }
            WalkPurpose::ToPlace(place_id) => {
                // The interior may have streamed in after the route was planned.
                // Finish the approach to the real threshold before entering it.
                if let Some(goal) = self.fitted_entrance(place_id) {
                    let pos = self.citizens[idx].pos;
                    if geom::hypot(goal[0] - pos[0], goal[1] - pos[1]) > 1.25 {
                        self.start_walk_leg(net, idx, goal, purpose);
                        return;
                    }
                }
                self.stats.trips_completed += 1;
                let place = self.places.get(place_id).cloned();
                let place_kind = place.as_ref().map_or(PlaceKind::Home, |p| p.kind);

                // Check if this building has a Tier-1 walkable interior in `VenueRegistry`!
                let venue_id = place
                    .as_ref()
                    .and_then(|p| self.venues.by_building(&p.building_id))
                    .filter(|&vid| !self.enable_cafe_life
                        || self.venues.get(vid).is_some_and(|v| v.counter.is_none())
                        || self.fitted_cafe(place_id).is_some())
                    .or_else(|| {
                        if net.walk_map.is_none() && place_kind == PlaceKind::Supermarket && self.enable_supermarket {
                            self.venues.find_by_kind(VenueKind::Supermarket)
                        } else {
                            None
                        }
                    });

                if let Some(vid) = venue_id {
                    let (_enter_pos, nav_path, vkind) = {
                        let v = self.venues.get(vid).unwrap();
                        let start = [self.citizens[idx].pos[0], v.floor_y, self.citizens[idx].pos[1]];
                        let path = v.find_path(start, v.entrance_inside);
                        (v.entrance_inside, path, v.kind)
                    };
                    let stage = match vkind {
                        VenueKind::Supermarket => VenueStage::EnterVestibule,
                        VenueKind::House => VenueStage::HomeRest,
                        VenueKind::Cafe if self.venues.get(vid).is_some_and(|v| v.counter.is_some()) => VenueStage::CafeEnter,
                        VenueKind::Cafe | VenueKind::Office => VenueStage::LeisureSeat,
                    };
                    if stage == VenueStage::CafeEnter && self.enable_cafe_life {
                        self.arrive_at_cafe(idx, vid);
                    }
                    let shelves = 2 + (Key::new().int(self.seed as u64).str("-sh-").int(cid as u64).draw() * 2.0) as u8;
                    if self.enable_cafe_life && stage != VenueStage::CafeEnter {
                        self.finish_bag_trip(cid);
                    }
                    self.citizens[idx].held_prop = HeldPropKind::None;
                    self.citizens[idx].leg = CitizenLeg::InVenue {
                        venue_id: vid,
                        place_id,
                        stage,
                        nav_path,
                        nav_idx: 0,
                        slot_id: None,
                        dwell_s: 0.0,
                        shelves_left: shelves,
                        checkout_lane: None,
                    };
                } else {
                    // Tier-2 portal building: pause at front door (unlock/open) before entering!
                    let door_normal = place.as_ref().map_or([0.0, 1.0], |p| p.door.normal);
                    self.citizens[idx].speed = 0.0;
                    self.citizens[idx].leg = CitizenLeg::EnterBuilding {
                        place_id,
                        place_kind,
                        door_normal,
                        timer_s: 0.0,
                    };
                }
            }
            WalkPurpose::Stroll => {
                let home = self.citizens[idx].home_place;
                let door_normal = self.places.get(home).map_or([0.0, 1.0], |p| p.door.normal);
                self.citizens[idx].leg = CitizenLeg::EnterBuilding {
                    place_id: home,
                    place_kind: PlaceKind::Home,
                    door_normal,
                    timer_s: 0.0,
                };
            }
            WalkPurpose::DetourPoint(resume_place) => {
                let dest_pos = self
                    .places
                    .get(resume_place)
                    .map_or(self.citizens[idx].pos, |p| p.door.pos);
                self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(resume_place));
            }
        }
    }

    fn start_driving_from_stall(&mut self, net: &Network, idx: usize, stall_id: StallId, dest_place: PlaceId) {
        let cid = self.citizens[idx].id;
        let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
        let Some(car) = self.citizens[idx].owned_car.clone() else {
            self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
            return;
        };

        // Pick a free destination parking stall near `dest_place` and reserve it.
        let dest_stall = self.stalls.find_nearest_free(dest_pos, 180.0, car.len);
        let goal_pt = dest_stall
            .and_then(|sid| self.stalls.get(sid).map(|s| s.pos))
            .unwrap_or(dest_pos);

        // A parked car may have slept through several graph replacements.
        // Its stall owns the current street projection, not the archived car.
        let start_lane = self.stalls.street_at(net, stall_id)
            .filter(|s| s.lane != NONE)
            .map(|s| (s.lane, s.lane_arc))
            .or_else(|| nearest_lane(net, car.pos, 32.0, car.len, car.wid).map(|lp| (lp.lane, lp.arc)));
        let end_lane = dest_stall
            .and_then(|sid| {
                let s = self.stalls.street_at(net, sid)?;
                (s.lane != NONE).then_some((s.lane, s.lane_arc))
            })
            .or_else(|| nearest_lane(net, goal_pt, 40.0, car.len, car.wid).map(|lp| (lp.lane, lp.arc)));

        let route = match (start_lane, end_lane) {
            (Some((sl, sa)), Some((el, ea))) => {
                find_lane_route(net, sl, sa, el, ea, car.len, car.wid, DEFAULT_MAX_EXPANSIONS)
            }
            _ => None,
        };

        if let Some(route) = route {
            // Release origin stall and reserve destination stall (never two cars in one stall!).
            self.stalls.release(stall_id, cid);
            let reserved_dest = dest_stall.filter(|&sid| self.stalls.reserve(sid, cid, car.vehicle_id));
            let first_lane = route.steps[0].lane;
            let lane = &net.lanes[first_lane as usize];
            let (tx, tz, tyaw) = lane.vehicle_pose(route.start_arc, car.len);
            let start_pos = car.pos;
            let start_heading = car.heading;
            let cit = &mut self.citizens[idx];
            if let Some(c) = &mut cit.owned_car {
                c.current_stall = None;
                c.parked = false;
                c.driver_door_open = 0.0;
                c.lane = first_lane;
                c.arc = route.start_arc;
                c.stop_hold_s = 0.0;
                c.stop_released = false;
                c.turn_side = 1;
                cit.pos = c.pos;
                cit.yaw = c.heading;
            }
            self.stats.drive_legs_started += 1;
            // Smoothly pull out from curb stall into active lane instead of snapping onto centerline!
            self.citizens[idx].leg = CitizenLeg::PullOutCar {
                dest_place,
                dest_stall: reserved_dest,
                route,
                start_pos,
                start_heading,
                target_pos: [tx, tz],
                target_heading: tyaw,
                timer_s: 0.0,
                duration_s: 1.8,
                yield_s: 0.0,
            };
        } else {
            // No drivable path to destination in current loaded tiles -> exit smoothly & walk.
            if let Some(c) = &mut self.citizens[idx].owned_car {
                c.driver_door_open = 0.0;
                c.parked = true;
            }
            self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_driving(
        &mut self,
        net: &Network,
        fleet: &Fleet,
        other_cars: &[(u32, LaneId, f64, P2, f64, f64, f64)],
        all_peds: &[PedObstacle],
        player_vehicle: Option<TrafficObstacle>,
        idx: usize,
        time: f64,
        dt: f64,
        dest_place: PlaceId,
        dest_stall: Option<StallId>,
        route: LaneRoute,
        mut step_idx: usize,
    ) {
        let anger = self.social.emotion(self.citizens[idx].id).anger as f64;
        if self.citizens[idx].owned_car.is_none() {
            let dest_pos = self.places.get(dest_place).map_or(self.citizens[idx].pos, |p| p.door.pos);
            self.start_walk_leg(net, idx, dest_pos, WalkPurpose::ToPlace(dest_place));
            return;
        }
        if route.is_empty() {
            // A missing route is not an arrival. Keep the reserved stall
            // and the vehicle while waiting for a matching road to return.
            let c = &mut self.citizens[idx];
            c.speed = 0.;
            if let Some(car) = &mut c.owned_car {
                car.speed = 0.;
                car.braking = true;
            }
            c.leg = CitizenLeg::Driving { dest_place, dest_stall, route, step_idx };
            return;
        }
        let Some(step) = route.steps.get(step_idx) else {
            self.finish_driving_leg(idx, dest_place, dest_stall);
            return;
        };
        let lane_id = step.lane;
        let Some(lane) = net.lanes.get(lane_id as usize).filter(|l| l.alive && l.pts.len() >= 2) else {
            self.finish_driving_leg(idx, dest_place, dest_stall);
            return;
        };
        let cid_drv = self.citizens[idx].id;
        let evade_boost = self
            .enable_stories
            .then(|| {
                let vid = self.citizens[idx].owned_car.as_ref()?.vehicle_id;
                self.carjack_evade_boosts.get(&vid).copied()
            })
            .flatten();
        let carjack_hold = self.enable_stories
            && evade_boost.is_none()
            && self
                .last_crime_directives
                .get(&cid_drv)
                .is_some_and(|d| d.crime_kind == CrimeKind::Carjacking && d.hold_position);

        let cit = &mut self.citizens[idx];
        let Some(car) = cit.owned_car.as_mut() else {
            self.finish_driving_leg(idx, dest_place, dest_stall);
            return;
        };
        car.lane = lane_id;

        let is_final = step_idx + 1 >= route.steps.len();
        let target_end_arc = if is_final { clamp_arc(route.goal_arc, lane.length) } else { lane.length.max(0.0) };
        let remaining = (target_end_arc - car.arc).max(0.0);

        // Speed envelope: posted/class limit modulated by calm/angry driving style or carjacking panic evade.
        let angry_boost = 1.0 + 0.14 * anger;
        let mut target_speed = (lane.max_speed * angry_boost).min(AUTONOMOUS_TRAFFIC_CEILING_MPS * 1.15);
        if carjack_hold {
            target_speed = 0.0;
        } else if let Some((evade_spd, rem_s, _)) = evade_boost {
            if rem_s > 0.0 {
                target_speed = target_speed.max(f64::from(evade_spd));
            }
        }

        // 1. CA MUTCD signal & stop-sign compliance (ZERO red-light entries!).
        let nose = car.len * 0.5;
        let mut hold_at_signal = false;
        let mut stop_at = LEGACY_STOP_LINE + nose;
        let mut sig_aspect = None;
        if !is_final {
            match lane.control {
                ControlKind::Signal { junction, axis, stop_offset_m, .. } => {
                    let aspect = net.junctions[junction as usize].aspect_at(axis as usize, time);
                    sig_aspect = Some(aspect);
                    stop_at = stop_offset_m + nose;
                    if matches!(aspect, RED | YELLOW) && remaining <= SIGNAL_LOOKAHEAD {
                        hold_at_signal = true;
                    }
                }
                ControlKind::Stop { enforced: true, hold_s, .. } if !car.stop_released => {
                    if remaining <= stop_at + 1.0 && car.speed <= STALL_SPEED_MS {
                        car.stop_hold_s += dt;
                        if car.stop_hold_s >= hold_s {
                            car.stop_released = true;
                        }
                    }
                    if !car.stop_released && remaining <= SIGNAL_LOOKAHEAD {
                        hold_at_signal = true;
                    }
                }
                ControlKind::MappedStop { stop_offset_m, .. } if !car.stop_released => {
                    stop_at = stop_offset_m + nose;
                    if remaining <= stop_at + 1.0 && car.speed <= STALL_SPEED_MS {
                        car.stop_hold_s += dt;
                        if car.stop_hold_s >= 1.0 {
                            car.stop_released = true;
                        }
                    }
                    if !car.stop_released && remaining <= SIGNAL_LOOKAHEAD {
                        hold_at_signal = true;
                    }
                }
                _ => {}
            }
        }
        let mut committed = false;
        if hold_at_signal {
            let dist = remaining - stop_at;
            if dist >= 0.0 {
                let s = (2.0 * APPROACH_COMFORT_DECEL * (dist - 0.3).max(0.0)).sqrt();
                target_speed = target_speed.min(if dist <= 0.35 { 0.0 } else { s });
            } else {
                committed = true;
            }
        }

        // Slow smoothly approaching destination stall (unless actively flooring away from a carjacking).
        if is_final && remaining < 20.0 && evade_boost.is_none() {
            target_speed = target_speed.min((2.0 * APPROACH_COMFORT_DECEL * remaining).sqrt().max(1.5));
        }

        // 2. Leader spacing against ambient `Fleet`, other resident cars, cross-traffic,
        //    pedestrians/player in front corridor, and the player's vehicle!
        //    Separate same-lane / player / pedestrian gaps (strictly honoured) from cross-lane
        //    corridor gaps so stalled cross-traffic resolves via `CROSS_STALL_S` creep relief
        //    just like ambient `Fleet` instead of gridlocking permanently.
        let mut same_lane_gap = f64::INFINITY;
        let mut cross_gap = f64::INFINITY;
        let mut cross_blocker_spd = f64::INFINITY;
        let mut cross_blocker_id = u32::MAX;
        let mut player_veh_gap = f64::INFINITY;
        let mut ped_gap = f64::INFINITY;
        let next_lane_id = if !is_final {
            route.steps.get(step_idx + 1).map(|s| s.lane)
        } else {
            None
        };
        let next_lane_ref = next_lane_id
            .and_then(|nl| net.lanes.get(nl as usize))
            .filter(|l| l.alive && l.pts.len() >= 2);
        let mut next_lane_entry_gap = f64::INFINITY;
        let rem_cur = (lane.length - car.arc).max(0.0);

        for (fi, fc) in fleet.cars.iter().enumerate() {
            if fleet.level[fi] != 0 {
                continue;
            }
            if fc.lane == lane_id {
                let g = fc.arc - car.arc - (car.len + fc.len) * 0.5;
                if g > -0.5 && g < same_lane_gap {
                    same_lane_gap = g;
                }
            } else {
                if rem_cur <= 4.0 && Some(fc.lane) == next_lane_id && fc.arc < car.len + MIN_BUMPER_GAP {
                    let g = rem_cur + fc.arc - (car.len + fc.len) * 0.5;
                    if g > -0.5 && g < cross_gap {
                        cross_gap = g;
                        cross_blocker_spd = fleet.spd[fi];
                        cross_blocker_id = fc.id;
                    }
                }
                if (fleet.x[fi] - car.pos[0]).hypot(fleet.z[fi] - car.pos[1]) < 22.0 {
                    if let Some(g) = cross_corridor_gap(
                        car.pos[0], car.pos[1], car.heading, car.len, car.wid,
                        fleet.x[fi], fleet.z[fi], fleet.yaw[fi], fc.len, fc.wid, 16.0,
                    ) {
                        if g < cross_gap {
                            cross_gap = g;
                            cross_blocker_spd = fleet.spd[fi];
                            cross_blocker_id = fc.id;
                        }
                    }
                }
            }
        }
        for &(oid, olane, oarc, opos, oyaw, olen, ospd) in other_cars {
            if oid == car.vehicle_id {
                continue;
            }
            if olane == lane_id {
                let g = oarc - car.arc - (car.len + olen) * 0.5;
                if g > -0.5 && g < same_lane_gap {
                    same_lane_gap = g;
                }
            } else {
                if rem_cur <= 4.0 && Some(olane) == next_lane_id && oarc < car.len + MIN_BUMPER_GAP {
                    let g = rem_cur + oarc - (car.len + olen) * 0.5;
                    if g > -0.5 && g < next_lane_entry_gap {
                        next_lane_entry_gap = g;
                    }
                }
                if (opos[0] - car.pos[0]).hypot(opos[1] - car.pos[1]) < 22.0 {
                    if let Some(g) = cross_corridor_gap(
                        car.pos[0], car.pos[1], car.heading, car.len, car.wid,
                        opos[0], opos[1], oyaw, olen, 1.9, 16.0,
                    ) {
                        if g < cross_gap {
                            cross_gap = g;
                            cross_blocker_spd = ospd;
                            cross_blocker_id = oid;
                        }
                    }
                }
            }
        }
        same_lane_gap = same_lane_gap.min(next_lane_entry_gap);
        // Yield to player's vehicle!
        if let Some(pv) = player_vehicle {
            if let Some(g) = cross_corridor_gap(
                car.pos[0], car.pos[1], car.heading, car.len, car.wid,
                pv.pos[0], pv.pos[1], pv.yaw, pv.length, pv.width, 20.0,
            ) {
                if g < player_veh_gap {
                    player_veh_gap = g;
                }
            }
        }
        // Brake cleanly for any pedestrian (crossing ambient walker, resident, dog, or player on foot)
        // along the actual forward lane polyline, ignoring ambient walkers standing on a routed
        // sidewalk (`AMBIENT_SIDEWALK_PED_BASE`) where OSM kerb geometry overlaps a tight corner lane.
        let mut ped_ahead_is_player = false;
        let look_ahead = 14.5_f64;
        for ped in all_peds {
            if evade_boost.is_some() && ped.is_player {
                continue;
            }
            if !ped.is_player
                && ped.id >= AMBIENT_SIDEWALK_PED_BASE
                && ped.id < 0xC000_0000
            {
                continue;
            }
            if (ped.pos[0] - car.pos[0]).hypot(ped.pos[1] - car.pos[1]) > look_ahead + 2.5 {
                continue;
            }
            let lat_lim = if ped.is_player {
                car.wid * 0.5 + ped.radius + 0.35
            } else {
                car.wid * 0.5 + PERSON_CAPSULE_R_M
            };
            let mut best_g = lane_corridor_ped_gap(
                &lane.pts, &lane.cum, car.arc, 0.0, look_ahead, car.len, lat_lim, ped.pos, ped.radius,
            );
            if rem_cur <= 4.0 {
                if let Some(nl) = next_lane_ref {
                    if let Some(ng) = lane_corridor_ped_gap(
                        &nl.pts, &nl.cum, 0.0, rem_cur, (look_ahead - rem_cur).min(6.0), car.len, lat_lim, ped.pos, ped.radius,
                    ) {
                        best_g = Some(best_g.map_or(ng, |g| g.min(ng)));
                    }
                }
            }
            if let Some(g) = best_g {
                if g < ped_gap {
                    ped_gap = g;
                    ped_ahead_is_player = ped.is_player;
                }
            }
        }

        let settle = FOLLOW_SETTLE_GAP * (1.0 - 0.25 * anger);
        let veh_hard_gap = same_lane_gap.min(player_veh_gap);
        let ped_blocking = ped_gap.is_finite() && ped_gap <= PERSON_STOP_MARGIN_M;
        let hard_clear = veh_hard_gap > settle && !ped_blocking;
        let veh_id = car.vehicle_id;
        let stalled_on_cross = !hold_at_signal
            && hard_clear
            && cross_gap.is_finite()
            && cross_gap <= settle
            && car.speed <= STALL_SPEED_MS;
        let prev_stall = self.drive_stall_s.get(&veh_id).copied().unwrap_or(0.0);
        let stall_s = if !cross_gap.is_finite() || cross_gap > settle + 0.5 {
            self.drive_stall_s.remove(&veh_id);
            0.0
        } else if stalled_on_cross || (prev_stall >= CROSS_STALL_S && !hold_at_signal && hard_clear) {
            let next = (prev_stall + dt).min(30.0);
            self.drive_stall_s.insert(veh_id, next);
            next
        } else {
            prev_stall
        };

        // Re-borrow `cit`/`car` after updating `self.drive_stall_s`.
        let cit = &mut self.citizens[idx];
        let Some(car) = cit.owned_car.as_mut() else {
            self.finish_driving_leg(idx, dest_place, dest_stall);
            return;
        };

        if veh_hard_gap.is_finite() {
            if veh_hard_gap <= settle {
                target_speed = 0.0;
                if anger > 0.55 && car.horn_timer_s <= 0.0 {
                    car.horn_timer_s = 6.0;
                    cit.car_audio_events |= AUDIO_EVENT_HORN_ANGRY;
                }
            } else {
                target_speed = target_speed.min((2.0 * FOLLOW_DECEL * (veh_hard_gap - settle)).sqrt());
            }
        }
        if ped_gap.is_finite() {
            let clear = ped_gap - PERSON_STOP_MARGIN_M;
            if clear <= 0.0 {
                target_speed = 0.0;
                if (anger > 0.55 || ped_ahead_is_player) && car.horn_timer_s <= 0.0 {
                    car.horn_timer_s = 6.0;
                    cit.car_audio_events |= AUDIO_EVENT_HORN_ANGRY;
                }
            } else {
                target_speed = target_speed.min((2.0 * PERSON_DECEL * clear).sqrt());
            }
        }
        let cross_creeping = stall_s >= CROSS_STALL_S;
        // Deterministic tie-break (`veh_id < cross_blocker_id`) lets one vehicle claim right-of-way
        // cleanly during a symmetric 4-way standstill instead of all cars oscillating together.
        let cross_priority = veh_id < cross_blocker_id;
        let cross_hard_release = (stall_s >= CROSS_STALL_S + 1.5 && cross_priority && cross_blocker_spd <= 1.2)
            || (stall_s >= CROSS_STALL_S + 3.5 && cross_blocker_spd <= 0.5);
        if cross_gap.is_finite() && !cross_hard_release {
            let cross_floor = if cross_creeping { CROSS_CREEP_GAP } else { settle };
            if cross_gap <= cross_floor {
                target_speed = 0.0;
                if anger > 0.55 && car.horn_timer_s <= 0.0 {
                    car.horn_timer_s = 6.0;
                    cit.car_audio_events |= AUDIO_EVENT_HORN_ANGRY;
                }
            } else {
                target_speed = target_speed.min((2.0 * FOLLOW_DECEL * (cross_gap - cross_floor)).sqrt());
            }
            if cross_creeping {
                target_speed = target_speed.min(CROSS_CREEP_SPEED);
            }
        } else if cross_hard_release {
            target_speed = target_speed.min(CROSS_CREEP_SPEED * 1.15);
        }
        car.horn_timer_s = (car.horn_timer_s - dt).max(0.0);

        // Turn signal on approach to next link.
        car.turn_side = if !is_final && remaining < TURN_SIGNAL_DIST && step.next_link != NO_LINK {
            lane.links
                .get(step.next_link as usize)
                .and_then(|l| l.plan.as_ref())
                .map_or(0, |p| p.turn_side)
        } else {
            0
        };

        // 3. Rate-limit acceleration & advance.
        let prev_speed = car.speed;
        let accel_cap = if evade_boost.is_some() { 6.8 } else { ACCEL };
        let rate = if target_speed < car.speed { DECEL } else { accel_cap };
        car.speed += js_clamp(target_speed - car.speed, -rate * dt, rate * dt);
        if target_speed <= 0.02 && car.speed < 0.05 {
            car.speed = 0.0;
        }
        car.braking = car.speed < prev_speed || target_speed <= 0.02;

        let mut adv = car.speed * dt;
        if hold_at_signal && !committed && remaining - adv < stop_at {
            adv = (remaining - stop_at).max(0.0);
            car.speed = if dt > 0.0 { adv / dt } else { 0.0 };
            car.braking = true;
        }
        if veh_hard_gap.is_finite() {
            adv = adv.min((veh_hard_gap - MIN_BUMPER_GAP).max(0.0));
        }
        if ped_gap.is_finite() {
            adv = adv.min((ped_gap - PERSON_EMERGENCY_M).max(0.0));
        }
        if cross_gap.is_finite() && !cross_hard_release {
            let gap_floor = if cross_creeping { CROSS_CREEP_GAP } else { MIN_BUMPER_GAP };
            adv = adv.min((cross_gap - gap_floor).max(0.0));
        }

        car.arc += adv;
        car.travelled += adv;

        let mut finished = false;
        if car.arc >= target_end_arc - 0.15 {
            if is_final {
                finished = true;
            } else {
                // Verify we are NEVER entering a red signal illegally.
                if sig_aspect == Some(RED) && !committed {
                    car.arc = (lane.length - stop_at).max(0.0);
                    car.speed = 0.0;
                    car.braking = true;
                } else {
                    step_idx += 1;
                    if let Some(next_step) = route.steps.get(step_idx) {
                        car.lane = next_step.lane;
                        car.arc = 0.0;
                        car.stop_hold_s = 0.0;
                        car.stop_released = false;
                    } else {
                        finished = true;
                    }
                }
            }
        }

        // Write updated pose along active lane.
        if let Some(cur_lane) = net.lanes.get(car.lane as usize).filter(|l| l.pts.len() >= 2) {
            let (x, z, yaw) = cur_lane.vehicle_pose(clamp_arc(car.arc, cur_lane.length), car.len);
            car.pos = [x, z];
            car.heading = yaw;
            let cur_spd = car.speed;
            cit.pos = [x, z];
            cit.yaw = yaw;
            cit.speed = cur_spd;
        }

        if finished {
            self.finish_driving_leg(idx, dest_place, dest_stall);
        } else {
            self.citizens[idx].leg = CitizenLeg::Driving { dest_place, dest_stall, route, step_idx };
        }
    }

    fn finish_driving_leg(&mut self, idx: usize, dest_place: PlaceId, dest_stall: Option<StallId>) {
        let cid = self.citizens[idx].id;
        let (start_pos, start_heading, car_len, vehicle_id) = match &self.citizens[idx].owned_car {
            Some(c) => (c.pos, c.heading, c.len, c.vehicle_id),
            None => return,
        };
        self.drive_stall_s.remove(&vehicle_id);
        // Ensure we have a valid stall to pull into (use reserved dest_stall or find nearest free).
        let stall = dest_stall
            .filter(|&sid| self.stalls.get(sid).is_some())
            .or_else(|| {
                let sid = self.stalls.find_nearest_free(start_pos, 180.0, car_len)?;
                self.stalls.reserve(sid, cid, vehicle_id).then_some(sid)
            });

        if let Some(stall_id) = stall {
            self.citizens[idx].leg = CitizenLeg::ParkingCar {
                dest_place,
                stall_id,
                start_pos,
                start_heading,
                timer_s: 0.0,
                duration_s: 2.2,
            };
        } else {
            // Fallback: stop neatly at destination and exit without claiming an overlapping stall.
            if let Some(c) = &mut self.citizens[idx].owned_car {
                c.parked = true;
                c.speed = 0.0;
            }
            self.stats.drive_legs_completed += 1;
            let dest_pos = self.places.get(dest_place).map_or(start_pos, |p| p.door.pos);
            self.citizens[idx].leg = CitizenLeg::Walking {
                goal: dest_pos,
                purpose: WalkPurpose::ToPlace(dest_place),
                route: None,
                step_idx: 0,
                footway: NONE,
                arc: 0.0,
                dir: 1,
                kerb_wait: None,
                crossing_leg: None,
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_in_venue(
        &mut self,
        net: &Network,
        all_peds: &[PedObstacle],
        idx: usize,
        dt: f64,
        venue_id: VenueId,
        place_id: PlaceId,
        mut stage: VenueStage,
        mut nav_path: Vec<[f64; 3]>,
        mut nav_idx: usize,
        mut slot_id: Option<SlotId>,
        mut dwell_s: f64,
        mut shelves_left: u8,
        mut checkout_lane: Option<u16>,
    ) {
        let cid = self.citizens[idx].id;
        let walk_speed = self.citizens[idx].cruise_speed * 0.85;
        let carrying = self.enable_cafe_life && self.citizens[idx].held_prop == HeldPropKind::CoffeeCup;
        let floor_y = self.venues.get(venue_id).map_or(0.0, |v| v.floor_y);
        // Keep the till until the body has actually left. Releasing it in
        // the payment tick lets the next shopper walk into the outgoing
        // customer and traps both between the line and the counter.
        if matches!(stage, VenueStage::CafeWait | VenueStage::CafePickup)
            && checkout_lane.is_some()
            && let Some(v) = self.venues.get_mut(venue_id)
            && let Some((_, register, true)) = v.checkout_slot_for(cid)
            && slot_id != Some(register)
        {
            let here = self.citizens[idx].pos;
            let mark = v.slots[register as usize].pos;
            if geom::hypot(here[0] - mark[0], here[1] - mark[2]) >= 0.75 {
                v.leave_checkout(cid);
                checkout_lane = None;
            }
        }
        // The call for a finished order can arrive en route. Change the
        // destination through the normal reservation path, without requiring
        // a visit to an obsolete waiting mark first.
        if self.enable_cafe_life && stage == VenueStage::CafeWait && nav_idx < nav_path.len()
            && self.venues.get(venue_id).is_some_and(|v| {
                v.counter.as_ref().is_some_and(|c| c.is_ready(cid))
                    && v.slots.iter().any(|s| s.kind == SmartSlotKind::CafePickup
                        && s.group == 0 && s.is_free())
            })
        {
            self.step_cafe(idx, dt, venue_id, &mut stage, &mut nav_path, &mut nav_idx,
                &mut slot_id, &mut dwell_s, &mut checkout_lane);
            self.walk_stuck_s.remove(&cid);
        }
        let cafe = self.venues.get(venue_id).filter(|v| v.cafe.is_some());
        self.citizens[idx].y = floor_y;

        // (`--npc-stories`) Store robbery choreography inside walkable venues (cashiers & shoppers).
        if self.enable_stories {
            if let Some(cd) = self.last_crime_directives.get(&cid).copied() {
                if cd.held_prop != HeldPropKind::None {
                    self.citizens[idx].held_prop = cd.held_prop;
                }
                let cur = self.citizens[idx].pos;
                let face_yaw = (cd.face_pos[0] - cur[0]).atan2(cd.face_pos[1] - cur[1]);
                if cd.hold_position || cd.target_pos.is_none() || cd.speed_scale <= 0.05 {
                    self.citizens[idx].speed = 0.0;
                    if face_yaw.is_finite() {
                        let diff = normalize_angle(face_yaw - self.citizens[idx].yaw);
                        self.citizens[idx].yaw = normalize_angle(
                            self.citizens[idx].yaw
                                + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                        );
                    }
                } else if let Some(tpos) = cd.target_pos {
                    let dx = tpos[0] - cur[0];
                    let dz = tpos[1] - cur[1];
                    let d = dx.hypot(dz);
                    if d > 0.30 {
                        let spd = (self.citizens[idx].cruise_speed * f64::from(cd.speed_scale)).clamp(0.45, 4.2);
                        let own_id = self.citizens[idx].walker_id;
                        let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);
                        let desired = [dx / d * spd, dz / d * spd];
                        let (_, next_pos) = steer_local_avoidance_squeeze(
                            cur, desired, spd, own_id, None, 0.34, all_peds, stuck_s, dt,
                        );
                        let next_pos = if cafe.is_some_and(|v| !v.walk_clear(cur, next_pos)) {
                            cur
                        } else { next_pos };
                        let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                        self.citizens[idx].pos = next_pos;
                        self.citizens[idx].speed = actual_spd;
                        if actual_spd > 0.08 {
                            let move_yaw = (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1]);
                            let diff = normalize_angle(move_yaw - self.citizens[idx].yaw);
                            self.citizens[idx].yaw = normalize_angle(
                                self.citizens[idx].yaw
                                    + js_clamp(diff, -PEDESTRIAN_TURN_RATE * dt, PEDESTRIAN_TURN_RATE * dt),
                            );
                        }
                        self.citizens[idx].gait +=
                            std::f64::consts::PI * crate::pedestrians::cadence_for_speed(actual_spd) * dt;
                    } else {
                        self.citizens[idx].speed = 0.0;
                    }
                }
                self.citizens[idx].leg = CitizenLeg::InVenue {
                    venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                };
                return;
            }
        }

        // If waiting in checkout queue, ensure nav target tracks our current FIFO slot as the line moves forward!
        if stage == VenueStage::CheckoutQueue {
            if let Some(v) = self.venues.get(venue_id) {
                if let Some((lane, cur_slot, at_register)) = v.checkout_slot_for(cid) {
                    checkout_lane = Some(lane);
                    if slot_id != Some(cur_slot) {
                        slot_id = Some(cur_slot);
                        let target = v.slots[cur_slot as usize].pos;
                        let cur = self.citizens[idx].pos;
                        nav_path = if v.cafe.is_some() && !v.walk_clear(cur, [target[0], target[2]]) {
                            v.find_path([cur[0], floor_y, cur[1]], target)
                        } else { vec![target] };
                        nav_idx = 0;
                    }
                    if at_register {
                        stage = VenueStage::CheckoutRegister;
                    }
                }
            }
        }

        // 1. Follow interior navmesh waypoints with anti-overlap steering (respecting carts & shoppers).
        // A path from the nearest graph node can double back through a
        // queue. String-pull only through open floor, preserving door and
        // bench transfers and giving stationary people their full space.
        if nav_idx + 1 < nav_path.len()
            && let Some(v) = cafe
            && v.bench_heading(
                self.citizens[idx].pos,
                [nav_path[nav_idx][0], nav_path[nav_idx][2]],
            ).is_none()
            && matches!(stage, VenueStage::CafeWait | VenueStage::CafePickup
                | VenueStage::CheckoutQueue | VenueStage::CheckoutRegister | VenueStage::ExitVenue
                | VenueStage::CafeSitDown)
        {
            let here = self.citizens[idx].pos;
            let own = self.citizens[idx].walker_id;
            let last = nav_path.len() - 1;
            let transfer = stage == VenueStage::CafeSitDown && v.bench_heading(
                [nav_path[last-1][0], nav_path[last-1][2]], [nav_path[last][0], nav_path[last][2]],
            ).is_some();
            let through = if stage == VenueStage::ExitVenue || transfer {
                nav_path.len().saturating_sub(1)
            } else {
                nav_path.len()
            };
            for later in ((nav_idx + 1)..through).rev() {
                let p = nav_path[later];
                let goal = [p[0], p[2]];
                let (x, z) = (goal[0] - here[0], goal[1] - here[1]);
                let len_sq = x * x + z * z;
                if len_sq < 1e-6 || !v.walk_clear(here, goal)
                    || v.bench_heading(here, goal).is_some()
                {
                    continue;
                }
                let open = all_peds.iter().all(|other| {
                    if other.id == own {
                        return true;
                    }
                    let gap = 0.34 + other.radius + if other.is_player { 0.16 } else { 0.0 };
                    let (dx, dz) = (other.pos[0] - here[0], other.pos[1] - here[1]);
                    let t = ((dx * x + dz * z) / len_sq).clamp(0.0, 1.0);
                    (dx - t * x).powi(2) + (dz - t * z).powi(2) >= gap * gap
                });
                if open {
                    nav_idx = later;
                    self.walk_stuck_s.remove(&cid);
                    break;
                }
            }
            if self.enable_cafe_life
                && matches!(stage, VenueStage::ExitVenue | VenueStage::CafeSitDown
                    | VenueStage::CafePickup | VenueStage::CafeWait)
                && nav_idx + 1 < through && !self.walk_stuck_s.contains_key(&cid)
                && let Some((at,corner)) = aisle_bypass(v, here, own, all_peds, &nav_path[..through], nav_idx)
            {
                nav_path[at] = corner;
                nav_idx = at;
            }
        }
        if let Some(&wp) = nav_path.get(nav_idx) {
            if self.enable_cafe_life && matches!(stage, VenueStage::CafeEnter | VenueStage::ExitVenue)
                && let Some(v) = self.venues.get(venue_id)
                && let Some((mark,yaw)) = self.interactions.waiting_mark(
                    v, &self.citizens[idx], wp, stage == VenueStage::CafeEnter,
                    self.cafe_decision(cid).is_some_and(|d| d.venue == venue_id && d.staff),
                )
            {
                let c=&mut self.citizens[idx];
                let dx=mark[0]-c.pos[0];
                let dz=mark[1]-c.pos[1];
                let step=(walk_speed*dt).min(dx.hypot(dz));
                let f=step/dx.hypot(dz).max(1e-6);
                let next = [c.pos[0]+f*dx,c.pos[1]+f*dz];
                let clear = v.walk_clear(c.pos, next);
                if clear { c.pos = next; }
                let arc=PEDESTRIAN_TURN_RATE*dt;
                c.yaw=normalize_angle(c.yaw+normalize_angle(yaw-c.yaw).clamp(-arc,arc));
                c.speed=if clear { step/dt.max(1e-4) } else { 0. };
                if c.speed>0.08 {
                    c.gait+=std::f64::consts::PI*crate::pedestrians::cadence_for_speed(c.speed)*dt;
                }
                c.leg=CitizenLeg::InVenue {venue_id,place_id,stage,nav_path,nav_idx,slot_id,dwell_s,shelves_left,checkout_lane};
                return;
            }
            let cur = self.citizens[idx].pos;
            let dx = wp[0] - cur[0];
            let dz = wp[2] - cur[1];
            // The bench side-step is an oriented seat transfer. Keep facing
            // the table and follow only the prechecked segment, in either
            // direction. Ordinary avoidance cannot bend it into a fixture.
            if matches!(stage, VenueStage::CafeSitDown | VenueStage::CafeSeated | VenueStage::ExitVenue)
                && let Some(heading) = cafe.and_then(|v| v.bench_heading(cur, [wp[0], wp[2]]))
            {
                let c = &mut self.citizens[idx];
                let turn = normalize_angle(heading - c.yaw);
                let arc = PEDESTRIAN_TURN_RATE * dt;
                c.yaw = normalize_angle(c.yaw + turn.clamp(-arc, arc));
                c.speed = 0.0;
                if turn.abs() <= arc {
                    let distance = dx.hypot(dz);
                    let step = (crate::cafe_life::LAST_STEP_MPS * dt).min(distance);
                    let next = if step >= distance {
                        [wp[0], wp[2]]
                    } else {
                        [cur[0] + dx * step / distance, cur[1] + dz * step / distance]
                    };
                    if all_peds.iter().all(|p| {
                        if p.id == c.walker_id { return true; }
                        let before = geom::hypot(cur[0] - p.pos[0], cur[1] - p.pos[1]);
                        let after = geom::hypot(next[0] - p.pos[0], next[1] - p.pos[1]);
                        after >= (0.34 + p.radius).min(before)
                    }) {
                        c.pos = next;
                        c.speed = step / dt.max(1e-4);
                        c.gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
                        if step >= distance {
                            self.walk_stuck_s.remove(&cid);
                            nav_idx += 1;
                        }
                    }
                }
                c.leg = CitizenLeg::InVenue {
                    venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                };
                return;
            }
            let d = dx.hypot(dz);
            // A resident with an open drink plants, turns, then steps out.
            // Spending the full stride sideways makes the wrist sweep through
            // the counter just as the cup changes hands.
            let steady_stride = walk_speed.min(0.95);
            let mut walk_speed = if carrying { steady_stride } else { walk_speed };
            if carrying && d > walk_speed * dt {
                let c = &mut self.citizens[idx];
                let turn = normalize_angle(dx.atan2(dz) - c.yaw);
                let arc = PEDESTRIAN_TURN_RATE * dt;
                if turn.abs() > arc {
                    c.yaw = normalize_angle(c.yaw + turn.clamp(-arc, arc));
                    c.speed = 0.0;
                    c.leg = CitizenLeg::InVenue {
                        venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                    };
                    return;
                }
                // The hands travel a longer arc on the outside of a turn.
                let sweep = 2.0 * 0.35 * (turn.abs() * 0.5).sin();
                walk_speed = (walk_speed - sweep / dt.max(1e-4)).max(walk_speed * 0.25);
            }
            let step = walk_speed * dt;
            let own_id = self.citizens[idx].walker_id;
            let stuck_s = self.walk_stuck_s.get(&cid).copied().unwrap_or(0.0);
            let is_queue_slot = (matches!(stage, VenueStage::CheckoutQueue | VenueStage::CheckoutRegister)
                || matches!(stage, VenueStage::CafeWait | VenueStage::CafePickup))
                && nav_idx + 1 == nav_path.len();
            let wp_occupied = all_peds.iter().any(|p| {
                p.id != own_id && geom::hypot(p.pos[0] - wp[0], p.pos[1] - wp[2]) < 0.75
            });
            // a chair is walked up to, whoever sits on the next one
            let to_chair = stage == VenueStage::CafeSitDown && nav_idx + 1 == nav_path.len();
            let room = self.enable_cafe_life && matches!(stage, VenueStage::LeisureSeat | VenueStage::HomeRest | VenueStage::ExitVenue)
                && self.venues.get(venue_id).is_some_and(|v| v.counter.is_none() && v.kind != VenueKind::Supermarket);
            let working_mark = nav_idx + 1 == nav_path.len()
                && (room && slot_id.is_some()
                    || self.enable_cafe_life && stage == VenueStage::CafeWork
                    || cafe.is_some() && matches!(stage,
                        VenueStage::CafeWait | VenueStage::CafePickup | VenueStage::CheckoutRegister));
            let arrival = if working_mark { step.max(0.04) } else { step.max(0.22) };
            let snap = !wp_occupied && (d <= step || cafe.is_none() && !carrying && net.walk_map.is_none());
            let at = if snap { [wp[0], wp[2]] } else { cur };
            let arrived = d <= arrival || (!working_mark && !is_queue_slot && d <= 1.05
                && (wp_occupied && !to_chair || stuck_s >= 1.8));
            // Occupancy can relax distance, never line of sight. Test the
            // next leg from the actual position after this update.
            if arrived && cafe.is_none_or(|v| {
                v.walk_clear(cur, [wp[0], wp[2]]) && nav_path.get(nav_idx + 1)
                    .is_none_or(|next| v.walk_clear(at, [next[0], next[2]]))
            }) {
                self.citizens[idx].pos = at;
                self.citizens[idx].y = wp[1];
                self.walk_stuck_s.remove(&cid);
                nav_idx += 1;
                // Do not claim, sit down or leave at an intermediate waypoint.
                if nav_idx < nav_path.len() && (room || self.venues.get(venue_id).is_some_and(|v| v.counter.is_some())) {
                    self.citizens[idx].leg = CitizenLeg::InVenue {
                        venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                    };
                    return;
                }
            } else if d <= 1e-6 {
                // The next leg is blocked even at the waypoint. Wait rather
                // than normalizing an empty direction or claiming arrival.
                self.citizens[idx].speed = 0.;
                self.citizens[idx].leg = CitizenLeg::InVenue {
                    venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                };
                return;
            } else {
                let own_r = if self.citizens[idx].held_prop == HeldPropKind::ShoppingCart { 0.46 } else { 0.34 };
                let desired = [dx / d * walk_speed, dz / d * walk_speed];
                // Predict only as far as the stopping point. Extrapolating
                // past a work surface makes actors dodge people across it.
                let horizon = if room || cafe.is_some() {
                    (d / walk_speed.max(1e-4)).clamp(0., 2.4)
                } else { 2.4 };
                // The queue and paid waiting areas have narrow, reserved
                // approaches. Follow a clear line past neighbours instead of
                // retreating from their extra comfort margin.
                let reserved_approach = self.enable_cafe_life && cafe.is_some()
                    && matches!(stage, VenueStage::CafeWait | VenueStage::CheckoutQueue
                        | VenueStage::CheckoutRegister);
                let (_, mut next_pos) = steer_to_stop(
                    cur, desired, walk_speed, own_id, None, own_r, all_peds, stuck_s, dt,
                    horizon, reserved_approach,
                );
                if let Some(v) = cafe {
                    let goal = [wp[0], wp[2]];
                    next_pos = slide_by_fixture(
                        v, cur, goal, next_pos, d, step, own_id, own_r, all_peds, stuck_s,
                    );
                    // Walking back and forth across the collection lane can
                    // repeatedly reset the stall timer. Yield to its current
                    // claimant even on a moving queue or an intermediate exit.
                    let crossing = matches!(stage, VenueStage::CheckoutQueue | VenueStage::CheckoutRegister)
                        || stage == VenueStage::ExitVenue && nav_idx + 1 < nav_path.len();
                    if self.enable_cafe_life && (crossing || is_queue_slot && stuck_s >= 1.0)
                        && let Some(next) = service_step(
                            v, cur, goal, step, own_id, own_r, all_peds, stage, stuck_s,
                        )
                    {
                        next_pos = next;
                    }
                }
                let new_d = geom::hypot(wp[0] - next_pos[0], wp[2] - next_pos[1]);
                let progress = d - new_d;
                let next_stuck = if progress < 0.15 * walk_speed * dt {
                    (stuck_s + dt).min(10.0)
                } else {
                    (stuck_s - 2.0 * dt).max(0.0)
                };
                self.walk_stuck_s.insert(cid, next_stuck);
                // Keep interior lateral deflection bounded inside aisles so shelves aren't penetrated,
                // widening slightly when squeezing past another shopper.
                let dir_x = dx / d;
                let dir_z = dz / d;
                let lat = (next_pos[0] - cur[0]) * (-dir_z) + (next_pos[1] - cur[1]) * dir_x;
                let lat_gain = if next_stuck > 1.0 { 0.85 } else { 0.55 };
                let max_lat = lat_gain * dt.max(0.05) * 4.0;
                if lat.abs() > max_lat {
                    let excess = lat - lat.clamp(-max_lat, max_lat);
                    next_pos[0] -= (-dir_z) * excess;
                    next_pos[1] -= dir_x * excess;
                }
                if cafe.is_some_and(|v| !v.walk_clear(cur, next_pos)
                    || !v.walk_clear(next_pos, [wp[0], wp[2]]))
                {
                    next_pos = cur;
                }
                let actual_spd = geom::hypot(next_pos[0] - cur[0], next_pos[1] - cur[1]) / dt.max(1e-4);
                self.citizens[idx].pos = next_pos;
                self.citizens[idx].y = wp[1];
                if actual_spd > 0.08 {
                    // Sidestep around the queue without swinging an open drink
                    // toward each tiny change in the avoidance velocity.
                    let move_yaw = if carrying { dx.atan2(dz) } else {
                        (next_pos[0] - cur[0]).atan2(next_pos[1] - cur[1])
                    };
                    let dyaw = normalize_angle(move_yaw - self.citizens[idx].yaw);
                    let arc = if carrying {
                        ((steady_stride - actual_spd).max(0.) * dt / 0.35).min(PEDESTRIAN_TURN_RATE * dt)
                    } else { PEDESTRIAN_TURN_RATE * dt };
                    self.citizens[idx].yaw = normalize_angle(
                        self.citizens[idx].yaw + js_clamp(dyaw, -arc, arc),
                    );
                }
                self.citizens[idx].speed = actual_spd;
                self.citizens[idx].gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(actual_spd) * dt;
                if self.citizens[idx].held_prop == HeldPropKind::ShoppingCart && actual_spd > 0.1 {
                    self.citizens[idx].audio_events |= AUDIO_EVENT_CART_ROLL;
                }
                self.citizens[idx].leg = CitizenLeg::InVenue {
                    venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                };
                return;
            }
        }

        // A disconnected fixture must not be treated as an arrival.
        if nav_path.is_empty() && let Some(v) = cafe {
            let target = match stage {
                VenueStage::CafeEnter => Some(v.entrance_inside),
                VenueStage::ExitVenue => Some(v.entrance_outside),
                _ => slot_id.and_then(|s| v.slots.get(s as usize)).map(|s| s.pos),
            };
            if let Some(goal) = target {
                let cur = self.citizens[idx].pos;
                if (cur[0] - goal[0]).hypot(cur[1] - goal[2]) > 0.22
                    && !v.walk_clear(cur, [goal[0], goal[2]])
                {
                    self.citizens[idx].speed = 0.;
                    self.citizens[idx].leg = CitizenLeg::InVenue {
                        venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                    };
                    return;
                }
            }
        }

        // Arrived at target slot / waypoint!
        self.walk_stuck_s.remove(&cid);
        self.citizens[idx].speed = 0.0;
        if let Some(sid) = slot_id {
            if let Some(s) = self.venues.get(venue_id).and_then(|v| v.slots.get(sid as usize)) {
                if self.enable_cafe_life {
                    let c = &mut self.citizens[idx];
                    let turn = normalize_angle(s.heading - c.yaw);
                    let arc = PEDESTRIAN_TURN_RATE * dt;
                    if turn.abs() > arc {
                        c.yaw = normalize_angle(c.yaw + turn.clamp(-arc, arc));
                        c.leg = CitizenLeg::InVenue {
                            venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
                        };
                        return;
                    }
                }
                self.citizens[idx].yaw = s.heading;
            }
        }

        // 2. Stage-specific Smart-Object interactions & transitions.
        match stage {
            VenueStage::CashierDuty => {}
            VenueStage::HomeRest | VenueStage::LeisureSeat => {
                if self.enable_cafe_life {
                    if let Some(slot) = slot_id {
                        if self.venues.get(venue_id).and_then(|v| v.slots.get(slot as usize))
                            .is_some_and(|s| s.occupant == cid && s.kind == SmartSlotKind::CafeSeat)
                        {
                            stage = VenueStage::CafeSitDown;
                            dwell_s = crate::cafe_life::SIT_S;
                        } else {
                            dwell_s += dt;
                        }
                    } else if dwell_s > 0.0 {
                        dwell_s = (dwell_s - dt).max(0.0);
                    } else if let Some((slot, path)) = self.room_station(idx, venue_id, place_id) {
                        slot_id = Some(slot);
                        nav_path = path;
                        nav_idx = 0;
                    } else {
                        // A busy station can become available before the next schedule block.
                        dwell_s = crate::cafe_life::TURN_S;
                    }
                }
            }
            // A shared chair in a home or office belongs to the current schedule block.
            VenueStage::CafeSeated if self.venues.get(venue_id).is_some_and(|v| v.counter.is_none()) => {}
            VenueStage::CafeEnter | VenueStage::CafeWait | VenueStage::CafePickup | VenueStage::CafeWork
            | VenueStage::CafeSitDown | VenueStage::CafeSeated | VenueStage::CafeStandUp => {
                self.step_cafe(idx, dt, venue_id, &mut stage, &mut nav_path, &mut nav_idx, &mut slot_id, &mut dwell_s, &mut checkout_lane);
            }
            VenueStage::CheckoutRegister if self.venues.get(venue_id).is_some_and(|v| v.counter.is_some()) => {
                self.step_cafe(idx, dt, venue_id, &mut stage, &mut nav_path, &mut nav_idx, &mut slot_id, &mut dwell_s, &mut checkout_lane);
            }
            VenueStage::CheckoutQueue | VenueStage::CheckoutRegister => {
                // Handled by `Venue::step` -> emits `ShopperCheckoutComplete` transitioning to `ExitVenue`.
            }
            VenueStage::EnterVestibule => {
                // Supermarket shopper grabs a cart or basket first.
                let prefer = (cid as usize).wrapping_mul(7);
                if let Some(v) = self.venues.get_mut(venue_id) {
                    if let Some(cart_slot) = v.claim_free_slot(SmartSlotKind::CartDispenser, cid, prefer) {
                        let target = v.slots[cart_slot as usize].pos;
                        nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], target);
                        nav_idx = 0;
                        slot_id = Some(cart_slot);
                        dwell_s = 1.6;
                        stage = VenueStage::FetchCart;
                    } else if let Some(shelf_slot) = v.claim_free_slot(SmartSlotKind::ShelfBrowseSlot, cid, prefer) {
                        self.citizens[idx].held_prop = HeldPropKind::ShoppingBasket;
                        let target = v.slots[shelf_slot as usize].pos;
                        nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], target);
                        nav_idx = 0;
                        slot_id = Some(shelf_slot);
                        dwell_s = 4.5;
                        stage = VenueStage::BrowseShelf;
                    }
                }
            }
            VenueStage::FetchCart => {
                dwell_s -= dt;
                if dwell_s <= 0.0 {
                    self.citizens[idx].held_prop = HeldPropKind::ShoppingCart;
                    if let Some(v) = self.venues.get_mut(venue_id) {
                        if let Some(sid) = slot_id.take() {
                            v.release_slot(sid, cid);
                        }
                        let prefer = (cid as usize) + (shelves_left as usize) * 5;
                        if let Some(shelf_slot) = v.claim_free_slot(SmartSlotKind::ShelfBrowseSlot, cid, prefer) {
                            let target = v.slots[shelf_slot as usize].pos;
                            nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], target);
                            nav_idx = 0;
                            slot_id = Some(shelf_slot);
                            dwell_s = 4.5;
                            stage = VenueStage::BrowseShelf;
                        }
                    }
                }
            }
            VenueStage::BrowseShelf => {
                dwell_s -= dt;
                if dwell_s <= 0.0 {
                    if let Some(v) = self.venues.get_mut(venue_id) {
                        if let Some(sid) = slot_id.take() {
                            v.release_slot(sid, cid);
                        }
                        if shelves_left > 1 {
                            shelves_left -= 1;
                            let prefer = (cid as usize) * 3 + (shelves_left as usize) * 7;
                            if let Some(next_shelf) = v.claim_free_slot(SmartSlotKind::ShelfBrowseSlot, cid, prefer) {
                                let target = v.slots[next_shelf as usize].pos;
                                nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], target);
                                nav_idx = 0;
                                slot_id = Some(next_shelf);
                                dwell_s = 4.5;
                            }
                        } else {
                            // Done browsing -> join shortest FIFO checkout queue!
                            let items = 3 + ((cid % 4) as u8);
                            let patience = 20.0 + f64::from(self.citizens[idx].personality.patience) * 35.0;
                            if let Some((lane, q_slot)) = v.join_checkout_queue(cid, items, patience) {
                                let target = v.slots[q_slot as usize].pos;
                                nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], target);
                                nav_idx = 0;
                                slot_id = Some(q_slot);
                                checkout_lane = Some(lane);
                                stage = VenueStage::CheckoutQueue;
                            } else {
                                // All queues completely full -> exit with basket/bag.
                                self.citizens[idx].held_prop = HeldPropKind::GroceryBag;
                                nav_path = v.find_path([self.citizens[idx].pos[0], floor_y, self.citizens[idx].pos[1]], v.entrance_outside);
                                nav_idx = 0;
                                stage = VenueStage::ExitVenue;
                            }
                        }
                    }
                }
            }
            VenueStage::ExitVenue => {
                if self.enable_cafe_life && self.cafe_active(cid) {
                    self.finish_cafe_visit(cid);
                    // The resident has already reached the outside door. Start the next trip there.
                    self.citizens[idx].leg = CitizenLeg::InsidePortal { place_id, place_kind: PlaceKind::Cafe, macro_dest: None, macro_progress: 0.0 };
                }
                self.citizens[idx].y = f64::NAN;
                if let Some((place, kind, pos)) = self.after_exit.remove(&cid) {
                    self.begin_trip_to(net, idx, place, kind, pos);
                    return;
                }
                let home = self.citizens[idx].home_place;
                let home_pos = self.places.get(home).map_or(self.citizens[idx].pos, |p| p.door.pos);
                self.begin_trip_to(net, idx, home, PlaceKind::Home, home_pos);
                return;
            }
        }

        self.citizens[idx].leg = CitizenLeg::InVenue {
            venue_id, place_id, stage, nav_path, nav_idx, slot_id, dwell_s, shelves_left, checkout_lane,
        };
    }

    /// Append materialized resident vehicles, walkers (including children & active companion dogs),
    /// and rich side-channels into `out`.
    pub fn write_output(&self, out: &mut AgentBuffer, origin: [f64; 2]) {
        out.npc_dialogue.clear();
        out.npc_dialogue.extend(self.output_dialogue().cloned());
        for c in &self.citizens {
            if !c.materialized {
                continue;
            }

            if self.boarding.values().any(|id| *id == Some(c.id)) { continue; }
            if let Some(&key) = self.former_drivers.get(&c.id) {out.former_drivers.push((c.walker_id,key));}
            // Compute unified seated state FIRST so `VehicleRichState.seated_driver_citizen_id`
            // and standing walker emission are 100% mutually exclusive (zero duplicate twins!).
            let (car_access, car_access_progress, seated) = match c.leg {
                CitizenLeg::Walking { purpose: WalkPurpose::ToCar { .. }, .. } => {
                    (CarAccessPhase::ApproachCar, 0.0, false)
                }
                CitizenLeg::UnlockCar { timer_s, .. } => {
                    (CarAccessPhase::UnlockCar, (timer_s / 0.7).clamp(0.0, 1.0) as f32, false)
                }
                CitizenLeg::EnterCar { timer_s, duration_s, .. } => {
                    let frac = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32;
                    (CarAccessPhase::EnterCar, frac, frac >= ENTER_SEAT_FRAC)
                }
                CitizenLeg::PullOutCar { timer_s, duration_s, .. } => {
                    (CarAccessPhase::PullOutCar, (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32, true)
                }
                CitizenLeg::Driving { .. } => (CarAccessPhase::Driving, 1.0, true),
                CitizenLeg::ParkingCar { timer_s, duration_s, .. } => {
                    (CarAccessPhase::ParkCar, (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32, true)
                }
                CitizenLeg::ExitCar { timer_s, duration_s, .. } => {
                    let frac = (timer_s / duration_s.max(1e-3)).clamp(0.0, 1.0) as f32;
                    (CarAccessPhase::ExitCar, frac, frac < EXIT_SEAT_FRAC)
                }
                CitizenLeg::LockCar { timer_s, .. } => {
                    (CarAccessPhase::LockCar, (timer_s / 0.6).clamp(0.0, 1.0) as f32, false)
                }
                _ => (CarAccessPhase::None, 0.0, false),
            };

            // 1. Owned vehicle (parked in stall OR actively driving/pulling-out/parking).
            if let Some(car) = &c.owned_car {
                let mut flags = 0u16;
                if car.braking {
                    flags |= FLAG_BRAKING;
                }
                if car.speed <= 0.02 {
                    flags |= FLAG_STOPPED;
                }
                if car.turn_side > 0 {
                    flags |= FLAG_TURN_LEFT;
                } else if car.turn_side < 0 {
                    flags |= FLAG_TURN_RIGHT;
                }
                if car.horn_timer_s > 5.7 {
                    flags |= FLAG_HORN;
                }
                if car.parked {
                    // parked: no running lamps (the renderer's `FLAG_PARKED`), as the props' parked cars.
                    flags |= FLAG_PARKED;
                }
                out.vehicles.push(AgentInstance {
                    pos: [(car.pos[0] - origin[0]) as f32, 0.0, (car.pos[1] - origin[1]) as f32],
                    heading: car.heading as f32,
                    speed: car.speed as f32,
                    anim: (car.travelled % 10_000.0) as f32,
                    kind: car.kind as u16,
                    flags,
                    id: car.vehicle_id,
                });

                let seated_driver = if seated { c.id } else { ID_NONE };
                let em = self.social.emotion(c.id);
                out.vehicle_rich.push(VehicleRichState {
                    vehicle_id: car.vehicle_id,
                    owner_citizen_id: c.id,
                    seated_driver_citizen_id: seated_driver,
                    driver_avatar_override: c.avatar_override,
                    body_hint: car.body_hint,
                    driver_door_open: car.driver_door_open,
                    passenger_door_open: car.passenger_door_open,
                    lock_flash: car.lock_flash,
                    parked: car.parked,
                    stall_id: car.current_stall.unwrap_or(STALL_NONE),
                    driver_anger: em.anger,
                    audio_events: c.car_audio_events,
                });
            }

            // 2. Citizen body & rich state.
            if matches!(c.leg, CitizenLeg::InsidePortal { .. }) {
                continue;
            }

            if let CitizenLeg::Visit(v) = &c.leg {
                out.activities.push((c.walker_id, v.performance));
            }
            let activity_hint = self.activity_hint_for(c, seated);
            let walker_activity = match activity_hint {
                NpcActivityHint::ShopBrowseShelf => Activity::Browse,
                NpcActivityHint::ShopQueueWait | NpcActivityHint::Idle => Activity::Wait,
                NpcActivityHint::CarryBagWalk | NpcActivityHint::ShopPushCart => Activity::Carry,
                NpcActivityHint::RunPanic => Activity::Walk,
                _ => match c.last_social.state {
                    SocialState::ChatTalk
                    | SocialState::ChatListen
                    | SocialState::ArgueTalk
                    | SocialState::ArgueListen
                    | SocialState::ConfrontThief
                    | SocialState::Laugh => Activity::Talk,
                    SocialState::Glare | SocialState::Greeting => Activity::Stand,
                    SocialState::PanicFlee => Activity::Walk,
                    _ => if c.speed > 0.05 { Activity::Walk } else { Activity::Stand },
                },
            };

            let walker_id = if seated { ID_NONE } else { c.walker_id };
            if !seated {
                let mut wflags = 0u16;
                if c.speed <= 0.02 {
                    wflags |= FLAG_STOPPED;
                }
                if let CitizenLeg::Walking { kerb_wait: Some(_), .. } = c.leg {
                    wflags |= FLAG_KERB_WAIT;
                }
                if let CitizenLeg::Walking { crossing_leg: Some(_), .. } = c.leg {
                    wflags |= FLAG_CROSSING;
                }
                let y = if c.y.is_finite() { c.y as f32 } else { 0.0 };
                out.walkers.push(AgentInstance {
                    pos: [(c.pos[0] - origin[0]) as f32, y, (c.pos[1] - origin[1]) as f32],
                    heading: c.yaw as f32,
                    speed: c.speed as f32,
                    anim: (c.gait % std::f64::consts::TAU) as f32,
                    kind: KIND_WALKER_BASE + walker_activity as u16,
                    flags: wflags,
                    id: c.walker_id,
                });
            }

            let em = self.social.emotion(c.id);
            let mut look_at = if c.last_social.look_at_world.iter().all(|v| v.is_finite()) {
                [
                    (c.last_social.look_at_world[0] - origin[0]) as f32,
                    c.last_social.look_at_world[1] as f32,
                    (c.last_social.look_at_world[2] - origin[1]) as f32,
                ]
            } else {
                [f32::NAN; 3]
            };
            let mut look_at_weight = if look_at.iter().all(|v| v.is_finite()) {
                c.last_social.look_at_weight
            } else {
                0.0
            };
            let mut expression = c.last_social.expression;
            let mut valence = em.valence;
            let mut held_prop = c.held_prop;
            let mut final_activity_hint = activity_hint;
            let mut final_social_state = c.last_social.state;
            let cafe_active = self.cafe_active(c.id);
            let behavior = if self.enable_behavior || self.enable_stories || cafe_active {
                let mut cue = if self.enable_behavior {
                    self.behavior.cue_for(c.id, origin)
                } else {
                    let mut cue = NpcBehaviorCue::default();
                    if cafe_active {
                        cue.future_offsets_xz = self.behavior.cue_for(c.id, origin).future_offsets_xz;
                    }
                    cue
                };
                let ov = self.dialogue.cue_overlay_for(c.id, self.last_time);
                cue.is_speaking = ov.is_speaking;
                cue.speaking_emphasis = ov.speaking_emphasis;
                cue.listening_nod = ov.listening_nod;
                cue.conversation_partner_pos = ov.conversation_partner_pos;
                if cue.is_speaking {
                    expression.speaking = expression.speaking.max(0.45 + 0.55 * cue.speaking_emphasis);
                }
                if self.enable_behavior {
                    let bdir = self.behavior.directive_for(c.id);
                    if cue.alert_target.iter().all(|v| v.is_finite()) && cue.alert_weight > 0.15 {
                        if !look_at.iter().all(|v| v.is_finite()) || cue.alert_weight > look_at_weight {
                            look_at = cue.alert_target;
                            look_at_weight = look_at_weight.max(cue.alert_weight);
                        }
                    }
                    expression.smile = expression.smile.max(bdir.expression_delta.smile);
                    expression.anger = expression.anger.max(bdir.expression_delta.anger);
                    expression.sneer = expression.sneer.max(bdir.expression_delta.sneer);
                    expression.surprise = expression.surprise.max(bdir.expression_delta.surprise);
                    expression.sadness = expression.sadness.max(bdir.expression_delta.sadness);
                    expression.speaking = expression.speaking.max(bdir.expression_delta.speaking);
                    expression.flush = expression.flush.max(bdir.expression_delta.flush);
                    match cue.reaction {
                        NpcReactionKind::WarmGreet => valence = valence.max(0.46),
                        NpcReactionKind::BriefNod if expression.smile >= 0.45 => valence = valence.max(0.30),
                        _ => {}
                    }
                    if let Some(st) = bdir.social_state_override {
                        if matches!(
                            final_social_state,
                            SocialState::None
                                | SocialState::BystanderLook
                                | SocialState::PanicFlee
                                | SocialState::ConfrontThief
                        ) {
                            final_social_state = st;
                        }
                    }
                    if !seated {
                        if let Some(p) = bdir.held_prop_override && self.cafe_bag(c).is_none() {
                            held_prop = p;
                        }
                        if final_social_state == SocialState::PanicFlee {
                            final_activity_hint = NpcActivityHint::RunPanic;
                        } else if matches!(
                            cue.reaction,
                            NpcReactionKind::RainShelter | NpcReactionKind::CrossStreetAvoid
                        ) && final_activity_hint == NpcActivityHint::Walk
                            && c.speed > c.cruise_speed * 1.12
                        {
                            final_activity_hint = NpcActivityHint::WalkRushed;
                        }
                    }
                }
                if self.enable_stories {
                    cue.is_unhoused = c.profile.is_unhoused;
                    let eye_h = if c.profile.age_group == AgeGroup::Child { 1.24 } else { 1.56 };
                    if let Some(cd) = self.last_crime_directives.get(&c.id) {
                        cue.action_cue = crime_pose_to_action_cue(cd.pose_hint);
                        cue.action_phase = cd.pose_phase.clamp(0.0, 1.0);
                        cue.action_dir_xz = cd.impulse_dir_xz;
                        cue.fear_terror = cd.fear_intensity.clamp(0.0, 1.0);
                        cue.shove_pain = cd.shove_pain.clamp(0.0, 1.0);
                        cue.tension = cue.tension.max(cd.anger_intensity.max(cd.fear_intensity));
                        cue.startle = cue.startle.max(cd.shove_pain.max(cd.fear_intensity * 0.6));
                        if !seated && cd.held_prop != HeldPropKind::None {
                            held_prop = cd.held_prop;
                        }
                        if cd.face_pos[0].is_finite() && cd.face_pos[1].is_finite() {
                            let target = [
                                (cd.face_pos[0] - origin[0]) as f32,
                                eye_h,
                                (cd.face_pos[1] - origin[1]) as f32,
                            ];
                            look_at = target;
                            look_at_weight = look_at_weight.max(0.95);
                            cue.alert_target = target;
                            cue.alert_weight = cue.alert_weight.max(0.95);
                        }
                        final_social_state = cd.social_state;
                        expression.anger = expression.anger.max(cd.anger_intensity);
                        expression.surprise = expression.surprise.max(cd.fear_intensity);
                        expression.flush = expression.flush.max(cd.anger_intensity * 0.85);
                        if cd.anger_intensity >= 0.75 || cd.fear_intensity >= 0.75 {
                            expression.stare_lock = true;
                        }
                        if !seated {
                            if cd.social_state == SocialState::PanicFlee && c.speed > 0.35 {
                                final_activity_hint = NpcActivityHint::RunPanic;
                            } else if cd.social_state == SocialState::ConfrontThief && c.speed > 0.25 {
                                final_activity_hint = NpcActivityHint::WalkAngry;
                            }
                        }
                    } else if let Some(sd) = self.last_story_directives.get(&c.id) {
                        cue.action_cue = story_pose_to_action_cue(sd.pose_hint);
                        cue.action_phase = sd.action_phase.clamp(0.0, 1.0);
                        cue.smoke_phase = if sd.pose_hint == StoryPoseHint::SmokePuff {
                            sd.smoke_phase.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        cue.action_dir_xz = dir_xz_between(c.pos, sd.face_pos);
                        if !seated {
                            match sd.pose_hint {
                                StoryPoseHint::Dial911 | StoryPoseHint::FilmPhone => {
                                    held_prop = HeldPropKind::Phone;
                                }
                                StoryPoseHint::CartPush => {
                                    held_prop = HeldPropKind::ShoppingCart;
                                }
                                StoryPoseHint::CoffeeSip => {
                                    held_prop = HeldPropKind::CoffeeCup;
                                }
                                _ => {}
                            }
                        }
                        if sd.face_pos[0].is_finite() && sd.face_pos[1].is_finite() {
                            let target = [
                                (sd.face_pos[0] - origin[0]) as f32,
                                eye_h,
                                (sd.face_pos[1] - origin[1]) as f32,
                            ];
                            if !look_at.iter().all(|v| v.is_finite()) || look_at_weight < 0.75 {
                                look_at = target;
                                look_at_weight = look_at_weight.max(0.80);
                            }
                            if !cue.alert_target.iter().all(|v| v.is_finite()) || cue.alert_weight < 0.75 {
                                cue.alert_target = target;
                                cue.alert_weight = cue.alert_weight.max(0.80);
                            }
                        }
                        match sd.pose_hint {
                            StoryPoseHint::PanicCower => {
                                cue.fear_terror = cue.fear_terror.max(0.88);
                                expression.surprise = expression.surprise.max(0.85);
                                final_social_state = SocialState::PanicFlee;
                            }
                            StoryPoseHint::ShoveRecoil | StoryPoseHint::StumbleBack => {
                                cue.shove_pain = cue.shove_pain.max(0.75);
                                expression.anger = expression.anger.max(0.78);
                                final_social_state = SocialState::ArgueTalk;
                            }
                            StoryPoseHint::BrawlGuard
                            | StoryPoseHint::BrawlWindup
                            | StoryPoseHint::BrawlStrike
                            | StoryPoseHint::BrandishThreat => {
                                cue.tension = cue.tension.max(0.92);
                                expression.anger = expression.anger.max(0.92);
                                expression.flush = expression.flush.max(0.75);
                                expression.stare_lock = true;
                                final_social_state = SocialState::ConfrontThief;
                            }
                            StoryPoseHint::WallLean
                            | StoryPoseHint::SmokePuff
                            | StoryPoseHint::CoffeeSip
                            | StoryPoseHint::BuskerPlay
                            | StoryPoseHint::AudienceClap => {
                                if sd.story_kind == StoryKind::CornerHangout
                                    || sd.story_kind == StoryKind::StreetBuskerCluster
                                {
                                    expression.smile = expression.smile.max(0.45);
                                }
                            }
                            _ => {}
                        }
                        if sd.role == StoryRole::BystanderScatter {
                            cue.fear_terror = cue.fear_terror.max(0.82);
                            final_social_state = SocialState::PanicFlee;
                            if !seated && c.speed > 0.35 {
                                final_activity_hint = NpcActivityHint::RunPanic;
                            }
                        }
                    }
                }
                if !look_at.iter().all(|v| v.is_finite()) || look_at_weight <= 0.0 {
                    look_at = [f32::NAN; 3];
                    look_at_weight = 0.0;
                }
                let speak_open = if cue.is_speaking {
                    (0.30 + 0.60 * cue.speaking_emphasis).clamp(0.0, 1.0)
                } else {
                    expression.speaking * 0.75
                };
                cue.mouth_open_ao = speak_open
                    .max(cue.fear_terror * 0.75)
                    .max(cue.shove_pain * 0.65)
                    .clamp(0.0, 1.0);
                cue
            } else {
                NpcBehaviorCue::default()
            };
            let body_kind = if c.profile.age_group == AgeGroup::Child {
                NpcBodyKind::Child
            } else {
                NpcBodyKind::Adult
            };

            let visibility = if let CitizenLeg::EnterBuilding { timer_s, .. } = c.leg {
                if self.enable_behavior && self.behavior.is_rain_sheltering(c.id) && self.rain_intensity >= 0.15 {
                    1.0
                } else {
                    (1.0 - ((timer_s - 0.25) / 0.55).clamp(0.0, 1.0)) as f32
                }
            } else {
                1.0
            };

            let (hint_progress, cup) = if self.enable_cafe_life {
                let (progress, surface) = self.manner(c);
                let shelf = (held_prop != HeldPropKind::CoffeeCup && self.cafe_active(c.id))
                    .then(|| self.served_cup(c)).flatten();
                (progress, shelf.unwrap_or(surface))
            } else { crate::cafe_life::NO_MANNER };
            out.npc_rich.push(NpcRichState {
                walker_id,
                citizen_id: c.id,
                avatar_override: c.avatar_override,
                body_kind,
                hero_candidate: c.hero_candidate,
                valence,
                arousal: em.arousal,
                anger: em.anger,
                stress: em.stress,
                expression,
                look_at,
                look_at_weight,
                held_prop,
                activity_hint: final_activity_hint,
                social_state: final_social_state,
                hint_progress,
                interaction: self.interaction_pose(c, origin),
                set_down: [(cup[0] - origin[0]) as f32, cup[1] as f32, (cup[2] - origin[1]) as f32],
                social_partner: c.last_social.partner_id,
                car_access,
                car_access_progress,
                vehicle_id: c.owned_car.as_ref().map_or(ID_NONE, |v| v.vehicle_id),
                audio_events: c.audio_events,
                interior_y: if c.y.is_finite() { c.y as f32 } else { f32::NAN },
                dog: None,
                visibility,
                behavior,
            });

            // 3. Active companion dog trotting on-leash beside walking owner!
            if let Some(d) = &c.dog {
                if d.active && !seated && !matches!(c.leg, CitizenLeg::InVenue { .. }) {
                    let mut dflags = 0u16;
                    if d.speed <= 0.05 {
                        dflags |= FLAG_STOPPED;
                    }
                    let d_act = if d.speed > 0.05 { Activity::Walk } else { Activity::Stand };
                    out.walkers.push(AgentInstance {
                        pos: [(d.pos[0] - origin[0]) as f32, 0.0, (d.pos[1] - origin[1]) as f32],
                        heading: d.yaw as f32,
                        speed: d.speed as f32,
                        anim: (d.gait % std::f64::consts::TAU) as f32,
                        kind: KIND_WALKER_BASE + d_act as u16,
                        flags: dflags,
                        id: d.walker_id,
                    });
                    out.npc_rich.push(NpcRichState {
                        walker_id: d.walker_id,
                        citizen_id: c.id,
                        avatar_override: AVATAR_DEFAULT,
                        body_kind: NpcBodyKind::CompanionDog,
                        hero_candidate: false,
                        activity_hint: NpcActivityHint::WalkDog,
                        audio_events: if self.enable_dogs { d.mind.audio_events } else { AUDIO_EVENT_NONE },
                        dog: self.enable_dogs.then(|| d.mind.state(d.yaw, origin)),
                        ..Default::default()
                    });
                }
            }
        }
    }

    fn activity_hint_for(&self, c: &Citizen, seated: bool) -> NpcActivityHint {
        if seated {
            return NpcActivityHint::SeatedDriver;
        }
        if let CitizenLeg::EnterBuilding { .. } = c.leg {
            return NpcActivityHint::OpenDoor;
        }
        if let CitizenLeg::ReactingToCrime { confront, .. } = c.leg {
            return if confront { NpcActivityHint::WalkAngry } else { NpcActivityHint::RunPanic };
        }
        if let CitizenLeg::InVenue { stage, .. } = c.leg {
            return match stage {
                VenueStage::FetchCart | VenueStage::EnterVestibule => NpcActivityHint::ShopPushCart,
                VenueStage::BrowseShelf => {
                    if c.speed > 0.05 { NpcActivityHint::ShopPushCart } else { NpcActivityHint::ShopBrowseShelf }
                }
                VenueStage::CheckoutQueue => NpcActivityHint::ShopQueueWait,
                VenueStage::CheckoutRegister => NpcActivityHint::ShopCheckout,
                VenueStage::CashierDuty => NpcActivityHint::CashierScan,
                VenueStage::LeisureSeat if self.enable_cafe_life => NpcActivityHint::Idle,
                VenueStage::LeisureSeat => NpcActivityHint::SitCafe,
                VenueStage::CafeSeated if c.held_prop == HeldPropKind::CoffeeCup => NpcActivityHint::SitDrink,
                VenueStage::CafeSeated if c.held_prop == HeldPropKind::Phone => NpcActivityHint::SitPhone,
                VenueStage::CafeSeated => NpcActivityHint::SitCafe,
                VenueStage::CafeSitDown => NpcActivityHint::SitDown,
                VenueStage::CafeStandUp => NpcActivityHint::StandUp,
                VenueStage::CafeWait if c.held_prop == HeldPropKind::Phone => NpcActivityHint::WaitPhone,
                VenueStage::CafeEnter | VenueStage::CafeWait | VenueStage::CafePickup => NpcActivityHint::ShopQueueWait,
                VenueStage::CafeWork => NpcActivityHint::CashierScan,
                VenueStage::HomeRest => NpcActivityHint::Idle,
                VenueStage::ExitVenue => NpcActivityHint::CarryBagWalk,
            };
        }
        if c.last_social.state == SocialState::PanicFlee {
            return NpcActivityHint::RunPanic;
        }
        if matches!(c.last_social.state, SocialState::StormOff | SocialState::ConfrontThief) {
            return NpcActivityHint::WalkAngry;
        }
        if c.dog.as_ref().is_some_and(|d| d.active) {
            return NpcActivityHint::WalkDog;
        }
        if c.held_prop == HeldPropKind::Umbrella {
            return NpcActivityHint::UmbrellaWalk;
        }
        if c.held_prop == HeldPropKind::GroceryBag && c.speed > 0.05 {
            return NpcActivityHint::CarryBagWalk;
        }
        if c.held_prop == HeldPropKind::CoffeeCup {
            return NpcActivityHint::DrinkCoffee;
        }
        if c.profile.occupation == Occupation::Student
            && c.schedule.get(c.active_block).is_some_and(|b| b.place_kind == PlaceKind::School)
        {
            return NpcActivityHint::Study;
        }
        if c.speed > 0.05 {
            NpcActivityHint::Walk
        } else {
            NpcActivityHint::Idle
        }
    }
}

fn district_cell(pos: P2) -> (i32, i32) {
    (
        (pos[0] / DISTRICT_CELL_M).floor() as i32,
        (pos[1] / DISTRICT_CELL_M).floor() as i32,
    )
}

fn pick_vehicle_for_profile(
    wealth: WealthTier,
    occupation: Occupation,
    has_child: bool,
    roll: f64,
) -> (u8, VehicleBodyHint) {
    if occupation == Occupation::DeliveryDriver {
        return if roll < 0.70 {
            (2, VehicleBodyHint::DeliveryVan)
        } else {
            (2, VehicleBodyHint::Pickup)
        };
    }
    match wealth {
        WealthTier::Affluent => {
            if has_child {
                if roll < 0.55 {
                    (0, VehicleBodyHint::FullSizeSuv)
                } else {
                    (0, VehicleBodyHint::SedanLuxe)
                }
            } else if roll < 0.36 {
                (0, VehicleBodyHint::ExoticCoupe)
            } else if roll < 0.76 {
                (0, VehicleBodyHint::SedanLuxe)
            } else {
                (0, VehicleBodyHint::Coupe)
            }
        }
        WealthTier::MiddleClass => {
            if has_child {
                if roll < 0.45 {
                    (0, VehicleBodyHint::Minivan)
                } else if roll < 0.80 {
                    (0, VehicleBodyHint::CompactSuv)
                } else {
                    (0, VehicleBodyHint::Wagon)
                }
            } else if roll < 0.40 {
                (0, VehicleBodyHint::Sedan)
            } else if roll < 0.72 {
                (0, VehicleBodyHint::CompactSuv)
            } else if roll < 0.88 {
                (0, VehicleBodyHint::Wagon)
            } else {
                (0, VehicleBodyHint::Coupe)
            }
        }
        WealthTier::WorkingClass => {
            if has_child {
                if roll < 0.45 {
                    (0, VehicleBodyHint::Minivan)
                } else if roll < 0.75 {
                    (0, VehicleBodyHint::Wagon)
                } else {
                    (0, VehicleBodyHint::Sedan)
                }
            } else if roll < 0.42 {
                (0, VehicleBodyHint::CompactHatch)
            } else if roll < 0.76 {
                (0, VehicleBodyHint::Sedan)
            } else {
                (2, VehicleBodyHint::Pickup)
            }
        }
        WealthTier::StudentBudget => {
            if roll < 0.72 {
                (0, VehicleBodyHint::CompactHatch)
            } else {
                (0, VehicleBodyHint::Sedan)
            }
        }
    }
}

#[inline]
fn crime_pose_to_action_cue(pose: CrimePoseHint) -> NpcActionCue {
    match pose {
        CrimePoseHint::None => NpcActionCue::None,
        CrimePoseHint::ShoveRecoil => NpcActionCue::ShoveRecoil,
        CrimePoseHint::PushBack => NpcActionCue::PushBack,
        CrimePoseHint::BrawlGuard => NpcActionCue::BrawlGuard,
        CrimePoseHint::BrawlWindup => NpcActionCue::BrawlWindup,
        CrimePoseHint::BrawlStrike => NpcActionCue::BrawlStrike,
        CrimePoseHint::HandsUpSurrender => NpcActionCue::HandsUpSurrender,
        CrimePoseHint::CrouchCover => NpcActionCue::CrouchCover,
        CrimePoseHint::CarDoorStruggle => NpcActionCue::CarDoorStruggle,
        CrimePoseHint::CurbTumble => NpcActionCue::CurbTumble,
        CrimePoseHint::Dial911 => NpcActionCue::Dial911,
        CrimePoseHint::FilmPhone => NpcActionCue::FilmPhone,
    }
}

#[inline]
fn story_pose_to_action_cue(pose: StoryPoseHint) -> NpcActionCue {
    match pose {
        StoryPoseHint::None => NpcActionCue::None,
        StoryPoseHint::WallLean => NpcActionCue::WallLean,
        StoryPoseHint::SmokePuff => NpcActionCue::SmokePuff,
        StoryPoseHint::CoffeeSip => NpcActionCue::CoffeeSip,
        StoryPoseHint::UnhousedSit => NpcActionCue::UnhousedSit,
        StoryPoseHint::CartPush => NpcActionCue::CartPush,
        StoryPoseHint::BuskerPlay => NpcActionCue::BuskerPlay,
        StoryPoseHint::AudienceClap => NpcActionCue::AudienceClap,
        StoryPoseHint::BrawlGuard => NpcActionCue::BrawlGuard,
        StoryPoseHint::BrawlWindup => NpcActionCue::BrawlWindup,
        StoryPoseHint::BrawlStrike => NpcActionCue::BrawlStrike,
        StoryPoseHint::ShoveRecoil | StoryPoseHint::StumbleBack => NpcActionCue::ShoveRecoil,
        StoryPoseHint::Dial911 => NpcActionCue::Dial911,
        StoryPoseHint::FilmPhone => NpcActionCue::FilmPhone,
        StoryPoseHint::BrandishThreat => NpcActionCue::BrandishThreat,
        StoryPoseHint::PanicCower => NpcActionCue::PanicCower,
    }
}

#[inline]
fn dir_xz_between(from: P2, to: P2) -> [f32; 2] {
    let dx = to[0] - from[0];
    let dz = to[1] - from[1];
    let d = geom::hypot(dx, dz);
    if !d.is_finite() || d <= 1e-5 {
        [0.0, 0.0]
    } else {
        [(dx / d) as f32, (dz / d) as f32]
    }
}

/// Outdoor daytime plaza / market / storefront routine for humane unhoused residents
/// (no private residential `Home` portal).
fn build_unhoused_schedule(
    favorite_park: PlaceId,
    favorite_supermarket: PlaceId,
    favorite_cafe: PlaceId,
) -> Vec<ScheduleBlock> {
    vec![
        ScheduleBlock {
            start_hour: 0.0,
            place_id: favorite_park,
            place_kind: PlaceKind::ParkPlaza,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
        ScheduleBlock {
            start_hour: 9.0,
            place_id: favorite_supermarket,
            place_kind: PlaceKind::Supermarket,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
        ScheduleBlock {
            start_hour: 13.5,
            place_id: favorite_cafe,
            place_kind: PlaceKind::Cafe,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
        ScheduleBlock {
            start_hour: 17.5,
            place_id: favorite_park,
            place_kind: PlaceKind::ParkPlaza,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_adult_schedule(
    occupation: Occupation,
    wealth: WealthTier,
    has_child: bool,
    has_dog: bool,
    wake: f64,
    lunch_roll: f64,
    shop_roll: f64,
    ret_roll: f64,
    home_place: PlaceId,
    work_place: PlaceId,
    school_place: PlaceId,
    favorite_supermarket: PlaceId,
    bay_market_place: Option<PlaceId>,
    favorite_cafe: PlaceId,
    favorite_restaurant: PlaceId,
    favorite_park: PlaceId,
) -> Vec<ScheduleBlock> {
    let mut blocks = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: home_place,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];

    // Morning dog walk to the park before work/school.
    if has_dog {
        blocks.push(ScheduleBlock {
            start_hour: (wake - 0.55).max(6.0),
            place_id: favorite_park,
            place_kind: PlaceKind::ParkPlaza,
            is_cashier_shift: false,
            is_dog_walk: true,
        });
    }

    match occupation {
        Occupation::Cashier => {
            let mkt = bay_market_place.unwrap_or(favorite_supermarket);
            blocks.push(ScheduleBlock {
                start_hour: 7.5,
                place_id: mkt,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: true,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 19.5,
                place_id: home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
        Occupation::Student => {
            blocks.push(ScheduleBlock {
                start_hour: 8.15 + lunch_roll * 0.6,
                place_id: school_place,
                place_kind: PlaceKind::School,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 12.25 + lunch_roll * 0.5,
                place_id: favorite_cafe,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 13.75,
                place_id: school_place,
                place_kind: PlaceKind::School,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 16.5 + shop_roll * 0.7,
                place_id: if has_dog { favorite_park } else { favorite_supermarket },
                place_kind: if has_dog { PlaceKind::ParkPlaza } else { PlaceKind::Supermarket },
                is_cashier_shift: false,
                is_dog_walk: has_dog,
            });
            blocks.push(ScheduleBlock {
                start_hour: 18.75 + ret_roll * 1.2,
                place_id: home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
        Occupation::Executive | Occupation::OfficeWorker => {
            if has_child {
                // Morning school drop-off before heading to the office.
                blocks.push(ScheduleBlock {
                    start_hour: 7.75,
                    place_id: school_place,
                    place_kind: PlaceKind::School,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            }
            blocks.push(ScheduleBlock {
                start_hour: if has_child { 8.35 } else { wake },
                place_id: work_place,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 12.0 + lunch_roll * 0.9,
                place_id: if wealth == WealthTier::Affluent { favorite_restaurant } else { favorite_cafe },
                place_kind: if wealth == WealthTier::Affluent { PlaceKind::Restaurant } else { PlaceKind::Cafe },
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 13.4 + lunch_roll * 0.6,
                place_id: work_place,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            if has_child {
                // Afternoon school pick-up.
                blocks.push(ScheduleBlock {
                    start_hour: 15.35,
                    place_id: school_place,
                    place_kind: PlaceKind::School,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            }
            blocks.push(ScheduleBlock {
                start_hour: 17.2 + shop_roll * 0.9,
                place_id: if has_dog && shop_roll > 0.55 { favorite_park } else { favorite_supermarket },
                place_kind: if has_dog && shop_roll > 0.55 { PlaceKind::ParkPlaza } else { PlaceKind::Supermarket },
                is_cashier_shift: false,
                is_dog_walk: has_dog && shop_roll > 0.55,
            });
            if wealth == WealthTier::Affluent && ret_roll > 0.45 {
                blocks.push(ScheduleBlock {
                    start_hour: 19.25,
                    place_id: favorite_restaurant,
                    place_kind: PlaceKind::Restaurant,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
                blocks.push(ScheduleBlock {
                    start_hour: 21.25,
                    place_id: home_place,
                    place_kind: PlaceKind::Home,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            } else {
                blocks.push(ScheduleBlock {
                    start_hour: 19.0 + ret_roll * 1.4,
                    place_id: home_place,
                    place_kind: PlaceKind::Home,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            }
        }
        Occupation::BaristaChef => {
            blocks.push(ScheduleBlock {
                start_hour: 6.5 + lunch_roll * 0.5,
                place_id: favorite_cafe,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: true,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 14.5 + shop_roll * 0.8,
                place_id: favorite_supermarket,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            if has_dog {
                blocks.push(ScheduleBlock {
                    start_hour: 16.5,
                    place_id: favorite_park,
                    place_kind: PlaceKind::ParkPlaza,
                    is_cashier_shift: false,
                    is_dog_walk: true,
                });
            }
            blocks.push(ScheduleBlock {
                start_hour: 18.2 + ret_roll * 1.2,
                place_id: home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
        Occupation::DeliveryDriver => {
            blocks.push(ScheduleBlock {
                start_hour: 7.5 + lunch_roll * 0.4,
                place_id: favorite_supermarket,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 10.5,
                place_id: work_place,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 13.5,
                place_id: favorite_restaurant,
                place_kind: PlaceKind::Restaurant,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 16.0,
                place_id: favorite_cafe,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 18.5 + ret_roll * 1.0,
                place_id: home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
        Occupation::NightShiftWorker => {
            blocks.push(ScheduleBlock {
                start_hour: 13.5 + lunch_roll * 0.8,
                place_id: favorite_cafe,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 16.0 + shop_roll * 0.6,
                place_id: favorite_supermarket,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 20.5,
                place_id: work_place,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
        Occupation::Retiree | Occupation::Homemaker | Occupation::Unemployed => {
            if has_child {
                blocks.push(ScheduleBlock {
                    start_hour: 7.8,
                    place_id: school_place,
                    place_kind: PlaceKind::School,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            }
            blocks.push(ScheduleBlock {
                start_hour: 9.2 + lunch_roll * 0.8,
                place_id: favorite_cafe,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 11.2 + shop_roll * 0.8,
                place_id: favorite_supermarket,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
            blocks.push(ScheduleBlock {
                start_hour: 14.2 + ret_roll * 0.8,
                place_id: favorite_park,
                place_kind: PlaceKind::ParkPlaza,
                is_cashier_shift: false,
                is_dog_walk: has_dog,
            });
            if has_child {
                blocks.push(ScheduleBlock {
                    start_hour: 15.4,
                    place_id: school_place,
                    place_kind: PlaceKind::School,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                });
            }
            blocks.push(ScheduleBlock {
                start_hour: 17.8 + ret_roll * 1.0,
                place_id: home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            });
        }
    }

    blocks.sort_by(|a, b| a.start_hour.total_cmp(&b.start_hour));
    blocks
}

#[test]
fn an_approach_stops_beside_a_neighbour_without_orbiting_or_cutting_through() {
    let mut obstacle = PedObstacle { id: 2, pos: [-0.58, 0.48], vel: [0.; 2], radius: 0.36, is_player: false };
    let next = |p: PedObstacle| steer_to_stop([0.30, 0.0], [-1., 0.], 1., 1, None, 0.34, &[p], 0., 0.1, 0.3, false).1;
    let step = next(obstacle);
    assert!((step[0] - 0.2).abs() < 1e-8 && step[1].abs() < 1e-8);
    obstacle.pos = [-0.46, 0.26];
    let diverted = next(obstacle);
    assert!(geom::hypot(diverted[0] + 0.46, diverted[1] - 0.26) >= 0.7);
    obstacle.pos = [-0.58, 0.48];
    obstacle.is_player = true;
    assert_ne!(next(obstacle), step);
    obstacle.is_player = false;
    obstacle.vel = [1.5, 0.0];
    assert_ne!(next(obstacle), step);
}

/// Predictive Closest-Point-of-Approach (CPA) right-hand pedestrian avoidance + hard non-overlap
/// separation guard against every nearby walker, shopping cart, companion dog, and player.
#[allow(dead_code)]
fn steer_local_avoidance(
    pos: P2,
    desired_vel: P2,
    max_speed: f64,
    own_id: u32,
    ignore_id: Option<u32>,
    own_radius: f64,
    all_peds: &[PedObstacle],
    dt: f64,
) -> (P2, P2) {
    steer_local_avoidance_squeeze(pos, desired_vel, max_speed, own_id, ignore_id, own_radius, all_peds, 0.0, dt)
}

/// Avoidance steering with progressive shoulder-squeeze and adaptive side selection when a walker
/// has been stalled (`stuck_s > 0.8`) by a dense sidewalk cluster or blocked doorway.
#[allow(clippy::too_many_arguments)]
fn steer_local_avoidance_squeeze(
    pos: P2,
    desired_vel: P2,
    max_speed: f64,
    own_id: u32,
    ignore_id: Option<u32>,
    own_radius: f64,
    all_peds: &[PedObstacle],
    stuck_s: f64,
    dt: f64,
) -> (P2, P2) {
    steer_to_stop(pos, desired_vel, max_speed, own_id, ignore_id, own_radius, all_peds, stuck_s, dt, 2.4, false)
}

fn aisle_offsets(center: P2, radius: f64) -> [P2; 12] {
    std::array::from_fn(|i| {
        let (s, c) = (std::f64::consts::TAU * i as f64 / 12.).sin_cos();
        [center[0] + radius * s, center[1] + radius * c]
    })
}

/// Look for one clear bend to a later point on a known route. The
/// authored route may follow the same aisle as a standing queue.
fn aisle_bypass(
    v: &crate::venues::Venue, here: P2, own: u32, people: &[PedObstacle],
    path: &[[f64; 3]], start: usize,
) -> Option<(usize, [f64; 3])> {
    let xz = |p: [f64; 3]| [p[0], p[2]];
    let clearance = |p: &PedObstacle| 0.34 + p.radius + if p.is_player { 0.16 } else { 0. };
    let blocks = |a: P2, b: P2, p: &PedObstacle| {
        if p.id == own { return false; }
        let r = clearance(p);
        let (x, z) = (p.pos[0], p.pos[1]);
        if x < a[0].min(b[0]) - r || x > a[0].max(b[0]) + r
            || z < a[1].min(b[1]) - r || z > a[1].max(b[1]) + r {
            return false;
        }
        // Allow walking away from someone already in shoulder contact.
        let initial = (x - a[0]).hypot(z - a[1]);
        geom::dist_to_polyline(&[a,b], x,z) + 1e-6 < r.min(initial)
    };
    let blocker = people.iter().find(|p| {
        !p.is_player && p.vel[0].hypot(p.vel[1]) < 0.18 && blocks(here, xz(path[start]), p)
    })?;
    let clear = |a: P2,b: P2| {
        v.walk_clear(a,b) && v.bench_heading(a,b).is_none() && !people.iter().any(|p| blocks(a,b,p))
    };
    let radius = clearance(blocker) + 0.14;
    let offsets = aisle_offsets(blocker.pos, radius);
    let mut best = None;
    for corner in v.nav_nodes.iter().map(|n| xz(n.pos)).chain(offsets) {
        let length = (corner[0]-here[0]).hypot(corner[1]-here[1]);
        if !(0.24..=3.6).contains(&length) || !clear(here, corner) { continue; }
        for later in ((start+1)..path.len()).rev() {
            let goal = xz(path[later]);
            let cost = length + (goal[0]-corner[0]).hypot(goal[1]-corner[1]);
            if best.is_some_and(|(at,score,_)| at > later || at == later && score <= cost) { break; }
            if clear(corner,goal) {
                best = Some((later,cost,[corner[0],v.floor_y,corner[1]]));
                break;
            }
        }
    }
    best.map(|(later,_,point)| (later-1,point))
}

#[allow(clippy::too_many_arguments)]
/// A stalled customer can take one normal stride along a clear approach.
/// A queue or exit crossing a claimed pickup lane must first clear it.
fn service_step(
    venue: &crate::venues::Venue,
    pos: P2,
    goal: P2,
    step: f64,
    own_id: u32,
    radius: f64,
    people: &[PedObstacle],
    stage: VenueStage,
    stuck_s: f64,
) -> Option<P2> {
    let gap = |p: &PedObstacle| {
        crowd_clearance(radius, p, crowd_squeeze(stuck_s)) + if p.is_player { 0.16 } else { 0.0 }
    };
    let visible = |target: P2| {
        venue.walk_clear(pos, target) && people.iter().all(|p| {
            if p.id == own_id { return true; }
            // An existing overlap can separate, but cannot deepen.
            let separation = geom::hypot(pos[0] - p.pos[0], pos[1] - p.pos[1]);
            geom::dist_to_polyline(&[pos, target], p.pos[0], p.pos[1]) + 1e-8 >= gap(p).min(separation)
        })
    };
    let toward = |target: P2| {
        let (dx, dz) = (target[0] - pos[0], target[1] - pos[1]);
        let scale = step.min(dx.hypot(dz)) / dx.hypot(dz).max(1e-9);
        [pos[0] + scale * dx, pos[1] + scale * dz]
    };
    let queueing = matches!(stage, VenueStage::CheckoutQueue | VenueStage::CheckoutRegister);
    if !queueing && stage != VenueStage::ExitVenue {
        return visible(goal).then(|| toward(goal));
    }
    let (path, clearance, pickup) = venue.slots.iter().find_map(|slot| {
        if slot.kind != SmartSlotKind::CafePickup || slot.is_free()
            || slot.group != 0 && !(queueing && stuck_s >= 1.0)
        {
            return None;
        }
        let owner = people.iter().find(|p| p.id != own_id && p.id == RESIDENT_WALKER_ID_BASE + slot.occupant)?;
        let path = [owner.pos, [slot.pos[0], slot.pos[2]]];
        let clearance = radius + owner.radius;
        (geom::dist_to_polyline(&path, pos[0], pos[1]) < clearance)
            .then_some((path, clearance, slot.group == 0))
    })?;
    // Step out of the claimed passage along its nearest free normal. An
    // otherwise clear destination can still start by cutting across it.
    let separation = |at: P2| geom::dist_to_polyline(&path, at[0], at[1]);
    let before = separation(pos);
    // A walker against the counter may have to cross the empty end of
    // the claim to reach the aisle. Test the real people over the entire
    // escape segment, including any initial shoulder contact.
    if pickup && separation(goal) >= clearance && visible(goal)
        && venue.bench_heading(pos, goal).is_none()
    {
        return Some(toward(goal));
    }
    let delta = [path[1][0] - path[0][0], path[1][1] - path[0][1]];
    let projection = (((pos[0] - path[0][0]) * delta[0] + (pos[1] - path[0][1]) * delta[1])
        / (delta[0] * delta[0] + delta[1] * delta[1]).max(1e-10)).clamp(0., 1.);
    let normal = [pos[0] - path[0][0] - projection * delta[0],
                  pos[1] - path[0][1] - projection * delta[1]];
    if !pickup && before > 1e-6 {
        let next = [pos[0] + step * normal[0] / before, pos[1] + step * normal[1] / before];
        if separation(next) > before && visible(next) && venue.walk_clear(next, goal) {
            return Some(next);
        }
    }
    let offsets = pickup.then(|| aisle_offsets(path[1], clearance + 0.14));
    let mut best = None;
    for target in venue.nav_nodes.iter().map(|n| [n.pos[0], n.pos[2]]).chain(offsets.into_iter().flatten()) {
        if separation(target) < clearance || !pickup && separation(toward(target)) <= before
            || venue.slots.iter().any(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0
                && geom::hypot(s.pos[0] - target[0], s.pos[2] - target[1]) < clearance)
            || !venue.walk_clear(target, goal) || !visible(target)
            || venue.bench_heading(pos, target).is_some() || venue.bench_heading(target, goal).is_some()
        {
            continue;
        }
        let mut cost = geom::hypot(pos[0] - target[0], pos[1] - target[1]);
        if pickup {
            cost += geom::hypot(goal[0] - target[0], goal[1] - target[1]);
        }
        if best.is_none_or(|(score, _)| cost < score) {
            best = Some((cost, target));
        }
    }
    best.map(|(_, target)| toward(target))
}

/// Preserve the crowd solver's clearance when a fixture blocks its preferred
/// sidestep. Test a short fan beside the obstruction without allocating a path
/// or turning a walk into a teleport to a distant free point.
#[allow(clippy::too_many_arguments)]
fn slide_by_fixture(
    venue: &crate::venues::Venue,
    pos: P2,
    goal: P2,
    steered: P2,
    distance: f64,
    step: f64,
    own_id: u32,
    radius: f64,
    people: &[PedObstacle],
    stuck_s: f64,
) -> P2 {
    let clear = |to| venue.walk_clear(pos, to) && venue.walk_clear(to, goal);
    if clear(steered) {
        return steered;
    }
    if distance <= 1e-6 || step <= 0.0 {
        return pos;
    }
    let (x, z) = ((goal[0] - pos[0]) / distance, (goal[1] - pos[1]) / distance);
    let turn = (steered[0] - pos[0]) * z - (steered[1] - pos[1]) * x;
    let preferred = if turn < 0.0 { -1.0 } else { 1.0 };
    let squeeze = crowd_squeeze(stuck_s);
    let travel = step.min(distance);
    let safe = |p: P2| {
        people.iter().all(|other| {
            if other.id == own_id {
                return true;
            }
            let gap = crowd_clearance(radius, other, squeeze);
            let dx = other.pos[0] - pos[0];
            let dz = other.pos[1] - pos[1];
            if dx.abs() > gap + travel || dz.abs() > gap + travel {
                return true;
            }
            let (sx, sz) = (p[0] - pos[0], p[1] - pos[1]);
            let t = ((dx * sx + dz * sz) / (sx * sx + sz * sz).max(1e-10)).clamp(0.0, 1.0);
            let before = dx * dx + dz * dz;
            (dx - t * sx).powi(2) + (dz - t * sz).powi(2) + 1e-10 >= before.min(gap * gap)
        })
    };
    let test = |forward: f64, side: f64| {
        let p = [
            pos[0] + travel * (forward * x + side * z),
            pos[1] + travel * (forward * z - side * x),
        ];
        if clear(p) && safe(p) { Some(p) } else { None }
    };
    if let Some(p) = test(1.0, 0.0) {
        return p;
    }
    let diagonal = std::f64::consts::FRAC_1_SQRT_2;
    for (along, aside) in [(diagonal, diagonal), (0.0, 1.0), (-diagonal, diagonal)] {
        for side in [preferred, -preferred] {
            if let Some(p) = test(along, side * aside) {
                return p;
            }
        }
    }
    pos
}

fn crowd_squeeze(stuck_s: f64) -> f64 {
    ((stuck_s - 0.8) / 3.5).clamp(0.0, 1.0)
}

fn crowd_clearance(radius: f64, other: &PedObstacle, squeeze: f64) -> f64 {
    let scale = if other.is_player { 1.0 } else { 1.0 - 0.18 * squeeze };
    (radius + other.radius) * scale
}

#[allow(clippy::too_many_arguments)]
fn steer_to_stop(
    pos: P2,
    desired_vel: P2,
    max_speed: f64,
    own_id: u32,
    ignore_id: Option<u32>,
    own_radius: f64,
    all_peds: &[PedObstacle],
    stuck_s: f64,
    dt: f64,
    horizon: f64,
    reserved_approach: bool,
) -> (P2, P2) {
    // A short or reserved approach ends at a known mark. Check the full
    // swept distance and keep the player's additional clearance.
    if horizon < 2.4 && (reserved_approach || horizon * max_speed <= 0.85) && horizon >= dt && all_peds.iter().all(|p| {
        if p.id == own_id || ignore_id == Some(p.id) { return true; }
        let dx = p.pos[0] - pos[0];
        let dz = p.pos[1] - pos[1];
        let vx = desired_vel[0] - p.vel[0];
        let vz = desired_vel[1] - p.vel[1];
        let t = ((dx * vx + dz * vz) / (vx * vx + vz * vz).max(1e-10)).clamp(0.0, horizon);
        let gap = own_radius + p.radius + if p.is_player { 0.16 } else { 0.0 };
        (dx - t * vx).powi(2) + (dz - t * vz).powi(2) >= gap * gap
    }) {
        return (desired_vel, [pos[0] + desired_vel[0] * dt, pos[1] + desired_vel[1] * dt]);
    }
    let des_spd = desired_vel[0].hypot(desired_vel[1]);
    let (dfx, dfz) = if des_spd > 1e-4 {
        (desired_vel[0] / des_spd, desired_vel[1] / des_spd)
    } else {
        (0.0, 1.0)
    };
    let squeeze = crowd_squeeze(stuck_s);
    // Antisymmetric right-hand pass vector by default; switch to left when the right side of the
    // forward cone is clearly more congested than the left so walkers flow around crowds/walls.
    let (rx, rz) = (dfz, -dfx);
    let mut right_load = 0.0_f64;
    let mut left_load = 0.0_f64;
    for p in all_peds {
        if p.id == own_id || ignore_id == Some(p.id) {
            continue;
        }
        let dx = p.pos[0] - pos[0];
        let dz = p.pos[1] - pos[1];
        let ahead = dx * dfx + dz * dfz;
        if ahead <= -0.3 || ahead >= 3.2 {
            continue;
        }
        let side = dx * rx + dz * rz;
        if side.abs() >= 2.2 {
            continue;
        }
        let w = (1.0 - ahead.max(0.0) / 3.4) * (1.0 - side.abs() / 2.3);
        if side > 0.12 {
            right_load += w;
        } else if side < -0.12 {
            left_load += w;
        }
    }
    let pass_sign = if right_load > left_load + 0.45 { -1.0 } else { 1.0 };
    let (rx_pass, rz_pass) = (rx * pass_sign, rz * pass_sign);

    let pad = 0.16 * (1.0 - squeeze);
    let slip_gain = 0.55 + 0.70 * squeeze;
    let fwd_floor = 0.15 + 0.40 * squeeze;

    let mut steer_x = desired_vel[0];
    let mut steer_z = desired_vel[1];
    let mut fwd_scale = 1.0_f64;

    for p in all_peds {
        if p.id == own_id || ignore_id == Some(p.id) {
            continue;
        }
        let dx = p.pos[0] - pos[0];
        let dz = p.pos[1] - pos[1];
        let dist_sq = dx * dx + dz * dz;
        if dist_sq > 4.2 * 4.2 {
            continue;
        }
        let dist = dist_sq.sqrt();
        let p_pad = if p.is_player { 0.16 } else { pad };
        let min_sep = own_radius + p.radius + p_pad;

        // 1. Direct overlap / personal-space push + adaptive tangential slip.
        if dist < min_sep {
            let (nx, nz) = if dist > 1e-4 {
                (-dx / dist, -dz / dist)
            } else if own_id < p.id {
                (rx_pass, rz_pass)
            } else {
                (-rx_pass, -rz_pass)
            };
            let pen = (min_sep - dist) / min_sep;
            let push_scale = if p.is_player { 1.0 } else { 1.0 - 0.35 * squeeze };
            let push = max_speed * (1.15 + 2.4 * pen) * push_scale;
            steer_x += nx * push + rx_pass * (max_speed * slip_gain);
            steer_z += nz * push + rz_pass * (max_speed * slip_gain);
            let ahead = dx * dfx + dz * dfz;
            if ahead > 0.0 {
                let floor = if p.is_player { 0.15 } else { fwd_floor };
                fwd_scale = fwd_scale.min((dist / min_sep).clamp(floor, 0.85));
            }
            continue;
        }

        // 2. Predictive CPA steering for approaching pedestrians within 2.4 s horizon.
        let rvx = desired_vel[0] - p.vel[0];
        let rvz = desired_vel[1] - p.vel[1];
        let rv_sq = rvx * rvx + rvz * rvz;
        if rv_sq > 1e-4 {
            let t_cpa = ((dx * rvx + dz * rvz) / rv_sq).clamp(0.0, horizon);
            if t_cpa > 0.0 {
                let cx = -dx + rvx * t_cpa;
                let cz = -dz + rvz * t_cpa;
                let cpa_dist = cx.hypot(cz);
                let avoid_r = min_sep + 0.14 * (1.0 - 0.5 * squeeze);
                if cpa_dist < avoid_r {
                    let urgency = ((avoid_r - cpa_dist) / avoid_r) * (1.0 - t_cpa / 2.6).max(0.20);
                    let (ax, az) = if cpa_dist > 0.10 {
                        let ux = cx / cpa_dist;
                        let uz = cz / cpa_dist;
                        // Blend natural miss direction with chosen pass preference.
                        let bx = ux * 0.55 + rx_pass * 0.85;
                        let bz = uz * 0.55 + rz_pass * 0.85;
                        let bl = bx.hypot(bz).max(1e-4);
                        (bx / bl, bz / bl)
                    } else {
                        (rx_pass, rz_pass)
                    };
                    let strength = max_speed * 1.35 * urgency;
                    steer_x += ax * strength;
                    steer_z += az * strength;
                }
            }
        }
    }

    // Apply forward slowdown if another walker is right in front of us.
    if fwd_scale < 1.0 {
        let fwd_part = steer_x * dfx + steer_z * dfz;
        if fwd_part > 0.0 {
            let cut = fwd_part * (1.0 - fwd_scale);
            steer_x -= dfx * cut;
            steer_z -= dfz * cut;
        }
    }

    // Clamp output speed to `max_speed`.
    let out_spd = steer_x.hypot(steer_z);
    let cap = max_speed.max(0.1);
    let vel = if out_spd > cap {
        [steer_x * cap / out_spd, steer_z * cap / out_spd]
    } else {
        [steer_x, steer_z]
    };

    let mut next = [pos[0] + vel[0] * dt, pos[1] + vel[1] * dt];

    // 3. Hard post-step non-overlap resolution so even large `dt` never allows two bodies to overlap.
    //    When deeply squeezed between NPCs, turn shoulders slightly (down to 82% of nominal sum,
    //    still > 0.50 m separation) and add a tangential slide nudge so dense clusters unstick.
    for p in all_peds {
        if p.id == own_id || ignore_id == Some(p.id) {
            continue;
        }
        let dx = next[0] - p.pos[0];
        let dz = next[1] - p.pos[1];
        let hard_min = crowd_clearance(own_radius, p, squeeze);
        let d_sq = dx * dx + dz * dz;
        if d_sq < hard_min * hard_min {
            let d = d_sq.sqrt();
            let (nx, nz) = if d > 1e-4 {
                (dx / d, dz / d)
            } else if own_id < p.id {
                (rx_pass, rz_pass)
            } else {
                (-rx_pass, -rz_pass)
            };
            let stiff = if p.is_player { 0.65 } else { 0.65 - 0.20 * squeeze };
            let corr = (hard_min - d) * stiff;
            next[0] += nx * corr;
            next[1] += nz * corr;
            if !p.is_player && squeeze > 0.0 {
                let slide = (hard_min - d) * 0.25 * squeeze;
                next[0] += rx_pass * slide;
                next[1] += rz_pass * slide;
            }
        }
    }

    (vel, next)
}

/// Smoothly follow beside an on-foot dog owner on a ~1.1 m leash offset.
fn update_companion_dog(cit: &mut Citizen, dt: f64) {
    let Some(dog) = &mut cit.dog else {
        return;
    };
    let on_foot = !matches!(
        cit.leg,
        CitizenLeg::InsidePortal { .. }
            | CitizenLeg::InVenue { .. }
            | CitizenLeg::Driving { .. }
            | CitizenLeg::PullOutCar { .. }
            | CitizenLeg::ParkingCar { .. }
    );
    if !dog.active || !on_foot {
        dog.pos = [cit.pos[0] + 0.55, cit.pos[1] + 0.55];
        dog.speed = 0.0;
        return;
    }

    let (s, c) = cit.yaw.sin_cos();
    // Heel slightly ahead and to the owner's right on a ~1.05 m leash.
    let target = [cit.pos[0] + s * 0.45 + c * 0.85, cit.pos[1] + c * 0.45 - s * 0.85];
    let dx = target[0] - dog.pos[0];
    let dz = target[1] - dog.pos[1];
    let d = dx.hypot(dz);
    if d > 8.0 {
        dog.pos = target;
        dog.yaw = cit.yaw;
        dog.speed = cit.speed;
        return;
    }
    if d > 0.16 {
        let max_dog_spd = (cit.cruise_speed * 1.45).clamp(1.6, 3.2);
        let spd = (d * 3.0).min(max_dog_spd);
        let step = (spd * dt).min(d);
        dog.pos = [dog.pos[0] + dx * step / d, dog.pos[1] + dz * step / d];
        let target_yaw = dx.atan2(dz);
        let dyaw = normalize_angle(target_yaw - dog.yaw);
        dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -6.5 * dt, 6.5 * dt));
        dog.speed = spd;
        dog.gait += std::f64::consts::PI * (spd * 2.4).clamp(1.5, 6.0) * dt;
    } else {
        dog.speed = 0.0;
        let dyaw = normalize_angle(cit.yaw - dog.yaw);
        dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -4.0 * dt, 4.0 * dt));
    }
}

// ---------------------------------------------------------------------------
// (`--npc-life` dogs, `LifeSim::enable_dogs`) The companion dogs' actions.
// ---------------------------------------------------------------------------

/// Leash length, owner's hand to the dog's collar, m.
pub const DOG_LEASH_M: f64 = 1.8;
/// The farthest the dog's body centre gets from its owner's, m, across the ground: the
/// leash's 1.8 m less the hand's drop to the collar (about 0.55 m, leaving 1.71 m across
/// the ground) and the hand's and the collar's offsets from the two bodies' centres.
pub const DOG_REACH_M: f64 = 1.5;
/// Run above this speed, m/s (the leash-follow speed caps at 3.2), back to Walk below the next.
const DOG_RUN_ENTER_MPS: f64 = 2.1;
const DOG_RUN_EXIT_MPS: f64 = 1.8;
/// Walk above this speed, m/s, back to Idle below the next.
const DOG_WALK_ENTER_MPS: f64 = 0.3;
const DOG_WALK_EXIT_MPS: f64 = 0.12;
/// A gait is kept at least this long before the next, s (no flicker at a threshold), and
/// chosen on the dog's speed smoothed over this long, s (no Run for the swing of the heel
/// point round a corner).
const DOG_GAIT_DWELL_S: f64 = 0.35;
const DOG_GAIT_SMOOTH_S: f64 = 0.25;
/// The dog crouches once its owner has stood this long, s.
const DOG_CROUCH_AFTER_S: f64 = 3.0;
/// Walking time between two pees, s (3 to 8 min).
const DOG_PEE_EVERY_S: [f64; 2] = [180.0, 480.0];
/// A pee spot qualifies this far ahead on the owner's path, m, and this far to its side,
/// so the owner stops beside it and the dog reaches it with the leash slack.
const DOG_PEE_AHEAD_M: [f64; 2] = [1.0, 8.0];
const DOG_PEE_SIDE_M: [f64; 2] = [0.75, 1.5];
/// Wanting to pee with no spot ahead this long, the dog waits for the next time, s.
const DOG_PEE_GIVE_UP_S: f64 = 90.0;
/// Where the spot is from the dog's centre in the Pee clip, m: beside the lifted left hind
/// leg (the dog model's `PEE_POST`), so `stance = spot - left * LEFT + forward * BACK`.
const DOG_PEE_SPOT_LEFT_M: f64 = 0.21;
const DOG_PEE_SPOT_BACK_M: f64 = 0.17;
/// The stream starts this far into the Pee clip, s (the model's `pee_flow`).
const DOG_PEE_STREAM_AT_S: f64 = 2.95;
/// The walking time into a walk at which the dog poops, s: about once a walk.
const DOG_POOP_AFTER_S: [f64; 2] = [45.0, 240.0];
/// The first piece lands this far into the Poop clip, s, this far behind the dog's centre,
/// m (the model's `POOP_PIECES` release, under its tail).
const DOG_POOP_DROP_AT_S: f64 = 3.58;
const DOG_POOP_DROP_BACK_M: f64 = 0.30;
/// A dog barks at another dog within 6 m, the player within 3 m, a call within 6 m.
const DOG_BARK_DOG_M: f64 = 6.0;
const DOG_BARK_PLAYER_M: f64 = 3.0;
const DOG_BARK_CALL_M: f64 = 6.0;
/// A dog's quiet time after it starts to bark, s.
const DOG_BARK_COOLDOWN_S: [f64; 2] = [20.0, 60.0];
/// The mean idle time in a park between two flips, s, and the least.
const DOG_FLIP_MEAN_S: f64 = 150.0;
const DOG_FLIP_GAP_S: f64 = 30.0;
/// An owner idles "in the park" within this distance of the park's place, m.
const DOG_PARK_NEAR_M: f64 = 40.0;
/// How long an owner stays with the dog at the park before going in, s, and how far short
/// of the park's place they stop, m.
const DOG_PARK_STAY_S: [f64; 2] = [120.0, 300.0];
const DOG_PARK_STOP_M: f64 = 2.5;
/// A dog slides down park grass falling more than this along the path, degrees, read this
/// far ahead, m; the mean time on such a slope before a slide, s, and the least between two.
const DOG_SLIDE_FALL_DEG: f64 = 12.0;
const DOG_SLIDE_PROBE_M: f64 = 1.5;
const DOG_SLIDE_MEAN_S: f64 = 90.0;
const DOG_SLIDE_GAP_S: f64 = 120.0;
/// The ground is read for a slope this often, s.
const DOG_SLOPE_EVERY_S: f64 = 0.25;
/// The pee spots' grid cell, m.
const DOG_SPOT_CELL_M: f64 = 8.0;

/// What a dog reads of the ground (`LifeSim::set_dog_ground`): its height, m, and whether
/// it is park grass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DogGround {
    pub height: f64,
    pub park_grass: bool,
}

/// The ground at a point in plan metres, `None` where unknown (`LifeSim::set_dog_ground`).
pub type DogGroundFn = Arc<dyn Fn(P2) -> Option<DogGround> + Send + Sync>;

/// A companion dog's action state (`LifeSim::enable_dogs`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DogMind {
    action: DogAction,
    elapsed_s: f64,
    /// Since the last gait change, s (`DOG_GAIT_DWELL_S`), and the speed the gait reads, m/s.
    gait_s: f64,
    gait_speed: f64,
    target: Option<P2>,
    target_yaw: f64,
    errand: DogErrand,
    /// The owner stands and waits for the dog (`LifeSim::step_walking`), from the next step.
    owner_hold: bool,
    /// How long the owner has stood of their own accord, s.
    owner_still_s: f64,
    /// On a walk: active, the owner on foot.
    on_walk: bool,
    /// Walking time since the last pee, s, the walking time the next is due at, and how
    /// long the dog has wanted it with no spot ahead.
    walk_s: f64,
    pee_due_s: f64,
    pee_want_s: f64,
    /// Walking time on this walk, s, the time the poop is due at, and whether it is done.
    walk_this_s: f64,
    poop_due_s: f64,
    pooped: bool,
    /// The park stay is done on this walk.
    stayed: bool,
    bark_ready_at: f64,
    flip_ready_at: f64,
    slide_ready_at: f64,
    /// Since the ground was last read, s, and whether it fell steeply on park grass then.
    slope_read_s: f64,
    on_slope: bool,
    /// This dog's keyed draws so far.
    draws: u32,
    audio_events: u32,
    puddle: Option<(P2, f64)>,
    droppings: Option<(P2, f64)>,
}

/// What a dog is about, beyond its next step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum DogErrand {
    #[default]
    None,
    /// A pee spot ahead: the owner walks on until level with it (`waiting` false), then waits
    /// while the dog goes to `stance`, turns to `yaw` (the spot on its left) and pees.
    Pee { spot: P2, stance: P2, yaw: f64, path: P2, waiting: bool, t: f64 },
    /// The owner has stopped; the dog settles, then squats.
    Poop { t: f64 },
    /// The owner waits at the park `left_s` more; the dog poops there at `poop_at_s` left if
    /// it has not on this walk.
    Stay { left_s: f64, poop_at_s: f64 },
    /// The owner waits while the dog slides from `from`, the clip's travel times `scale`.
    Slide { from: P2, scale: f64 },
}

impl DogMind {
    pub fn action(&self) -> DogAction {
        self.action
    }

    /// Seconds since the action began.
    pub fn elapsed_s(&self) -> f64 {
        self.elapsed_s
    }

    /// Whether the owner waits for the dog: on the way to a pee spot, while it plays a one-shot
    /// clip (Bark, Pee, Poop, Flip, SlideDown), at the park.
    pub fn owner_waits(&self) -> bool {
        self.owner_hold
    }

    /// What the action is aimed at, plan metres (`DogState::target`).
    pub fn target(&self) -> Option<P2> {
        self.target
    }

    /// The latest puddle and droppings: plan metres, sim time (`DogState`).
    pub fn marks(&self) -> [Option<(P2, f64)>; 2] {
        [self.puddle, self.droppings]
    }

    /// The bark and other sound flags of this step (`AUDIO_EVENT_DOG_BARK`).
    pub fn audio_events(&self) -> u32 {
        self.audio_events
    }

    /// The output record, positions relative to `origin`; `yaw` the dog's heading.
    pub fn state(&self, yaw: f64, origin: [f64; 2]) -> DogState {
        let rel = |p: P2| [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32];
        let mark = |m: Option<(P2, f64)>| m.map(|(p, time)| DogMark { pos: rel(p), time });
        let aimed = !self.action.lasting() || self.target.is_some();
        DogState {
            action: self.action,
            elapsed_s: self.elapsed_s as f32,
            duration_s: self.action.clip_s(),
            target: self.target.map(rel),
            target_yaw: if aimed { self.target_yaw as f32 } else { yaw as f32 },
            puddle: mark(self.puddle),
            droppings: mark(self.droppings),
        }
    }

    fn set_action(&mut self, action: DogAction) {
        if action != self.action {
            self.action = action;
            self.elapsed_s = 0.0;
            self.gait_s = 0.0;
        }
    }

    fn draw(&mut self, seed: u32, walker: u32, salt: &str) -> f64 {
        self.draws = self.draws.wrapping_add(1);
        Key::new().int(u64::from(seed)).str("-dog-").int(u64::from(walker)).sep().str(salt).int(u64::from(self.draws)).draw()
    }

    /// The squat begins: the droppings fall behind the dog.
    fn begin_poop(&mut self, pos: P2, yaw: f64, time: f64) {
        let (fs, fc) = yaw.sin_cos();
        let drop = [pos[0] - fs * DOG_POOP_DROP_BACK_M, pos[1] - fc * DOG_POOP_DROP_BACK_M];
        self.set_action(DogAction::Poop);
        self.target = Some(drop);
        self.target_yaw = yaw;
        self.droppings = Some((drop, time + DOG_POOP_DROP_AT_S));
    }

    /// The walk is over (the owner went in or drove off, or the dog stays at home).
    fn end_walk(&mut self) {
        self.on_walk = false;
        self.errand = DogErrand::None;
        self.owner_hold = false;
        self.owner_still_s = 0.0;
        self.target = None;
        self.on_slope = false;
        if self.action != DogAction::Idle {
            self.action = DogAction::Idle;
            self.elapsed_s = 0.0;
        }
    }
}

/// The pee spots on a grid.
#[derive(Clone, Debug, Default)]
struct DogSpots {
    cells: HashMap<(i32, i32), Vec<P2>>,
    count: usize,
}

impl DogSpots {
    fn cell(p: P2) -> (i32, i32) {
        ((p[0] / DOG_SPOT_CELL_M).floor() as i32, (p[1] / DOG_SPOT_CELL_M).floor() as i32)
    }

    fn new(spots: Vec<P2>) -> Self {
        let mut s = DogSpots::default();
        for p in spots.into_iter().filter(|p| p[0].is_finite() && p[1].is_finite()) {
            s.cells.entry(Self::cell(p)).or_default().push(p);
            s.count += 1;
        }
        s
    }

    /// The nearest spot ahead of `from` along the unit heading `path` that qualifies
    /// (`DOG_PEE_AHEAD_M` ahead, `DOG_PEE_SIDE_M` to the side).
    fn ahead(&self, from: P2, path: P2) -> Option<P2> {
        let reach = DOG_PEE_AHEAD_M[1] + DOG_PEE_SIDE_M[1];
        let c0 = Self::cell([from[0] - reach, from[1] - reach]);
        let c1 = Self::cell([from[0] + reach, from[1] + reach]);
        let mut best: Option<(P2, f64)> = None;
        for cx in c0.0..=c1.0 {
            for cz in c0.1..=c1.1 {
                for &p in self.cells.get(&(cx, cz)).into_iter().flatten() {
                    let rel = [p[0] - from[0], p[1] - from[1]];
                    let along = rel[0] * path[0] + rel[1] * path[1];
                    let side = (rel[0] * path[1] - rel[1] * path[0]).abs();
                    if !(DOG_PEE_AHEAD_M[0]..=DOG_PEE_AHEAD_M[1]).contains(&along)
                        || !(DOG_PEE_SIDE_M[0]..=DOG_PEE_SIDE_M[1]).contains(&side)
                    {
                        continue;
                    }
                    if best.is_none_or(|(b, ba)| along < ba || (along == ba && (p[0], p[1]) < (b[0], b[1]))) {
                        best = Some((p, along));
                    }
                }
            }
        }
        best.map(|(p, _)| p)
    }
}

/// What a stepping dog reads of the world.
struct DogWorld<'a> {
    seed: u32,
    places: &'a PlaceIndex,
    spots: &'a DogSpots,
    ground: Option<&'a DogGroundFn>,
    /// Every walking dog: walker id, position at the start of the step.
    dogs: &'a [(u32, P2)],
    calls: &'a [P2],
    player: Option<P2>,
}

/// Whether a dog walks with its owner on this leg (as `update_companion_dog`).
fn dog_owner_on_foot(leg: &CitizenLeg) -> bool {
    !matches!(
        leg,
        CitizenLeg::InsidePortal { .. }
            | CitizenLeg::InVenue { .. }
            | CitizenLeg::Driving { .. }
            | CitizenLeg::PullOutCar { .. }
            | CitizenLeg::ParkingCar { .. }
    )
}

fn dog_range(r: [f64; 2], u: f64) -> f64 {
    r[0] + (r[1] - r[0]) * u
}

/// A body's left as a unit vector (the dog model's +X), for heading `yaw` (`atan2(dx, dz)`).
fn dog_left(yaw: f64) -> P2 {
    let (s, c) = yaw.sin_cos();
    [c, -s]
}

fn smootherstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// The SlideDown clip's travel `t` s in, m, as the dog model's `slide_path`: it sits 0.95 s,
/// shuffles 0.10 m to the edge in 0.30 s, slides 1 m down a 25 degree ramp from 0.25 m/s
/// (friction 0.3), then runs out on the flat braking at 0.55 g: 1.29 m in all by 2.58 s.
fn dog_slide_travel_m(t: f64) -> f64 {
    let slope = 25f64.to_radians();
    let (t_go, t_tip, mu, v_in, edge) = (0.95, 0.30, 0.30, 0.25, 0.10);
    if t < t_go {
        return 0.0;
    }
    if t < t_go + t_tip {
        return edge * smootherstep((t - t_go) / t_tip);
    }
    let a = 9.81 * (slope.sin() - mu * slope.cos());
    let tt = t - t_go - t_tip;
    let s = v_in * tt + 0.5 * a * tt * tt;
    if s < 1.0 {
        return edge + s * slope.cos();
    }
    let t_end = (-v_in + (v_in * v_in + 2.0 * a).sqrt()) / a;
    let v0 = v_in + a * t_end;
    let dec = 9.81 * 0.55;
    let t2 = (tt - t_end).min(v0 / dec);
    edge + slope.cos() + v0 * t2 - 0.5 * dec * t2 * t2
}

/// (`LifeSim::enable_dogs`) Step a companion dog: its errand, a bark, poop, pee, park stay,
/// slide or flip, then its move on the leash (never past `DOG_REACH_M` from its owner) and
/// its gait. Off the walk it waits at its owner's side as `update_companion_dog` has it.
fn step_companion_dog(cit: &mut Citizen, w: &DogWorld, counts: &mut [u64; 9], time: f64, dt: f64) {
    let owner = cit.pos;
    let owner_yaw = cit.yaw;
    let owner_speed = cit.speed;
    let max_dog_spd = (cit.cruise_speed * 1.45).clamp(1.6, 3.2);
    let on_foot = dog_owner_on_foot(&cit.leg);
    let (walking, kerb_or_crossing, crossing, goal, purpose) = match &cit.leg {
        CitizenLeg::Walking { goal, purpose, kerb_wait, crossing_leg, .. } => {
            (true, kerb_wait.is_some() || crossing_leg.is_some(), crossing_leg.is_some(), *goal, Some(*purpose))
        }
        _ => (false, false, false, owner, None),
    };
    let block = cit.schedule.get(cit.active_block).copied();
    let Some(dog) = &mut cit.dog else {
        return;
    };
    let walker = dog.walker_id;
    let m = &mut dog.mind;
    m.audio_events = AUDIO_EVENT_NONE;
    if !dog.active || !on_foot {
        dog.pos = [owner[0] + 0.55, owner[1] + 0.55];
        dog.speed = 0.0;
        m.end_walk();
        return;
    }
    if !m.on_walk {
        m.on_walk = true;
        m.walk_this_s = 0.0;
        m.pooped = false;
        m.stayed = false;
        m.poop_due_s = dog_range(DOG_POOP_AFTER_S, m.draw(w.seed, walker, "poop"));
        if m.pee_due_s <= 0.0 {
            m.pee_due_s = dog_range(DOG_PEE_EVERY_S, m.draw(w.seed, walker, "pee"));
        }
    }
    m.elapsed_s += dt;
    m.gait_s += dt;
    let action_before = m.action;

    // The owner's own stillness (not waiting on this dog's errand), and the walking time.
    let waits_for_dog = matches!(m.errand, DogErrand::Pee { waiting: true, .. } | DogErrand::Poop { .. } | DogErrand::Slide { .. })
        || !m.action.lasting();
    if owner_speed <= 0.05 && !waits_for_dog {
        m.owner_still_s += dt;
    } else {
        m.owner_still_s = 0.0;
    }
    let footway = walking && !kerb_or_crossing;
    if footway && owner_speed > 0.3 && !m.owner_hold {
        m.walk_s += dt;
        m.walk_this_s += dt;
    }

    // 1. A one-shot that has played its clip ends.
    if !m.action.lasting() && m.elapsed_s >= f64::from(m.action.clip_s()) {
        match m.action {
            DogAction::Pee => {
                m.errand = DogErrand::None;
                m.walk_s = 0.0;
                m.pee_want_s = 0.0;
                m.pee_due_s = dog_range(DOG_PEE_EVERY_S, m.draw(w.seed, walker, "pee"));
            }
            DogAction::Poop => {
                m.pooped = true;
                if matches!(m.errand, DogErrand::Poop { .. }) {
                    m.errand = DogErrand::None;
                }
            }
            DogAction::SlideDown => {
                m.errand = DogErrand::None;
                m.slide_ready_at = time + DOG_SLIDE_GAP_S;
            }
            DogAction::Flip => m.flip_ready_at = time + DOG_FLIP_GAP_S,
            _ => {}
        }
        m.target = None;
        m.set_action(DogAction::Idle);
        m.gait_s = DOG_GAIT_DWELL_S;
    }

    // 2. An owner who left the walk (a door, a car, a fright) waits for nothing.
    if !walking && m.errand != DogErrand::None {
        m.errand = DogErrand::None;
        if matches!(m.action, DogAction::Pee | DogAction::Poop | DogAction::SlideDown) {
            m.set_action(DogAction::Idle);
            m.gait_s = DOG_GAIT_DWELL_S;
        }
        if m.action.lasting() {
            m.target = None;
        }
    }

    let (ps, pc) = owner_yaw.sin_cos();
    let path = [ps, pc];
    let heel = [owner[0] + ps * 0.45 + pc * 0.85, owner[1] + pc * 0.45 - ps * 0.85];

    // 3. The errand under way.
    match m.errand {
        DogErrand::Pee { spot, stance, yaw, path: pdir, waiting: false, t } => {
            // The owner walks on until level with the spot, then stops beside it.
            let rel = [spot[0] - owner[0], spot[1] - owner[1]];
            let along = rel[0] * pdir[0] + rel[1] * pdir[1];
            let side = (rel[0] * pdir[1] - rel[1] * pdir[0]).abs();
            let t = t + dt;
            if kerb_or_crossing || side > DOG_PEE_SIDE_M[1] + 0.5 || along < -1.0 || t > 15.0 {
                m.errand = DogErrand::None;
                m.target = None;
            } else {
                let waiting = along <= 0.15;
                m.errand = DogErrand::Pee { spot, stance, yaw, path: pdir, waiting, t: if waiting { 0.0 } else { t } };
            }
        }
        DogErrand::Pee { spot, stance, yaw, path: pdir, waiting: true, t } if m.action != DogAction::Pee => {
            if t + dt > 8.0 {
                m.errand = DogErrand::None;
                m.target = None;
            } else {
                m.errand = DogErrand::Pee { spot, stance, yaw, path: pdir, waiting: true, t: t + dt };
            }
        }
        DogErrand::Poop { t } if m.action != DogAction::Poop => {
            let t = t + dt;
            m.errand = DogErrand::Poop { t };
            if (dog.speed < 0.05 && t > 0.5) || t > 4.0 {
                m.begin_poop(dog.pos, dog.yaw, time);
            }
        }
        DogErrand::Stay { left_s, poop_at_s } => {
            let left_s = left_s - dt;
            m.errand = DogErrand::Stay { left_s, poop_at_s };
            if !m.pooped && left_s <= poop_at_s && m.action.lasting() {
                m.begin_poop(dog.pos, dog.yaw, time);
            } else if left_s <= 0.0 && m.action.lasting() {
                m.errand = DogErrand::None;
            }
        }
        _ => {}
    }

    // 4. A bark: at another dog, the player or a call, when free and quiet long enough, and
    // not in the road (the owner stops while it barks).
    let errand_busy =
        matches!(m.errand, DogErrand::Pee { waiting: true, .. } | DogErrand::Poop { .. } | DogErrand::Slide { .. });
    if m.action.lasting() && !errand_busy && !crossing && time >= m.bark_ready_at {
        let at = dog.pos;
        let mut source: Option<(f64, P2)> = None;
        let mut consider = |p: P2, r: f64| {
            let d = geom::hypot(p[0] - at[0], p[1] - at[1]);
            if d <= r && source.is_none_or(|s| d < s.0) {
                source = Some((d, p));
            }
        };
        for &(id, p) in w.dogs {
            if id != walker {
                consider(p, DOG_BARK_DOG_M);
            }
        }
        if let Some(p) = w.player {
            consider(p, DOG_BARK_PLAYER_M);
        }
        for &p in w.calls {
            consider(p, DOG_BARK_CALL_M);
        }
        if let Some((_, src)) = source {
            m.set_action(DogAction::Bark);
            m.target = Some(src);
            m.target_yaw = (src[0] - at[0]).atan2(src[1] - at[1]);
            m.audio_events |= AUDIO_EVENT_DOG_BARK;
            m.bark_ready_at = time + dog_range(DOG_BARK_COOLDOWN_S, m.draw(w.seed, walker, "bark"));
        }
    }

    // 5. A new errand or one-shot, when free.
    if m.errand == DogErrand::None && m.action.lasting() {
        let striding = footway && owner_speed > 0.5;
        let park_goal = match purpose {
            Some(WalkPurpose::ToPlace(pid)) => w.places.get(pid).is_some_and(|p| p.kind == PlaceKind::ParkPlaza),
            _ => false,
        };
        if striding && !m.pooped && m.walk_this_s >= m.poop_due_s {
            m.errand = DogErrand::Poop { t: 0.0 };
        } else if striding && m.walk_s >= m.pee_due_s && w.spots.count > 0 {
            m.pee_want_s += dt;
            if let Some(spot) = w.spots.ahead(owner, path) {
                // Side-on, the spot by the lifted left hind leg: face along the path with the
                // spot on the left, or back along it with the spot on the right.
                let l = dog_left(owner_yaw);
                let on_left = (spot[0] - owner[0]) * l[0] + (spot[1] - owner[1]) * l[1] > 0.0;
                let yaw = if on_left { owner_yaw } else { normalize_angle(owner_yaw + std::f64::consts::PI) };
                let (fs, fc) = yaw.sin_cos();
                let l = dog_left(yaw);
                let stance = [
                    spot[0] - l[0] * DOG_PEE_SPOT_LEFT_M + fs * DOG_PEE_SPOT_BACK_M,
                    spot[1] - l[1] * DOG_PEE_SPOT_LEFT_M + fc * DOG_PEE_SPOT_BACK_M,
                ];
                m.errand = DogErrand::Pee { spot, stance, yaw, path, waiting: false, t: 0.0 };
                m.target = Some(spot);
                m.target_yaw = yaw;
            } else if m.pee_want_s > DOG_PEE_GIVE_UP_S {
                m.walk_s = 0.0;
                m.pee_want_s = 0.0;
                m.pee_due_s = dog_range(DOG_PEE_EVERY_S, m.draw(w.seed, walker, "pee"));
            }
        } else if walking && park_goal && !m.stayed && geom::hypot(goal[0] - owner[0], goal[1] - owner[1]) <= DOG_PARK_STOP_M {
            let stay = dog_range(DOG_PARK_STAY_S, m.draw(w.seed, walker, "stay"));
            let poop_at_s =
                if m.pooped { f64::NEG_INFINITY } else { stay * dog_range([0.35, 0.8], m.draw(w.seed, walker, "stay-poop")) };
            m.errand = DogErrand::Stay { left_s: stay, poop_at_s };
            m.stayed = true;
        } else if let Some(ground) = w.ground.filter(|_| footway && dog.speed > 0.5 && time >= m.slide_ready_at) {
            m.slope_read_s += dt;
            if m.slope_read_s >= DOG_SLOPE_EVERY_S {
                m.slope_read_s = 0.0;
                let ahead = [dog.pos[0] + ps * DOG_SLIDE_PROBE_M, dog.pos[1] + pc * DOG_SLIDE_PROBE_M];
                m.on_slope = match (ground(dog.pos), ground(ahead)) {
                    (Some(g0), Some(g1)) if g0.park_grass && g1.park_grass => {
                        (g0.height - g1.height).atan2(DOG_SLIDE_PROBE_M).to_degrees() > DOG_SLIDE_FALL_DEG
                    }
                    _ => false,
                };
            }
            if m.on_slope && m.draw(w.seed, walker, "slide") < dt / DOG_SLIDE_MEAN_S {
                m.on_slope = false;
                // Down the fall along the path, as far as the leash lets it from where it is.
                let rel = [dog.pos[0] - owner[0], dog.pos[1] - owner[1]];
                let b = rel[0] * ps + rel[1] * pc;
                let room = (DOG_REACH_M - 0.05).powi(2) - (rel[0] * rel[0] + rel[1] * rel[1]);
                let travel = if room > 0.0 { -b + (b * b + room).sqrt() } else { 0.0 };
                let full = dog_slide_travel_m(f64::from(DogAction::SlideDown.clip_s()));
                m.errand = DogErrand::Slide { from: dog.pos, scale: (travel / full).clamp(0.0, 1.0) };
                m.set_action(DogAction::SlideDown);
                m.target = None;
                m.target_yaw = owner_yaw;
            }
        }
    }

    // 6. A flip, rarely, while the owner idles at the park.
    let park_idle = m.owner_still_s > DOG_CROUCH_AFTER_S
        && (matches!(m.errand, DogErrand::Stay { .. })
            || block.is_some_and(|b| {
                b.place_kind == PlaceKind::ParkPlaza
                    && w.places.get(b.place_id).is_some_and(|p| {
                        geom::hypot(p.door.pos[0] - owner[0], p.door.pos[1] - owner[1]) <= DOG_PARK_NEAR_M
                    })
            }));
    if park_idle
        && matches!(m.action, DogAction::Idle | DogAction::Crouch)
        && time >= m.flip_ready_at
        && m.draw(w.seed, walker, "flip") < dt / DOG_FLIP_MEAN_S
    {
        m.set_action(DogAction::Flip);
        m.target = None;
        m.target_yaw = dog.yaw;
    }

    // 7. The move.
    let prev = dog.pos;
    let to_spot = match m.errand {
        DogErrand::Pee { spot, stance, yaw, waiting: true, .. } if m.action != DogAction::Pee => Some((spot, stance, yaw)),
        _ => None,
    };
    if m.action == DogAction::SlideDown {
        if let DogErrand::Slide { from, scale } = m.errand {
            let (fs, fc) = m.target_yaw.sin_cos();
            let x = dog_slide_travel_m(m.elapsed_s) * scale;
            dog.pos = [from[0] + fs * x, from[1] + fc * x];
            dog.yaw = m.target_yaw;
        }
    } else if !m.action.lasting() {
        // Bark, Pee, Poop, Flip: in place, turning to the action's heading.
        let dyaw = normalize_angle(m.target_yaw - dog.yaw);
        dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -6.5 * dt, 6.5 * dt));
    } else if let Some((spot, stance, yaw)) = to_spot {
        // To the spot: walk up, then turn side-on and lift the leg.
        let dx = stance[0] - dog.pos[0];
        let dz = stance[1] - dog.pos[1];
        let d = dx.hypot(dz);
        if d > 0.04 {
            let step = ((d * 3.0).min(1.2) * dt).min(d);
            dog.pos = [dog.pos[0] + dx * step / d, dog.pos[1] + dz * step / d];
            let dyaw = normalize_angle(dx.atan2(dz) - dog.yaw);
            dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -6.5 * dt, 6.5 * dt));
        } else {
            dog.pos = stance;
            let dyaw = normalize_angle(yaw - dog.yaw);
            dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -4.0 * dt, 4.0 * dt));
            if normalize_angle(yaw - dog.yaw).abs() < 0.08 {
                dog.yaw = yaw;
                m.set_action(DogAction::Pee);
                m.target = Some(spot);
                m.target_yaw = yaw;
                let foot = [spot[0] + (stance[0] - spot[0]) * 0.25, spot[1] + (stance[1] - spot[1]) * 0.25];
                m.puddle = Some((foot, time + DOG_PEE_STREAM_AT_S));
            }
        }
    } else {
        // Heel, a little ahead and beside the owner (as `update_companion_dog`).
        let dx = heel[0] - dog.pos[0];
        let dz = heel[1] - dog.pos[1];
        let d = dx.hypot(dz);
        if d > 8.0 {
            dog.pos = heel;
            dog.yaw = owner_yaw;
        } else if d > 0.16 {
            let spd = (d * 3.0).min(max_dog_spd);
            let step = (spd * dt).min(d);
            dog.pos = [dog.pos[0] + dx * step / d, dog.pos[1] + dz * step / d];
            let dyaw = normalize_angle(dx.atan2(dz) - dog.yaw);
            dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -6.5 * dt, 6.5 * dt));
        } else {
            let dyaw = normalize_angle(owner_yaw - dog.yaw);
            dog.yaw = normalize_angle(dog.yaw + js_clamp(dyaw, -4.0 * dt, 4.0 * dt));
        }
    }

    // 8. The leash: never past reach. A bark or flip the owner pulls the dog out of (they
    // left the walk: a fright, a door) ends.
    let rx = dog.pos[0] - owner[0];
    let rz = dog.pos[1] - owner[1];
    let r = rx.hypot(rz);
    if r > DOG_REACH_M {
        dog.pos = [owner[0] + rx / r * DOG_REACH_M, owner[1] + rz / r * DOG_REACH_M];
        if matches!(m.action, DogAction::Bark | DogAction::Flip) {
            m.target = None;
            m.set_action(DogAction::Walk);
        }
    }
    let moved = geom::hypot(dog.pos[0] - prev[0], dog.pos[1] - prev[1]);
    dog.speed = moved / dt.max(1e-6);
    if moved > 1e-6 {
        dog.gait += std::f64::consts::PI * (dog.speed * 2.4).clamp(1.5, 6.0) * dt;
    }
    m.gait_speed += (dog.speed - m.gait_speed) * (1.0 - (-dt / DOG_GAIT_SMOOTH_S).exp());

    // 9. The gait when no one-shot plays: by speed with hysteresis, Crouch while the owner stands.
    if m.action.lasting() {
        let spd = m.gait_speed;
        let next = if spd > DOG_RUN_ENTER_MPS || (m.action == DogAction::Run && spd >= DOG_RUN_EXIT_MPS) {
            DogAction::Run
        } else if spd > DOG_WALK_ENTER_MPS || (matches!(m.action, DogAction::Walk | DogAction::Run) && spd >= DOG_WALK_EXIT_MPS) {
            DogAction::Walk
        } else if m.owner_still_s > DOG_CROUCH_AFTER_S {
            DogAction::Crouch
        } else {
            DogAction::Idle
        };
        let dwell_ok = m.gait_s >= DOG_GAIT_DWELL_S || next == DogAction::Crouch || m.action == DogAction::Crouch;
        if next != m.action && dwell_ok {
            m.set_action(next);
        }
    }

    // 10. Whether the owner waits for the dog (an errand, or any one-shot clip, so it plays
    // whole); the action begun this step, counted.
    m.owner_hold = matches!(
        m.errand,
        DogErrand::Pee { waiting: true, .. } | DogErrand::Poop { .. } | DogErrand::Stay { .. } | DogErrand::Slide { .. }
    ) || !m.action.lasting();
    if m.action != action_before {
        counts[m.action as usize] += 1;
    }
}

pub(crate) fn active_schedule_block(schedule: &[ScheduleBlock], hour: f64) -> usize {
    if schedule.is_empty() {
        return 0;
    }
    let h = if hour.is_finite() { ((hour % 24.0) + 24.0) % 24.0 } else { 12.0 };
    let mut best = 0usize;
    for (i, b) in schedule.iter().enumerate() {
        if b.start_hour <= h + 1e-6 {
            best = i;
        }
    }
    best
}

fn crosswalk_clear_of_player_vehicle(
    player_vehicle: Option<TrafficObstacle>,
    from: P2,
    to: P2,
    _crossing_s: f64,
) -> bool {
    let Some(pv) = player_vehicle else {
        return true;
    };
    let mx = (from[0] + to[0]) * 0.5;
    let mz = (from[1] + to[1]) * 0.5;
    let half_span = geom::hypot(to[0] - from[0], to[1] - from[1]) * 0.5;
    let dx = mx - pv.pos[0];
    let dz = mz - pv.pos[1];
    let range = geom::hypot(dx, dz);
    if range <= MIN_BUMPER_GAP * 2.5 {
        return false;
    }
    let (fx, fz) = pv.yaw.sin_cos();
    let lon = dx * fx + dz * fz;
    let miss = (dx * fz - dz * fx).abs();
    if lon > 0.0 && lon < CROSSING_GAP_M && miss <= half_span + CROSSING_MISS_MARGIN_M {
        return false;
    }
    true
}

fn crosswalk_clear_of_fleet(fleet: &Fleet, from: P2, to: P2, crossing_s: f64) -> bool {
    let mx = (from[0] + to[0]) * 0.5;
    let mz = (from[1] + to[1]) * 0.5;
    let half_span = geom::hypot(to[0] - from[0], to[1] - from[1]) * 0.5;
    for (k, &spd) in fleet.spd.iter().enumerate() {
        if spd <= 1.0 || fleet.level[k] != 0 {
            continue;
        }
        let dx = mx - fleet.x[k];
        let dz = mz - fleet.z[k];
        let range = geom::hypot(dx, dz);
        if range <= MIN_BUMPER_GAP * 2.0 {
            return false;
        }
        let (fx, fz) = fleet.yaw[k].sin_cos();
        let closing = (dx * fx + dz * fz) / range.max(1e-6) * spd;
        if closing <= 0.5 {
            continue;
        }
        let miss = (dx * fz - dz * fx).abs();
        if miss > half_span + CROSSING_MISS_MARGIN_M {
            continue;
        }
        if range / closing <= crossing_s + 2.0 || range <= CROSSING_GAP_M {
            return false;
        }
    }
    true
}

/// Relaxed unsignalized crosswalk safety check used only after waiting longer than
/// `kerb_wait_max_s`: ensures no vehicle is occupying the crosswalk or approaching within
/// its physical braking distance, allowing a patient pedestrian to step out when distant
/// vehicles have ample room to yield.
fn crosswalk_clear_of_imminent_fleet(fleet: &Fleet, from: P2, to: P2) -> bool {
    let mx = (from[0] + to[0]) * 0.5;
    let mz = (from[1] + to[1]) * 0.5;
    let half_span = geom::hypot(to[0] - from[0], to[1] - from[1]) * 0.5;
    for (k, &spd) in fleet.spd.iter().enumerate() {
        if fleet.level[k] != 0 {
            continue;
        }
        let dx = mx - fleet.x[k];
        let dz = mz - fleet.z[k];
        let range = geom::hypot(dx, dz);
        if range <= MIN_BUMPER_GAP * 2.5 {
            return false;
        }
        if spd <= 1.0 {
            continue;
        }
        let (fx, fz) = fleet.yaw[k].sin_cos();
        let closing = (dx * fx + dz * fz) / range.max(1e-6) * spd;
        if closing <= 0.5 {
            continue;
        }
        let miss = (dx * fz - dz * fx).abs();
        if miss > half_span + CROSSING_MISS_MARGIN_M {
            continue;
        }
        let brake_d = spd * spd / (2.0 * DECEL) + 5.0;
        if range <= brake_d.max(10.0) {
            return false;
        }
    }
    true
}

/// Forward gap to a pedestrian measured along the actual curved lane polyline `[start_arc .. start_arc + max_ahead]`,
/// returning `Some(gap)` only when the pedestrian lies inside the lane's lateral corridor.
#[allow(clippy::too_many_arguments)]
fn lane_corridor_ped_gap(
    pts: &[P2],
    cum: &[f64],
    start_arc: f64,
    arc_offset: f64,
    max_ahead: f64,
    car_len: f64,
    lat_lim: f64,
    ped_pos: P2,
    ped_r: f64,
) -> Option<f64> {
    if pts.len() < 2 || cum.len() < pts.len() || max_ahead <= 0.0 {
        return None;
    }
    let end_arc = start_arc + max_ahead;
    let mut best: Option<f64> = None;
    for k in 0..(pts.len() - 1) {
        let c0 = cum[k];
        let c1 = cum[k + 1];
        if c1 < start_arc || c0 > end_arc {
            continue;
        }
        let seg_len = c1 - c0;
        if seg_len <= 1e-6 {
            continue;
        }
        let ax = pts[k][0];
        let az = pts[k][1];
        let bx = pts[k + 1][0];
        let bz = pts[k + 1][1];
        let sx = bx - ax;
        let sz = bz - az;
        let t = (((ped_pos[0] - ax) * sx + (ped_pos[1] - az) * sz) / (seg_len * seg_len)).clamp(0.0, 1.0);
        let proj_arc = c0 + t * seg_len;
        let lon = arc_offset + (proj_arc - start_arc);
        if lon <= car_len * 0.35 || lon > arc_offset + max_ahead {
            continue;
        }
        let lat = geom::hypot(ped_pos[0] - (ax + sx * t), ped_pos[1] - (az + sz * t));
        if lat <= lat_lim {
            // Bumper-to-capsule clearance directly matching `Fleet`'s `PERSON_STOP_MARGIN_M`.
            let g = (lon - car_len * 0.5 - ped_r).max(0.0);
            best = Some(best.map_or(g, |b| b.min(g)));
        }
    }
    best
}

/// (`--npc-behavior`) Project real `+0.20, +0.40, +0.60 s` world XZ trajectory offsets
/// relative to `c.pos` from the citizen's actual active leg, footway route, or interior
/// nav path plus their signed anticipatory lateral sidestep (`sidestep_bias`).
fn compute_future_offsets(net: &Network, c: &Citizen, sidestep_bias: f32) -> [[f32; 2]; 3] {
    const HORIZONS: [f64; 3] = [0.20, 0.40, 0.60];
    match &c.leg {
        CitizenLeg::InsidePortal { .. }
        | CitizenLeg::Driving { .. }
        | CitizenLeg::PullOutCar { .. }
        | CitizenLeg::ParkingCar { .. } => [[f32::NAN; 2]; 3],
        CitizenLeg::UnlockCar { .. }
        | CitizenLeg::EnterCar { .. }
        | CitizenLeg::ExitCar { .. }
        | CitizenLeg::LockCar { .. }
        | CitizenLeg::EnterBuilding { .. } => [[0.0, 0.0]; 3],
        CitizenLeg::Walking {
            goal,
            route,
            step_idx,
            footway,
            arc,
            dir,
            kerb_wait,
            crossing_leg,
            ..
        } => {
            if kerb_wait.is_some() || c.last_social.hold_position {
                return [[0.0, 0.0]; 3];
            }
            let spd = c.speed.max(0.0);
            if spd < 0.03 && sidestep_bias.abs() < 0.05 {
                return [[0.0, 0.0]; 3];
            }
            let (fs, fc) = c.yaw.sin_cos();
            let right_x = -fc;
            let right_z = fs;

            if let Some((from, to, prog, total)) = *crossing_leg {
                let len = total.max(1e-3);
                let ux = (to[0] - from[0]) / len;
                let uz = (to[1] - from[1]) / len;
                let mut out = [[0.0_f32; 2]; 3];
                for (i, &t) in HORIZONS.iter().enumerate() {
                    let p = (prog + spd * t).min(len);
                    let fx = from[0] + ux * p;
                    let fz = from[1] + uz * p;
                    out[i] = [(fx - c.pos[0]) as f32, (fz - c.pos[1]) as f32];
                }
                return out;
            }

            if let Some(r) = route {
                if let Some(step) = r.steps.get(*step_idx) {
                    if let Some(fw) = net
                        .footways
                        .get(*footway as usize)
                        .filter(|f| f.alive && f.pts.len() >= 2)
                    {
                        let (base_x, base_z, _, _, _) =
                            geom::at_arc(&fw.pts, &fw.cum, clamp_arc(*arc, fw.length));
                        let off_x = base_x - c.pos[0];
                        let off_z = base_z - c.pos[1];
                        let off_d = off_x.hypot(off_z);
                        let mut out = [[0.0_f32; 2]; 3];
                        for (i, &t) in HORIZONS.iter().enumerate() {
                            let mut rem_d = spd * t;
                            let mut s_idx = *step_idx;
                            let mut cur_fw = fw;
                            let mut cur_arc = *arc;
                            let mut cur_dir = *dir;
                            let mut cur_exit = step.exit_arc;
                            let mut fx = base_x;
                            let mut fz = base_z;
                            for _ in 0..4 {
                                let avail = ((cur_exit - cur_arc) * f64::from(cur_dir)).max(0.0);
                                if rem_d <= avail || s_idx + 1 >= r.steps.len() {
                                    let next_arc = clamp_arc(
                                        cur_arc + f64::from(cur_dir) * rem_d.min(avail),
                                        cur_fw.length,
                                    );
                                    let (px, pz, _, _, _) = geom::at_arc(&cur_fw.pts, &cur_fw.cum, next_arc);
                                    fx = px;
                                    fz = pz;
                                    break;
                                }
                                rem_d -= avail;
                                s_idx += 1;
                                let next_step = &r.steps[s_idx];
                                if next_step.transition == FootTransition::Cross {
                                    // Anticipate kerb stop before crossing!
                                    let (px, pz, _, _, _) = geom::at_arc(
                                        &cur_fw.pts,
                                        &cur_fw.cum,
                                        clamp_arc(cur_exit, cur_fw.length),
                                    );
                                    fx = px;
                                    fz = pz;
                                    break;
                                }
                                if let Some(nfw) = net
                                    .footways
                                    .get(next_step.footway as usize)
                                    .filter(|f| f.alive && f.pts.len() >= 2)
                                {
                                    cur_fw = nfw;
                                    cur_arc = next_step.enter_arc;
                                    cur_dir = next_step.dir;
                                    cur_exit = next_step.exit_arc;
                                    let (px, pz, _, _, _) = geom::at_arc(
                                        &cur_fw.pts,
                                        &cur_fw.cum,
                                        clamp_arc(cur_arc, cur_fw.length),
                                    );
                                    fx = px;
                                    fz = pz;
                                } else {
                                    break;
                                }
                            }
                            // Combine along-footway progression with gradual convergence from doorway offset
                            // and signed lateral sidestep so offsets never jump instantaneously to centerline.
                            let pull_frac = if off_d > 1e-4 {
                                (0.45 * spd * t / off_d).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let lat = f64::from(sidestep_bias) * (0.45 * (t / 0.60));
                            let mut dx = (fx - base_x) + off_x * pull_frac + right_x * lat;
                            let mut dz = (fz - base_z) + off_z * pull_frac + right_z * lat;
                            let max_r = (spd.max(0.2) * t + 0.65).min(3.5);
                            let mag = dx.hypot(dz);
                            if mag > max_r && mag > 1e-6 {
                                let s = max_r / mag;
                                dx *= s;
                                dz *= s;
                            }
                            out[i] = [dx as f32, dz as f32];
                        }
                        return out;
                    }
                }
            }

            let dx = goal[0] - c.pos[0];
            let dz = goal[1] - c.pos[1];
            let heading = if dx.hypot(dz) > 0.1 { dx.atan2(dz) } else { c.yaw };
            crate::behavior::project_future_offsets_linear(c.pos, heading, spd, Some(*goal), sidestep_bias)
        }
        CitizenLeg::InVenue { nav_path, nav_idx, .. } => {
            let spd = c.speed.max(0.0);
            if spd < 0.03 || *nav_idx >= nav_path.len() {
                return [[0.0, 0.0]; 3];
            }
            let mut out = [[0.0_f32; 2]; 3];
            for (i, &t) in HORIZONS.iter().enumerate() {
                let mut rem = spd * t;
                let mut px = c.pos[0];
                let mut pz = c.pos[1];
                let mut k = *nav_idx;
                while k < nav_path.len() && rem > 1e-4 {
                    let wp = nav_path[k];
                    let dx = wp[0] - px;
                    let dz = wp[2] - pz;
                    let d = dx.hypot(dz);
                    if d <= rem {
                        px = wp[0];
                        pz = wp[2];
                        rem -= d;
                        k += 1;
                    } else {
                        px += dx / d * rem;
                        pz += dz / d * rem;
                        rem = 0.0;
                    }
                }
                out[i] = [(px - c.pos[0]) as f32, (pz - c.pos[1]) as f32];
            }
            out
        }
        CitizenLeg::ReactingToCrime { .. } | CitizenLeg::Visit(_) => {
            crate::behavior::project_future_offsets_linear(c.pos, c.yaw, c.speed, None, sidestep_bias)
        }
    }
}

/// Unit vector pointing from a sidewalk's centerline toward the building facade (`road_side * normal`).
/// The opposite vector `(-wx, -wz)` points toward the curb / street carriageway.
#[inline]
fn footway_wall_dir(fw: &crate::network::Footway) -> (f64, f64) {
    let side = if fw.road_side < 0 { -1.0 } else { 1.0 };
    let wx = fw.normal[0] * side;
    let wz = fw.normal[1] * side;
    let l = wx.hypot(wz);
    if l > 1e-6 {
        (wx / l, wz / l)
    } else {
        (0.0, 1.0)
    }
}

/// Pick a shelter awning standing spot beside `door_pos` spaced >= 0.90 m from other citizens
/// already sheltering or walking toward the same shelter doorway, standing slightly outward
/// along `door_normal` so sheltered pedestrians face the street/rain rather than brick walls.
fn pick_spaced_shelter_slot(citizens: &[Citizen], self_idx: usize, door_pos: P2, door_normal: P2) -> P2 {
    let nl = door_normal[0].hypot(door_normal[1]).max(1e-6);
    let nx = door_normal[0] / nl;
    let nz = door_normal[1] / nl;
    let tx = -nz;
    let tz = nx;
    let offsets = [0.0_f64, -1.05, 1.05, -2.10, 2.10, -3.15, 3.15];
    for &off in &offsets {
        let cand = [
            door_pos[0] + tx * off + nx * 0.35,
            door_pos[1] + tz * off + nz * 0.35,
        ];
        let crowded = citizens.iter().enumerate().any(|(j, o)| {
            if j == self_idx || !o.materialized {
                return false;
            }
            if geom::hypot(o.pos[0] - cand[0], o.pos[1] - cand[1]) < 0.90 {
                return true;
            }
            if let CitizenLeg::Walking { goal, .. } = o.leg {
                if geom::hypot(goal[0] - cand[0], goal[1] - cand[1]) < 0.90 {
                    return true;
                }
            }
            false
        });
        if !crowded {
            return cand;
        }
    }
    let idx_off = ((self_idx % 5) as f64 - 2.0) * 1.05;
    [
        door_pos[0] + tx * idx_off + nx * 0.35,
        door_pos[1] + tz * idx_off + nz * 0.35,
    ]
}

/// Compute a safe, walkable, unoccluded avoidance waypoint strictly AWAY from `threat`,
/// staying on the curb/walkable side of any nearby footway (never marching into building walls).
fn safe_avoid_goal_on_network(net: &Network, cur: P2, threat: P2) -> P2 {
    let away_x = cur[0] - threat[0];
    let away_z = cur[1] - threat[1];
    let cur_dist = away_x.hypot(away_z);
    let (ux, uz) = if cur_dist > 1e-4 {
        (away_x / cur_dist, away_z / cur_dist)
    } else {
        (1.0, 0.0)
    };

    if let Some(fp) = nearest_footway(net, cur, 18.0) {
        let fw = &net.footways[fp.footway as usize];
        let (_, _, tdx, tdz, _) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(fp.arc, fw.length));
        let (wdir_x, wdir_z) = footway_wall_dir(fw);
        let curb_x = -wdir_x;
        let curb_z = -wdir_z;
        let along_sign = if ux * tdx + uz * tdz >= 0.0 { 1.0 } else { -1.0 };

        // Prefer continuing away along the current sidewalk with a slight curb-side berth.
        let target_arc = (fp.arc + along_sign * 11.0).clamp(0.5, (fw.length - 0.5).max(0.5));
        let (gx, gz, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, target_arc);
        let cand = [gx + curb_x * 0.50, gz + curb_z * 0.50];
        if !net.occluded_2d(cur, cand)
            && geom::hypot(cand[0] - threat[0], cand[1] - threat[1]) > cur_dist + 0.5
        {
            return cand;
        }

        // If near the end of this footway block, check cross-street opposite sidewalk farther from threat.
        let mut best_cross: Option<(f64, P2)> = None;
        for &cid_fw in &fw.cross {
            if cid_fw == NONE {
                continue;
            }
            if let Some(cfw) = net.footways.get(cid_fw as usize).filter(|f| f.alive && f.pts.len() >= 2) {
                let mid_arc = (cfw.length * 0.5).clamp(0.0, cfw.length);
                let (cx, cz, _, _, _) = geom::at_arc(&cfw.pts, &cfw.cum, mid_arc);
                let d_threat = geom::hypot(cx - threat[0], cz - threat[1]);
                if d_threat > cur_dist + 1.0 && !net.occluded_2d(cur, [cx, cz]) {
                    if best_cross.is_none_or(|(bd, _)| d_threat > bd) {
                        best_cross = Some((d_threat, [cx, cz]));
                    }
                }
            }
        }
        if let Some((_, pt)) = best_cross {
            return pt;
        }
        return [gx, gz];
    }

    // Open ground (no footway within 18 m): step radially away without crossing any building occluder.
    for deg in [0.0_f64, 30.0, -30.0, 55.0, -55.0] {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        let rx = ux * c - uz * s;
        let rz = ux * s + uz * c;
        let cand = [cur[0] + rx * 10.0, cur[1] + rz * 10.0];
        if !net.occluded_2d(cur, cand) {
            return cand;
        }
    }
    [cur[0] + ux * 8.0, cur[1] + uz * 8.0]
}

/// Hard post-step sidewalk wall & building-occluder guard (`--npc-behavior`).
/// Prevents lateral avoidance from pushing a pedestrian into a building facade and prevents
/// retreating walkers from stepping closer to `retreat_from`.
fn clamp_sidewalk_and_walls(
    net: &Network,
    cur: P2,
    mut next: P2,
    fw_hint: Option<FootwayId>,
    retreat_from: Option<P2>,
    approach: Option<P2>,
) -> P2 {
    // 1. Clamp building-wall side lateral offset strictly to walkable sidewalk bounds.
    let fw_proj = fw_hint
        .and_then(|id| {
            let fw = net.footways.get(id as usize).filter(|f| f.alive && f.pts.len() >= 2)?;
            nearest_footway(net, next, 8.0).filter(|fp| fp.footway == id).map(|fp| (fw, fp.pos))
        })
        .or_else(|| {
            nearest_footway(net, cur, 6.0).and_then(|fp| {
                let fw = net.footways.get(fp.footway as usize).filter(|f| f.alive && f.pts.len() >= 2)?;
                Some((fw, fp.pos))
            })
        });
    if let Some((fw, center)) = fw_proj {
        let (wx, wz) = footway_wall_dir(fw);
        let cur_wall_off = (cur[0] - center[0]) * wx + (cur[1] - center[1]) * wz;
        let next_wall_off = (next[0] - center[0]) * wx + (next[1] - center[1]) * wz;
        let wall_cap = cur_wall_off.max(0.55);
        let wall_cap = approach.map_or(wall_cap, |p| {
            wall_cap.max((p[0] - center[0]) * wx + (p[1] - center[1]) * wz)
        });
        if next_wall_off > wall_cap {
            let excess = next_wall_off - wall_cap;
            next[0] -= wx * excess;
            next[1] -= wz * excess;
        }
    }

    // 2. Enforce strictly non-approaching movement AFTER wall clamping so a wall clamp
    //    can NEVER push a retreating/avoiding pedestrian back toward `retreat_from`!
    if let Some(tp) = retreat_from {
        let d_cur = geom::hypot(cur[0] - tp[0], cur[1] - tp[1]);
        let d_next = geom::hypot(next[0] - tp[0], next[1] - tp[1]);
        if d_next < d_cur - 1e-4 {
            let step_len = geom::hypot(next[0] - cur[0], next[1] - cur[1]);
            if d_cur > 1e-4 && step_len > 1e-4 {
                if let Some((fw, _)) = fw_proj {
                    // Slide tangentially along the sidewalk away from the threat!
                    let (wx, wz) = footway_wall_dir(fw);
                    let (tx, tz) = (-wz, wx);
                    let ax = cur[0] - tp[0];
                    let az = cur[1] - tp[1];
                    let sign = if ax * tx + az * tz >= 0.0 { 1.0 } else { -1.0 };
                    let cand = [cur[0] + tx * sign * step_len, cur[1] + tz * sign * step_len];
                    if geom::hypot(cand[0] - tp[0], cand[1] - tp[1]) >= d_cur - 1e-4 {
                        next = cand;
                    } else {
                        let ux = ax / d_cur;
                        let uz = az / d_cur;
                        next = [cur[0] + ux * step_len, cur[1] + uz * step_len];
                    }
                } else {
                    let ax = (cur[0] - tp[0]) / d_cur;
                    let az = (cur[1] - tp[1]) / d_cur;
                    next = [cur[0] + ax * step_len, cur[1] + az * step_len];
                }
            } else {
                next = cur;
            }
        }
    }

    // 3. Hard building-occluder barrier: never cross a mapped 2D facade wall segment,
    //    and never slide closer to `retreat_from`!
    if net.has_occluders() && net.occluded_2d(cur, next) {
        if let Some((fw, _)) = fw_proj {
            let (wx, wz) = footway_wall_dir(fw);
            let sx = next[0] - cur[0];
            let sz = next[1] - cur[1];
            let dot_w = sx * wx + sz * wz;
            let slide = [cur[0] + sx - wx * dot_w, cur[1] + sz - wz * dot_w];
            let approaches = retreat_from.is_some_and(|tp| {
                geom::hypot(slide[0] - tp[0], slide[1] - tp[1]) + 1e-4
                    < geom::hypot(cur[0] - tp[0], cur[1] - tp[1])
            });
            if !approaches && !net.occluded_2d(cur, slide) {
                return slide;
            }
        }
        return cur;
    }

    next
}

#[cfg(test)]
mod walking_tests {
    use super::*;
    use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};

    fn sidewalk(a: P2, b: P2, keys: [&str; 2]) -> FootwayBuild {
        let end = FootEndBuild {
            kerb_trim: 0.0,
            crossing_arc: 0.0,
            no_crossing: true,
            zebra_only: true,
        };
        FootwayBuild {
            points: vec![a, b],
            highway: "residential".into(),
            segment: keys[0].into(),
            road_side: 1,
            node_keys: Some(keys.map(str::to_string)),
            normal: [0.0, 1.0],
            cross_index: [None; 2],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }
    }

    #[test]
    fn cafe_route_reaches_the_motion_feed_without_optional_behavior() {
        let (net, mut life, vid, at) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        life.enable_behavior = false;
        let c = &mut life.citizens[0];
        let id = c.id;
        let [x, y, z] = at.point(1.2, 4.1);
        c.materialized = true;
        c.pos = [x, z];
        c.y = y;
        c.speed = 1.;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::CafeWait,
            nav_path: vec![[x + 0.2, y, z], [x + 0.2, y, z + 0.2]],
            nav_idx: 0,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.arrive_at_cafe(0, vid);
        life.update_future_offsets(&net);
        let mut out = AgentBuffer::default();
        life.write_output(&mut out, [31., -18.]);
        let resident = out.npc_rich.iter().find(|r| r.citizen_id == id).unwrap();
        assert!(resident.interaction.is_some());
        let cue = resident.behavior;
        for (point, expected) in cue.future_offsets_xz.into_iter().zip([[0.2, 0.], [0.2, 0.2], [0.2, 0.2]]) {
            assert!((point[0] - expected[0]).abs() < 1e-5 && (point[1] - expected[1]).abs() < 1e-5);
        }
        assert_eq!(cue.sidestep_bias, 0.);
        assert_eq!(cue.alert_weight, 0.);
        assert!(!life.enable_behavior);
    }

    #[test]
    fn cafe_occupied_or_stalled_corner_cannot_skip_through_the_counter() {
        for occupied in [false, true] {
            let (net, mut life, vid, at) = crate::cafe::tests::town(9.);
            let point = |x, z| at.point(x, z);
            let xz = |p: [f64; 3]| [p[0], p[2]];
            let start = xz(point(1.2, 4.1));
            let corner = point(2.05, 4.2);
            let next = point(2.2, 4.9);
            let c = &mut life.citizens[0];
            c.pos = start;
            c.cruise_speed = 1.2;
            c.held_prop = HeldPropKind::None;
            let id = c.id;
            let obstacle = PedObstacle {
                id: c.walker_id.wrapping_add(1), pos: xz(corner), vel: [0.; 2],
                radius: 0.34, is_player: false,
            };
            if !occupied { life.walk_stuck_s.insert(id, 2.); }
            let mut previous = start;
            let mut advanced = false;
            for frame in 0..30 {
                let others = if occupied && frame == 0 { std::slice::from_ref(&obstacle) } else { &[] };
                life.step_in_venue(
                    &net, others, 0, 0.1, vid, 0, VenueStage::CafeWait,
                    vec![corner, next], 0, None, 0., 0, None,
                );
                let c = &life.citizens[0];
                let v = life.venues.get(vid).unwrap();
                assert!(v.walk_clear(previous, c.pos), "collision on step {frame}");
                let CitizenLeg::InVenue { nav_idx, .. } = &c.leg else { panic!() };
                if *nav_idx == 1 {
                    assert!(frame > 0 && v.walk_clear(c.pos, xz(next)));
                    advanced = true;
                    break;
                }
                previous = c.pos;
            }
            assert!(advanced, "no recovery after the corner cleared");
        }
    }

    #[test]
    fn cafe_service_step_resolves_a_clear_waiting_approach() {
        let (_, life, vid, at) = crate::cafe::tests::town(9.0);
        let room = life.venues.get(vid).unwrap();
        let world = |x, z| {
            let p = at.point(x, z);
            [p[0], p[2]]
        };
        // A seated guest and a second customer waiting at the counter leave
        // the next mark open. Their comfort zones still overlap the approach.
        let obstacles = [world(-1.75, 4.22), world(0.119, 4.039), world(0.62, 3.355)]
            .map(|pos| PedObstacle { id: 2, pos, vel: [0.; 2], radius: 0.36, is_player: false });
        let start = world(-0.921, 3.871);
        let goal = world(-0.30, 3.25);
        let next = service_step(room, start, goal, 0.0965, 1, 0.34, &obstacles, VenueStage::CafeWait, 1.0).unwrap();
        assert!(room.walk_clear(start, next));
        let distance = |p: P2| geom::hypot(p[0] - goal[0], p[1] - goal[1]);
        assert!((distance(start) - distance(next) - 0.0965).abs() < 1e-8);
        let blocked = PedObstacle { id: 3, pos: goal, vel: [0.; 2], radius: 0.42, is_player: true };
        assert!(service_step(room, start, goal, 0.0965, 1, 0.34, &[blocked], VenueStage::CafeWait, 1.0).is_none());
    }

    #[test]
    fn cafe_service_step_clears_the_occupied_counter_lane() {
        let (_, mut life, vid, at) = crate::cafe::tests::town(9.0);
        let room = life.venues.get_mut(vid).unwrap();
        let world = |x, z| {
            let p = at.point(x, z);
            [p[0], p[2]]
        };
        let goal = world(0.1, 3.98);
        let mark = room.slots.iter_mut().find(|s| [s.pos[0], s.pos[2]] == goal).unwrap();
        mark.occupant = 2;
        let owner = PedObstacle {
            id: RESIDENT_WALKER_ID_BASE + 2, pos: world(0.152, 4.281),
            vel: [0.; 2], radius: 0.36, is_player: false,
        };
        let start = world(-0.389, 4.204);
        let target = world(1.2, 4.1);
        let next = service_step(room, start, target, 0.1098, 1, 0.34, &[owner], VenueStage::CheckoutQueue, 1.0).unwrap();
        assert!(room.walk_clear(start, next));
        assert!(geom::hypot(next[0] - start[0], next[1] - start[1]) <= 0.1098 + 1e-8);
        let corridor = [owner.pos, goal];
        assert!(geom::dist_to_polyline(&corridor, next[0], next[1])
            > geom::dist_to_polyline(&corridor, start[0], start[1]));
    }

    #[test]
    fn cafe_service_step_leaves_unrelated_queues_and_open_aisles_alone() {
        let (_, mut life, vid, at) = crate::cafe::tests::town(9.0);
        let room = life.venues.get_mut(vid).unwrap();
        let world = |x, z| {
            let p = at.point(x, z);
            [p[0], p[2]]
        };
        let start = world(0.3, 2.735);
        let goal = world(0.62, 3.355);
        let owner = PedObstacle {
            id: RESIDENT_WALKER_ID_BASE + 2, pos: world(0.152, 4.281),
            vel: [0.; 2], radius: 0.36, is_player: false,
        };
        let movement = |room: &crate::venues::Venue| {
            service_step(room, start, goal, 0.11, 1, 0.34, &[owner], VenueStage::CheckoutQueue, 2.0)
        };
        assert!(movement(room).is_none());
        let target = world(0.1, 3.98);
        let mark = room.slots.iter_mut().find(|s| [s.pos[0], s.pos[2]] == target).unwrap();
        mark.occupant = 2;
        assert!(movement(room).is_none(), "a claim elsewhere stopped this queue");
    }

    #[test]
    fn cafe_crossing_walkers_clear_the_claimed_pickup_before_stalling() {
        let (net, mut life, vid, at) = crate::cafe::tests::town(9.0);
        life.enable_cafe_life = true;
        let room = life.venues.get_mut(vid).unwrap();
        let mark = room.slots.iter_mut()
            .find(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0).unwrap();
        mark.occupant = 2;
        let pickup = [mark.pos[0], mark.pos[2]];
        let exit = room.entrance_outside;
        let xz = |[x, z]: P2| {
            let p = at.point(x, z);
            [p[0], p[2]]
        };
        // Opposing traffic at the first post-claim sample. The nearest
        // normal can point into the counter, even when the aisle is clear.
        for (stage, start, owner, target) in [
            (VenueStage::CheckoutQueue, [-0.637, 4.253], [0.268, 4.195], [0.620, 3.355]),
            (VenueStage::ExitVenue, [-0.792, 4.181], [0.015, 4.227], [0.300, 2.735]),
            (VenueStage::ExitVenue, [-0.998, 4.256], [-0.195, 4.212], [-0.300, 3.250]),
            (VenueStage::CheckoutQueue, [-0.628, 4.193], [0.236, 4.189], [0.620, 3.355]),
        ] {
            let owner = PedObstacle {
                id: RESIDENT_WALKER_ID_BASE + 2, pos: xz(owner), vel: [0.; 2],
                radius: 0.36, is_player: false,
            };
            let people = [owner];
            let mut pos = xz(start);
            let goal = xz(target);
            let lane = [owner.pos, pickup];
            let distance = |p: P2| geom::dist_to_polyline(&lane, p[0], p[1]);
            assert!(distance(pos) < 0.70);
            let mut path = vec![at.point(target[0], target[1])];
            if stage == VenueStage::ExitVenue {
                path.push(exit);
            }
            let c = &mut life.citizens[0];
            c.pos = pos;
            c.cruise_speed = 1. / 0.85;
            c.held_prop = HeldPropKind::None;
            let id = c.id;
            let own = c.walker_id;
            life.walk_stuck_s.remove(&id);
            for frame in 0..18 {
                if distance(pos) >= 0.70 { break; }
                let room = life.venues.get(vid).unwrap();
                let next = service_step(room, pos, goal, 0.1, own, 0.34, &people, stage, 0.0)
                    .expect("a clear aisle is reachable");
                assert!(room.walk_clear(pos, next));
                assert!(room.walk_clear(next, goal));
                assert!(geom::hypot(next[0] - pos[0], next[1] - pos[1]) <= 0.1 + 1e-8);
                assert!(geom::dist_to_polyline(&[pos, next], owner.pos[0], owner.pos[1]) >= 0.70 - 1e-8);
                if frame == 0 {
                    life.step_in_venue(
                        &net, &people, 0, 0.1, vid, 0, stage, path.clone(), 0, None, 0., 0, None,
                    );
                    let actual = life.citizens[0].pos;
                    assert!(geom::hypot(actual[0] - next[0], actual[1] - next[1]) < 1e-8);
                }
                pos = next;
            }
            assert!(distance(pos) >= 0.70, "still blocking the pickup at {pos:?}");
        }
    }

    #[test]
    fn cafe_service_step_prevents_long_pickup_stalls() {
        let fleet = Fleet::default();
        for seed in [71, 85] {
            let (net, mut life, vid, _) = crate::cafe::tests::town_seed(9.0, seed);
            life.enable_cafe_life = true;
            let mut ready = HashMap::new();
            let mut longest = 0;
            for tick in 0..4_000 {
                let time = tick as f64 * 0.1;
                life.step(&net, &fleet, [0.; 2], 9.0 + time / 3600.0, time, 0.1, &[]);
                let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
                ready.retain(|id, _| counter.ready.iter().any(|cup| cup.guest == *id));
                for cup in &counter.ready {
                    let since = *ready.entry(cup.guest).or_insert(tick);
                    longest = longest.max(tick - since);
                }
            }
            let collected = life.cafe_diagnostics().served;
            eprintln!("service seed {seed}, collected {collected}, longest wait {longest} ticks");
            assert!(collected >= 3 && longest < 900, "service stagnated in seed {seed}");
        }
    }

    #[test]
    fn cafe_avoidance_cannot_push_a_walker_into_a_solid() {
        let (net, mut life, vid, at) = crate::cafe::tests::town(9.);
        let world = |x, z| {
            let p = at.point(x, z);
            [p[0], p[2]]
        };
        let start = world(1.2, 4.24);
        let target = at.point(0.3, 3.0);
        let c = &mut life.citizens[0];
        c.pos = start;
        c.cruise_speed = 1.2;
        c.held_prop = HeldPropKind::None;
        let blocker = PedObstacle {
            id: c.walker_id.wrapping_add(1), pos: world(1.2, 3.92),
            vel: [0.; 2], radius: 0.34, is_player: true,
        };
        let mut previous = start;
        for _ in 0..5 {
            life.step_in_venue(
                &net, &[blocker], 0, 0.1, vid, 0, VenueStage::CafeWait,
                vec![target], 0, None, 0., 0, None,
            );
            let position = life.citizens[0].pos;
            let venue = life.venues.get(vid).unwrap();
            assert!(venue.walk_clear(previous, position));
            assert!(venue.walk_clear(position, position));
            previous = position;
        }
    }

    fn resident_trip_tile(x: f64) -> NetworkBuild {
        use crate::network::{ControlKind, LaneBuild};
        let start = [x, 0.];
        let end = [x + 96., 0.];
        NetworkBuild {
            lanes: vec![LaneBuild {
                key: format!("road-{x}"),
                segment: format!("road-{x}"),
                street: "street".into(),
                highway: "residential".into(),
                role: crate::geom::LaneRole::Through,
                painted_through_mapped: false,
                width: 3.5,
                points: vec![start, end],
                start_node: start,
                end_node: end,
                max_speed: 10.,
                control: ControlKind::None,
                outgoing: None,
                legal: None,
                tile: Some(crate::TileKey::of(x, 0.)),
                level: 0,
            }],
            footways: vec![sidewalk([x, 8.], [x + 96., 8.], [&format!("left-{x}"), &format!("right-{x}")])],
            ..Default::default()
        }
    }

    fn disconnected_driver(reserved: Option<bool>) -> (Network, LifeSim) {
        use crate::stalls::{StallInput, StallKind};
        let (mut net, mut life, _, _) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        life.enable_district_streaming = true;
        life.enable_routines = true;
        life.citizens.truncate(1);
        net.add(resident_trip_tile(0.));
        let id = life.citizens[0].id;
        let vehicle_id = RESIDENT_VEHICLE_ID_BASE + id;
        let lane = net.alive_lanes().next().unwrap();
        let route = find_lane_route(&net, lane, 12., lane, 60., 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).unwrap();
        let stall = StallInput {
            stall_id: 77, pos: [60., 3.], heading: std::f64::consts::FRAC_PI_2,
            length: 6., width: 2.5, kind: StallKind::CurbParallel, street_key: "street".into(),
        };
        if let Some(held) = reserved {
            assert_eq!(life.stalls.ingest_stalls(&net, &[stall]), 1);
            if held {
                assert!(life.stalls.reserve(77, id, vehicle_id));
            }
        }
        assert!(life.set_cafe_balance(id, 725));
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [12., 0.];
        c.speed = 2.;
        c.leg = CitizenLeg::Driving { dest_place: 41, dest_stall: (reserved == Some(true)).then_some(77), route, step_idx: 0 };
        c.owned_car = Some(OwnedVehicle {
            vehicle_id, kind: 0, body_hint: VehicleBodyHint::Sedan, len: 4.6, wid: 1.9,
            home_stall: Some(50), current_stall: None, pos: c.pos, heading: std::f64::consts::FRAC_PI_2,
            speed: 2., travelled: 12., lane, arc: 12., braking: false, turn_side: 0,
            driver_door_open: 0., passenger_door_open: 0., lock_flash: false, parked: false,
            stop_hold_s: 0., stop_released: false, horn_timer_s: 0.,
        });
        life.network_changed(&net);
        assert_eq!(life.citizens[0].speed, 2.);
        net.remove_tile(crate::TileKey::of(0., 0.));
        life.network_changed(&net);
        net.add(resident_trip_tile(7000.));
        assert_eq!(net.alive_lanes().next(), Some(lane));
        life.network_changed(&net);
        (net, life)
    }

    #[test]
    fn resident_stream_reuse_holds_a_followed_driver_until_their_own_lane_returns() {
        let (mut net, mut life) = disconnected_driver(Some(true));
        let id = life.citizens[0].id;
        assert!(life.follow_citizen(Some(id)));
        let block = life.citizens[0].active_block;
        let fleet = Fleet::default();
        life.step(&net, &fleet, [7000., 0.], 9., 0.1, 0.1, &[]);
        let c = &life.citizens[0];
        let car = c.owned_car.as_ref().unwrap();
        assert_eq!(c.pos, [12., 0.]);
        assert_eq!(car.pos, c.pos);
        assert_eq!(car.lane, NONE);
        assert_eq!(car.speed, 0.);
        assert_eq!(c.active_block, block);
        assert!(matches!(&c.leg, CitizenLeg::Driving {
            dest_place: 41, dest_stall: Some(77), route, ..
        } if route.is_empty()));
        assert_eq!(life.followed_citizen(), Some(id));
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 725);
        let stall = life.stalls.get(77).unwrap();
        assert_eq!((stall.lane, stall.footway), (NONE, NONE));
        assert!(life.stalls.claimed_stall_ids().contains(&77));

        net.add(resident_trip_tile(0.));
        life.network_changed(&net);
        assert_eq!(life.citizens[0].pos, [12., 0.]);
        assert!(matches!(&life.citizens[0].leg, CitizenLeg::Driving { route, .. } if !route.is_empty()));
        life.step(&net, &fleet, [12., 0.], 9., 0.2, 0.1, &[]);
        let x = life.citizens[0].pos[0];
        assert!(x > 12. && x < 12.5);
    }

    #[test]
    fn resident_stream_reuse_recovers_a_drive_without_a_stall() {
        let (mut net, mut life) = disconnected_driver(None);
        let fleet = Fleet::default();
        life.step(&net, &fleet, [7000., 0.], 9., 0.1, 0.1, &[]);
        assert_eq!(life.citizens[0].pos, [12., 0.]);
        assert!(life.stalls.claimed_stall_ids().is_empty());
        net.add(resident_trip_tile(0.));
        life.network_changed(&net);
        life.step(&net, &fleet, [12., 0.], 9., 0.2, 0.1, &[]);
        assert!(matches!(&life.citizens[0].leg, CitizenLeg::Driving {
            dest_place: 41, dest_stall: None, route, ..
        } if !route.is_empty()));
        assert!(life.citizens[0].pos[0] > 12.);
    }

    #[test]
    fn resident_stream_reuse_finishes_a_hidden_trip_at_the_reserved_stall() {
        let (net, mut life) = disconnected_driver(Some(false));
        let id = life.citizens[0].id;
        let block = life.citizens[0].active_block;
        let fleet = Fleet::default();
        life.step(&net, &fleet, [7000., 0.], 9., 0.1, 0.1, &[]);
        let c = &life.citizens[0];
        assert!(!c.materialized);
        assert!(c.pos[0] > 12. && c.pos[0] < 13.);
        assert_eq!(c.owned_car.as_ref().unwrap().pos, [12., 0.]);
        assert!(life.stalls.claimed_stall_ids().contains(&77));
        for tick in 2..=60 {
            life.step(&net, &fleet, [7000., 0.], 9., tick as f64 * 0.1, 0.1, &[]);
        }
        let c = &life.citizens[0];
        let car = c.owned_car.as_ref().unwrap();
        assert!(matches!(c.leg, CitizenLeg::InsidePortal { place_id: 41, macro_dest: None, .. }));
        assert_eq!(c.active_block, block);
        assert_eq!(car.vehicle_id, RESIDENT_VEHICLE_ID_BASE + id);
        assert!(car.parked && car.current_stall == Some(77));
        assert_eq!(car.pos, life.stalls.get(77).unwrap().pos);
        assert!(matches!(life.stalls.get(77).unwrap().status,
            crate::stalls::StallStatus::Occupied { citizen_id, .. } if citizen_id == id));
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 725);
        life.step(&net, &fleet, [20., 14.], 9., 6.1, 0.1, &[]);
        assert!(life.citizens[0].materialized);
        assert_eq!(life.citizens[0].id, id);
    }

    #[test]
    fn resident_stream_reuse_follows_a_dormant_drive_until_safe_exit() {
        let (net, mut life) = disconnected_driver(Some(true));
        let id = life.citizens[0].id;
        let fleet = Fleet::default();
        life.step(&net, &fleet, [7000., 0.], 9., 0.1, 0.1, &[]);
        assert!(life.follow_citizen(Some(id)));
        for tick in 2..=55 {
            let prev = life.followed_position().unwrap();
            life.step(&net, &fleet, [prev[0], prev[2]], 9., tick as f64 * 0.1, 0.1, &[]);
            let pos = life.followed_position().unwrap();
            assert!((pos[0] - prev[0]).hypot(pos[2] - prev[2]) <= 0.91);
            let c = &life.citizens[0];
            if c.materialized {
                assert!(matches!(c.leg, CitizenLeg::ExitCar { dest_place: 41, stall_id: 77, .. }));
                assert_eq!(c.pos, life.stalls.get(77).unwrap().pos);
                assert!(c.owned_car.as_ref().unwrap().parked);
                return;
            }
            assert_eq!(c.owned_car.as_ref().unwrap().pos, [12., 0.]);
        }
        panic!("followed driver did not reach the reserved stall");
    }

    #[test]
    fn resident_stream_reuse_replans_from_the_walkers_feet() {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(9.);
        net.walk_map = Some(Arc::new(crate::navigation::WalkMap::default()));
        life.enable_cafe_life = true;
        life.citizens.truncate(1);
        let start = [12., 8.];
        let goal = [60., 8.];
        let purpose = WalkPurpose::ToPlace(41);
        life.citizens[0].pos = start;
        life.citizens[0].materialized = true;
        net.add(resident_trip_tile(0.));
        life.walk_searches_left = 2;
        life.start_walk_leg(&net, 0, goal, purpose);
        assert!(matches!(&life.citizens[0].leg, CitizenLeg::Walking { route: Some(_), .. }));
        net.remove_tile(crate::TileKey::of(0., 0.));
        life.network_changed(&net);
        net.add(resident_trip_tile(7000.));
        life.network_changed(&net);
        let fleet = Fleet::default();
        life.walk_searches_left = 2;
        life.step_citizen(&net, &fleet, &[], &[], None, 0, 0.1, 0.1);
        assert_eq!(life.citizens[0].pos, start);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            route: None, purpose: WalkPurpose::ToPlace(41), goal: point, ..
        } if point == goal));

        net.add(resident_trip_tile(0.));
        life.network_changed(&net);
        for frame in 2..=6 {
            life.walk_searches_left = 2;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, frame as f64 * 0.1, 0.1);
        }
        assert!(life.citizens[0].pos[0] > start[0] && life.citizens[0].pos[0] < start[0] + 1.);
    }

    #[test]
    fn walk_waits_on_reachable_sidewalk_until_the_missing_link_streams_in() {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9.0, 5);
        life.enable_cafe_life = true;
        life.enable_behavior = true;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [0.0, 0.0];
        c.cruise_speed = 1.25;
        let goal = [110.0, 90.0];
        net.add(NetworkBuild {
            footways: vec![
                sidewalk([0.0, 0.0], [24.0, 0.0], ["a", "b"]),
                sidewalk([110.0, 90.0], [130.0, 90.0], ["c", "d"]),
            ],
            ..Default::default()
        });
        life.start_walk_leg(&net, 0, goal, WalkPurpose::ToPlace(41));
        let fleet = Fleet::default();
        let mut previous = [0.0, 0.0];
        let mut searches = 0;
        for tick in 0..400 {
            life.walk_searches_left = 2;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, tick as f64 * 0.1, 0.1);
            searches += 2 - life.walk_searches_left;
            let next = life.citizens[0].pos;
            assert!((next[0] - previous[0]).hypot(next[1] - previous[1]) <= 0.14);
            assert!(next[0] <= 24.0 && next[1].abs() < 0.01);
            previous = next;
        }
        assert!(previous[0] > 23.0, "the reachable stretch was never used");
        assert!(searches <= 21, "repeated search: {searches}");
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking { route: None, goal: p, .. } if p == goal));

        net.add(NetworkBuild {
            footways: vec![sidewalk([24.0, 0.0], goal, ["b", "c"])],
            ..Default::default()
        });
        for tick in 400..520 {
            life.walk_searches_left = 2;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, tick as f64 * 0.1, 0.1);
            let next = life.citizens[0].pos;
            assert!((next[0] - previous[0]).hypot(next[1] - previous[1]) <= 0.14);
            previous = next;
        }
        assert!(previous[0] > 29.0 && previous[1] > 5.0, "a new connection did not resume walking");
    }

    #[test]
    fn optional_visit_returns_home_after_a_missing_sidewalk_exceeds_patience() {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9.0, 5);
        life.enable_cafe_life = true;
        life.enable_routines = false;
        life.rain_intensity = 1.0;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        let id = c.id;
        let home = c.home_place;
        let start = life.places.get(home).unwrap().door.pos;
        c.materialized = true;
        c.pos = start;
        c.leg = CitizenLeg::InsidePortal {
            place_id: home,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        };
        c.schedule = vec![ScheduleBlock {
            start_hour: 0.0,
            place_id: home,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.active_block = 0;
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().pavement = Some(Arc::new(|_| true));
        let mut leaving = None;
        let fleet = Fleet::default();
        for tick in 0..2_000 {
            let t = tick as f64 * 0.1;
            life.step(&net, &fleet, [0.0, 0.0], 9.0 + t / 3600.0, t, 0.1, &[]);
            let c = &life.citizens[0];
            assert_eq!(c.pos, start);
            if life.cafe_active(id) {
                let d = life.cafe_decision(id).unwrap();
                assert!(!d.staff && d.intent == crate::cafe::CafeIntent::Approach);
                leaving.get_or_insert(t + d.patience_s);
            } else if let Some(deadline) = leaving {
                assert!((t - deadline).abs() < 0.25);
                assert!(!life.after_exit.contains_key(&id));
                assert!(matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(p), .. } if p == home));
                return;
            }
        }
        panic!("a resident waited indefinitely for a missing sidewalk");
    }

    #[test]
    fn walk_does_not_consume_a_route_through_a_wall() {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9.0, 5);
        life.enable_cafe_life = true;
        life.enable_behavior = true;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [0.0, 0.0];
        c.cruise_speed = 1.25;
        let goal = [80.0, 0.0];
        net.add(NetworkBuild {
            footways: vec![sidewalk([0.0, 0.0], goal, ["a", "b"])],
            ..Default::default()
        });
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().add_barrier(
            &[[4.0, -6.0], [5.0, -6.0], [5.0, 6.0], [4.0, 6.0]],
            0.0,
        );
        life.start_walk_leg(&net, 0, goal, WalkPurpose::ToPlace(41));
        let fleet = Fleet::default();
        for tick in 0..900 {
            life.walk_searches_left = 2;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, tick as f64 * 0.1, 0.1);
            let c = &life.citizens[0];
            assert!(c.pos[0] <= 4.0 && matches!(c.leg, CitizenLeg::Walking { .. }));
            if let CitizenLeg::Walking { arc, .. } = c.leg {
                assert!(arc <= 4.1, "moved a route anchor through the obstruction");
            }
        }
        assert!(life.citizens[0].pos[0] >= 3.5);
    }
}
