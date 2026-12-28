//! Opt-in Player Crime, Escalating Shove-to-Brawl, Occupied Carjacking,
//! Store Robbery & 911 Police Dispatch Engine (`CrimeDirector`).
//!
//! Pure deterministic CPU simulation layered alongside `LifeSim`, `BehaviorEngine`,
//! `DialogueDirector`, and `EmergencyDirector` on the single 60 Hz `eo-sim` clock.
//!
//! Strictly opt-in (`enabled == false` by default): when disabled, every trigger is
//! a no-op and `step()` returns an empty `CrimeStepOutput` with zero allocations and
//! zero RNG draws.
//!
//! Subsystems:
//! 1. **Repeated Push / Shove Escalation (`ShoveEscalationState`)**:
//!    per-citizen shove memory decaying after 25 s, branching across 1st-shove
//!    recoil, personality-driven 2nd-shove push-back / stern warning / panic
//!    retreat, and 3rd+ shove or strike dynamic melee brawl vs panic flee.
//! 2. **Occupied-Vehicle Carjacking (`CarjackingEncounter`)**:
//!    `ApproachDoor` -> `DriverNotice` -> realistic 3-way branch
//!    (`LockAndPanicDrive`, `PullOutStruggle` + `CurbTumble`, `ComplyAndBail`),
//!    plus independent per-passenger outcomes (`BailOppositeDoor`, `FreezeHandsUp`,
//!    `ScreamAndFlee`).
//! 3. **Store Robbery State Machine (`StoreRobberyEncounter`)**:
//!    personality-driven cashier stages (`NoticeThreat` -> `HandsUpComply` ->
//!    `OpenRegisterHandCash`, `DuckBehindCounterAlarm` with 1.8 s silent alarm,
//!    or rare `BraveResist`) and heterogeneous anti-clone shopper roles
//!    (`DropToFloorCover`, `BoltForExit`, `HideBehindAisle`, `CovertDial911`).
//! 4. **Witness 911 Phone Call & Emergency Dispatch Bridge**:
//!    interruptible 2.8–4.0 s `Witness911Call` progression emitting
//!    `CrimeDispatchOrder` ready to feed directly into `EmergencyDirector`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::behavior::ExtendedPersonality;
use crate::dialogue::{PRIORITY_ARGUMENT, PRIORITY_BARGE_IN, PRIORITY_EMERGENCY};
use crate::emergency::EmergencyDirector;
use crate::geom::{self, P2, normalize_angle};
use crate::life::{AgeGroup, CitizenId, Occupation};
use crate::network::Network;
use crate::output::{HeldPropKind, KIND_AMBULANCE, KIND_POLICE, SocialState, VoiceAgeBand};
use crate::rng::Key;

/// (`--car-pull-out`) What a driver does about being pulled out, and the child rule.
pub mod pull_out;
use crate::routing::nearest_lane;
use crate::social::Personality;
use crate::vehicles::Fleet;
use crate::venues::VenueId;

// ---------------------------------------------------------------------------
// Tuned Timing & Spatial Constants
// ---------------------------------------------------------------------------

/// Time without another shove after which a citizen's shove count decays to 0 (s).
pub const SHOVE_DECAY_S: f64 = 25.0;
/// 1st shove knockback recoil stumble duration (s).
pub const SHOVE_RECOIL_DURATION_S: f64 = 0.65;
/// Brief tense glare recovery after recoil or push-back (s).
pub const SHOVE_GLARE_DURATION_S: f64 = 1.60;
/// 2nd shove aggressive push-back lunge duration (s).
pub const PUSH_BACK_DURATION_S: f64 = 0.90;
/// 2nd shove stern warning guard stance duration (s).
pub const STERN_WARNING_DURATION_S: f64 = 2.40;
/// 2nd shove panic retreat flee duration (s).
pub const PANIC_RETREAT_DURATION_S: f64 = 6.50;
/// 3rd+ shove / strike panic flee duration (s).
pub const PANIC_FLEE_DURATION_S: f64 = 8.00;
/// Minimum courage required for an adult citizen to enter `MeleeBrawl` on 3rd+ shove or strike.
pub const MELEE_BRAWL_COURAGE_THRESHOLD: f32 = 0.48;
/// Hard ceiling on a single melee brawl before natural disengagement (s).
pub const MELEE_BRAWL_MAX_DURATION_S: f64 = 18.0;
/// Distance beyond which a sustained retreat disengages an active melee brawl (m).
pub const MELEE_BRAWL_DISENGAGE_DIST_M: f64 = 14.0;
/// Sustained far-distance duration required to disengage a melee brawl (s).
pub const MELEE_BRAWL_DISENGAGE_HOLD_S: f64 = 3.0;

/// Melee brawl sub-phase durations (s).
pub const BRAWL_GUARD_S: f64 = 0.70;
pub const BRAWL_WINDUP_S: f64 = 0.36;
pub const BRAWL_SWING_S: f64 = 0.30;
pub const BRAWL_RECOVER_S: f64 = 0.54;

/// Carjacking door approach stage duration (s).
pub const CARJACK_APPROACH_S: f64 = 0.35;
/// Carjacking driver head-snap notice stage duration (s).
pub const CARJACK_DRIVER_NOTICE_S: f64 = 0.35;
/// Paired struggle duration at vehicle door before driver is pulled out (s).
pub const CARJACK_STRUGGLE_S: f64 = 1.35;
/// Curb tumble recovery duration after driver is yanked from car (s).
pub const CARJACK_CURB_TUMBLE_S: f64 = 0.75;
/// Hands-up surrender exit duration for `ComplyAndBail` (s).
pub const CARJACK_COMPLY_HANDSUP_S: f64 = 1.40;
/// Post-carjacking driver confront / flee duration (s).
pub const CARJACK_POST_REACTION_S: f64 = 5.50;
/// Lateral offset from vehicle center to driver / passenger curb exit position (m).
pub const CARJACK_DOOR_OFFSET_M: f64 = 1.85;

/// Store robbery initial startled threat-recognition stage duration (s).
pub const ROBBERY_NOTICE_THREAT_S: f64 = 0.35;
/// Store robbery cashier hands-up freeze before opening register (s).
pub const ROBBERY_HANDS_UP_S: f64 = 1.20;
/// Store robbery cashier trembling cash-register handover duration (s).
pub const ROBBERY_OPEN_REGISTER_S: f64 = 3.50;
/// Store robbery duck-behind-counter delay until silent alarm triggers dispatch (s).
pub const ROBBERY_SILENT_ALARM_DELAY_S: f64 = 1.80;
/// Store robbery rare brave-resistance confrontation duration (s).
pub const ROBBERY_BRAVE_RESIST_S: f64 = 6.00;
/// Hard ceiling on store robbery encounter duration before cleanup (s).
pub const ROBBERY_MAX_DURATION_S: f64 = 45.0;
/// Player departure distance that resolves an active store robbery (m).
pub const ROBBERY_EXIT_RESOLVE_DIST_M: f64 = 28.0;
/// Sustained player departure time before store robbery resolves (s).
pub const ROBBERY_EXIT_RESOLVE_HOLD_S: f64 = 3.5;

/// Minimum witness 911 phone call duration before dispatch order fires (s).
pub const CALL_911_MIN_DURATION_S: f64 = 2.80;
/// Maximum witness 911 phone call duration before dispatch order fires (s).
pub const CALL_911_MAX_DURATION_S: f64 = 4.00;
/// Radius within which nearby outdoor citizens react as crime witnesses (m).
pub const WITNESS_ALERT_RADIUS_M: f64 = 24.0;
/// Maximum number of new bystander witnesses enlisted per incident.
pub const MAX_WITNESSES_PER_INCIDENT: usize = 6;
/// Radius within which unarmed intimidation interrupts an in-progress 911 call (m).
pub const INTIMIDATE_UNARMED_RADIUS_M: f64 = 6.5;
/// Radius within which armed intimidation interrupts an in-progress 911 call (m).
pub const INTIMIDATE_ARMED_RADIUS_M: f64 = 11.5;

// ---------------------------------------------------------------------------
// Core Domain Enums & Shared Inputs
// ---------------------------------------------------------------------------

/// High-level player crime category tracked by `CrimeDirector` and reported to 911 dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrimeKind {
    AssaultShove,
    StreetBrawl,
    Carjacking,
    StoreRobbery,
    ArmedThreat,
}

impl CrimeKind {
    pub const fn as_label(self) -> &'static str {
        match self {
            CrimeKind::AssaultShove => "assault_shove",
            CrimeKind::StreetBrawl => "street_brawl",
            CrimeKind::Carjacking => "carjacking",
            CrimeKind::StoreRobbery => "store_robbery",
            CrimeKind::ArmedThreat => "armed_threat",
        }
    }

    pub const fn gossip_tag(self) -> &'static str {
        match self {
            CrimeKind::AssaultShove => "crime_shove_assault",
            CrimeKind::StreetBrawl => "crime_street_brawl",
            CrimeKind::Carjacking => "crime_carjacking",
            CrimeKind::StoreRobbery => "crime_store_robbery",
            CrimeKind::ArmedThreat => "crime_armed_threat",
        }
    }
}

/// Confrontational or violent player action directed at a citizen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlayerAction {
    /// Physical shove / push / hard shoulder-check.
    Shove,
    /// Direct punch / strike (immediately triggers 3rd-level escalation).
    Strike,
    /// Aggressive verbal threat / weapon brandish (can interrupt nearby 911 calls).
    Intimidate,
}

/// Choreography / pose hint consumed by `eo-agents` live motion and facial morphs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrimePoseHint {
    #[default]
    None,
    ShoveRecoil,
    PushBack,
    BrawlGuard,
    BrawlWindup,
    BrawlStrike,
    HandsUpSurrender,
    CrouchCover,
    CarDoorStruggle,
    CurbTumble,
    Dial911,
    FilmPhone,
}

/// Demographic and personality profile for a citizen interacting with `CrimeDirector`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrimeCitizenProfile {
    pub personality: ExtendedPersonality,
    pub age_group: AgeGroup,
    pub age_band: VoiceAgeBand,
    pub occupation: Occupation,
}

impl Default for CrimeCitizenProfile {
    fn default() -> Self {
        Self {
            personality: ExtendedPersonality::default(),
            age_group: AgeGroup::Adult,
            age_band: VoiceAgeBand::Adult,
            occupation: Occupation::OfficeWorker,
        }
    }
}

impl CrimeCitizenProfile {
    /// Deterministic fallback profile derived from `(citizen_id, seed)`.
    pub fn for_citizen(citizen_id: CitizenId, seed: u32) -> Self {
        let base = Personality::for_citizen(citizen_id, seed);
        let personality = ExtendedPersonality::for_citizen(citizen_id, seed, base);
        let age_roll = crime_draw(seed, citizen_id, "profile-age");
        let (age_group, age_band, occupation) = if age_roll < 0.08 {
            (AgeGroup::Child, VoiceAgeBand::Child, Occupation::Student)
        } else if age_roll > 0.88 {
            (AgeGroup::Adult, VoiceAgeBand::Senior, Occupation::Retiree)
        } else if age_roll < 0.30 {
            (AgeGroup::Adult, VoiceAgeBand::YoungAdult, Occupation::OfficeWorker)
        } else {
            (AgeGroup::Adult, VoiceAgeBand::Adult, Occupation::OfficeWorker)
        };
        Self { personality, age_group, age_band, occupation }
    }

    /// True if this citizen is a child or senior (always prefers flight/cover over brawling).
    #[inline]
    pub fn is_vulnerable(&self) -> bool {
        self.age_group == AgeGroup::Child
            || self.age_band == VoiceAgeBand::Child
            || self.age_band == VoiceAgeBand::Senior
            || self.occupation == Occupation::Retiree
    }

    /// True if this citizen is a child (never dials 911 solo, prefers immediate flight/cover).
    #[inline]
    pub fn is_child(&self) -> bool {
        self.age_group == AgeGroup::Child || self.age_band == VoiceAgeBand::Child
    }
}

/// Per-frame snapshot of a nearby citizen passed into `CrimeDirector`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrimeCitizenInput {
    pub citizen_id: CitizenId,
    pub pos: P2,
    pub yaw: f64,
    pub personality: ExtendedPersonality,
    pub age_group: AgeGroup,
    pub age_band: VoiceAgeBand,
    pub occupation: Occupation,
    pub outdoors: bool,
    pub in_vehicle: bool,
}

impl CrimeCitizenInput {
    /// Convenience constructor for an adult outdoor citizen with default occupation.
    pub fn adult(citizen_id: CitizenId, pos: P2, personality: ExtendedPersonality) -> Self {
        Self {
            citizen_id,
            pos,
            yaw: 0.0,
            personality,
            age_group: AgeGroup::Adult,
            age_band: VoiceAgeBand::Adult,
            occupation: Occupation::OfficeWorker,
            outdoors: true,
            in_vehicle: false,
        }
    }

    #[inline]
    pub fn profile(&self) -> CrimeCitizenProfile {
        CrimeCitizenProfile {
            personality: self.personality,
            age_group: self.age_group,
            age_band: self.age_band,
            occupation: self.occupation,
        }
    }

    #[inline]
    pub fn is_vulnerable(&self) -> bool {
        self.profile().is_vulnerable()
    }

    #[inline]
    pub fn is_child(&self) -> bool {
        self.profile().is_child()
    }
}

// ---------------------------------------------------------------------------
// 1. Repeated Push / Shove Escalation
// ---------------------------------------------------------------------------

/// Dynamic sub-phase of an active `MeleeBrawl` loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BrawlPhase {
    Guard,
    Windup,
    Swing,
    Recover,
}

impl BrawlPhase {
    pub const fn duration_s(self) -> f64 {
        match self {
            BrawlPhase::Guard => BRAWL_GUARD_S,
            BrawlPhase::Windup => BRAWL_WINDUP_S,
            BrawlPhase::Swing => BRAWL_SWING_S,
            BrawlPhase::Recover => BRAWL_RECOVER_S,
        }
    }

    pub const fn next(self) -> Self {
        match self {
            BrawlPhase::Guard => BrawlPhase::Windup,
            BrawlPhase::Windup => BrawlPhase::Swing,
            BrawlPhase::Swing => BrawlPhase::Recover,
            BrawlPhase::Recover => BrawlPhase::Guard,
        }
    }

    pub const fn pose_hint(self) -> CrimePoseHint {
        match self {
            BrawlPhase::Guard | BrawlPhase::Recover => CrimePoseHint::BrawlGuard,
            BrawlPhase::Windup => CrimePoseHint::BrawlWindup,
            BrawlPhase::Swing => CrimePoseHint::BrawlStrike,
        }
    }
}

/// Active stage of a citizen's shove-to-brawl escalation state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShoveEscalationStage {
    /// No active physical reaction; shove count is still remembered until 25 s decay.
    Idle,
    /// 1st shove: 0.65 s knockback stumble + angry/startled snap + glare.
    ShoveRecoil,
    /// Short glare recovery immediately following recoil or push-back.
    GlareHold,
    /// 2nd shove (high courage/volatility): steps forward, shoves back, loud warning.
    AggressivePushBack,
    /// 2nd shove (mid personality): guard stance, backing half-step, fiery warning.
    SternWarningHold,
    /// 2nd shove (low courage / child / senior): flee away + possible 911 call.
    PanicRetreat,
    /// 3rd+ shove or strike (`courage >= 0.48`): dynamic guard -> windup -> swing -> recover loop.
    MeleeBrawl,
    /// 3rd+ shove or strike (`courage < 0.48` or vulnerable): frantic flee + witness alarm.
    PanicFlee,
}

/// Per-citizen repeated-shove history and active confrontation state.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoveEscalationState {
    pub citizen_id: CitizenId,
    pub incident_id: u32,
    pub shove_count: u8,
    pub last_shove_s: f64,
    pub stage: ShoveEscalationStage,
    pub stage_elapsed_s: f64,
    pub stage_duration_s: f64,
    pub brawl_phase: Option<BrawlPhase>,
    pub brawl_phase_elapsed_s: f64,
    pub brawl_cycles_completed: u32,
    pub total_brawl_s: f64,
    pub disengage_timer_s: f64,
    pub citizen_pos: P2,
    pub aggressor_pos: P2,
    pub push_dir_xz: [f32; 2],
    pub personality: ExtendedPersonality,
    pub vulnerable: bool,
    pub is_child: bool,
    pub escalation_level: u8,
    pub witnesses_alerted: bool,
    pub retreat_911_started: bool,
    pub gossip_emitted: bool,
}

// ---------------------------------------------------------------------------
// 2. Occupied-Vehicle Carjacking
// ---------------------------------------------------------------------------

/// Realistic 3-way branch taken by a carjacked driver after `DriverNotice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CarjackOutcome {
    /// Engine running & clear lane ahead: doors lock, tires chirp, driver floors gas & swerves away.
    LockAndPanicDrive,
    /// Blocked or pulled from door: 1.35 s paired struggle, 0.75 s curb tumble, then confront or 911.
    PullOutStruggle,
    /// Armed player or low courage: hands up, exits backing away slowly, runs to safety.
    ComplyAndBail,
}

/// Lifecycle stage of an active occupied-vehicle carjacking encounter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CarjackStage {
    ApproachDoor,
    DriverNotice,
    LockAndPanicDrive,
    PullOutStruggle,
    CurbTumble,
    PostEjectConfront,
    PostEjectCall911,
    ComplyHandsUp,
    BailAndFlee,
    Resolved,
}

/// Independent reaction outcome for each passenger inside a targeted vehicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassengerOutcome {
    /// Opens opposite door away from player and bails out onto far side.
    BailOppositeDoor,
    /// Freezes with hands raised in terror before escaping once clear.
    FreezeHandsUp,
    /// Screams loudly alerting witnesses and sprints away.
    ScreamAndFlee,
}

/// Per-passenger state within a `CarjackingEncounter`.
#[derive(Clone, Debug, PartialEq)]
pub struct PassengerCarjackState {
    pub citizen_id: CitizenId,
    pub outcome: PassengerOutcome,
    pub pos: P2,
    pub opposite_door_pos: P2,
    pub elapsed_s: f64,
    pub bailed_out: bool,
    pub dialogue_emitted: bool,
}

/// Active occupied-vehicle carjacking state machine.
#[derive(Clone, Debug, PartialEq)]
pub struct CarjackingEncounter {
    pub encounter_id: u32,
    pub incident_id: u32,
    pub vehicle_id: u32,
    pub driver_id: CitizenId,
    pub driver_personality: ExtendedPersonality,
    pub passengers: Vec<PassengerCarjackState>,
    pub vehicle_pos: P2,
    pub vehicle_yaw: f64,
    pub driver_pos: P2,
    pub curb_eject_pos: P2,
    pub lane_clear_ahead: bool,
    pub engine_running: bool,
    pub player_armed: bool,
    pub outcome: CarjackOutcome,
    pub stage: CarjackStage,
    pub stage_elapsed_s: f64,
    /// Escape speed in m/s when `outcome == CarjackOutcome::LockAndPanicDrive`.
    pub evade_speed_mps: f32,
    /// Escape burst duration in seconds when `outcome == CarjackOutcome::LockAndPanicDrive`.
    pub evade_duration_s: f32,
    /// Escape heading (slightly swerved away from the player's door side).
    pub evade_heading: f64,
    pub doors_locked: bool,
    pub tires_chirped: bool,
    /// True once the driver has vacated/been ejected so the player controls the car.
    pub vehicle_captured: bool,
    /// True if driver chooses angry chase/confrontation after `CurbTumble` instead of calling 911.
    pub driver_post_confront: bool,
    pub started_at_s: f64,
    pub witnesses_alerted: bool,
    pub gossip_emitted: bool,
}

// ---------------------------------------------------------------------------
// 3. Store Robbery State Machine
// ---------------------------------------------------------------------------

/// Personality-driven stage of a cashier during a store robbery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CashierRobberyStage {
    /// 0.35 s startled wide-eye lock upon seeing threat.
    NoticeThreat,
    /// Hands raised in trembling compliance before opening the cash register.
    HandsUpComply,
    /// 3.5 s trembling compliance handing over register cash, then drops to `Cowering`.
    OpenRegisterHandCash,
    /// Ducks below counter and presses silent alarm at 1.8 s -> immediate police dispatch!
    DuckBehindCounterAlarm,
    /// Rare (high courage + unarmed player): shouts back / grabs broom or phone and confronts.
    BraveResist,
    /// Low defensive cover behind counter after complying or triggering alarm.
    Cowering,
    /// Robbery ended cleanly.
    Resolved,
}

/// Per-cashier state inside a `StoreRobberyEncounter`.
#[derive(Clone, Debug, PartialEq)]
pub struct CashierRobberyState {
    pub citizen_id: CitizenId,
    pub personality: ExtendedPersonality,
    pub stage: CashierRobberyStage,
    /// Pre-selected personality branch entered right after `NoticeThreat`.
    pub chosen_branch: CashierRobberyStage,
    pub stage_elapsed_s: f64,
    pub silent_alarm_triggered: bool,
    pub loot_handed_over: bool,
    pub loot_value_usd: u32,
    pub dialogue_emitted: bool,
}

/// Anti-clone heterogeneous reaction role assigned to each shopper in a store robbery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShopperRobberyRole {
    DropToFloorCover,
    BoltForExit,
    HideBehindAisle,
    CovertDial911,
}

/// Per-shopper state inside a `StoreRobberyEncounter`.
#[derive(Clone, Debug, PartialEq)]
pub struct ShopperRobberyState {
    pub citizen_id: CitizenId,
    pub role: ShopperRobberyRole,
    pub pos: P2,
    pub target_pos: Option<P2>,
    pub elapsed_s: f64,
    pub call_id: Option<u32>,
    /// True if a `CovertDial911` shopper was intimidated and forced into floor cover.
    pub forced_to_cover: bool,
    pub dialogue_emitted: bool,
}

/// Active store robbery state machine (Bay Market, convenience stores, retail/cafe venues).
#[derive(Clone, Debug, PartialEq)]
pub struct StoreRobberyEncounter {
    pub encounter_id: u32,
    pub incident_id: u32,
    pub venue_id: VenueId,
    pub store_pos: P2,
    pub exit_pos: P2,
    pub player_pos: P2,
    pub player_armed: bool,
    pub cashiers: Vec<CashierRobberyState>,
    pub shoppers: Vec<ShopperRobberyState>,
    pub silent_alarm_triggered: bool,
    pub total_loot_dropped_usd: u32,
    pub elapsed_s: f64,
    pub player_away_s: f64,
    pub started_at_s: f64,
    pub resolved: bool,
    pub gossip_emitted: bool,
}

// ---------------------------------------------------------------------------
// 4. Witness Reactions, 911 Phone Calls & Emergency Dispatch Bridge
// ---------------------------------------------------------------------------

/// Heterogeneous reaction role for an outdoor bystander witnessing a brawl or carjacking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WitnessRole {
    ScatterFlee,
    FilmPhone,
    Dial911,
    YellWarn,
}

/// Active bystander witness state attached to a crime incident.
#[derive(Clone, Debug, PartialEq)]
pub struct WitnessReactionState {
    pub citizen_id: CitizenId,
    pub incident_id: u32,
    pub crime_kind: CrimeKind,
    pub role: WitnessRole,
    pub pos: P2,
    pub incident_pos: P2,
    pub elapsed_s: f64,
    pub duration_s: f64,
    pub call_id: Option<u32>,
    pub dialogue_emitted: bool,
}

/// Lifecycle progress of an active witness 911 phone call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CallProgress {
    /// Caller holds phone to ear speaking to dispatcher (`elapsed_s < duration_s`).
    InProgress,
    /// Interrupted / intimidated before completion; no dispatch order emitted.
    Aborted,
    /// Completed cleanly; `CrimeDispatchOrder` emitted.
    Completed,
}

/// Active or recently finished witness 911 phone call (`2.8..=4.0 s`).
#[derive(Clone, Debug, PartialEq)]
pub struct Witness911Call {
    pub call_id: u32,
    pub caller_id: CitizenId,
    pub caller_pos: P2,
    pub incident_id: u32,
    pub incident_pos: P2,
    pub crime_kind: CrimeKind,
    pub severity: f32,
    pub player_armed: bool,
    pub ems_needed: bool,
    pub covert: bool,
    pub elapsed_s: f64,
    /// Required hold-to-ear call duration in `[2.8, 4.0]` seconds.
    pub duration_s: f64,
    pub progress: CallProgress,
    pub started_at_s: f64,
    pub dialogue_emitted: bool,
}

impl Witness911Call {
    /// Normalized call progress in `[0.0, 1.0]`.
    #[inline]
    pub fn fraction(&self) -> f32 {
        if self.duration_s <= 1e-6 {
            return 1.0;
        }
        (self.elapsed_s / self.duration_s).clamp(0.0, 1.0) as f32
    }
}

/// Emergency police / EMS dispatch order emitted upon 911 call completion or silent alarm.
/// Designed to feed directly into `crate::emergency::EmergencyDirector`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrimeDispatchOrder {
    pub incident_id: u32,
    pub incident_pos: P2,
    pub crime_kind: CrimeKind,
    /// Normalized urgency/severity in `[0.0, 1.0]`.
    pub severity: f32,
    /// Requested patrol units (`1..=3`).
    pub police_units_needed: u8,
    /// Whether an ambulance (`KIND_AMBULANCE`) should also respond.
    pub ems_needed: bool,
    /// Concise suspect / incident description for dispatch radio and UI/SLM context.
    pub suspect_desc: String,
    /// Simulation timestamp when dispatch was finalized.
    pub reported_at_s: f64,
}

impl CrimeDispatchOrder {
    /// Feed this order directly into `EmergencyDirector`, spawning `police_units_needed`
    /// patrol units (and an ambulance if `ems_needed`) on the nearest drivable lane to
    /// `self.incident_pos`. Returns spawned vehicle IDs.
    pub fn dispatch_into(
        &self,
        emergency: &mut EmergencyDirector,
        net: &Network,
        fleet: &mut Fleet,
        max_radius_m: f64,
        seed: u32,
    ) -> Vec<u32> {
        if !emergency.enabled {
            return Vec::new();
        }
        let Some(lp) = nearest_lane(net, self.incident_pos, max_radius_m, 4.8, 1.95) else {
            return Vec::new();
        };
        let mut spawned = Vec::new();
        let units = self.police_units_needed.clamp(1, 3);
        for i in 0..units {
            if let Some(car_id) = emergency.dispatch_unit(
                net,
                fleet,
                self.incident_id,
                KIND_POLICE,
                lp.lane,
                lp.arc,
                seed.wrapping_add(u32::from(i).wrapping_mul(31)),
            ) {
                spawned.push(car_id);
            }
        }
        if self.ems_needed {
            if let Some(car_id) = emergency.dispatch_unit(
                net,
                fleet,
                self.incident_id,
                KIND_AMBULANCE,
                lp.lane,
                lp.arc,
                seed.wrapping_add(101),
            ) {
                spawned.push(car_id);
            }
        }
        spawned
    }
}

// ---------------------------------------------------------------------------
// Per-Step Directives, Dialogue, Commotion, Gossip & Telemetry
// ---------------------------------------------------------------------------

/// Per-citizen choreography, movement, prop, and emotion directive emitted by `CrimeDirector`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrimeDirective {
    pub citizen_id: CitizenId,
    pub incident_id: u32,
    pub crime_kind: CrimeKind,
    pub pose_hint: CrimePoseHint,
    /// Normalized phase `[0.0, 1.0]` within the active choreography stage.
    pub pose_phase: f32,
    /// Directional knockback / push vector in world XZ (unit or zero).
    pub impulse_dir_xz: [f32; 2],
    /// Optional target XZ position for retreat, flee, or aisle-cover movement.
    pub target_pos: Option<P2>,
    /// World XZ position to face / glare / focus toward.
    pub face_pos: P2,
    /// Desired movement speed multiplier (`0.0` hold, `1.0` walk, `1.65` panic sprint).
    pub speed_scale: f32,
    /// True when the citizen should hold stance rather than walk normally.
    pub hold_position: bool,
    /// Suggested `SocialState` for facial/behavior alignment.
    pub social_state: SocialState,
    /// Suggested handheld prop (`HeldPropKind::Phone` for `Dial911` / `FilmPhone`).
    pub held_prop: HeldPropKind,
    /// Acute fear/terror drive `[0.0, 1.0]` (drives fear morphs & skin pallor).
    pub fear_intensity: f32,
    /// Acute anger/adrenaline drive `[0.0, 1.0]` (drives anger morphs & skin flush).
    pub anger_intensity: f32,
    /// Acute physical impact/wince drive `[0.0, 1.0]` (drives shove/tumble pain morphs).
    pub shove_pain: f32,
    /// Escalation tier `0..=3`.
    pub escalation_level: u8,
}

/// Per-vehicle control directive emitted during an active occupied-vehicle carjacking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrimeVehicleDirective {
    pub vehicle_id: u32,
    pub encounter_id: u32,
    pub doors_locked: bool,
    pub driver_door_open: bool,
    pub passenger_door_open: bool,
    pub tires_chirp: bool,
    pub evade_speed_mps: f32,
    pub evade_heading: f64,
    pub evade_duration_s: f32,
    pub vehicle_captured: bool,
}

/// Semantic dialogue category emitted by `CrimeDirector` for `DialogueDirector`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrimeDialogueKind {
    ShoveEscalation,
    CarjackingStruggle,
    CarjackingComply,
    CarjackingLockFlee,
    PassengerBailScream,
    StoreRobberyCashierComply,
    StoreRobberyCashierAlarm,
    StoreRobberyCashierResist,
    StoreRobberyCustomer,
    Witness911Call,
    WitnessBystanderReact,
}

/// Spoken dialogue trigger ready for `DialogueDirector` (Wave 2 wiring).
#[derive(Clone, Debug, PartialEq)]
pub struct CrimeDialogueTrigger {
    pub speaker_id: CitizenId,
    pub target_id: Option<CitizenId>,
    pub incident_id: u32,
    pub kind: CrimeDialogueKind,
    /// Escalation turn index (`0` = 1st shove/notice, `1` = 2nd shove/warning, `2` = brawl/peak).
    pub escalation_turn: u8,
    /// VoiceDesign emotion tag (`"shove_furious"`, `"brawl_aggressive"`, `"terrified_robbery"`, `"carjack_panic"`, `"whispered_911"`).
    pub emotion_tag: &'static str,
    /// Utterance priority (`80..=100`).
    pub priority: u8,
    pub pos: P2,
    pub context_hint: String,
}

/// Spatial commotion impulse emitted on shoves, strikes, tire chirps, screams, and robberies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrimeCommotion {
    pub incident_id: u32,
    pub pos: P2,
    pub radius_m: f64,
    pub severity: f32,
    pub crime_kind: CrimeKind,
    pub source_id: CitizenId,
    pub time: f64,
}

/// Gossip seed emitted after notable crimes so citizens blocks away discuss the event.
#[derive(Clone, Debug, PartialEq)]
pub struct CrimeGossipReport {
    pub incident_id: u32,
    pub reporter_id: CitizenId,
    pub pos: P2,
    pub crime_kind: CrimeKind,
    pub severity: f32,
    pub summary_tag: &'static str,
    pub reported_at_s: f64,
}

/// Complete per-step output produced by `CrimeDirector::step`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrimeStepOutput {
    pub directives: Vec<CrimeDirective>,
    pub vehicle_directives: Vec<CrimeVehicleDirective>,
    pub dialogue_triggers: Vec<CrimeDialogueTrigger>,
    pub commotions: Vec<CrimeCommotion>,
    pub gossip_reports: Vec<CrimeGossipReport>,
    pub dispatch_orders: Vec<CrimeDispatchOrder>,
}

impl CrimeStepOutput {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.directives.is_empty()
            && self.vehicle_directives.is_empty()
            && self.dialogue_triggers.is_empty()
            && self.commotions.is_empty()
            && self.gossip_reports.is_empty()
            && self.dispatch_orders.is_empty()
    }
}

/// Cumulative deterministic telemetry counters for `CrimeDirector`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrimeStats {
    pub shoves_recorded: u64,
    pub strikes_recorded: u64,
    pub push_backs_triggered: u64,
    pub brawls_started: u64,
    pub carjackings_attempted: u64,
    pub carjack_lock_escapes: u64,
    pub carjack_struggles: u64,
    pub carjack_complies: u64,
    pub store_robberies_started: u64,
    pub silent_alarms_triggered: u64,
    pub loot_handed_over_count: u64,
    pub calls_911_started: u64,
    pub calls_911_completed: u64,
    pub calls_911_aborted: u64,
    pub dispatch_orders_emitted: u64,
}

// ---------------------------------------------------------------------------
// CrimeDirector
// ---------------------------------------------------------------------------

/// Opt-in deterministic crime & confrontation director (OFF by default).
#[derive(Clone, Debug)]
pub struct CrimeDirector {
    seed: u32,
    enabled: bool,
    next_incident_id: u32,
    next_encounter_id: u32,
    next_call_id: u32,
    citizen_profiles: BTreeMap<CitizenId, CrimeCitizenProfile>,
    shove_states: BTreeMap<CitizenId, ShoveEscalationState>,
    carjackings: BTreeMap<u32, CarjackingEncounter>,
    store_robberies: BTreeMap<u32, StoreRobberyEncounter>,
    witness_reactions: BTreeMap<CitizenId, WitnessReactionState>,
    calls_911: BTreeMap<u32, Witness911Call>,
    /// Highest dispatched severity per `incident_id` to prevent duplicate spam.
    dispatched_incidents: BTreeMap<u32, f32>,
    pending_dialogue: Vec<CrimeDialogueTrigger>,
    pending_commotions: Vec<CrimeCommotion>,
    pending_gossip: Vec<CrimeGossipReport>,
    pending_dispatches: Vec<CrimeDispatchOrder>,
    pub stats: CrimeStats,
}

impl Default for CrimeDirector {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl CrimeDirector {
    /// Construct a new `CrimeDirector`. Pass `enabled = false` for zero-cost off-parity.
    pub fn new(seed: u32, enabled: bool) -> Self {
        Self {
            seed,
            enabled,
            next_incident_id: 1,
            next_encounter_id: 1,
            next_call_id: 1,
            citizen_profiles: BTreeMap::new(),
            shove_states: BTreeMap::new(),
            carjackings: BTreeMap::new(),
            store_robberies: BTreeMap::new(),
            witness_reactions: BTreeMap::new(),
            calls_911: BTreeMap::new(),
            dispatched_incidents: BTreeMap::new(),
            pending_dialogue: Vec::new(),
            pending_commotions: Vec::new(),
            pending_gossip: Vec::new(),
            pending_dispatches: Vec::new(),
            stats: CrimeStats::default(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.shove_states.clear();
            self.carjackings.clear();
            self.store_robberies.clear();
            self.witness_reactions.clear();
            self.calls_911.clear();
            self.dispatched_incidents.clear();
            self.pending_dialogue.clear();
            self.pending_commotions.clear();
            self.pending_gossip.clear();
            self.pending_dispatches.clear();
        }
    }

    /// Register or update a citizen's live personality & age profile so carjacking
    /// passengers and store robbery participants use live traits from `LifeSim`.
    pub fn register_citizen_profile(&mut self, citizen_id: CitizenId, profile: CrimeCitizenProfile) {
        self.citizen_profiles.insert(citizen_id, profile);
    }

    fn resolve_profile(&self, citizen_id: CitizenId) -> CrimeCitizenProfile {
        self.citizen_profiles
            .get(&citizen_id)
            .copied()
            .unwrap_or_else(|| CrimeCitizenProfile::for_citizen(citizen_id, self.seed))
    }

    #[inline]
    fn alloc_incident_id(&mut self) -> u32 {
        let id = self.next_incident_id;
        self.next_incident_id = self.next_incident_id.wrapping_add(1).max(1);
        id
    }

    #[inline]
    fn alloc_encounter_id(&mut self) -> u32 {
        let id = self.next_encounter_id;
        self.next_encounter_id = self.next_encounter_id.wrapping_add(1).max(1);
        id
    }

    #[inline]
    fn alloc_call_id(&mut self) -> u32 {
        let id = self.next_call_id;
        self.next_call_id = self.next_call_id.wrapping_add(1).max(1);
        id
    }

    // -----------------------------------------------------------------------
    // Read-Only Inspection Accessors
    // -----------------------------------------------------------------------

    pub fn shove_state(&self, citizen_id: CitizenId) -> Option<&ShoveEscalationState> {
        self.shove_states.get(&citizen_id)
    }

    pub fn carjacking(&self, encounter_id: u32) -> Option<&CarjackingEncounter> {
        self.carjackings.get(&encounter_id)
    }

    pub fn store_robbery(&self, encounter_id: u32) -> Option<&StoreRobberyEncounter> {
        self.store_robberies.get(&encounter_id)
    }

    pub fn witness_911_call(&self, call_id: u32) -> Option<&Witness911Call> {
        self.calls_911.get(&call_id)
    }

    pub fn active_911_call_for(&self, caller_id: CitizenId) -> Option<&Witness911Call> {
        self.calls_911
            .values()
            .find(|c| c.caller_id == caller_id && c.progress == CallProgress::InProgress)
    }

    pub fn active_shove_count(&self) -> usize {
        self.shove_states.len()
    }

    pub fn active_carjacking_count(&self) -> usize {
        self.carjackings.len()
    }

    pub fn active_store_robbery_count(&self) -> usize {
        self.store_robberies.len()
    }

    pub fn active_911_call_count(&self) -> usize {
        self.calls_911
            .values()
            .filter(|c| c.progress == CallProgress::InProgress)
            .count()
    }

    /// True if `citizen_id` is currently engaged in an active crime interaction
    /// (non-idle shove/brawl, carjacking driver/passenger, store robbery participant,
    /// active witness reaction, or active 911 call). Used by `StoryDirector` to avoid
    /// overriding citizens who are mid-crime.
    pub fn is_citizen_in_crime(&self, citizen_id: CitizenId) -> bool {
        if !self.enabled {
            return false;
        }
        if self
            .shove_states
            .get(&citizen_id)
            .is_some_and(|s| s.stage != ShoveEscalationStage::Idle)
        {
            return true;
        }
        if self.witness_reactions.contains_key(&citizen_id) {
            return true;
        }
        if self.active_911_call_for(citizen_id).is_some() {
            return true;
        }
        if self.carjackings.values().any(|e| {
            e.stage != CarjackStage::Resolved
                && (e.driver_id == citizen_id
                    || e.passengers.iter().any(|p| p.citizen_id == citizen_id))
        }) {
            return true;
        }
        if self.store_robberies.values().any(|r| {
            !r.resolved
                && (r.cashiers.iter().any(|c| c.citizen_id == citizen_id)
                    || r.shoppers.iter().any(|s| s.citizen_id == citizen_id))
        }) {
            return true;
        }
        false
    }

    // -----------------------------------------------------------------------
    // 1. Player Shove / Strike / Intimidate Entrypoint
    // -----------------------------------------------------------------------

    /// Record a player shove, strike, or intimidation directed at `target`.
    /// Returns the resulting `ShoveEscalationStage`, or `None` when `CrimeDirector` is disabled.
    pub fn record_player_action(
        &mut self,
        target: &CrimeCitizenInput,
        action: PlayerAction,
        player_pos: P2,
        player_armed: bool,
        nearby_witnesses: &[CrimeCitizenInput],
        time: f64,
    ) -> Option<ShoveEscalationStage> {
        if !self.enabled {
            return None;
        }
        self.citizen_profiles.insert(target.citizen_id, target.profile());

        // Any direct shove, strike, or intimidation on a citizen dialing 911 immediately aborts their call.
        self.abort_911_call(target.citizen_id, time);
        if action == PlayerAction::Intimidate {
            let _ = self.intimidate_nearby(player_pos, player_armed, time);
        }

        let push_dir = unit_dir_xz(player_pos, target.pos);
        let vulnerable = target.is_vulnerable();
        let is_child = target.is_child();

        let (incident_id, shove_count) = match self.shove_states.get(&target.citizen_id) {
            Some(prev) if time - prev.last_shove_s < SHOVE_DECAY_S => {
                (prev.incident_id, prev.shove_count)
            }
            _ => (self.alloc_incident_id(), 0),
        };

        let next_count = match action {
            PlayerAction::Shove => {
                self.stats.shoves_recorded += 1;
                shove_count.saturating_add(1)
            }
            PlayerAction::Strike => {
                self.stats.strikes_recorded += 1;
                shove_count.saturating_add(1).max(3)
            }
            PlayerAction::Intimidate => shove_count.max(1),
        };

        let (stage, stage_duration_s, brawl_phase, escalation_level) = match action {
            PlayerAction::Intimidate => {
                if vulnerable || player_armed || target.personality.courage < 0.50 {
                    (ShoveEscalationStage::PanicRetreat, PANIC_RETREAT_DURATION_S, None, 2)
                } else {
                    (ShoveEscalationStage::SternWarningHold, STERN_WARNING_DURATION_S, None, 2)
                }
            }
            PlayerAction::Shove if next_count == 1 => {
                (ShoveEscalationStage::ShoveRecoil, SHOVE_RECOIL_DURATION_S, None, 1)
            }
            PlayerAction::Shove if next_count == 2 => {
                let branch = classify_second_shove(target.personality, vulnerable);
                match branch {
                    ShoveEscalationStage::AggressivePushBack => {
                        self.stats.push_backs_triggered += 1;
                        (branch, PUSH_BACK_DURATION_S, None, 2)
                    }
                    ShoveEscalationStage::SternWarningHold => {
                        (branch, STERN_WARNING_DURATION_S, None, 2)
                    }
                    _ => (ShoveEscalationStage::PanicRetreat, PANIC_RETREAT_DURATION_S, None, 2),
                }
            }
            // 3rd+ shove or direct strike
            _ => {
                if !vulnerable && target.personality.courage >= MELEE_BRAWL_COURAGE_THRESHOLD {
                    self.stats.brawls_started += 1;
                    (
                        ShoveEscalationStage::MeleeBrawl,
                        MELEE_BRAWL_MAX_DURATION_S,
                        Some(BrawlPhase::Guard),
                        3,
                    )
                } else {
                    (ShoveEscalationStage::PanicFlee, PANIC_FLEE_DURATION_S, None, 3)
                }
            }
        };

        let state = ShoveEscalationState {
            citizen_id: target.citizen_id,
            incident_id,
            shove_count: next_count,
            last_shove_s: time,
            stage,
            stage_elapsed_s: 0.0,
            stage_duration_s,
            brawl_phase,
            brawl_phase_elapsed_s: 0.0,
            brawl_cycles_completed: 0,
            total_brawl_s: 0.0,
            disengage_timer_s: 0.0,
            citizen_pos: target.pos,
            aggressor_pos: player_pos,
            push_dir_xz: push_dir,
            personality: target.personality,
            vulnerable,
            is_child,
            escalation_level,
            witnesses_alerted: false,
            retreat_911_started: false,
            gossip_emitted: false,
        };
        self.shove_states.insert(target.citizen_id, state);

        // Emit immediate vocal reaction + spatial commotion for this escalation step.
        match stage {
            ShoveEscalationStage::ShoveRecoil => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 0,
                    emotion_tag: "shove_furious",
                    priority: PRIORITY_BARGE_IN,
                    pos: target.pos,
                    context_hint: "1st shove recoil startled snap".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 12.0,
                    severity: 0.30,
                    crime_kind: CrimeKind::AssaultShove,
                    source_id: target.citizen_id,
                    time,
                });
            }
            ShoveEscalationStage::AggressivePushBack => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 1,
                    emotion_tag: "shove_furious",
                    priority: PRIORITY_BARGE_IN,
                    pos: target.pos,
                    context_hint: "2nd shove aggressive push back warning".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 16.0,
                    severity: 0.58,
                    crime_kind: CrimeKind::AssaultShove,
                    source_id: target.citizen_id,
                    time,
                });
            }
            ShoveEscalationStage::SternWarningHold => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 1,
                    emotion_tag: "shove_furious",
                    priority: PRIORITY_BARGE_IN,
                    pos: target.pos,
                    context_hint: "2nd shove stern warning guard stance".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 14.0,
                    severity: 0.45,
                    crime_kind: CrimeKind::AssaultShove,
                    source_id: target.citizen_id,
                    time,
                });
            }
            ShoveEscalationStage::PanicRetreat => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 1,
                    emotion_tag: "carjack_panic",
                    priority: PRIORITY_BARGE_IN,
                    pos: target.pos,
                    context_hint: "2nd shove vulnerable panic retreat".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 16.0,
                    severity: 0.52,
                    crime_kind: CrimeKind::AssaultShove,
                    source_id: target.citizen_id,
                    time,
                });
                if !is_child && crime_draw(self.seed, target.citizen_id ^ incident_id, "retreat-911") < 0.60 {
                    let _ = self.start_911_call(
                        target.citizen_id,
                        target.pos,
                        incident_id,
                        target.pos,
                        CrimeKind::AssaultShove,
                        0.55,
                        player_armed,
                        false,
                        false,
                        time,
                    );
                    if let Some(st) = self.shove_states.get_mut(&target.citizen_id) {
                        st.retreat_911_started = true;
                    }
                }
            }
            ShoveEscalationStage::MeleeBrawl => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 2,
                    emotion_tag: "brawl_aggressive",
                    priority: PRIORITY_EMERGENCY,
                    pos: target.pos,
                    context_hint: "3rd shove or strike melee brawl engaged".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 24.0,
                    severity: 0.84,
                    crime_kind: CrimeKind::StreetBrawl,
                    source_id: target.citizen_id,
                    time,
                });
                self.pending_gossip.push(CrimeGossipReport {
                    incident_id,
                    reporter_id: target.citizen_id,
                    pos: target.pos,
                    crime_kind: CrimeKind::StreetBrawl,
                    severity: 0.84,
                    summary_tag: CrimeKind::StreetBrawl.gossip_tag(),
                    reported_at_s: time,
                });
                if let Some(st) = self.shove_states.get_mut(&target.citizen_id) {
                    st.witnesses_alerted = true;
                    st.gossip_emitted = true;
                }
                self.alert_witnesses(
                    incident_id,
                    CrimeKind::StreetBrawl,
                    target.pos,
                    0.84,
                    player_armed,
                    true,
                    &[target.citizen_id],
                    nearby_witnesses,
                    time,
                );
            }
            ShoveEscalationStage::PanicFlee => {
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: target.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::ShoveEscalation,
                    escalation_turn: 2,
                    emotion_tag: "terrified_robbery",
                    priority: PRIORITY_EMERGENCY,
                    pos: target.pos,
                    context_hint: "3rd shove or strike terrified flee".to_string(),
                });
                self.pending_commotions.push(CrimeCommotion {
                    incident_id,
                    pos: target.pos,
                    radius_m: 22.0,
                    severity: 0.78,
                    crime_kind: CrimeKind::AssaultShove,
                    source_id: target.citizen_id,
                    time,
                });
                self.pending_gossip.push(CrimeGossipReport {
                    incident_id,
                    reporter_id: target.citizen_id,
                    pos: target.pos,
                    crime_kind: CrimeKind::AssaultShove,
                    severity: 0.78,
                    summary_tag: CrimeKind::AssaultShove.gossip_tag(),
                    reported_at_s: time,
                });
                if let Some(st) = self.shove_states.get_mut(&target.citizen_id) {
                    st.witnesses_alerted = true;
                    st.gossip_emitted = true;
                }
                self.alert_witnesses(
                    incident_id,
                    CrimeKind::AssaultShove,
                    target.pos,
                    0.78,
                    player_armed,
                    false,
                    &[target.citizen_id],
                    nearby_witnesses,
                    time,
                );
            }
            ShoveEscalationStage::Idle | ShoveEscalationStage::GlareHold => {}
        }

        Some(stage)
    }

    // -----------------------------------------------------------------------
    // 2. Occupied-Vehicle Carjacking Entrypoint
    // -----------------------------------------------------------------------

    /// Attempt to carjack an occupied vehicle.
    ///
    /// Transitions through `ApproachDoor` (0.35 s) -> `DriverNotice` -> one of
    /// `LockAndPanicDrive`, `PullOutStruggle` (1.35 s struggle + 0.75 s `CurbTumble`),
    /// or `ComplyAndBail`, with independent passenger reactions.
    ///
    /// Returns the new `encounter_id`, or `None` if `CrimeDirector` is disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn attempt_carjack(
        &mut self,
        vehicle_id: u32,
        driver_id: CitizenId,
        passenger_ids: &[CitizenId],
        vehicle_pos: P2,
        vehicle_yaw: f64,
        lane_clear_ahead: bool,
        engine_running: bool,
        driver_personality: ExtendedPersonality,
        player_armed: bool,
        time: f64,
    ) -> Option<u32> {
        if !self.enabled {
            return None;
        }
        // Avoid duplicating an active carjacking on the same vehicle.
        if let Some(existing) = self
            .carjackings
            .values()
            .find(|e| e.vehicle_id == vehicle_id && e.stage != CarjackStage::Resolved)
        {
            return Some(existing.encounter_id);
        }

        // Never a car with a child in it.
        if std::iter::once(&driver_id)
            .chain(passenger_ids)
            .any(|id| self.citizen_profiles.get(id).is_some_and(CrimeCitizenProfile::is_child))
        {
            return None;
        }

        let encounter_id = self.alloc_encounter_id();
        let incident_id = self.alloc_incident_id();
        self.stats.carjackings_attempted += 1;

        let outcome = classify_carjack_outcome(
            lane_clear_ahead,
            engine_running,
            driver_personality,
            player_armed,
        );
        match outcome {
            CarjackOutcome::LockAndPanicDrive => self.stats.carjack_lock_escapes += 1,
            CarjackOutcome::PullOutStruggle => self.stats.carjack_struggles += 1,
            CarjackOutcome::ComplyAndBail => self.stats.carjack_complies += 1,
        }

        // In eo-sim coordinates (+x east, +z south, yaw = atan2(dx, dz)):
        // forward = (sin, cos), left (driver side in US RHT) = (cos, -sin),
        // right (passenger opposite door) = (-cos, sin).
        let (s, c) = vehicle_yaw.sin_cos();
        let curb_eject_pos = [
            vehicle_pos[0] + c * CARJACK_DOOR_OFFSET_M,
            vehicle_pos[1] - s * CARJACK_DOOR_OFFSET_M,
        ];
        let opp_door_base = [
            vehicle_pos[0] - c * CARJACK_DOOR_OFFSET_M,
            vehicle_pos[1] + s * CARJACK_DOOR_OFFSET_M,
        ];

        let evade_draw = crime_draw(self.seed, driver_id ^ vehicle_id, "carjack-evade");
        let (evade_speed_mps, evade_duration_s, evade_heading) =
            if outcome == CarjackOutcome::LockAndPanicDrive {
                let speed = 11.5 + (evade_draw as f32) * 4.5;
                let dur = 4.2 + (crime_draw(self.seed, driver_id, "carjack-evade-dur") as f32) * 2.0;
                // Swerve slightly away from the player on the driver-left side (toward right = -0.14 rad).
                let heading = normalize_angle(vehicle_yaw - 0.14);
                (speed, dur, heading)
            } else {
                (0.0, 0.0, vehicle_yaw)
            };

        let driver_post_confront = !player_armed
            && (driver_personality.courage >= 0.55 || driver_personality.base.volatility >= 0.62);

        let mut passengers = Vec::with_capacity(passenger_ids.len());
        let mut outcome_counts = [0u8; 3];
        for (slot_idx, &pid) in passenger_ids.iter().enumerate() {
            if pid == driver_id {
                continue;
            }
            let p_prof = self.resolve_profile(pid);
            let p_outcome = classify_passenger_outcome(
                self.seed,
                pid,
                p_prof,
                player_armed,
                &outcome_counts,
            );
            outcome_counts[passenger_outcome_idx(p_outcome)] += 1;

            // Stagger rear-seat passengers slightly along vehicle longitudinal axis.
            let rear_shift = -0.85 * (slot_idx as f64);
            let opp_pos = [
                opp_door_base[0] + s * rear_shift,
                opp_door_base[1] + c * rear_shift,
            ];
            passengers.push(PassengerCarjackState {
                citizen_id: pid,
                outcome: p_outcome,
                pos: vehicle_pos,
                opposite_door_pos: opp_pos,
                elapsed_s: 0.0,
                bailed_out: false,
                dialogue_emitted: false,
            });
        }

        let enc = CarjackingEncounter {
            encounter_id,
            incident_id,
            vehicle_id,
            driver_id,
            driver_personality,
            passengers,
            vehicle_pos,
            vehicle_yaw,
            driver_pos: vehicle_pos,
            curb_eject_pos,
            lane_clear_ahead,
            engine_running,
            player_armed,
            outcome,
            stage: CarjackStage::ApproachDoor,
            stage_elapsed_s: 0.0,
            evade_speed_mps,
            evade_duration_s,
            evade_heading,
            doors_locked: false,
            tires_chirped: false,
            vehicle_captured: false,
            driver_post_confront,
            started_at_s: time,
            witnesses_alerted: false,
            gossip_emitted: false,
        };
        self.carjackings.insert(encounter_id, enc);
        Some(encounter_id)
    }

    // -----------------------------------------------------------------------
    // 3. Store Robbery Entrypoint
    // -----------------------------------------------------------------------

    /// Trigger a store robbery inside a retail / supermarket / cafe venue (e.g. Bay Market).
    ///
    /// Cashiers transition from `NoticeThreat` (0.35 s) into personality-driven
    /// `HandsUpComply` -> `OpenRegisterHandCash` (3.5 s), `DuckBehindCounterAlarm`
    /// (triggers silent alarm -> immediate police dispatch at 1.8 s), or rare `BraveResist`.
    /// Shoppers split heterogeneously across `DropToFloorCover`, `BoltForExit`,
    /// `HideBehindAisle`, and `CovertDial911`.
    ///
    /// Returns the new `encounter_id`, or `None` if `CrimeDirector` is disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_store_robbery(
        &mut self,
        venue_id: VenueId,
        store_pos: P2,
        cashier_ids: &[CitizenId],
        shopper_ids: &[CitizenId],
        player_pos: P2,
        player_armed: bool,
        time: f64,
    ) -> Option<u32> {
        if !self.enabled {
            return None;
        }
        if let Some(existing) = self
            .store_robberies
            .values()
            .find(|r| r.venue_id == venue_id && !r.resolved)
        {
            return Some(existing.encounter_id);
        }

        let encounter_id = self.alloc_encounter_id();
        let incident_id = self.alloc_incident_id();
        self.stats.store_robberies_started += 1;

        // Place exit opposite the player's entry vector relative to the store center.
        let away = unit_dir_xz(player_pos, store_pos);
        let exit_pos = [
            store_pos[0] + f64::from(away[0]) * 11.0,
            store_pos[1] + f64::from(away[1]) * 11.0,
        ];

        let mut cashiers = Vec::with_capacity(cashier_ids.len());
        for &cid in cashier_ids {
            let prof = self.resolve_profile(cid);
            let branch = classify_cashier_branch(
                self.seed,
                cid,
                prof.personality,
                prof.is_vulnerable(),
                player_armed,
            );
            let loot_draw = crime_draw(self.seed, cid ^ venue_id, "register-cash");
            let loot_value_usd = 180 + (loot_draw * 670.0) as u32;
            cashiers.push(CashierRobberyState {
                citizen_id: cid,
                personality: prof.personality,
                stage: CashierRobberyStage::NoticeThreat,
                chosen_branch: branch,
                stage_elapsed_s: 0.0,
                silent_alarm_triggered: false,
                loot_handed_over: false,
                loot_value_usd,
                dialogue_emitted: false,
            });
        }

        let mut shoppers = Vec::with_capacity(shopper_ids.len());
        let mut role_counts = [0u8; 4];
        for (idx, &sid) in shopper_ids.iter().enumerate() {
            if cashier_ids.contains(&sid) {
                continue;
            }
            let prof = self.resolve_profile(sid);
            let role = classify_shopper_role(
                self.seed,
                sid,
                prof,
                player_armed,
                &role_counts,
            );
            role_counts[shopper_role_idx(role)] += 1;

            // Deterministic interior offset for shopper if caller hasn't streamed exact positions yet.
            let angle = (idx as f64) * 2.399_963 + crime_draw(self.seed, sid, "shopper-ang") * 0.5;
            let rad = 3.0 + crime_draw(self.seed, sid, "shopper-rad") * 4.5;
            let pos = [store_pos[0] + angle.cos() * rad, store_pos[1] + angle.sin() * rad];
            let target_pos = match role {
                ShopperRobberyRole::BoltForExit => Some(exit_pos),
                ShopperRobberyRole::HideBehindAisle => {
                    let side = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    Some([
                        store_pos[0] + f64::from(-away[1]) * 5.0 * side,
                        store_pos[1] + f64::from(away[0]) * 5.0 * side,
                    ])
                }
                ShopperRobberyRole::DropToFloorCover | ShopperRobberyRole::CovertDial911 => None,
            };

            let call_id = if role == ShopperRobberyRole::CovertDial911 {
                self.start_911_call(
                    sid,
                    pos,
                    incident_id,
                    store_pos,
                    CrimeKind::StoreRobbery,
                    if player_armed { 0.96 } else { 0.82 },
                    player_armed,
                    false,
                    true,
                    time,
                )
            } else {
                None
            };

            shoppers.push(ShopperRobberyState {
                citizen_id: sid,
                role,
                pos,
                target_pos,
                elapsed_s: 0.0,
                call_id,
                forced_to_cover: false,
                dialogue_emitted: false,
            });
        }

        let severity = if player_armed { 0.96 } else { 0.80 };
        self.pending_commotions.push(CrimeCommotion {
            incident_id,
            pos: store_pos,
            radius_m: if player_armed { 26.0 } else { 18.0 },
            severity,
            crime_kind: CrimeKind::StoreRobbery,
            source_id: cashier_ids.first().copied().unwrap_or(0),
            time,
        });

        let enc = StoreRobberyEncounter {
            encounter_id,
            incident_id,
            venue_id,
            store_pos,
            exit_pos,
            player_pos,
            player_armed,
            cashiers,
            shoppers,
            silent_alarm_triggered: false,
            total_loot_dropped_usd: 0,
            elapsed_s: 0.0,
            player_away_s: 0.0,
            started_at_s: time,
            resolved: false,
            gossip_emitted: false,
        };
        self.store_robberies.insert(encounter_id, enc);
        Some(encounter_id)
    }

    // -----------------------------------------------------------------------
    // 4. Witness 911 Phone Call & Interruption Controls
    // -----------------------------------------------------------------------

    /// Start an interruptible 2.8–4.0 s witness 911 phone call.
    /// Returns the new `call_id`, or `None` if disabled or `caller_id` already has an active call.
    #[allow(clippy::too_many_arguments)]
    pub fn start_911_call(
        &mut self,
        caller_id: CitizenId,
        caller_pos: P2,
        incident_id: u32,
        incident_pos: P2,
        crime_kind: CrimeKind,
        severity: f32,
        player_armed: bool,
        ems_needed: bool,
        covert: bool,
        time: f64,
    ) -> Option<u32> {
        if !self.enabled {
            return None;
        }
        if self
            .calls_911
            .values()
            .any(|c| c.caller_id == caller_id && c.progress == CallProgress::InProgress)
        {
            return None;
        }
        let call_id = self.alloc_call_id();
        let draw = crime_draw(self.seed, caller_id ^ incident_id, "911-dur");
        let duration_s = CALL_911_MIN_DURATION_S
            + draw * (CALL_911_MAX_DURATION_S - CALL_911_MIN_DURATION_S);
        self.stats.calls_911_started += 1;

        self.pending_dialogue.push(CrimeDialogueTrigger {
            speaker_id: caller_id,
            target_id: None,
            incident_id,
            kind: CrimeDialogueKind::Witness911Call,
            escalation_turn: 2,
            emotion_tag: if covert { "whispered_911" } else { "carjack_panic" },
            priority: PRIORITY_EMERGENCY,
            pos: caller_pos,
            context_hint: format!(
                "911 report {} armed={} covert={}",
                crime_kind.as_label(),
                player_armed,
                covert
            ),
        });

        self.calls_911.insert(
            call_id,
            Witness911Call {
                call_id,
                caller_id,
                caller_pos,
                incident_id,
                incident_pos,
                crime_kind,
                severity: severity.clamp(0.0, 1.0),
                player_armed,
                ems_needed,
                covert,
                elapsed_s: 0.0,
                duration_s,
                progress: CallProgress::InProgress,
                started_at_s: time,
                dialogue_emitted: true,
            },
        );
        Some(call_id)
    }

    /// Interrupt / abort an in-progress 911 phone call by `caller_id`.
    /// Returns `true` if an active call was aborted before completion.
    pub fn abort_911_call(&mut self, caller_id: CitizenId, _time: f64) -> bool {
        if !self.enabled {
            return false;
        }
        let mut aborted_any = false;
        for call in self.calls_911.values_mut() {
            if call.caller_id == caller_id && call.progress == CallProgress::InProgress {
                call.progress = CallProgress::Aborted;
                self.stats.calls_911_aborted += 1;
                aborted_any = true;
            }
        }
        if aborted_any {
            // If this caller was a covert-dialing store shopper, force them to floor cover.
            for rob in self.store_robberies.values_mut() {
                for shopper in &mut rob.shoppers {
                    if shopper.citizen_id == caller_id {
                        shopper.forced_to_cover = true;
                    }
                }
            }
            if let Some(wr) = self.witness_reactions.get_mut(&caller_id) {
                wr.role = WitnessRole::ScatterFlee;
            }
        }
        aborted_any
    }

    /// Intimidate all witnesses within range of `player_pos`, aborting any in-progress 911 calls.
    /// Returns the sorted list of caller `CitizenId`s whose 911 calls were aborted.
    pub fn intimidate_nearby(
        &mut self,
        player_pos: P2,
        player_armed: bool,
        time: f64,
    ) -> Vec<CitizenId> {
        if !self.enabled {
            return Vec::new();
        }
        let radius = if player_armed {
            INTIMIDATE_ARMED_RADIUS_M
        } else {
            INTIMIDATE_UNARMED_RADIUS_M
        };
        let to_abort: Vec<CitizenId> = self
            .calls_911
            .values()
            .filter(|c| {
                c.progress == CallProgress::InProgress
                    && geom::hypot(c.caller_pos[0] - player_pos[0], c.caller_pos[1] - player_pos[1])
                        <= radius
            })
            .map(|c| c.caller_id)
            .collect();

        let mut aborted = Vec::new();
        for cid in to_abort {
            if self.abort_911_call(cid, time) {
                aborted.push(cid);
            }
        }
        aborted.sort_unstable();
        aborted.dedup();
        aborted
    }

    // -----------------------------------------------------------------------
    // Fixed-Step Simulation Tick
    // -----------------------------------------------------------------------

    /// Advance all active crime state machines by `dt` seconds on the single 60 Hz clock.
    /// Returns an empty `CrimeStepOutput` in O(1) with zero allocations when disabled.
    pub fn step(
        &mut self,
        citizens: &[CrimeCitizenInput],
        player_pos: P2,
        player_armed: bool,
        dt: f64,
        time: f64,
    ) -> CrimeStepOutput {
        if !self.enabled {
            return CrimeStepOutput::default();
        }
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };

        // Index live citizen positions deterministically for fast lookup.
        let mut live_pos: BTreeMap<CitizenId, P2> = BTreeMap::new();
        for c in citizens {
            live_pos.insert(c.citizen_id, c.pos);
            self.citizen_profiles.insert(c.citizen_id, c.profile());
        }

        let mut out = CrimeStepOutput::default();

        // 1. Step Shove / Brawl Escalation states.
        self.step_shoves(&live_pos, player_pos, dt, time, &mut out.directives);

        // 2. Step Occupied-Vehicle Carjacking encounters.
        self.step_carjackings(
            citizens,
            &live_pos,
            player_pos,
            dt,
            time,
            &mut out.directives,
            &mut out.vehicle_directives,
        );

        // 3. Step Store Robbery encounters.
        self.step_store_robberies(&live_pos, player_pos, player_armed, dt, time, &mut out.directives);

        // 4. Step Outdoor Bystander Witness reactions.
        self.step_witnesses(&live_pos, dt, &mut out.directives);

        // 5. Step Witness 911 Phone Calls (may override/emit Dial911 directives & dispatch orders).
        self.step_911_calls(&live_pos, dt, time, &mut out.directives);

        // 6. Drain queued one-shot events into step output.
        out.dialogue_triggers = std::mem::take(&mut self.pending_dialogue);
        out.commotions = std::mem::take(&mut self.pending_commotions);
        out.gossip_reports = std::mem::take(&mut self.pending_gossip);
        out.dispatch_orders = std::mem::take(&mut self.pending_dispatches);

        out
    }

    // -----------------------------------------------------------------------
    // Internal Subsystem Steppers
    // -----------------------------------------------------------------------

    fn step_shoves(
        &mut self,
        live_pos: &BTreeMap<CitizenId, P2>,
        player_pos: P2,
        dt: f64,
        time: f64,
        directives: &mut Vec<CrimeDirective>,
    ) {
        let mut expired = Vec::new();
        let mut brawl_commotions = Vec::new();

        for (&cid, st) in &mut self.shove_states {
            if let Some(&pos) = live_pos.get(&cid) {
                st.citizen_pos = pos;
            }
            st.aggressor_pos = player_pos;
            st.stage_elapsed_s += dt;

            match st.stage {
                ShoveEscalationStage::Idle => {
                    if time - st.last_shove_s >= SHOVE_DECAY_S {
                        expired.push(cid);
                    }
                    continue;
                }
                ShoveEscalationStage::ShoveRecoil => {
                    if st.stage_elapsed_s >= st.stage_duration_s {
                        st.stage = ShoveEscalationStage::GlareHold;
                        st.stage_elapsed_s = 0.0;
                        st.stage_duration_s = SHOVE_GLARE_DURATION_S;
                    }
                }
                ShoveEscalationStage::AggressivePushBack => {
                    if st.stage_elapsed_s >= st.stage_duration_s {
                        st.stage = ShoveEscalationStage::GlareHold;
                        st.stage_elapsed_s = 0.0;
                        st.stage_duration_s = 1.40;
                    }
                }
                ShoveEscalationStage::GlareHold
                | ShoveEscalationStage::SternWarningHold
                | ShoveEscalationStage::PanicRetreat
                | ShoveEscalationStage::PanicFlee => {
                    if st.stage_elapsed_s >= st.stage_duration_s {
                        st.stage = ShoveEscalationStage::Idle;
                        st.stage_elapsed_s = 0.0;
                        st.stage_duration_s = 0.0;
                        continue;
                    }
                }
                ShoveEscalationStage::MeleeBrawl => {
                    st.total_brawl_s += dt;
                    let dist = geom::hypot(
                        st.citizen_pos[0] - player_pos[0],
                        st.citizen_pos[1] - player_pos[1],
                    );
                    if dist > MELEE_BRAWL_DISENGAGE_DIST_M {
                        st.disengage_timer_s += dt;
                    } else {
                        st.disengage_timer_s = 0.0;
                    }
                    if st.total_brawl_s >= MELEE_BRAWL_MAX_DURATION_S
                        || st.disengage_timer_s >= MELEE_BRAWL_DISENGAGE_HOLD_S
                    {
                        st.stage = ShoveEscalationStage::Idle;
                        st.brawl_phase = None;
                        st.stage_elapsed_s = 0.0;
                        continue;
                    }

                    let mut phase = st.brawl_phase.unwrap_or(BrawlPhase::Guard);
                    st.brawl_phase_elapsed_s += dt;
                    while st.brawl_phase_elapsed_s >= phase.duration_s() {
                        st.brawl_phase_elapsed_s -= phase.duration_s();
                        let next = phase.next();
                        if next == BrawlPhase::Swing {
                            brawl_commotions.push(CrimeCommotion {
                                incident_id: st.incident_id,
                                pos: st.citizen_pos,
                                radius_m: 18.0,
                                severity: 0.72,
                                crime_kind: CrimeKind::StreetBrawl,
                                source_id: cid,
                                time,
                            });
                        }
                        if next == BrawlPhase::Guard {
                            st.brawl_cycles_completed += 1;
                        }
                        phase = next;
                    }
                    st.brawl_phase = Some(phase);
                }
            }

            // Emit active directive for non-Idle shove/brawl states.
            let dir_away = unit_dir_xz(player_pos, st.citizen_pos);
            let (pose_hint, pose_phase, target_pos, speed_scale, hold_position, social_state, fear, anger) =
                match st.stage {
                    ShoveEscalationStage::ShoveRecoil => (
                        CrimePoseHint::ShoveRecoil,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        None,
                        0.0,
                        true,
                        SocialState::Glare,
                        0.30,
                        0.72,
                    ),
                    ShoveEscalationStage::GlareHold => (
                        CrimePoseHint::None,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        None,
                        0.0,
                        true,
                        SocialState::Glare,
                        0.15,
                        0.78,
                    ),
                    ShoveEscalationStage::AggressivePushBack => (
                        CrimePoseHint::PushBack,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        Some([
                            player_pos[0] + f64::from(dir_away[0]) * 0.85,
                            player_pos[1] + f64::from(dir_away[1]) * 0.85,
                        ]),
                        0.85,
                        false,
                        SocialState::ArgueTalk,
                        0.05,
                        0.95,
                    ),
                    ShoveEscalationStage::SternWarningHold => (
                        CrimePoseHint::BrawlGuard,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        Some([
                            st.citizen_pos[0] + f64::from(dir_away[0]) * 0.65,
                            st.citizen_pos[1] + f64::from(dir_away[1]) * 0.65,
                        ]),
                        0.45,
                        true,
                        SocialState::ArgueTalk,
                        0.22,
                        0.85,
                    ),
                    ShoveEscalationStage::PanicRetreat => (
                        CrimePoseHint::None,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        Some([
                            st.citizen_pos[0] + f64::from(dir_away[0]) * 18.0,
                            st.citizen_pos[1] + f64::from(dir_away[1]) * 18.0,
                        ]),
                        1.55,
                        false,
                        SocialState::PanicFlee,
                        0.88,
                        0.10,
                    ),
                    ShoveEscalationStage::MeleeBrawl => {
                        let phase = st.brawl_phase.unwrap_or(BrawlPhase::Guard);
                        let pfrac = safe_frac(st.brawl_phase_elapsed_s, phase.duration_s());
                        let engage_target = [
                            player_pos[0] + f64::from(dir_away[0]) * 1.15,
                            player_pos[1] + f64::from(dir_away[1]) * 1.15,
                        ];
                        (
                            phase.pose_hint(),
                            pfrac,
                            Some(engage_target),
                            1.15,
                            matches!(phase, BrawlPhase::Windup | BrawlPhase::Swing),
                            SocialState::ConfrontThief,
                            0.05,
                            1.0,
                        )
                    }
                    ShoveEscalationStage::PanicFlee => (
                        CrimePoseHint::None,
                        safe_frac(st.stage_elapsed_s, st.stage_duration_s),
                        Some([
                            st.citizen_pos[0] + f64::from(dir_away[0]) * 26.0,
                            st.citizen_pos[1] + f64::from(dir_away[1]) * 26.0,
                        ]),
                        1.70,
                        false,
                        SocialState::PanicFlee,
                        0.96,
                        0.05,
                    ),
                    ShoveEscalationStage::Idle => continue,
                };

            directives.push(CrimeDirective {
                citizen_id: cid,
                incident_id: st.incident_id,
                crime_kind: if st.stage == ShoveEscalationStage::MeleeBrawl {
                    CrimeKind::StreetBrawl
                } else {
                    CrimeKind::AssaultShove
                },
                pose_hint,
                pose_phase,
                impulse_dir_xz: if st.stage == ShoveEscalationStage::ShoveRecoil {
                    st.push_dir_xz
                } else {
                    [0.0, 0.0]
                },
                target_pos,
                face_pos: player_pos,
                speed_scale,
                hold_position,
                social_state,
                held_prop: HeldPropKind::None,
                fear_intensity: fear,
                anger_intensity: anger,
                shove_pain: if st.stage == ShoveEscalationStage::ShoveRecoil { 0.95 } else { 0.0 },
                escalation_level: st.escalation_level,
            });
        }

        for cid in expired {
            self.shove_states.remove(&cid);
        }
        self.pending_commotions.extend(brawl_commotions);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_carjackings(
        &mut self,
        citizens: &[CrimeCitizenInput],
        live_pos: &BTreeMap<CitizenId, P2>,
        player_pos: P2,
        dt: f64,
        time: f64,
        directives: &mut Vec<CrimeDirective>,
        vehicle_directives: &mut Vec<CrimeVehicleDirective>,
    ) {
        let enc_ids: Vec<u32> = self.carjackings.keys().copied().collect();
        let mut to_alert_witnesses: Vec<(u32, P2, f32, bool, bool, Vec<CitizenId>)> = Vec::new();
        let mut calls_to_start: Vec<(CitizenId, P2, u32, P2, f32, bool, bool)> = Vec::new();
        let mut resolved_ids = Vec::new();

        for enc_id in enc_ids {
            let Some(enc) = self.carjackings.get_mut(&enc_id) else {
                continue;
            };
            if enc.stage == CarjackStage::Resolved {
                resolved_ids.push(enc_id);
                continue;
            }
            if let Some(&pos) = live_pos.get(&enc.driver_id) {
                if enc.vehicle_captured {
                    enc.driver_pos = pos;
                }
            }
            enc.stage_elapsed_s += dt;

            // Stage transitions.
            match enc.stage {
                CarjackStage::ApproachDoor => {
                    if enc.stage_elapsed_s >= CARJACK_APPROACH_S {
                        enc.stage = CarjackStage::DriverNotice;
                        enc.stage_elapsed_s = 0.0;
                    }
                }
                CarjackStage::DriverNotice => {
                    if enc.stage_elapsed_s >= CARJACK_DRIVER_NOTICE_S {
                        enc.stage_elapsed_s = 0.0;
                        match enc.outcome {
                            CarjackOutcome::LockAndPanicDrive => {
                                enc.stage = CarjackStage::LockAndPanicDrive;
                                enc.doors_locked = true;
                                enc.tires_chirped = true;
                                self.pending_dialogue.push(CrimeDialogueTrigger {
                                    speaker_id: enc.driver_id,
                                    target_id: None,
                                    incident_id: enc.incident_id,
                                    kind: CrimeDialogueKind::CarjackingLockFlee,
                                    escalation_turn: 1,
                                    emotion_tag: "carjack_panic",
                                    priority: PRIORITY_EMERGENCY,
                                    pos: enc.vehicle_pos,
                                    context_hint: "driver locks doors chirps tires floors gas".to_string(),
                                });
                                self.pending_commotions.push(CrimeCommotion {
                                    incident_id: enc.incident_id,
                                    pos: enc.vehicle_pos,
                                    radius_m: 26.0,
                                    severity: 0.78,
                                    crime_kind: CrimeKind::Carjacking,
                                    source_id: enc.driver_id,
                                    time,
                                });
                            }
                            CarjackOutcome::PullOutStruggle => {
                                enc.stage = CarjackStage::PullOutStruggle;
                                self.pending_dialogue.push(CrimeDialogueTrigger {
                                    speaker_id: enc.driver_id,
                                    target_id: None,
                                    incident_id: enc.incident_id,
                                    kind: CrimeDialogueKind::CarjackingStruggle,
                                    escalation_turn: 1,
                                    emotion_tag: "shove_furious",
                                    priority: PRIORITY_EMERGENCY,
                                    pos: enc.vehicle_pos,
                                    context_hint: "driver resisting door pull struggle".to_string(),
                                });
                                self.pending_commotions.push(CrimeCommotion {
                                    incident_id: enc.incident_id,
                                    pos: enc.vehicle_pos,
                                    radius_m: 28.0,
                                    severity: 0.90,
                                    crime_kind: CrimeKind::Carjacking,
                                    source_id: enc.driver_id,
                                    time,
                                });
                            }
                            CarjackOutcome::ComplyAndBail => {
                                enc.stage = CarjackStage::ComplyHandsUp;
                                enc.vehicle_captured = true;
                                enc.driver_pos = enc.curb_eject_pos;
                                self.pending_dialogue.push(CrimeDialogueTrigger {
                                    speaker_id: enc.driver_id,
                                    target_id: None,
                                    incident_id: enc.incident_id,
                                    kind: CrimeDialogueKind::CarjackingComply,
                                    escalation_turn: 1,
                                    emotion_tag: "carjack_panic",
                                    priority: PRIORITY_EMERGENCY,
                                    pos: enc.driver_pos,
                                    context_hint: "Take it, just don't shoot! driver complies backing away".to_string(),
                                });
                                self.pending_commotions.push(CrimeCommotion {
                                    incident_id: enc.incident_id,
                                    pos: enc.vehicle_pos,
                                    radius_m: 24.0,
                                    severity: if enc.player_armed { 0.95 } else { 0.80 },
                                    crime_kind: CrimeKind::Carjacking,
                                    source_id: enc.driver_id,
                                    time,
                                });
                            }
                        }

                        if !enc.witnesses_alerted {
                            enc.witnesses_alerted = true;
                            let mut excluded = Vec::with_capacity(1 + enc.passengers.len());
                            excluded.push(enc.driver_id);
                            for p in &enc.passengers {
                                excluded.push(p.citizen_id);
                            }
                            to_alert_witnesses.push((
                                enc.incident_id,
                                enc.vehicle_pos,
                                if enc.player_armed { 0.95 } else { 0.85 },
                                enc.player_armed,
                                enc.outcome == CarjackOutcome::PullOutStruggle,
                                excluded,
                            ));
                        }
                        if !enc.gossip_emitted {
                            enc.gossip_emitted = true;
                            self.pending_gossip.push(CrimeGossipReport {
                                incident_id: enc.incident_id,
                                reporter_id: enc.driver_id,
                                pos: enc.vehicle_pos,
                                crime_kind: CrimeKind::Carjacking,
                                severity: if enc.player_armed { 0.95 } else { 0.85 },
                                summary_tag: CrimeKind::Carjacking.gossip_tag(),
                                reported_at_s: time,
                            });
                        }
                    }
                }
                CarjackStage::LockAndPanicDrive => {
                    // Advance synthetic vehicle position forward along evade_heading.
                    let (s, c) = enc.evade_heading.sin_cos();
                    let step_m = f64::from(enc.evade_speed_mps) * dt;
                    enc.vehicle_pos[0] += s * step_m;
                    enc.vehicle_pos[1] += c * step_m;
                    enc.driver_pos = enc.vehicle_pos;
                    if enc.stage_elapsed_s >= f64::from(enc.evade_duration_s) {
                        enc.stage = CarjackStage::Resolved;
                        resolved_ids.push(enc_id);
                        continue;
                    }
                }
                CarjackStage::PullOutStruggle => {
                    if enc.stage_elapsed_s >= CARJACK_STRUGGLE_S {
                        enc.stage = CarjackStage::CurbTumble;
                        enc.stage_elapsed_s = 0.0;
                        enc.vehicle_captured = true;
                        enc.driver_pos = enc.curb_eject_pos;
                        self.pending_commotions.push(CrimeCommotion {
                            incident_id: enc.incident_id,
                            pos: enc.driver_pos,
                            radius_m: 20.0,
                            severity: 0.82,
                            crime_kind: CrimeKind::Carjacking,
                            source_id: enc.driver_id,
                            time,
                        });
                    }
                }
                CarjackStage::CurbTumble => {
                    if enc.stage_elapsed_s >= CARJACK_CURB_TUMBLE_S {
                        enc.stage_elapsed_s = 0.0;
                        if enc.driver_post_confront {
                            enc.stage = CarjackStage::PostEjectConfront;
                            self.pending_dialogue.push(CrimeDialogueTrigger {
                                speaker_id: enc.driver_id,
                                target_id: None,
                                incident_id: enc.incident_id,
                                kind: CrimeDialogueKind::CarjackingStruggle,
                                escalation_turn: 2,
                                emotion_tag: "brawl_aggressive",
                                priority: PRIORITY_EMERGENCY,
                                pos: enc.driver_pos,
                                context_hint: "ejected driver angrily chases carjacker".to_string(),
                            });
                        } else {
                            enc.stage = CarjackStage::PostEjectCall911;
                            calls_to_start.push((
                                enc.driver_id,
                                enc.driver_pos,
                                enc.incident_id,
                                enc.vehicle_pos,
                                if enc.player_armed { 0.96 } else { 0.86 },
                                enc.player_armed,
                                true,
                            ));
                        }
                    }
                }
                CarjackStage::PostEjectConfront | CarjackStage::PostEjectCall911 => {
                    if enc.stage_elapsed_s >= CARJACK_POST_REACTION_S {
                        enc.stage = CarjackStage::Resolved;
                        resolved_ids.push(enc_id);
                        continue;
                    }
                }
                CarjackStage::ComplyHandsUp => {
                    if enc.stage_elapsed_s >= CARJACK_COMPLY_HANDSUP_S {
                        enc.stage = CarjackStage::BailAndFlee;
                        enc.stage_elapsed_s = 0.0;
                    }
                }
                CarjackStage::BailAndFlee => {
                    if enc.stage_elapsed_s >= 4.50 {
                        enc.stage = CarjackStage::Resolved;
                        resolved_ids.push(enc_id);
                        continue;
                    }
                }
                CarjackStage::Resolved => {
                    resolved_ids.push(enc_id);
                    continue;
                }
            }

            // Emit vehicle directive.
            let passenger_door_open = enc.stage != CarjackStage::ApproachDoor
                && enc.stage != CarjackStage::DriverNotice
                && !enc.doors_locked
                && enc
                    .passengers
                    .iter()
                    .any(|p| p.outcome != PassengerOutcome::FreezeHandsUp || enc.stage_elapsed_s > 0.4);
            vehicle_directives.push(CrimeVehicleDirective {
                vehicle_id: enc.vehicle_id,
                encounter_id: enc.encounter_id,
                doors_locked: enc.doors_locked,
                driver_door_open: matches!(
                    enc.stage,
                    CarjackStage::PullOutStruggle
                        | CarjackStage::CurbTumble
                        | CarjackStage::ComplyHandsUp
                ),
                passenger_door_open,
                tires_chirp: enc.tires_chirped && enc.stage_elapsed_s < 0.85,
                evade_speed_mps: if enc.stage == CarjackStage::LockAndPanicDrive {
                    enc.evade_speed_mps
                } else {
                    0.0
                },
                evade_heading: enc.evade_heading,
                evade_duration_s: enc.evade_duration_s,
                vehicle_captured: enc.vehicle_captured,
            });

            // Emit driver directive.
            let away = unit_dir_xz(player_pos, enc.driver_pos);
            let (pose_hint, pose_phase, target_pos, speed_scale, hold_pos, social, fear, anger) =
                match enc.stage {
                    CarjackStage::ApproachDoor => (
                        CrimePoseHint::None,
                        safe_frac(enc.stage_elapsed_s, CARJACK_APPROACH_S),
                        None,
                        0.0,
                        true,
                        SocialState::BystanderLook,
                        0.30,
                        0.10,
                    ),
                    CarjackStage::DriverNotice => (
                        CrimePoseHint::None,
                        safe_frac(enc.stage_elapsed_s, CARJACK_DRIVER_NOTICE_S),
                        None,
                        0.0,
                        true,
                        SocialState::PanicFlee,
                        0.72,
                        0.25,
                    ),
                    CarjackStage::LockAndPanicDrive => (
                        CrimePoseHint::None,
                        safe_frac(enc.stage_elapsed_s, f64::from(enc.evade_duration_s)),
                        None,
                        0.0,
                        true,
                        SocialState::PanicFlee,
                        0.82,
                        0.35,
                    ),
                    CarjackStage::PullOutStruggle => (
                        CrimePoseHint::CarDoorStruggle,
                        safe_frac(enc.stage_elapsed_s, CARJACK_STRUGGLE_S),
                        None,
                        0.0,
                        true,
                        SocialState::ConfrontThief,
                        0.45,
                        0.92,
                    ),
                    CarjackStage::CurbTumble => (
                        CrimePoseHint::CurbTumble,
                        safe_frac(enc.stage_elapsed_s, CARJACK_CURB_TUMBLE_S),
                        Some(enc.curb_eject_pos),
                        0.0,
                        true,
                        SocialState::PanicFlee,
                        0.68,
                        0.65,
                    ),
                    CarjackStage::PostEjectConfront => (
                        CrimePoseHint::BrawlGuard,
                        safe_frac(enc.stage_elapsed_s, CARJACK_POST_REACTION_S),
                        Some(player_pos),
                        1.40,
                        false,
                        SocialState::ConfrontThief,
                        0.15,
                        0.98,
                    ),
                    CarjackStage::PostEjectCall911 => (
                        CrimePoseHint::Dial911,
                        safe_frac(enc.stage_elapsed_s, CARJACK_POST_REACTION_S),
                        Some([
                            enc.driver_pos[0] + f64::from(away[0]) * 5.0,
                            enc.driver_pos[1] + f64::from(away[1]) * 5.0,
                        ]),
                        0.80,
                        false,
                        SocialState::PanicFlee,
                        0.75,
                        0.40,
                    ),
                    CarjackStage::ComplyHandsUp => (
                        CrimePoseHint::HandsUpSurrender,
                        safe_frac(enc.stage_elapsed_s, CARJACK_COMPLY_HANDSUP_S),
                        Some([
                            enc.driver_pos[0] + f64::from(away[0]) * 2.4,
                            enc.driver_pos[1] + f64::from(away[1]) * 2.4,
                        ]),
                        0.55,
                        false,
                        SocialState::PanicFlee,
                        0.95,
                        0.05,
                    ),
                    CarjackStage::BailAndFlee => (
                        CrimePoseHint::None,
                        safe_frac(enc.stage_elapsed_s, 4.50),
                        Some([
                            enc.driver_pos[0] + f64::from(away[0]) * 24.0,
                            enc.driver_pos[1] + f64::from(away[1]) * 24.0,
                        ]),
                        1.65,
                        false,
                        SocialState::PanicFlee,
                        0.92,
                        0.05,
                    ),
                    CarjackStage::Resolved => continue,
                };

            directives.push(CrimeDirective {
                citizen_id: enc.driver_id,
                incident_id: enc.incident_id,
                crime_kind: CrimeKind::Carjacking,
                pose_hint,
                pose_phase,
                impulse_dir_xz: [0.0, 0.0],
                target_pos,
                face_pos: player_pos,
                speed_scale,
                hold_position: hold_pos,
                social_state: social,
                held_prop: if pose_hint == CrimePoseHint::Dial911 {
                    HeldPropKind::Phone
                } else {
                    HeldPropKind::None
                },
                fear_intensity: fear,
                anger_intensity: anger,
                shove_pain: match enc.stage {
                    CarjackStage::CurbTumble => 0.78,
                    CarjackStage::PullOutStruggle => 0.45,
                    _ => 0.0,
                },
                escalation_level: 3,
            });

            // Independent passenger updates once driver notices threat.
            let active_for_passengers = !matches!(
                enc.stage,
                CarjackStage::ApproachDoor | CarjackStage::DriverNotice
            );
            if active_for_passengers {
                for passenger in &mut enc.passengers {
                    passenger.elapsed_s += dt;
                    if let Some(&ppos) = live_pos.get(&passenger.citizen_id) {
                        if passenger.bailed_out {
                            passenger.pos = ppos;
                        }
                    }
                    if enc.stage == CarjackStage::LockAndPanicDrive {
                        // Locked inside speeding car: passenger still reflects their individual fear reaction.
                        passenger.pos = enc.vehicle_pos;
                        let p_pose = match passenger.outcome {
                            PassengerOutcome::FreezeHandsUp => CrimePoseHint::HandsUpSurrender,
                            PassengerOutcome::BailOppositeDoor | PassengerOutcome::ScreamAndFlee => {
                                CrimePoseHint::CrouchCover
                            }
                        };
                        directives.push(CrimeDirective {
                            citizen_id: passenger.citizen_id,
                            incident_id: enc.incident_id,
                            crime_kind: CrimeKind::Carjacking,
                            pose_hint: p_pose,
                            pose_phase: safe_frac(passenger.elapsed_s, 2.0),
                            impulse_dir_xz: [0.0, 0.0],
                            target_pos: None,
                            face_pos: player_pos,
                            speed_scale: 0.0,
                            hold_position: true,
                            social_state: SocialState::PanicFlee,
                            held_prop: HeldPropKind::None,
                            fear_intensity: 0.92,
                            anger_intensity: 0.05,
                            shove_pain: 0.0,
                            escalation_level: 3,
                        });
                        continue;
                    }

                    if !passenger.bailed_out {
                        passenger.bailed_out = true;
                        passenger.pos = passenger.opposite_door_pos;
                    }
                    if !passenger.dialogue_emitted
                        && matches!(
                            passenger.outcome,
                            PassengerOutcome::ScreamAndFlee | PassengerOutcome::BailOppositeDoor
                        )
                    {
                        passenger.dialogue_emitted = true;
                        self.pending_dialogue.push(CrimeDialogueTrigger {
                            speaker_id: passenger.citizen_id,
                            target_id: None,
                            incident_id: enc.incident_id,
                            kind: CrimeDialogueKind::PassengerBailScream,
                            escalation_turn: 2,
                            emotion_tag: "carjack_panic",
                            priority: PRIORITY_EMERGENCY,
                            pos: passenger.pos,
                            context_hint: match passenger.outcome {
                                PassengerOutcome::BailOppositeDoor => {
                                    "passenger bailing out opposite door"
                                }
                                PassengerOutcome::ScreamAndFlee => {
                                    "passenger screaming and bolting away"
                                }
                                PassengerOutcome::FreezeHandsUp => "passenger frozen hands up",
                            }
                            .to_string(),
                        });
                    }

                    let p_away = unit_dir_xz(player_pos, passenger.pos);
                    let (p_pose, p_target, p_speed, p_hold) = match passenger.outcome {
                        PassengerOutcome::BailOppositeDoor => (
                            CrimePoseHint::None,
                            Some([
                                passenger.opposite_door_pos[0] + f64::from(p_away[0]) * 18.0,
                                passenger.opposite_door_pos[1] + f64::from(p_away[1]) * 18.0,
                            ]),
                            1.60,
                            false,
                        ),
                        PassengerOutcome::FreezeHandsUp => {
                            if passenger.elapsed_s < 2.2 {
                                (CrimePoseHint::HandsUpSurrender, None, 0.0, true)
                            } else {
                                (
                                    CrimePoseHint::None,
                                    Some([
                                        passenger.pos[0] + f64::from(p_away[0]) * 16.0,
                                        passenger.pos[1] + f64::from(p_away[1]) * 16.0,
                                    ]),
                                    1.45,
                                    false,
                                )
                            }
                        }
                        PassengerOutcome::ScreamAndFlee => (
                            CrimePoseHint::None,
                            Some([
                                passenger.pos[0] + f64::from(p_away[0]) * 26.0,
                                passenger.pos[1] + f64::from(p_away[1]) * 26.0,
                            ]),
                            1.75,
                            false,
                        ),
                    };

                    directives.push(CrimeDirective {
                        citizen_id: passenger.citizen_id,
                        incident_id: enc.incident_id,
                        crime_kind: CrimeKind::Carjacking,
                        pose_hint: p_pose,
                        pose_phase: safe_frac(passenger.elapsed_s, 2.5),
                        impulse_dir_xz: [0.0, 0.0],
                        target_pos: p_target,
                        face_pos: player_pos,
                        speed_scale: p_speed,
                        hold_position: p_hold,
                        social_state: SocialState::PanicFlee,
                        held_prop: HeldPropKind::None,
                        fear_intensity: 0.94,
                        anger_intensity: 0.05,
                        shove_pain: 0.0,
                        escalation_level: 3,
                    });
                }
            }
        }

        for (inc_id, pos, sev, armed, ems, excl) in to_alert_witnesses {
            self.alert_witnesses(
                inc_id,
                CrimeKind::Carjacking,
                pos,
                sev,
                armed,
                ems,
                &excl,
                citizens,
                time,
            );
        }
        for (caller, cpos, inc_id, ipos, sev, armed, ems) in calls_to_start {
            let _ = self.start_911_call(
                caller,
                cpos,
                inc_id,
                ipos,
                CrimeKind::Carjacking,
                sev,
                armed,
                ems,
                false,
                time,
            );
        }
        for enc_id in resolved_ids {
            self.carjackings.remove(&enc_id);
        }
    }

    fn step_store_robberies(
        &mut self,
        live_pos: &BTreeMap<CitizenId, P2>,
        player_pos: P2,
        player_armed: bool,
        dt: f64,
        time: f64,
        directives: &mut Vec<CrimeDirective>,
    ) {
        let enc_ids: Vec<u32> = self.store_robberies.keys().copied().collect();
        let mut alarm_dispatches: Vec<(u32, P2, f32, bool)> = Vec::new();
        let mut resolved_ids = Vec::new();

        for enc_id in enc_ids {
            let Some(rob) = self.store_robberies.get_mut(&enc_id) else {
                continue;
            };
            if rob.resolved {
                resolved_ids.push(enc_id);
                continue;
            }
            rob.elapsed_s += dt;
            rob.player_pos = player_pos;
            rob.player_armed = rob.player_armed || player_armed;

            let player_dist =
                geom::hypot(player_pos[0] - rob.store_pos[0], player_pos[1] - rob.store_pos[1]);
            if player_dist > ROBBERY_EXIT_RESOLVE_DIST_M {
                rob.player_away_s += dt;
            } else {
                rob.player_away_s = 0.0;
            }

            if rob.player_away_s >= ROBBERY_EXIT_RESOLVE_HOLD_S
                || rob.elapsed_s >= ROBBERY_MAX_DURATION_S
            {
                rob.resolved = true;
                for c in &mut rob.cashiers {
                    c.stage = CashierRobberyStage::Resolved;
                }
                if !rob.gossip_emitted {
                    rob.gossip_emitted = true;
                    self.pending_gossip.push(CrimeGossipReport {
                        incident_id: rob.incident_id,
                        reporter_id: rob
                            .cashiers
                            .first()
                            .map(|c| c.citizen_id)
                            .or_else(|| rob.shoppers.first().map(|s| s.citizen_id))
                            .unwrap_or(0),
                        pos: rob.store_pos,
                        crime_kind: CrimeKind::StoreRobbery,
                        severity: if rob.player_armed { 0.96 } else { 0.82 },
                        summary_tag: CrimeKind::StoreRobbery.gossip_tag(),
                        reported_at_s: time,
                    });
                }
                resolved_ids.push(enc_id);
                continue;
            }

            // Advance each cashier.
            for cashier in &mut rob.cashiers {
                cashier.stage_elapsed_s += dt;
                match cashier.stage {
                    CashierRobberyStage::NoticeThreat => {
                        if cashier.stage_elapsed_s >= ROBBERY_NOTICE_THREAT_S {
                            cashier.stage = cashier.chosen_branch;
                            cashier.stage_elapsed_s = 0.0;
                            if !cashier.dialogue_emitted {
                                cashier.dialogue_emitted = true;
                                let (dkind, emotion, hint) = match cashier.stage {
                                    CashierRobberyStage::HandsUpComply => (
                                        CrimeDialogueKind::StoreRobberyCashierComply,
                                        "terrified_robbery",
                                        "cashier raises hands trembling complying",
                                    ),
                                    CashierRobberyStage::DuckBehindCounterAlarm => (
                                        CrimeDialogueKind::StoreRobberyCashierAlarm,
                                        "terrified_robbery",
                                        "cashier ducks behind counter reaching silent alarm",
                                    ),
                                    CashierRobberyStage::BraveResist => (
                                        CrimeDialogueKind::StoreRobberyCashierResist,
                                        "brawl_aggressive",
                                        "defiant clerk shouts back confronting unarmed robber",
                                    ),
                                    _ => (
                                        CrimeDialogueKind::StoreRobberyCashierComply,
                                        "terrified_robbery",
                                        "cashier reacts to robbery",
                                    ),
                                };
                                self.pending_dialogue.push(CrimeDialogueTrigger {
                                    speaker_id: cashier.citizen_id,
                                    target_id: None,
                                    incident_id: rob.incident_id,
                                    kind: dkind,
                                    escalation_turn: 1,
                                    emotion_tag: emotion,
                                    priority: PRIORITY_EMERGENCY,
                                    pos: rob.store_pos,
                                    context_hint: hint.to_string(),
                                });
                            }
                        }
                    }
                    CashierRobberyStage::HandsUpComply => {
                        if cashier.stage_elapsed_s >= ROBBERY_HANDS_UP_S {
                            cashier.stage = CashierRobberyStage::OpenRegisterHandCash;
                            cashier.stage_elapsed_s = 0.0;
                        }
                    }
                    CashierRobberyStage::OpenRegisterHandCash => {
                        if cashier.stage_elapsed_s >= ROBBERY_OPEN_REGISTER_S {
                            if !cashier.loot_handed_over {
                                cashier.loot_handed_over = true;
                                rob.total_loot_dropped_usd = rob
                                    .total_loot_dropped_usd
                                    .saturating_add(cashier.loot_value_usd);
                                self.stats.loot_handed_over_count += 1;
                            }
                            cashier.stage = CashierRobberyStage::Cowering;
                            cashier.stage_elapsed_s = 0.0;
                        }
                    }
                    CashierRobberyStage::DuckBehindCounterAlarm => {
                        if !cashier.silent_alarm_triggered
                            && cashier.stage_elapsed_s >= ROBBERY_SILENT_ALARM_DELAY_S
                        {
                            cashier.silent_alarm_triggered = true;
                            rob.silent_alarm_triggered = true;
                            self.stats.silent_alarms_triggered += 1;
                            alarm_dispatches.push((
                                rob.incident_id,
                                rob.store_pos,
                                if rob.player_armed { 0.98 } else { 0.90 },
                                rob.player_armed,
                            ));
                            cashier.stage = CashierRobberyStage::Cowering;
                            cashier.stage_elapsed_s = 0.0;
                        }
                    }
                    CashierRobberyStage::BraveResist => {
                        if cashier.stage_elapsed_s >= ROBBERY_BRAVE_RESIST_S {
                            cashier.stage = CashierRobberyStage::Cowering;
                            cashier.stage_elapsed_s = 0.0;
                        }
                    }
                    CashierRobberyStage::Cowering | CashierRobberyStage::Resolved => {}
                }

                let (pose_hint, pose_phase, social, fear, anger) = match cashier.stage {
                    CashierRobberyStage::NoticeThreat => (
                        CrimePoseHint::None,
                        safe_frac(cashier.stage_elapsed_s, ROBBERY_NOTICE_THREAT_S),
                        SocialState::PanicFlee,
                        0.85,
                        0.10,
                    ),
                    CashierRobberyStage::HandsUpComply => (
                        CrimePoseHint::HandsUpSurrender,
                        safe_frac(cashier.stage_elapsed_s, ROBBERY_HANDS_UP_S),
                        SocialState::PanicFlee,
                        0.96,
                        0.05,
                    ),
                    CashierRobberyStage::OpenRegisterHandCash => (
                        CrimePoseHint::HandsUpSurrender,
                        safe_frac(cashier.stage_elapsed_s, ROBBERY_OPEN_REGISTER_S),
                        SocialState::PanicFlee,
                        0.92,
                        0.05,
                    ),
                    CashierRobberyStage::DuckBehindCounterAlarm => (
                        CrimePoseHint::CrouchCover,
                        safe_frac(cashier.stage_elapsed_s, ROBBERY_SILENT_ALARM_DELAY_S),
                        SocialState::PanicFlee,
                        0.88,
                        0.15,
                    ),
                    CashierRobberyStage::BraveResist => (
                        CrimePoseHint::BrawlGuard,
                        safe_frac(cashier.stage_elapsed_s, ROBBERY_BRAVE_RESIST_S),
                        SocialState::ConfrontThief,
                        0.25,
                        0.95,
                    ),
                    CashierRobberyStage::Cowering => (
                        CrimePoseHint::CrouchCover,
                        1.0,
                        SocialState::PanicFlee,
                        0.90,
                        0.05,
                    ),
                    CashierRobberyStage::Resolved => continue,
                };

                directives.push(CrimeDirective {
                    citizen_id: cashier.citizen_id,
                    incident_id: rob.incident_id,
                    crime_kind: CrimeKind::StoreRobbery,
                    pose_hint,
                    pose_phase,
                    impulse_dir_xz: [0.0, 0.0],
                    target_pos: None,
                    face_pos: player_pos,
                    speed_scale: 0.0,
                    hold_position: true,
                    social_state: social,
                    held_prop: HeldPropKind::None,
                    fear_intensity: fear,
                    anger_intensity: anger,
                    shove_pain: 0.0,
                    escalation_level: 3,
                });
            }

            // Advance each shopper.
            let mut customer_voices_left = 2usize;
            for shopper in &mut rob.shoppers {
                shopper.elapsed_s += dt;
                if let Some(&spos) = live_pos.get(&shopper.citizen_id) {
                    shopper.pos = spos;
                }
                if !shopper.dialogue_emitted && customer_voices_left > 0 {
                    shopper.dialogue_emitted = true;
                    customer_voices_left -= 1;
                    if shopper.role != ShopperRobberyRole::CovertDial911 {
                        self.pending_dialogue.push(CrimeDialogueTrigger {
                            speaker_id: shopper.citizen_id,
                            target_id: None,
                            incident_id: rob.incident_id,
                            kind: CrimeDialogueKind::StoreRobberyCustomer,
                            escalation_turn: 1,
                            emotion_tag: "terrified_robbery",
                            priority: PRIORITY_BARGE_IN,
                            pos: shopper.pos,
                            context_hint: format!("shopper robbery reaction {:?}", shopper.role),
                        });
                    }
                }

                let effective_role = if shopper.forced_to_cover {
                    ShopperRobberyRole::DropToFloorCover
                } else {
                    shopper.role
                };

                let (pose_hint, target_pos, speed_scale, hold_pos, prop) = match effective_role {
                    ShopperRobberyRole::DropToFloorCover => {
                        (CrimePoseHint::CrouchCover, None, 0.0, true, HeldPropKind::None)
                    }
                    ShopperRobberyRole::BoltForExit => (
                        CrimePoseHint::None,
                        shopper.target_pos.or(Some(rob.exit_pos)),
                        1.70,
                        false,
                        HeldPropKind::None,
                    ),
                    ShopperRobberyRole::HideBehindAisle => (
                        CrimePoseHint::CrouchCover,
                        shopper.target_pos,
                        1.25,
                        shopper.elapsed_s >= 1.5,
                        HeldPropKind::None,
                    ),
                    ShopperRobberyRole::CovertDial911 => (
                        CrimePoseHint::Dial911,
                        None,
                        0.0,
                        true,
                        HeldPropKind::Phone,
                    ),
                };

                directives.push(CrimeDirective {
                    citizen_id: shopper.citizen_id,
                    incident_id: rob.incident_id,
                    crime_kind: CrimeKind::StoreRobbery,
                    pose_hint,
                    pose_phase: safe_frac(shopper.elapsed_s, 3.0),
                    impulse_dir_xz: [0.0, 0.0],
                    target_pos,
                    face_pos: player_pos,
                    speed_scale,
                    hold_position: hold_pos,
                    social_state: SocialState::PanicFlee,
                    held_prop: prop,
                    fear_intensity: 0.92,
                    anger_intensity: 0.05,
                    shove_pain: 0.0,
                    escalation_level: 3,
                });
            }
        }

        for (inc_id, pos, sev, armed) in alarm_dispatches {
            self.emit_dispatch_order(
                inc_id,
                pos,
                CrimeKind::StoreRobbery,
                sev,
                armed,
                false,
                true,
                time,
            );
        }
        for enc_id in resolved_ids {
            self.store_robberies.remove(&enc_id);
        }
    }

    fn step_witnesses(
        &mut self,
        live_pos: &BTreeMap<CitizenId, P2>,
        dt: f64,
        directives: &mut Vec<CrimeDirective>,
    ) {
        let mut finished = Vec::new();
        for (&cid, wr) in &mut self.witness_reactions {
            if let Some(&pos) = live_pos.get(&cid) {
                wr.pos = pos;
            }
            wr.elapsed_s += dt;
            if wr.elapsed_s >= wr.duration_s {
                finished.push(cid);
                continue;
            }
            // If this witness is actively running a 911 call, `step_911_calls` emits their directive.
            if wr.role == WitnessRole::Dial911 {
                if let Some(call_id) = wr.call_id {
                    if self
                        .calls_911
                        .get(&call_id)
                        .is_some_and(|c| c.progress == CallProgress::InProgress)
                    {
                        continue;
                    }
                }
            }

            let away = unit_dir_xz(wr.incident_pos, wr.pos);
            let (pose_hint, target_pos, speed_scale, hold_pos, social, prop, fear) = match wr.role {
                WitnessRole::ScatterFlee => (
                    CrimePoseHint::None,
                    Some([
                        wr.pos[0] + f64::from(away[0]) * 22.0,
                        wr.pos[1] + f64::from(away[1]) * 22.0,
                    ]),
                    1.60,
                    false,
                    SocialState::PanicFlee,
                    HeldPropKind::None,
                    0.85,
                ),
                WitnessRole::FilmPhone => (
                    CrimePoseHint::FilmPhone,
                    None,
                    0.0,
                    true,
                    SocialState::BystanderLook,
                    HeldPropKind::Phone,
                    0.35,
                ),
                WitnessRole::Dial911 => (
                    CrimePoseHint::Dial911,
                    None,
                    0.0,
                    true,
                    SocialState::BystanderLook,
                    HeldPropKind::Phone,
                    0.55,
                ),
                WitnessRole::YellWarn => (
                    CrimePoseHint::None,
                    Some([
                        wr.pos[0] + f64::from(away[0]) * 4.5,
                        wr.pos[1] + f64::from(away[1]) * 4.5,
                    ]),
                    0.70,
                    true,
                    SocialState::ArgueTalk,
                    HeldPropKind::None,
                    0.45,
                ),
            };

            directives.push(CrimeDirective {
                citizen_id: cid,
                incident_id: wr.incident_id,
                crime_kind: wr.crime_kind,
                pose_hint,
                pose_phase: safe_frac(wr.elapsed_s, wr.duration_s),
                impulse_dir_xz: [0.0, 0.0],
                target_pos,
                face_pos: wr.incident_pos,
                speed_scale,
                hold_position: hold_pos,
                social_state: social,
                held_prop: prop,
                fear_intensity: fear,
                anger_intensity: if wr.role == WitnessRole::YellWarn { 0.65 } else { 0.15 },
                shove_pain: 0.0,
                escalation_level: 2,
            });
        }
        for cid in finished {
            self.witness_reactions.remove(&cid);
        }
    }

    fn step_911_calls(
        &mut self,
        live_pos: &BTreeMap<CitizenId, P2>,
        dt: f64,
        time: f64,
        directives: &mut Vec<CrimeDirective>,
    ) {
        let mut completed: Vec<(u32, CitizenId, P2, P2, CrimeKind, f32, bool, bool)> = Vec::new();
        let mut stale_ids = Vec::new();

        for (&call_id, call) in &mut self.calls_911 {
            if let Some(&pos) = live_pos.get(&call.caller_id) {
                call.caller_pos = pos;
            }
            match call.progress {
                CallProgress::InProgress => {
                    call.elapsed_s += dt;
                    if call.elapsed_s >= call.duration_s {
                        call.progress = CallProgress::Completed;
                        self.stats.calls_911_completed += 1;
                        completed.push((
                            call.incident_id,
                            call.caller_id,
                            call.caller_pos,
                            call.incident_pos,
                            call.crime_kind,
                            call.severity,
                            call.player_armed,
                            call.ems_needed,
                        ));
                    } else {
                        // Replace any duplicate directive for this citizen with the Dial911 pose.
                        directives.retain(|d| d.citizen_id != call.caller_id);
                        directives.push(CrimeDirective {
                            citizen_id: call.caller_id,
                            incident_id: call.incident_id,
                            crime_kind: call.crime_kind,
                            pose_hint: CrimePoseHint::Dial911,
                            pose_phase: call.fraction(),
                            impulse_dir_xz: [0.0, 0.0],
                            target_pos: None,
                            face_pos: call.incident_pos,
                            speed_scale: 0.0,
                            hold_position: true,
                            social_state: SocialState::BystanderLook,
                            held_prop: HeldPropKind::Phone,
                            fear_intensity: if call.covert { 0.85 } else { 0.65 },
                            anger_intensity: 0.25,
                            shove_pain: 0.0,
                            escalation_level: 3,
                        });
                    }
                }
                CallProgress::Completed | CallProgress::Aborted => {
                    // Retain completed/aborted call records for 30 s so tests/telemetry can inspect them.
                    if time - call.started_at_s > 30.0 {
                        stale_ids.push(call_id);
                    }
                }
            }
        }

        for (inc_id, caller_id, _cpos, ipos, kind, sev, armed, ems) in completed {
            self.emit_dispatch_order(inc_id, ipos, kind, sev, armed, ems, false, time);
            self.pending_gossip.push(CrimeGossipReport {
                incident_id: inc_id,
                reporter_id: caller_id,
                pos: ipos,
                crime_kind: kind,
                severity: sev,
                summary_tag: kind.gossip_tag(),
                reported_at_s: time,
            });
        }

        for call_id in stale_ids {
            self.calls_911.remove(&call_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn alert_witnesses(
        &mut self,
        incident_id: u32,
        crime_kind: CrimeKind,
        incident_pos: P2,
        severity: f32,
        player_armed: bool,
        ems_needed: bool,
        exclude_ids: &[CitizenId],
        candidates: &[CrimeCitizenInput],
        time: f64,
    ) {
        let mut nearby: Vec<(f64, &CrimeCitizenInput)> = candidates
            .iter()
            .filter(|c| {
                !exclude_ids.contains(&c.citizen_id)
                    && !c.in_vehicle
                    && !self.witness_reactions.contains_key(&c.citizen_id)
            })
            .map(|c| {
                let d = geom::hypot(c.pos[0] - incident_pos[0], c.pos[1] - incident_pos[1]);
                (d, c)
            })
            .filter(|&(d, _)| d <= WITNESS_ALERT_RADIUS_M)
            .collect();

        // Deterministic distance + citizen_id sort.
        nearby.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.citizen_id.cmp(&b.1.citizen_id)));

        let mut role_counts = [0u8; 4];
        let mut voiced = 0usize;
        for (_, w) in nearby.into_iter().take(MAX_WITNESSES_PER_INCIDENT) {
            let role = classify_witness_role(
                self.seed,
                w.citizen_id,
                w.profile(),
                player_armed,
                &role_counts,
            );
            role_counts[witness_role_idx(role)] += 1;

            let call_id = if role == WitnessRole::Dial911 {
                self.start_911_call(
                    w.citizen_id,
                    w.pos,
                    incident_id,
                    incident_pos,
                    crime_kind,
                    severity,
                    player_armed,
                    ems_needed,
                    false,
                    time,
                )
            } else {
                None
            };

            if role != WitnessRole::Dial911 && voiced < 2 {
                voiced += 1;
                self.pending_dialogue.push(CrimeDialogueTrigger {
                    speaker_id: w.citizen_id,
                    target_id: None,
                    incident_id,
                    kind: CrimeDialogueKind::WitnessBystanderReact,
                    escalation_turn: 2,
                    emotion_tag: if role == WitnessRole::ScatterFlee {
                        "carjack_panic"
                    } else {
                        "shove_furious"
                    },
                    priority: PRIORITY_ARGUMENT,
                    pos: w.pos,
                    context_hint: format!("witness {:?} to {}", role, crime_kind.as_label()),
                });
            }

            self.witness_reactions.insert(
                w.citizen_id,
                WitnessReactionState {
                    citizen_id: w.citizen_id,
                    incident_id,
                    crime_kind,
                    role,
                    pos: w.pos,
                    incident_pos,
                    elapsed_s: 0.0,
                    duration_s: match role {
                        WitnessRole::ScatterFlee => 7.0,
                        WitnessRole::FilmPhone => 8.5,
                        WitnessRole::Dial911 => 5.5,
                        WitnessRole::YellWarn => 4.5,
                    },
                    call_id,
                    dialogue_emitted: true,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_dispatch_order(
        &mut self,
        incident_id: u32,
        incident_pos: P2,
        crime_kind: CrimeKind,
        severity: f32,
        player_armed: bool,
        ems_needed: bool,
        silent_alarm: bool,
        time: f64,
    ) {
        let sev = severity.clamp(0.0, 1.0);
        // Deduplicate: skip if this incident already dispatched at equal or higher severity.
        if let Some(&prev_sev) = self.dispatched_incidents.get(&incident_id) {
            if sev <= prev_sev + 0.12 {
                return;
            }
        }
        self.dispatched_incidents.insert(incident_id, sev);

        let police_units_needed: u8 = match crime_kind {
            CrimeKind::AssaultShove => 1,
            CrimeKind::StreetBrawl => {
                if sev >= 0.80 { 2 } else { 1 }
            }
            CrimeKind::Carjacking => {
                if player_armed { 3 } else { 2 }
            }
            CrimeKind::StoreRobbery => {
                if player_armed || silent_alarm && sev >= 0.95 { 3 } else { 2 }
            }
            CrimeKind::ArmedThreat => {
                if sev >= 0.85 { 3 } else { 2 }
            }
        };

        let suspect_desc = match (crime_kind, player_armed, silent_alarm) {
            (CrimeKind::StoreRobbery, true, true) => {
                "Silent alarm: armed store robbery in progress".to_string()
            }
            (CrimeKind::StoreRobbery, false, true) => {
                "Silent alarm: store robbery in progress".to_string()
            }
            (CrimeKind::StoreRobbery, true, false) => {
                "911 caller reports armed robbery inside retail store".to_string()
            }
            (CrimeKind::StoreRobbery, false, false) => {
                "911 caller reports store robbery in progress".to_string()
            }
            (CrimeKind::Carjacking, true, _) => {
                "911 caller reports armed carjacking of occupied vehicle".to_string()
            }
            (CrimeKind::Carjacking, false, _) => {
                "911 caller reports forced carjacking in progress".to_string()
            }
            (CrimeKind::StreetBrawl, _, _) => {
                "911 caller reports active street brawl with injuries possible".to_string()
            }
            (CrimeKind::AssaultShove, _, _) => {
                "911 caller reports pedestrian assault on sidewalk".to_string()
            }
            (CrimeKind::ArmedThreat, _, _) => {
                "911 caller reports armed suspect threatening civilians".to_string()
            }
        };

        self.stats.dispatch_orders_emitted += 1;
        self.pending_dispatches.push(CrimeDispatchOrder {
            incident_id,
            incident_pos,
            crime_kind,
            severity: sev,
            police_units_needed: police_units_needed.clamp(1, 3),
            ems_needed,
            suspect_desc,
            reported_at_s: time,
        });
    }
}

// ---------------------------------------------------------------------------
// Pure Deterministic Classifiers & Geometry Helpers
// ---------------------------------------------------------------------------

#[inline]
fn crime_draw(seed: u32, entity_id: u32, salt: &str) -> f64 {
    Key::new()
        .int(seed as u64)
        .str("-crime-")
        .int(entity_id as u64)
        .sep()
        .str(salt)
        .draw()
}

#[inline]
fn safe_frac(elapsed: f64, total: f64) -> f32 {
    if total <= 1e-6 || !elapsed.is_finite() {
        return 1.0;
    }
    (elapsed / total).clamp(0.0, 1.0) as f32
}

#[inline]
fn unit_dir_xz(from: P2, to: P2) -> [f32; 2] {
    let dx = to[0] - from[0];
    let dz = to[1] - from[1];
    let len = geom::hypot(dx, dz);
    if len <= 1e-6 {
        [0.0, 1.0]
    } else {
        [(dx / len) as f32, (dz / len) as f32]
    }
}

/// Personality-driven 2nd-shove branch classifier.
pub fn classify_second_shove(
    personality: ExtendedPersonality,
    vulnerable: bool,
) -> ShoveEscalationStage {
    if vulnerable || personality.courage < 0.32 {
        return ShoveEscalationStage::PanicRetreat;
    }
    let aggression = 0.45 * personality.base.volatility
        + 0.35 * personality.courage
        + 0.20 * (1.0 - personality.base.patience);
    if aggression >= 0.60 && personality.courage >= 0.48 {
        ShoveEscalationStage::AggressivePushBack
    } else {
        ShoveEscalationStage::SternWarningHold
    }
}

/// Realistic 3-way carjacking outcome classifier.
pub fn classify_carjack_outcome(
    lane_clear_ahead: bool,
    engine_running: bool,
    driver_personality: ExtendedPersonality,
    player_armed: bool,
) -> CarjackOutcome {
    let courage = driver_personality.courage;
    let volatility = driver_personality.base.volatility;
    let patience = driver_personality.base.patience;

    if player_armed {
        // Against an armed threat, rational drivers with a clear getaway lane & cool nerves may floor it;
        // otherwise nearly everyone complies to stay alive.
        if engine_running && lane_clear_ahead && courage >= 0.58 && patience >= 0.40 {
            CarjackOutcome::LockAndPanicDrive
        } else if !lane_clear_ahead && courage >= 0.90 && volatility >= 0.85 {
            CarjackOutcome::PullOutStruggle
        } else {
            CarjackOutcome::ComplyAndBail
        }
    } else if engine_running && lane_clear_ahead {
        // Clear escape lane with engine running: moderate/high self-preservation locks doors & floors gas.
        if courage < 0.22 {
            CarjackOutcome::ComplyAndBail
        } else if volatility >= 0.85 && courage >= 0.78 && patience <= 0.22 {
            CarjackOutcome::PullOutStruggle
        } else {
            CarjackOutcome::LockAndPanicDrive
        }
    } else {
        // Boxed in traffic or engine off: cannot speed away.
        if courage < 0.36 {
            CarjackOutcome::ComplyAndBail
        } else {
            CarjackOutcome::PullOutStruggle
        }
    }
}

#[inline]
const fn passenger_outcome_idx(o: PassengerOutcome) -> usize {
    match o {
        PassengerOutcome::BailOppositeDoor => 0,
        PassengerOutcome::FreezeHandsUp => 1,
        PassengerOutcome::ScreamAndFlee => 2,
    }
}

fn classify_passenger_outcome(
    seed: u32,
    passenger_id: CitizenId,
    profile: CrimeCitizenProfile,
    player_armed: bool,
    counts: &[u8; 3],
) -> PassengerOutcome {
    let p = profile.personality;
    let d0 = crime_draw(seed, passenger_id, "pass-bail") as f32;
    let d1 = crime_draw(seed, passenger_id, "pass-freeze") as f32;
    let d2 = crime_draw(seed, passenger_id, "pass-scream") as f32;

    let mut scores = [
        // BailOppositeDoor: favored by decisive/moderate-courage adults.
        0.50 + 0.35 * p.courage + 0.25 * d0 - if player_armed { 0.12 } else { 0.0 },
        // FreezeHandsUp: favored when armed or low courage/high shock.
        0.35 + 0.38 * (1.0 - p.courage) + if player_armed { 0.30 } else { 0.0 } + 0.25 * d1,
        // ScreamAndFlee: favored by high volatility/sociability or children.
        0.40 + 0.35 * p.base.volatility
            + if profile.is_child() { 0.35 } else { 0.0 }
            + 0.25 * d2,
    ];
    for (i, s) in scores.iter_mut().enumerate() {
        *s -= f32::from(counts[i]) * 0.24;
    }

    if scores[0] >= scores[1] && scores[0] >= scores[2] {
        PassengerOutcome::BailOppositeDoor
    } else if scores[1] >= scores[2] {
        PassengerOutcome::FreezeHandsUp
    } else {
        PassengerOutcome::ScreamAndFlee
    }
}

/// Personality-driven store-robbery cashier reaction classifier.
pub fn classify_cashier_branch(
    seed: u32,
    cashier_id: CitizenId,
    personality: ExtendedPersonality,
    vulnerable: bool,
    player_armed: bool,
) -> CashierRobberyStage {
    if vulnerable {
        return CashierRobberyStage::HandsUpComply;
    }
    let courage = personality.courage;
    let volatility = personality.base.volatility;
    let patience = personality.base.patience;

    // Rare brave resistance: only unarmed robber + very high courage & fiery temperament.
    if !player_armed && courage >= 0.78 && volatility >= 0.55 {
        return CashierRobberyStage::BraveResist;
    }
    // Cool-headed cashier ducks behind counter and hits silent alarm at 1.8 s.
    let alarm_score = 0.45 * courage + 0.40 * patience
        + 0.15 * (crime_draw(seed, cashier_id, "cashier-alarm") as f32)
        - if player_armed { 0.08 } else { 0.0 };
    if courage >= 0.50 && patience >= 0.48 && alarm_score >= 0.55 {
        CashierRobberyStage::DuckBehindCounterAlarm
    } else {
        CashierRobberyStage::HandsUpComply
    }
}

#[inline]
const fn shopper_role_idx(r: ShopperRobberyRole) -> usize {
    match r {
        ShopperRobberyRole::DropToFloorCover => 0,
        ShopperRobberyRole::BoltForExit => 1,
        ShopperRobberyRole::HideBehindAisle => 2,
        ShopperRobberyRole::CovertDial911 => 3,
    }
}

fn classify_shopper_role(
    seed: u32,
    shopper_id: CitizenId,
    profile: CrimeCitizenProfile,
    player_armed: bool,
    counts: &[u8; 4],
) -> ShopperRobberyRole {
    let p = profile.personality;
    let d0 = crime_draw(seed, shopper_id, "shop-drop") as f32;
    let d1 = crime_draw(seed, shopper_id, "shop-bolt") as f32;
    let d2 = crime_draw(seed, shopper_id, "shop-aisle") as f32;
    let d3 = crime_draw(seed, shopper_id, "shop-911") as f32;

    let mut scores = [
        // DropToFloorCover
        0.48 + 0.32 * (1.0 - p.courage) + if player_armed { 0.18 } else { 0.0 } + 0.28 * d0,
        // BoltForExit
        0.46 + 0.30 * p.base.volatility + 0.15 * (1.0 - p.base.patience) + 0.28 * d1,
        // HideBehindAisle
        0.46 + 0.25 * p.base.patience + 0.20 * p.curiosity + 0.28 * d2,
        // CovertDial911 (adults only)
        if profile.is_child() {
            -10.0
        } else {
            0.44 + 0.34 * p.courage + 0.20 * p.base.patience + 0.28 * d3
        },
    ];
    // Soft anti-clone diversity penalty so a store crowd naturally spans multiple reactions.
    for (i, s) in scores.iter_mut().enumerate() {
        *s -= f32::from(counts[i]) * 0.32;
    }

    let mut best_i = 0;
    for i in 1..4 {
        if scores[i] > scores[best_i] {
            best_i = i;
        }
    }
    match best_i {
        0 => ShopperRobberyRole::DropToFloorCover,
        1 => ShopperRobberyRole::BoltForExit,
        2 => ShopperRobberyRole::HideBehindAisle,
        _ => ShopperRobberyRole::CovertDial911,
    }
}

#[inline]
const fn witness_role_idx(r: WitnessRole) -> usize {
    match r {
        WitnessRole::ScatterFlee => 0,
        WitnessRole::FilmPhone => 1,
        WitnessRole::Dial911 => 2,
        WitnessRole::YellWarn => 3,
    }
}

fn classify_witness_role(
    seed: u32,
    witness_id: CitizenId,
    profile: CrimeCitizenProfile,
    player_armed: bool,
    counts: &[u8; 4],
) -> WitnessRole {
    let p = profile.personality;
    let d0 = crime_draw(seed, witness_id, "wit-flee") as f32;
    let d1 = crime_draw(seed, witness_id, "wit-film") as f32;
    let d2 = crime_draw(seed, witness_id, "wit-911") as f32;
    let d3 = crime_draw(seed, witness_id, "wit-yell") as f32;

    let mut scores = [
        // ScatterFlee
        0.48 + 0.36 * (1.0 - p.courage)
            + if player_armed || profile.is_vulnerable() { 0.30 } else { 0.0 }
            + 0.26 * d0,
        // FilmPhone (curious bystanders when not immediately vulnerable)
        if profile.is_child() {
            -10.0
        } else {
            0.40 + 0.42 * p.curiosity - if player_armed { 0.22 } else { 0.0 } + 0.26 * d1
        },
        // Dial911 (civic-minded adults)
        if profile.is_child() {
            -10.0
        } else {
            0.46 + 0.30 * p.base.patience + 0.20 * p.courage + 0.26 * d2
        },
        // YellWarn (assertive adults when unarmed)
        if profile.is_vulnerable() || player_armed {
            -10.0
        } else {
            0.34 + 0.34 * p.courage + 0.22 * p.base.volatility + 0.24 * d3
        },
    ];
    for (i, s) in scores.iter_mut().enumerate() {
        *s -= f32::from(counts[i]) * 0.30;
    }

    let mut best_i = 0;
    for i in 1..4 {
        if scores[i] > scores[best_i] {
            best_i = i;
        }
    }
    match best_i {
        0 => WitnessRole::ScatterFlee,
        1 => WitnessRole::FilmPhone,
        2 => WitnessRole::Dial911,
        _ => WitnessRole::YellWarn,
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyCorridorRule, StreetContract,
        StripKind, TrafficGraph, VehicleEnvelope,
    };
    use crate::standards::{SignalTiming, Standards, StreetDims};
    use std::collections::HashSet;

    fn pers(sociability: f32, patience: f32, volatility: f32, courage: f32, curiosity: f32) -> ExtendedPersonality {
        ExtendedPersonality {
            base: Personality {
                sociability,
                patience,
                volatility,
                punctuality: 0.5,
            },
            courage,
            curiosity,
        }
    }

    fn citizen_with(
        id: CitizenId,
        pos: P2,
        p: ExtendedPersonality,
        age_group: AgeGroup,
        age_band: VoiceAgeBand,
    ) -> CrimeCitizenInput {
        CrimeCitizenInput {
            citizen_id: id,
            pos,
            yaw: 0.0,
            personality: p,
            age_group,
            age_band,
            occupation: if age_band == VoiceAgeBand::Senior {
                Occupation::Retiree
            } else {
                Occupation::OfficeWorker
            },
            outdoors: true,
            in_vehicle: false,
        }
    }

    fn make_straight_network() -> Network {
        let paths = eo_data::DataPaths::discover().unwrap();
        let standards = Standards::load(&paths).unwrap();
        let dims = StreetDims::from_standards(&standards).unwrap();
        let timing = SignalTiming::from_standards(&standards).unwrap();
        let env = VehicleEnvelope {
            max_length_m: 13.0,
            max_width_m: dims.vehicle_width_max_m,
            max_height_m: 4.2,
            min_turn_radius_m: 12.0,
        };
        let contract = StreetContract {
            driving_side: DrivingSide::Right,
            rulebook_id: "crime-dispatch-test".into(),
            traffic_graph: TrafficGraph {
                lanes: vec![DrivableLane {
                    id: 1,
                    corridor_id: 1,
                    way_id: "Market St".into(),
                    level_id: 0,
                    kind: StripKind::Travel,
                    role: ContractLaneRole::AllMovements,
                    direction: 1,
                    centerline_3d: vec![[0.0, 0.0, 0.0], [260.0, 0.0, 0.0]],
                    width_m: dims.state_lane_m,
                    speed_limit_mps: 13.4,
                    envelope: env,
                    left_change_legal: false,
                    right_change_legal: false,
                    approach_control: Default::default(),
                    in_roundabout: false,
                    roundabout_id: None,
                    no_lane_change_zones: vec![],
                }],
                turn_arcs: vec![],
                tapers: vec![],
                merges: vec![],
                conflicts: vec![],
                emergency_corridor: EmergencyCorridorRule::CurbPullOver,
                emergency_shoulders: vec![],
                ..Default::default()
            },
            parking_map: Default::default(),
            pedestrian_graph: Default::default(),
            signal_plans: vec![],
            signs: vec![],
            signal_heads: vec![],
        };
        let mut net = Network::new(timing);
        let _ = net.add_contract(&contract, &dims);
        net
    }

    #[test]
    fn crime_disabled_is_zero_cost_off_parity() {
        let mut dir = CrimeDirector::default();
        assert!(!dir.is_enabled());

        let target = CrimeCitizenInput::adult(10, [5.0, 5.0], pers(0.5, 0.5, 0.9, 0.9, 0.5));
        assert_eq!(
            dir.record_player_action(&target, PlayerAction::Shove, [4.0, 5.0], false, &[], 1.0),
            None
        );
        assert_eq!(
            dir.attempt_carjack(100, 10, &[11, 12], [10.0, 10.0], 0.0, true, true, target.personality, false, 1.0),
            None
        );
        assert_eq!(
            dir.trigger_store_robbery(1, [20.0, 20.0], &[30], &[31, 32], [19.0, 20.0], true, 1.0),
            None
        );
        assert_eq!(
            dir.start_911_call(50, [0.0, 0.0], 1, [2.0, 2.0], CrimeKind::Carjacking, 0.9, false, false, false, 1.0),
            None
        );

        let out = dir.step(&[target], [4.0, 5.0], false, 1.0 / 60.0, 1.0);
        assert!(out.is_empty());
        assert_eq!(dir.stats, CrimeStats::default());
        assert_eq!(dir.active_shove_count(), 0);
        assert_eq!(dir.active_carjacking_count(), 0);
        assert_eq!(dir.active_store_robbery_count(), 0);
        assert_eq!(dir.active_911_call_count(), 0);
    }

    #[test]
    fn shove_escalation_volatile_vs_calm_vs_vulnerable_and_decay() {
        let mut dir = CrimeDirector::new(42, true);
        let volatile = CrimeCitizenInput::adult(1, [10.0, 10.0], pers(0.5, 0.18, 0.88, 0.82, 0.4));
        let calm = CrimeCitizenInput::adult(2, [20.0, 10.0], pers(0.5, 0.82, 0.22, 0.52, 0.4));
        let timid = CrimeCitizenInput::adult(3, [30.0, 10.0], pers(0.4, 0.70, 0.15, 0.20, 0.3));
        let senior = citizen_with(
            4,
            [40.0, 10.0],
            pers(0.5, 0.20, 0.85, 0.80, 0.4),
            AgeGroup::Adult,
            VoiceAgeBand::Senior,
        );
        let witnesses = vec![
            CrimeCitizenInput::adult(50, [14.0, 11.0], pers(0.5, 0.7, 0.3, 0.6, 0.8)),
            CrimeCitizenInput::adult(51, [15.0, 9.0], pers(0.5, 0.8, 0.2, 0.5, 0.3)),
            CrimeCitizenInput::adult(52, [12.0, 14.0], pers(0.5, 0.4, 0.3, 0.2, 0.2)),
        ];

        // 1st shove: all enter ShoveRecoil (0.65 s).
        assert_eq!(
            dir.record_player_action(&volatile, PlayerAction::Shove, [9.0, 10.0], false, &witnesses, 1.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        assert_eq!(
            dir.record_player_action(&calm, PlayerAction::Shove, [19.0, 10.0], false, &witnesses, 1.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        assert_eq!(
            dir.record_player_action(&timid, PlayerAction::Shove, [29.0, 10.0], false, &witnesses, 1.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        assert_eq!(
            dir.record_player_action(&senior, PlayerAction::Shove, [39.0, 10.0], false, &witnesses, 1.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );

        let step0 = dir.step(&[volatile, calm, timid, senior], [9.0, 10.0], false, 0.10, 1.1);
        assert!(step0.directives.iter().any(|d| d.citizen_id == 1 && d.pose_hint == CrimePoseHint::ShoveRecoil));

        // 2nd shove within 25 s: branches by personality / vulnerability.
        assert_eq!(
            dir.record_player_action(&volatile, PlayerAction::Shove, [9.0, 10.0], false, &witnesses, 3.0),
            Some(ShoveEscalationStage::AggressivePushBack)
        );
        assert_eq!(
            dir.record_player_action(&calm, PlayerAction::Shove, [19.0, 10.0], false, &witnesses, 3.0),
            Some(ShoveEscalationStage::SternWarningHold)
        );
        assert_eq!(
            dir.record_player_action(&timid, PlayerAction::Shove, [29.0, 10.0], false, &witnesses, 3.0),
            Some(ShoveEscalationStage::PanicRetreat)
        );
        assert_eq!(
            dir.record_player_action(&senior, PlayerAction::Shove, [39.0, 10.0], false, &witnesses, 3.0),
            Some(ShoveEscalationStage::PanicRetreat)
        );

        let step1 = dir.step(&[volatile, calm, timid, senior], [9.0, 10.0], false, 0.10, 3.1);
        assert!(step1.directives.iter().any(|d| d.citizen_id == 1 && d.pose_hint == CrimePoseHint::PushBack));

        // 3rd shove: volatile (>=0.48 courage) -> MeleeBrawl; timid (<0.48) -> PanicFlee.
        assert_eq!(
            dir.record_player_action(&volatile, PlayerAction::Shove, [9.0, 10.0], false, &witnesses, 5.0),
            Some(ShoveEscalationStage::MeleeBrawl)
        );
        assert_eq!(
            dir.record_player_action(&timid, PlayerAction::Shove, [29.0, 10.0], false, &witnesses, 5.0),
            Some(ShoveEscalationStage::PanicFlee)
        );

        // Verify MeleeBrawl cycles through Guard -> Windup -> Swing -> Recover!
        let mut seen_poses = HashSet::new();
        let mut t = 5.0;
        for _ in 0..25 {
            t += 0.10;
            let out = dir.step(&[volatile], [9.2, 10.0], false, 0.10, t);
            if let Some(d) = out.directives.iter().find(|d| d.citizen_id == 1) {
                seen_poses.insert(d.pose_hint);
            }
        }
        assert!(seen_poses.contains(&CrimePoseHint::BrawlGuard));
        assert!(seen_poses.contains(&CrimePoseHint::BrawlWindup));
        assert!(seen_poses.contains(&CrimePoseHint::BrawlStrike));
        assert!(dir.shove_state(1).unwrap().brawl_cycles_completed >= 1);

        // Direct Strike on a fresh citizen with courage >= 0.48 immediately starts MeleeBrawl.
        let brave_fresh = CrimeCitizenInput::adult(99, [0.0, 0.0], pers(0.5, 0.6, 0.4, 0.60, 0.5));
        assert_eq!(
            dir.record_player_action(&brave_fresh, PlayerAction::Strike, [1.0, 0.0], false, &[], 10.0),
            Some(ShoveEscalationStage::MeleeBrawl)
        );

        // Verify 25 s shove decay resets shove_count back to 1 on a later shove.
        let decayer = CrimeCitizenInput::adult(77, [50.0, 50.0], pers(0.5, 0.2, 0.9, 0.9, 0.5));
        assert_eq!(
            dir.record_player_action(&decayer, PlayerAction::Shove, [49.0, 50.0], false, &[], 10.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        // After 26 seconds (> SHOVE_DECAY_S), next shove is treated as a fresh 1st shove!
        assert_eq!(
            dir.record_player_action(&decayer, PlayerAction::Shove, [49.0, 50.0], false, &[], 36.5),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        assert_eq!(dir.shove_state(77).unwrap().shove_count, 1);
    }

    #[test]
    fn carjacking_all_three_outcomes_and_independent_passenger_bail() {
        // Case A: LockAndPanicDrive (engine_running && lane_clear_ahead, unarmed rational driver)
        let mut dir_a = CrimeDirector::new(101, true);
        let rational = pers(0.5, 0.65, 0.35, 0.55, 0.5);
        let eid_a = dir_a
            .attempt_carjack(1, 10, &[11], [0.0, 0.0], 0.0, true, true, rational, false, 1.0)
            .unwrap();
        assert_eq!(dir_a.carjacking(eid_a).unwrap().outcome, CarjackOutcome::LockAndPanicDrive);
        assert_eq!(dir_a.carjacking(eid_a).unwrap().stage, CarjackStage::ApproachDoor);

        // Advance past ApproachDoor (0.35 s) + DriverNotice (0.35 s).
        let _ = dir_a.step(&[], [1.5, 0.0], false, 0.40, 1.40);
        assert_eq!(dir_a.carjacking(eid_a).unwrap().stage, CarjackStage::DriverNotice);
        let out_a = dir_a.step(&[], [1.5, 0.0], false, 0.40, 1.80);
        let enc_a = dir_a.carjacking(eid_a).unwrap();
        assert_eq!(enc_a.stage, CarjackStage::LockAndPanicDrive);
        assert!(enc_a.doors_locked);
        assert!(enc_a.tires_chirped);
        assert!(!enc_a.vehicle_captured);
        assert!(enc_a.evade_speed_mps >= 11.0);
        assert!(enc_a.evade_duration_s >= 4.0);
        assert!(out_a.vehicle_directives.iter().any(|v| v.vehicle_id == 1 && v.doors_locked && v.evade_speed_mps > 10.0));

        // Case B: PullOutStruggle (blocked lane -> 1.35 s struggle -> 0.75 s CurbTumble -> confront/911)
        // + 3 passengers with heterogeneous independent outcomes!
        let mut dir_b = CrimeDirector::new(202, true);
        let bold_driver = pers(0.5, 0.35, 0.75, 0.72, 0.4);
        // Seed distinct passenger personalities so all 3 passenger outcomes appear cleanly.
        dir_b.register_citizen_profile(21, CrimeCitizenProfile {
            personality: pers(0.5, 0.6, 0.3, 0.85, 0.4),
            ..Default::default()
        });
        dir_b.register_citizen_profile(22, CrimeCitizenProfile {
            personality: pers(0.3, 0.7, 0.1, 0.10, 0.3),
            ..Default::default()
        });
        dir_b.register_citizen_profile(23, CrimeCitizenProfile {
            personality: pers(0.8, 0.2, 0.95, 0.35, 0.5),
            ..Default::default()
        });
        // a car with a child in it is never taken
        dir_b.register_citizen_profile(24, CrimeCitizenProfile {
            age_group: AgeGroup::Child,
            age_band: VoiceAgeBand::Child,
            occupation: Occupation::Student,
            ..Default::default()
        });
        assert!(dir_b.attempt_carjack(2, 20, &[21, 24], [10.0, 20.0], 0.0, false, true, bold_driver, false, 1.0).is_none());

        let eid_b = dir_b
            .attempt_carjack(2, 20, &[21, 22, 23], [10.0, 20.0], 0.0, false, true, bold_driver, false, 1.0)
            .unwrap();
        assert_eq!(dir_b.carjacking(eid_b).unwrap().outcome, CarjackOutcome::PullOutStruggle);
        let pass_outcomes: HashSet<PassengerOutcome> = dir_b
            .carjacking(eid_b)
            .unwrap()
            .passengers
            .iter()
            .map(|p| p.outcome)
            .collect();
        assert!(pass_outcomes.len() >= 2, "passengers should have independent varied outcomes: {pass_outcomes:?}");
        assert!(pass_outcomes.contains(&PassengerOutcome::BailOppositeDoor));

        // Advance through ApproachDoor -> DriverNotice -> PullOutStruggle -> CurbTumble -> PostEjectConfront.
        let _ = dir_b.step(&[], [11.5, 20.0], false, 0.40, 1.40);
        let out_struggle = dir_b.step(&[], [11.5, 20.0], false, 0.40, 1.80);
        assert_eq!(dir_b.carjacking(eid_b).unwrap().stage, CarjackStage::PullOutStruggle);
        assert!(out_struggle.directives.iter().any(|d| d.citizen_id == 20 && d.pose_hint == CrimePoseHint::CarDoorStruggle));
        // Passengers bailed onto the opposite side (x < 10.0 for yaw=0 since driver door is +x).
        for p in &dir_b.carjacking(eid_b).unwrap().passengers {
            assert!(p.bailed_out);
            assert!(p.opposite_door_pos[0] < 10.0);
        }

        let out_tumble = dir_b.step(&[], [11.5, 20.0], false, 1.40, 3.20);
        assert_eq!(dir_b.carjacking(eid_b).unwrap().stage, CarjackStage::CurbTumble);
        assert!(dir_b.carjacking(eid_b).unwrap().vehicle_captured);
        assert!(out_tumble.directives.iter().any(|d| d.citizen_id == 20 && d.pose_hint == CrimePoseHint::CurbTumble));

        let _ = dir_b.step(&[], [11.5, 20.0], false, 0.80, 4.00);
        assert_eq!(dir_b.carjacking(eid_b).unwrap().stage, CarjackStage::PostEjectConfront);

        // Case C: ComplyAndBail (armed player -> hands up, exits backing away, then flees).
        let mut dir_c = CrimeDirector::new(303, true);
        let avg_driver = pers(0.5, 0.5, 0.4, 0.45, 0.5);
        let eid_c = dir_c
            .attempt_carjack(3, 30, &[31], [0.0, 0.0], 0.0, true, true, avg_driver, true, 1.0)
            .unwrap();
        assert_eq!(dir_c.carjacking(eid_c).unwrap().outcome, CarjackOutcome::ComplyAndBail);
        let _ = dir_c.step(&[], [1.5, 0.0], true, 0.40, 1.40);
        let out_comply = dir_c.step(&[], [1.5, 0.0], true, 0.40, 1.80);
        assert_eq!(dir_c.carjacking(eid_c).unwrap().stage, CarjackStage::ComplyHandsUp);
        assert!(dir_c.carjacking(eid_c).unwrap().vehicle_captured);
        assert!(out_comply.directives.iter().any(|d| d.citizen_id == 30 && d.pose_hint == CrimePoseHint::HandsUpSurrender));
        assert!(out_comply.dialogue_triggers.iter().any(|t| t.kind == CrimeDialogueKind::CarjackingComply));

        let _ = dir_c.step(&[], [1.5, 0.0], true, 1.50, 3.30);
        assert_eq!(dir_c.carjacking(eid_c).unwrap().stage, CarjackStage::BailAndFlee);
    }

    #[test]
    fn store_robbery_cashier_comply_vs_silent_alarm_vs_resist_and_shopper_diversity() {
        // Scenario 1: Compliant cashier hands cash at 3.5 s + 8 shoppers split across all 4 roles.
        let mut dir = CrimeDirector::new(5150, true);
        dir.register_citizen_profile(100, CrimeCitizenProfile {
            personality: pers(0.5, 0.35, 0.25, 0.28, 0.4),
            ..Default::default()
        });
        let shopper_ids: Vec<u32> = (200..208).collect();
        let eid = dir
            .trigger_store_robbery(7, [50.0, 50.0], &[100], &shopper_ids, [49.0, 50.0], true, 10.0)
            .unwrap();

        let roles: HashSet<ShopperRobberyRole> = dir
            .store_robbery(eid)
            .unwrap()
            .shoppers
            .iter()
            .map(|s| s.role)
            .collect();
        assert_eq!(roles.len(), 4, "8 shoppers must heterogeneously span all 4 robbery roles: {roles:?}");

        // Advance past NoticeThreat (0.35 s) -> HandsUpComply (1.20 s) -> OpenRegisterHandCash (3.50 s) -> Cowering.
        let _ = dir.step(&[], [49.0, 50.0], true, 0.40, 10.40);
        assert_eq!(dir.store_robbery(eid).unwrap().cashiers[0].stage, CashierRobberyStage::HandsUpComply);
        let _ = dir.step(&[], [49.0, 50.0], true, 1.25, 11.65);
        assert_eq!(dir.store_robbery(eid).unwrap().cashiers[0].stage, CashierRobberyStage::OpenRegisterHandCash);
        assert!(!dir.store_robbery(eid).unwrap().cashiers[0].loot_handed_over);
        let _ = dir.step(&[], [49.0, 50.0], true, 3.60, 15.25);
        let rob = dir.store_robbery(eid).unwrap();
        assert_eq!(rob.cashiers[0].stage, CashierRobberyStage::Cowering);
        assert!(rob.cashiers[0].loot_handed_over);
        assert!(rob.total_loot_dropped_usd >= 180);

        // Scenario 2: Cool cashier ducks behind counter and triggers silent alarm at 1.8 s -> immediate dispatch!
        let mut dir_alarm = CrimeDirector::new(5151, true);
        dir_alarm.register_citizen_profile(101, CrimeCitizenProfile {
            personality: pers(0.5, 0.85, 0.20, 0.72, 0.5),
            ..Default::default()
        });
        let eid2 = dir_alarm
            .trigger_store_robbery(8, [60.0, 60.0], &[101], &[], [59.0, 60.0], true, 20.0)
            .unwrap();
        let _ = dir_alarm.step(&[], [59.0, 60.0], true, 0.40, 20.40);
        assert_eq!(
            dir_alarm.store_robbery(eid2).unwrap().cashiers[0].stage,
            CashierRobberyStage::DuckBehindCounterAlarm
        );
        // At 1.0 s into ducking, silent alarm has not fired yet.
        let mid = dir_alarm.step(&[], [59.0, 60.0], true, 1.00, 21.40);
        assert!(!dir_alarm.store_robbery(eid2).unwrap().silent_alarm_triggered);
        assert!(mid.dispatch_orders.is_empty());
        // At >= 1.8 s into ducking, silent alarm fires and immediately emits CrimeDispatchOrder!
        let fired = dir_alarm.step(&[], [59.0, 60.0], true, 0.90, 22.30);
        assert!(dir_alarm.store_robbery(eid2).unwrap().silent_alarm_triggered);
        assert_eq!(fired.dispatch_orders.len(), 1);
        let order = &fired.dispatch_orders[0];
        assert_eq!(order.crime_kind, CrimeKind::StoreRobbery);
        assert!((1..=3).contains(&order.police_units_needed));
        assert_eq!(dir_alarm.stats.silent_alarms_triggered, 1);

        // Scenario 3: Rare BraveResist (unarmed player + high courage + high volatility).
        let mut dir_brave = CrimeDirector::new(5152, true);
        dir_brave.register_citizen_profile(102, CrimeCitizenProfile {
            personality: pers(0.5, 0.30, 0.80, 0.88, 0.5),
            ..Default::default()
        });
        let eid3 = dir_brave
            .trigger_store_robbery(9, [70.0, 70.0], &[102], &[], [69.0, 70.0], false, 30.0)
            .unwrap();
        let _ = dir_brave.step(&[], [69.0, 70.0], false, 0.40, 30.40);
        assert_eq!(
            dir_brave.store_robbery(eid3).unwrap().cashiers[0].stage,
            CashierRobberyStage::BraveResist
        );
    }

    #[test]
    fn witness_911_completion_vs_mid_call_intimidation_abort_and_emergency_bridge() {
        let mut dir = CrimeDirector::new(911, true);

        // Call 1: runs to completion -> emits CrimeDispatchOrder and feeds EmergencyDirector!
        let call_ok = dir
            .start_911_call(
                501,
                [135.0, 4.0],
                77,
                [140.0, 0.0],
                CrimeKind::Carjacking,
                0.92,
                true,
                true,
                false,
                1.0,
            )
            .unwrap();
        let dur_ok = dir.witness_911_call(call_ok).unwrap().duration_s;
        assert!((CALL_911_MIN_DURATION_S..=CALL_911_MAX_DURATION_S).contains(&dur_ok));

        // Call 2: intimidated mid-call -> Aborted, NEVER emits dispatch!
        let call_abort = dir
            .start_911_call(
                502,
                [10.0, 10.0],
                88,
                [12.0, 10.0],
                CrimeKind::StoreRobbery,
                0.90,
                true,
                false,
                true,
                1.0,
            )
            .unwrap();

        // Advance 1.5 s: both InProgress, no dispatch yet, Dial911 poses active.
        let mid = dir.step(&[], [25.0, 25.0], true, 1.50, 2.50);
        assert!(mid.dispatch_orders.is_empty());
        assert!(mid.directives.iter().any(|d| d.citizen_id == 501 && d.pose_hint == CrimePoseHint::Dial911));
        assert!(mid.directives.iter().any(|d| d.citizen_id == 502 && d.pose_hint == CrimePoseHint::Dial911));

        // Player intimidates near caller 502 before their call finishes.
        let aborted = dir.intimidate_nearby([11.0, 10.0], true, 2.60);
        assert_eq!(aborted, vec![502]);
        assert_eq!(dir.witness_911_call(call_abort).unwrap().progress, CallProgress::Aborted);

        // Advance another 3.0 s: call 501 completes and emits 1 CrimeDispatchOrder; call 502 emits nothing!
        let done = dir.step(&[], [25.0, 25.0], true, 3.00, 5.60);
        assert_eq!(dir.witness_911_call(call_ok).unwrap().progress, CallProgress::Completed);
        assert_eq!(done.dispatch_orders.len(), 1);
        let order = &done.dispatch_orders[0];
        assert_eq!(order.incident_id, 77);
        assert_eq!(order.crime_kind, CrimeKind::Carjacking);
        assert_eq!(order.police_units_needed, 3);
        assert!(order.ems_needed);
        assert_eq!(dir.stats.calls_911_completed, 1);
        assert_eq!(dir.stats.calls_911_aborted, 1);

        // Bridge directly into EmergencyDirector on a real road network!
        let net = make_straight_network();
        let mut fleet = Fleet::default();
        let mut emg = EmergencyDirector::new(true);
        let spawned = order.dispatch_into(&mut emg, &net, &mut fleet, 25.0, 911);
        // 3 police units + 1 ambulance = 4 responders dispatched cleanly.
        assert_eq!(spawned.len(), 4);
        assert_eq!(emg.stats.units_dispatched, 4);
        assert_eq!(emg.units.iter().filter(|u| u.kind == KIND_POLICE).count(), 3);
        assert_eq!(emg.units.iter().filter(|u| u.kind == KIND_AMBULANCE).count(), 1);
    }

    #[test]
    fn determinism_identical_outputs_across_identical_seeds() {
        let run_once = || {
            let mut dir = CrimeDirector::new(7777, true);
            let target = CrimeCitizenInput::adult(10, [5.0, 5.0], pers(0.5, 0.2, 0.9, 0.85, 0.5));
            let wits = vec![
                CrimeCitizenInput::adult(11, [8.0, 5.0], pers(0.6, 0.7, 0.3, 0.6, 0.7)),
                CrimeCitizenInput::adult(12, [6.0, 9.0], pers(0.4, 0.8, 0.2, 0.4, 0.8)),
                CrimeCitizenInput::adult(13, [2.0, 8.0], pers(0.5, 0.3, 0.8, 0.2, 0.3)),
            ];
            let _ = dir.record_player_action(&target, PlayerAction::Strike, [4.0, 5.0], false, &wits, 1.0);
            let _ = dir.attempt_carjack(44, 20, &[21, 22], [30.0, 30.0], 0.5, false, true, pers(0.5, 0.4, 0.7, 0.6, 0.4), false, 1.0);
            let _ = dir.trigger_store_robbery(3, [80.0, 80.0], &[30], &[31, 32, 33, 34], [79.0, 80.0], true, 1.0);

            let mut outputs = Vec::new();
            let mut t = 1.0;
            for _ in 0..50 {
                t += 0.10;
                outputs.push(dir.step(&wits, [4.0, 5.0], false, 0.10, t));
            }
            (outputs, dir.stats)
        };

        let (out_a, stats_a) = run_once();
        let (out_b, stats_b) = run_once();
        assert_eq!(out_a, out_b);
        assert_eq!(stats_a, stats_b);
    }

    #[test]
    fn carjacking_pull_out_non_confrontational_driver_calls_911_after_curb_tumble() {
        let mut dir = CrimeDirector::new(404, true);
        // Courage 0.44 (>= 0.36 so PullOutStruggle when blocked, < 0.55 & low volatility so calls 911 instead of chasing).
        let calm_blocked = pers(0.5, 0.72, 0.28, 0.44, 0.5);
        let eid = dir
            .attempt_carjack(12, 60, &[], [140.0, 0.0], 0.0, false, true, calm_blocked, false, 1.0)
            .unwrap();
        assert_eq!(dir.carjacking(eid).unwrap().outcome, CarjackOutcome::PullOutStruggle);
        assert!(!dir.carjacking(eid).unwrap().driver_post_confront);

        // ApproachDoor (0.35) -> DriverNotice (0.35) -> PullOutStruggle (1.35) -> CurbTumble (0.75) -> PostEjectCall911.
        let _ = dir.step(&[], [141.5, 0.0], false, 0.40, 1.40);
        let _ = dir.step(&[], [141.5, 0.0], false, 0.40, 1.80);
        let _ = dir.step(&[], [141.5, 0.0], false, 1.40, 3.20);
        assert_eq!(dir.carjacking(eid).unwrap().stage, CarjackStage::CurbTumble);
        let _ = dir.step(&[], [141.5, 0.0], false, 0.80, 4.00);
        assert_eq!(dir.carjacking(eid).unwrap().stage, CarjackStage::PostEjectCall911);
        assert!(dir.active_911_call_for(60).is_some());

        // Let the driver's 911 call complete (<= 4.0 s) and emit a CrimeDispatchOrder!
        let mut orders = Vec::new();
        let mut t = 4.0;
        for _ in 0..45 {
            t += 0.10;
            let out = dir.step(&[], [160.0, 0.0], false, 0.10, t);
            orders.extend(out.dispatch_orders);
        }
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].crime_kind, CrimeKind::Carjacking);
        assert!(orders[0].ems_needed);
        assert_eq!(orders[0].police_units_needed, 2);
    }

    #[test]
    fn store_robbery_intimidate_covert_shopper_aborts_911_and_forces_cover() {
        let mut dir = CrimeDirector::new(808, true);
        // Compliant cashier so no silent alarm fires.
        dir.register_citizen_profile(300, CrimeCitizenProfile {
            personality: pers(0.5, 0.30, 0.25, 0.25, 0.4),
            ..Default::default()
        });
        let shoppers: Vec<u32> = (301..309).collect();
        let eid = dir
            .trigger_store_robbery(15, [50.0, 50.0], &[300], &shoppers, [49.0, 50.0], true, 1.0)
            .unwrap();

        let covert_callers: Vec<(u32, P2)> = dir
            .store_robbery(eid)
            .unwrap()
            .shoppers
            .iter()
            .filter(|s| s.role == ShopperRobberyRole::CovertDial911)
            .map(|s| (s.citizen_id, s.pos))
            .collect();
        assert!(!covert_callers.is_empty());

        // Advance 1.0 s (mid-call) then intimidate from inside the store before any 2.8–4.0 s call finishes.
        let _ = dir.step(&[], [49.0, 50.0], true, 1.0, 2.0);
        let mut all_aborted = Vec::new();
        for &(_cid, cpos) in &covert_callers {
            all_aborted.extend(dir.intimidate_nearby(cpos, true, 2.1));
        }
        for &(cid, _) in &covert_callers {
            assert!(all_aborted.contains(&cid), "expected caller {cid} to be aborted, got {all_aborted:?}");
            assert!(dir.active_911_call_for(cid).is_none());
        }

        // Advance another 5.0 s: zero dispatch orders should fire and covert shoppers must be in CrouchCover!
        let out = dir.step(&[], [49.0, 50.0], true, 5.0, 7.1);
        assert!(out.dispatch_orders.is_empty());
        for &(cid, _) in &covert_callers {
            assert!(
                out.directives
                    .iter()
                    .any(|d| d.citizen_id == cid && d.pose_hint == CrimePoseHint::CrouchCover)
            );
        }
    }

    #[test]
    fn child_shove_retreats_without_solo_911_and_carjack_alerts_street_witnesses() {
        let mut dir = CrimeDirector::new(1234, true);
        let child = citizen_with(
            5,
            [10.0, 10.0],
            pers(0.5, 0.2, 0.9, 0.9, 0.5),
            AgeGroup::Child,
            VoiceAgeBand::Child,
        );
        assert_eq!(
            dir.record_player_action(&child, PlayerAction::Shove, [9.0, 10.0], false, &[], 1.0),
            Some(ShoveEscalationStage::ShoveRecoil)
        );
        let recoil_out = dir.step(&[child], [9.0, 10.0], false, 0.1, 1.1);
        let recoil_dir = recoil_out.directives.iter().find(|d| d.citizen_id == 5).unwrap();
        assert!(recoil_dir.shove_pain > 0.8);
        assert_eq!(recoil_dir.pose_hint, CrimePoseHint::ShoveRecoil);

        // 2nd shove on child -> PanicRetreat and never dials 911 solo; 3rd shove -> PanicFlee (never MeleeBrawl).
        assert_eq!(
            dir.record_player_action(&child, PlayerAction::Shove, [9.0, 10.0], false, &[], 2.0),
            Some(ShoveEscalationStage::PanicRetreat)
        );
        assert!(dir.active_911_call_for(5).is_none());
        assert_eq!(
            dir.record_player_action(&child, PlayerAction::Shove, [9.0, 10.0], false, &[], 3.0),
            Some(ShoveEscalationStage::PanicFlee)
        );

        // Carjacking near 4 outdoor witnesses triggers heterogeneous bystander roles, commotion, and gossip!
        let witnesses = vec![
            CrimeCitizenInput::adult(61, [104.0, 100.0], pers(0.5, 0.8, 0.2, 0.6, 0.2)),
            CrimeCitizenInput::adult(62, [96.0, 102.0], pers(0.5, 0.5, 0.3, 0.5, 0.9)),
            CrimeCitizenInput::adult(63, [101.0, 106.0], pers(0.5, 0.4, 0.2, 0.15, 0.2)),
            CrimeCitizenInput::adult(64, [99.0, 94.0], pers(0.5, 0.3, 0.8, 0.75, 0.4)),
        ];
        let _eid = dir
            .attempt_carjack(99, 70, &[], [100.0, 100.0], 0.0, false, true, pers(0.5, 0.5, 0.6, 0.6, 0.5), false, 10.0)
            .unwrap();
        let _ = dir.step(&witnesses, [101.5, 100.0], false, 0.40, 10.40);
        let out_alert = dir.step(&witnesses, [101.5, 100.0], false, 0.40, 10.80);
        assert!(!out_alert.commotions.is_empty());
        assert!(!out_alert.gossip_reports.is_empty());
        assert!(!out_alert.dialogue_triggers.is_empty());
        assert!(dir.active_911_call_count() >= 1, "at least one outdoor carjack witness should dial 911");
    }

    #[test]
    fn brawl_disengages_and_robbery_resolves_cleanly_zero_deadlocks() {
        let mut dir = CrimeDirector::new(909, true);
        let fighter = CrimeCitizenInput::adult(1, [0.0, 0.0], pers(0.5, 0.2, 0.9, 0.85, 0.5));
        assert_eq!(
            dir.record_player_action(&fighter, PlayerAction::Strike, [1.0, 0.0], false, &[], 1.0),
            Some(ShoveEscalationStage::MeleeBrawl)
        );
        assert!(dir.is_citizen_in_crime(1));

        let eid = dir
            .trigger_store_robbery(22, [0.0, 0.0], &[10], &[11, 12], [1.0, 0.0], false, 1.0)
            .unwrap();
        assert!(dir.is_citizen_in_crime(10));

        // Player retreats 40 m away: brawl disengages after 3 s, robbery resolves after 3.5 s,
        // and after 25 s shove history expires completely.
        let mut t = 1.0;
        for _ in 0..45 {
            t += 0.10;
            let _ = dir.step(&[fighter], [40.0, 0.0], false, 0.10, t);
        }
        assert_eq!(dir.shove_state(1).unwrap().stage, ShoveEscalationStage::Idle);
        assert!(!dir.is_citizen_in_crime(1));
        assert!(dir.store_robbery(eid).is_none());
        assert!(!dir.is_citizen_in_crime(10));

        // Advance past 25 s decay window.
        let _ = dir.step(&[fighter], [40.0, 0.0], false, 0.10, 30.0);
        assert_eq!(dir.active_shove_count(), 0);
    }
}
