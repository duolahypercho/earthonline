//! What a renderer uploads: one compact instance record per agent.
//!
//! `AgentInstance` is 32 bytes, `#[repr(C)]` and `Pod`, so a frame's buffer is
//! one `bytemuck::cast_slice` away from a GPU instance buffer. Positions are
//! f32 metres RELATIVE TO `AgentBuffer::origin` (the region's focus tile
//! corner, f64), so the instance data keeps centimetre precision anywhere on
//! Earth; the renderer adds `origin - camera` in f64 once per region.
//!
//! Layout (bytes):
//!   0  pos      [f32; 3]  x east, y up (road height with `FLAG_SURFACE_Y`), z south
//!  12  heading  f32       yaw about +y, radians, `atan2(dx, dz)` (three.js / the JS sim)
//!  16  speed    f32       ground speed, m/s
//!  20  anim     f32       vehicles: metres travelled (wheel spin = anim / wheel radius);
//!                         walkers: gait phase, radians (sin(anim) is the JS `walk.gait`)
//!  24  kind     u16       see `KIND_*`
//!  26  flags    u16       see `FLAG_*`; bits 8..11 the structure level of a
//!                         car's lane (`level_of_flags`), 0 at grade, so 0
//!                         everywhere without the grade-separated roads
//!  28  id       u32       stable id within the region (car entity id / walker key)

use bytemuck::{Pod, Zeroable};
pub use eo_data::sim_source::TRAFFIC_SURFACE_Y as FLAG_SURFACE_Y;
pub use crate::dialogue::{
    DialogueEvent, DialogueTopic, DialogueUtterance, NpcVoiceProfile, VoiceAgeBand, VoiceGender,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct AgentInstance {
    pub pos: [f32; 3],
    pub heading: f32,
    pub speed: f32,
    pub anim: f32,
    pub kind: u16,
    pub flags: u16,
    pub id: u32,
}

impl AgentInstance {
    pub fn vehicle_surface_y(&self) -> Option<f64> {
        (self.kind < KIND_WALKER_BASE && self.flags & FLAG_SURFACE_Y != 0)
            .then_some(f64::from(self.pos[1]))
    }
}

const _: () = assert!(std::mem::size_of::<AgentInstance>() == 32);

/// Vehicle kinds 0..=8 (`< KIND_WALKER_BASE`).
/// 0..=3 match `TRAFFIC_KIND_MIX` order; 4..=8 are native two-wheelers & emergency units.
pub const KIND_SEDAN: u16 = 0;
pub const KIND_TAXI: u16 = 1;
pub const KIND_TRUCK: u16 = 2;
pub const KIND_BUS: u16 = 3;
pub const KIND_BICYCLE: u16 = 4;
pub const KIND_MOTORCYCLE: u16 = 5;
pub const KIND_POLICE: u16 = 6;
pub const KIND_AMBULANCE: u16 = 7;
pub const KIND_TOW_TRUCK: u16 = 8;
/// Number of distinct vehicle kinds (`KIND_SEDAN..=KIND_TOW_TRUCK`).
pub const VEHICLE_KIND_COUNT: usize = 9;
/// Walkers: `KIND_WALKER_BASE + Activity as u16` (walk, wait, talk, phone, browse, stand, carry).
pub const KIND_WALKER_BASE: u16 = 16;

pub const FLAG_BRAKING: u16 = 1;
pub const FLAG_STOPPED: u16 = 2;
pub const FLAG_TURN_LEFT: u16 = 4;
pub const FLAG_TURN_RIGHT: u16 = 8;
/// Dual amber hazard flashers (both left and right blinkers flashing in unison).
pub const FLAG_HAZARDS: u16 = FLAG_TURN_LEFT | FLAG_TURN_RIGHT;
pub const FLAG_CROSSING: u16 = 16;
/// Vehicle-only bit 4: white reverse lamps active while backing (disjoint from walker `FLAG_CROSSING`).
pub const FLAG_REVERSE: u16 = 16;
pub const FLAG_KERB_WAIT: u16 = 32;
/// Vehicle-only bit 5: active headlamps / taillights (off when parked; disjoint from walker `FLAG_KERB_WAIT`).
pub const FLAG_HEADLAMPS: u16 = 32;
/// Stepped at the reduced far cadence this frame (level of detail).
pub const FLAG_FAR: u16 = 64;
pub const FLAG_CORNERING: u16 = 128;
/// Vehicle-only bit 13: emergency lightbar strobe active (disjoint from walker `FLAG_PARTY_SLOT_MASK`).
pub const FLAG_EMERGENCY_STROBE: u16 = 0x2000;
/// Vehicle-only bit 14: parked engine-off state; headlamps/DRL off unless hazards/strobe (disjoint from walker `FLAG_PARTY`).
pub const FLAG_PARKED: u16 = 0x4000;
/// A vehicle warning pulse issued by the simulation.
pub const FLAG_HORN: u16 = 0x8000;
/// (`--people-groups`) A walker in a social group that keeps together: bit
/// 14 set, its place in the group in bits 12..13 (0 the leader; members'
/// keys follow their leader's, so the leader's key is `id - place`).
pub const FLAG_PARTY: u16 = 0x4000;
pub const FLAG_PARTY_SLOT_SHIFT: u16 = 12;
pub const FLAG_PARTY_SLOT_MASK: u16 = 0x3000;
/// A car's structure level (`network::Lane::level`, -8..=7) in bits 8..11
/// of `flags`, two's complement: 0 at grade (and so for every car without
/// a level table), 1 the first deck level, negative in a tunnel. The feed
/// reads it to set a car on its deck; it is not a lamp or state flag.
pub const FLAG_LEVEL_SHIFT: u16 = 8;
pub const FLAG_LEVEL_MASK: u16 = 0x0F00;

/// `level`'s bits for `flags` (clamped to -8..=7).
#[inline]
pub fn level_flags(level: i8) -> u16 {
    (((level.clamp(-8, 7) as u8) & 0x0F) as u16) << FLAG_LEVEL_SHIFT
}

/// The structure level a car's `flags` carry.
#[inline]
pub fn level_of_flags(flags: u16) -> i8 {
    let v = ((flags & FLAG_LEVEL_MASK) >> FLAG_LEVEL_SHIFT) as u8;
    ((v << 4) as i8) >> 4
}

/// One corridor vehicle or walker (`corridor`): absolute world metres with
/// its height (the corridor's centreline carries it; nothing grounds it),
/// heading as `AgentInstance`, and the grade it rides, radians (nose up +).
/// 36 bytes, `Pod`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct CorridorInstance {
    pub pos: [f32; 3],
    pub heading: f32,
    pub pitch: f32,
    pub speed: f32,
    /// vehicles: metres travelled; walkers: gait phase, radians.
    pub anim: f32,
    pub kind: u16,
    pub flags: u16,
    pub id: u32,
}

const _: () = assert!(std::mem::size_of::<CorridorInstance>() == 36);

/// Sideband per-vehicle incident visual FX bits (`AgentBuffer::vehicle_incident_fx`),
/// keeping `AgentInstance` strictly 32 bytes and preserving `FLAG_LEVEL_MASK`/`FLAG_SURFACE_Y`.
pub const INCIDENT_FX_SMOKE: u8 = 1 << 0;
pub const INCIDENT_FX_DEBRIS: u8 = 1 << 1;

/// Handheld prop carried by an NPC (`--npc-life`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HeldPropKind {
    #[default]
    None = 0,
    GroceryBag = 1,
    ShoppingBasket = 2,
    ShoppingCart = 3,
    CoffeeCup = 4,
    Briefcase = 5,
    Phone = 6,
    Umbrella = 7,
}

/// High-level social interaction state driving gestures, poses, and audio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SocialState {
    #[default]
    None = 0,
    Greeting = 1,
    ChatTalk = 2,
    ChatListen = 3,
    Laugh = 4,
    Glare = 5,
    ColdAvoid = 6,
    ArgueTalk = 7,
    ArgueListen = 8,
    StormOff = 9,
    BystanderLook = 10,
    PanicFlee = 11,
    ConfrontThief = 12,
}

/// Visual body archetype for rich NPC & companion rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NpcBodyKind {
    #[default]
    Adult = 0,
    Child = 1,
    CompanionDog = 2,
}

/// Preferred vehicle body class driven by citizen wealth and occupation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VehicleBodyHint {
    #[default]
    Auto = 0,
    CompactHatch = 1,
    Sedan = 2,
    SedanLuxe = 3,
    ExoticCoupe = 4,
    Coupe = 5,
    Wagon = 6,
    CompactSuv = 7,
    Minivan = 8,
    Pickup = 9,
    FullSizeSuv = 10,
    DeliveryVan = 11,
}

impl VehicleBodyHint {
    pub const fn body_name(self) -> Option<&'static str> {
        match self {
            VehicleBodyHint::Auto => None,
            VehicleBodyHint::CompactHatch => Some("compactHatch"),
            VehicleBodyHint::Sedan => Some("sedan"),
            VehicleBodyHint::SedanLuxe => Some("sedanLuxe"),
            VehicleBodyHint::ExoticCoupe => Some("exoticCoupe"),
            VehicleBodyHint::Coupe => Some("coupe"),
            VehicleBodyHint::Wagon => Some("wagon"),
            VehicleBodyHint::CompactSuv => Some("compactSuv"),
            VehicleBodyHint::Minivan => Some("minivan"),
            VehicleBodyHint::Pickup => Some("pickup"),
            VehicleBodyHint::FullSizeSuv => Some("fullSizeSuv"),
            VehicleBodyHint::DeliveryVan => Some("deliveryVan"),
        }
    }
}

/// Car entry/exit/driving transfer phase synchronized with vehicle doors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CarAccessPhase {
    #[default]
    None = 0,
    ApproachCar = 1,
    UnlockCar = 2,
    EnterCar = 3,
    Driving = 4,
    ParkCar = 5,
    ExitCar = 6,
    LockCar = 7,
    PullOutCar = 8,
}

/// Fine-grained routine/venue activity hint for motion-family selection & upper-body layering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NpcActivityHint {
    #[default]
    Walk = 0,
    Idle = 1,
    ShopPushCart = 2,
    ShopBrowseShelf = 3,
    ShopQueueWait = 4,
    ShopCheckout = 5,
    CashierScan = 6,
    SitCafe = 7,
    SitOffice = 8,
    DrinkCoffee = 9,
    OpenDoor = 10,
    WalkAngry = 11,
    WalkRushed = 12,
    CarryBagWalk = 13,
    UmbrellaWalk = 14,
    SeatedDriver = 15,
    WalkDog = 16,
    RunPanic = 17,
    Study = 18,
    /// Seated at a cafe table, the cup at the mouth.
    SitDrink = 19,
    /// (`--cafe-life`) Seated with a phone; standing and waiting with one; sitting down; rising.
    SitPhone = 20,
    WaitPhone = 21,
    SitDown = 22,
    StandUp = 23,
}

/// Facial expression & speech viseme intent consumed by `eo-agents::FacialController`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpressionIntent {
    /// Smile intensity [0, 1].
    pub smile: f32,
    /// Anger / brow-furrow / scowl intensity [0, 1].
    pub anger: f32,
    /// Disgust / sneer intensity [0, 1].
    pub sneer: f32,
    /// Surprise / alarm intensity [0, 1].
    pub surprise: f32,
    /// Sadness / fatigue intensity [0, 1].
    pub sadness: f32,
    /// Speaking loudness / jaw-open drive [0, 1] (>0 activates syllable viseme oscillator).
    pub speaking: f32,
    /// Physiological facial flush [0, 1] (anger, exertion) for skin shader hemoglobin tint.
    pub flush: f32,
    /// Suppress natural blinking (e.g. intense angry glare).
    pub stare_lock: bool,
}

/// Bitflags for spatial audio events emitted in `NpcRichState` and `VehicleRichState`.
pub const AUDIO_EVENT_NONE: u32 = 0;
pub const AUDIO_EVENT_GREET: u32 = 1 << 0;
pub const AUDIO_EVENT_CHAT_MURMUR: u32 = 1 << 1;
pub const AUDIO_EVENT_LAUGH: u32 = 1 << 2;
pub const AUDIO_EVENT_SCOFF: u32 = 1 << 3;
pub const AUDIO_EVENT_ARGUE_SHOUT: u32 = 1 << 4;
pub const AUDIO_EVENT_CAR_LOCK_CHIRP: u32 = 1 << 5;
pub const AUDIO_EVENT_CAR_DOOR_OPEN: u32 = 1 << 6;
pub const AUDIO_EVENT_CAR_DOOR_CLOSE: u32 = 1 << 7;
pub const AUDIO_EVENT_CHECKOUT_BEEP: u32 = 1 << 8;
pub const AUDIO_EVENT_CART_ROLL: u32 = 1 << 9;
pub const AUDIO_EVENT_SLIDING_DOOR: u32 = 1 << 10;
pub const AUDIO_EVENT_HORN_ANGRY: u32 = 1 << 11;
/// (`--npc-life` dogs) A companion dog began to bark this step (on the dog's own `NpcRichState`).
pub const AUDIO_EVENT_DOG_BARK: u32 = 1 << 12;
/// (`--npc-stories`) Physical shove/bump impact sound.
pub const AUDIO_EVENT_SHOVE_IMPACT: u32 = 1 << 13;
/// (`--npc-stories`) Melee brawl punch/strike impact sound.
pub const AUDIO_EVENT_BRAWL_STRIKE: u32 = 1 << 14;
/// (`--npc-stories`) Witness dialing 911 emergency tone / urgent call cue.
pub const AUDIO_EVENT_DIAL_911: u32 = 1 << 15;
/// (`--npc-stories`) Store silent alarm / panic button triggered.
pub const AUDIO_EVENT_SILENT_ALARM: u32 = 1 << 16;
/// (`--npc-stories`) Carjacking door yank / struggle cue.
pub const AUDIO_EVENT_CAR_DOOR_STRUGGLE: u32 = 1 << 17;
/// (`--npc-stories`) Panic-evasion tire chirp on carjacking escape.
pub const AUDIO_EVENT_TIRE_CHIRP: u32 = 1 << 18;
/// (`--npc-stories`) Street busker live acoustic music cue.
pub const AUDIO_EVENT_BUSKER_MUSIC: u32 = 1 << 19;

/// Sentinel for "no override" on `avatar_override`.
pub const AVATAR_DEFAULT: u16 = u16::MAX;
/// Sentinel for "none" on entity/citizen/vehicle IDs.
pub const ID_NONE: u32 = u32::MAX;
/// High-level tactical reaction chosen by the opt-in predictive NPC behavior layer (`--npc-behavior`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NpcReactionKind {
    #[default]
    None = 0,
    /// Warm greeting / nod toward a recognized friendly actor.
    WarmGreet = 1,
    /// Quick polite acknowledgement while continuing routine.
    BriefNod = 2,
    /// Focused/rushed commuter ignoring low-salience interruptions.
    IgnoreRushed = 3,
    /// Pre-contact wary lateral sidestep with watchful glance.
    WarySidestep = 4,
    /// Proactive cross-street / wide-berth detour to avoid a distrusted actor.
    CrossStreetAvoid = 5,
    /// Sharp irritated verbal snap / defensive gesture.
    VerbalSnap = 6,
    /// Curious stop-and-observe / hold phone up to record an incident.
    PauseInspectOrFilm = 7,
    /// Active confrontation or rapid defensive retreat.
    ConfrontOrFlee = 8,
    /// Dynamic weather detour / rushing to shelter from rain.
    RainShelter = 9,
}

/// Compact choreography / action cue emitted by `StoryDirector` & `CrimeDirector`
/// (`--npc-stories`) for `eo-agents` live motion layering. `None` when disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NpcActionCue {
    #[default]
    None = 0,
    WallLean = 1,
    SmokePuff = 2,
    CoffeeSip = 3,
    UnhousedSit = 4,
    CartPush = 5,
    BuskerPlay = 6,
    AudienceClap = 7,
    ShoveRecoil = 8,
    PushBack = 9,
    BrawlGuard = 10,
    BrawlWindup = 11,
    BrawlStrike = 12,
    HandsUpSurrender = 13,
    CrouchCover = 14,
    CarDoorStruggle = 15,
    CurbTumble = 16,
    Dial911 = 17,
    FilmPhone = 18,
    BrandishThreat = 19,
    PanicCower = 20,
}

/// Compact continuous motion, posture, anticipation, and physiological state emitted
/// by the opt-in predictive NPC behavior layer (`--npc-behavior`) and street stories
/// (`--npc-stories`) for `eo-agents` (`--npc-live-motion`).
/// All zeroes / `None` / NaN targets when both `--npc-behavior` and `--npc-stories` are off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpcBehaviorCue {
    /// Active chosen tactical reaction.
    pub reaction: NpcReactionKind,
    /// Continuous physical exertion / breathing drive `[0, 1]`.
    pub exertion: f32,
    /// Forward spine hunch / weather shelter / fatigue posture `[0, 1]`.
    pub posture_hunch: f32,
    /// Muscle / shoulder tension & guardedness `[0, 1]`.
    pub tension: f32,
    /// Short startle / recoil impulse `[0, 1]` decaying after a sudden threat or bump.
    pub startle: f32,
    /// Glance-back / vigilance intensity `[0, 1]` when tailed or leaving an encounter.
    pub glance_back: f32,
    /// Signed lateral lean / sidestep bias `[-1, +1]` (+right, -left) for anticipatory dodging.
    pub sidestep_bias: f32,
    /// World-space anticipation target relative to `AgentBuffer::origin` (`[f32::NAN; 3]` = none).
    /// Drives the fast eyes -> head -> shoulders attention chain before physical contact.
    pub alert_target: [f32; 3],
    /// Attention urgency `[0, 1]` scaling eyes/head/shoulder turn speed.
    pub alert_weight: f32,
    /// Short-horizon predicted world XZ offsets `[(dx, dz); 3]` at `+0.20, +0.40, +0.60 s`
    /// relative to the walker's current position (`[f32::NAN; 2]` if unset).
    /// Consumed by near-field Motion Matching when `--npc-live-motion` is enabled.
    pub future_offsets_xz: [[f32; 2]; 3],
    /// True while this citizen is actively delivering a spoken utterance (`--npc-behavior`).
    pub is_speaking: bool,
    /// Prosodic vocal stress beat `[0, 1]` driving conversational hand gestures and brow coupling.
    pub speaking_emphasis: f32,
    /// Active listener head-nod cadence `[0, 1]` during friendly/attentive conversations.
    pub listening_nod: f32,
    /// World-space head/eye position `[x, y, z]` of the active conversation partner (`[f64::NAN; 3]` when none).
    pub conversation_partner_pos: [f64; 3],
    /// Accumulated rain wetness `[0, 1]` (ramps outdoors in rain without umbrella; dries slowly indoors/under awning).
    pub rain_wetness: f32,
    /// Physiological exertion sweat sheen `[0, 1]` for skin micro-specular shading.
    pub sweat_exertion: f32,
    /// (`--npc-stories`) Active story or crime choreography cue (`NpcActionCue::None` when off).
    pub action_cue: NpcActionCue,
    /// (`--npc-stories`) Normalized phase `[0, 1]` within the active choreography stage.
    pub action_phase: f32,
    /// (`--npc-stories`) Directional push/impulse/facing vector in world XZ (`[0.0, 0.0]` when none).
    pub action_dir_xz: [f32; 2],
    /// (`--npc-stories`) Acute fear / terror intensity `[0, 1]` driving fear morphs & skin pallor.
    pub fear_terror: f32,
    /// (`--npc-stories`) Acute physical impact / wince intensity `[0, 1]` driving shove/tumble pain morphs.
    pub shove_pain: f32,
    /// (`--npc-behavior` / `--npc-stories`) Oral-cavity darkening drive `[0, 1]` from open mouth / shouting.
    pub mouth_open_ao: f32,
    /// (`--npc-stories`) True when this resident follows humane outdoor unhoused street routines.
    pub is_unhoused: bool,
    /// (`--npc-stories`) Continuous cigarette puff cycle `[0, 1)` during `NpcActionCue::SmokePuff`.
    pub smoke_phase: f32,
}

impl Default for NpcBehaviorCue {
    fn default() -> Self {
        Self {
            reaction: NpcReactionKind::None,
            exertion: 0.0,
            posture_hunch: 0.0,
            tension: 0.0,
            startle: 0.0,
            glance_back: 0.0,
            sidestep_bias: 0.0,
            alert_target: [f32::NAN; 3],
            alert_weight: 0.0,
            future_offsets_xz: [[f32::NAN; 2]; 3],
            is_speaking: false,
            speaking_emphasis: 0.0,
            listening_nod: 0.0,
            conversation_partner_pos: [f64::NAN; 3],
            rain_wetness: 0.0,
            sweat_exertion: 0.0,
            action_cue: NpcActionCue::None,
            action_phase: 0.0,
            action_dir_xz: [0.0, 0.0],
            fear_terror: 0.0,
            shove_pain: 0.0,
            mouth_open_ao: 0.0,
            is_unhoused: false,
            smoke_phase: 0.0,
        }
    }
}

/// Sentinel for "none" on parking stall IDs.
pub const STALL_NONE: u64 = u64::MAX;

/// Rich per-NPC state side-channel for live pose, facial animation, props, and audio.
/// Emitted only when rich NPC life/social features are enabled (empty on default `medium`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpcRichState {
    /// Matches `AgentInstance::id` in `AgentBuffer::walkers` (`ID_NONE` if seated inside a car).
    pub walker_id: u32,
    /// Persistent citywide citizen ID (stable across walk/drive/venue transitions).
    pub citizen_id: u32,
    /// Optional avatar/hero-cast override index (`AVATAR_DEFAULT` = hash from `citizen_id`).
    pub avatar_override: u16,
    /// True when eligible for a near-field hero close-up (read by the hero renderer; ignored by `--npc-life` alone).
    pub hero_candidate: bool,
    /// Continuous emotional state: valence in [-1, 1], arousal/anger/stress in [0, 1].
    pub valence: f32,
    pub arousal: f32,
    pub anger: f32,
    pub stress: f32,
    /// Facial expression & viseme intent.
    pub expression: ExpressionIntent,
    /// Look-at world point relative to `AgentBuffer::origin` (`[f32::NAN; 3]` = look forward).
    /// `look_at[1]` is vertical offset above ground (e.g. eye height ~1.62 m) or interior world Y.
    pub look_at: [f32; 3],
    /// Head/eye look-at blend weight [0, 1].
    pub look_at_weight: f32,
    /// Socketed handheld prop.
    pub held_prop: HeldPropKind,
    /// Fine-grained activity hint for motion/pose selection.
    pub activity_hint: NpcActivityHint,
    /// How far through the hint's motion, played once, `[0, 1]`; NaN for one that loops.
    pub hint_progress: f32,
    /// Where the cup stands that this person has put down: x and z relative to `AgentBuffer::origin`,
    /// world height (`[f32::NAN; 3]` = none).
    pub set_down: [f32; 3],
    /// Social encounter state.
    pub social_state: SocialState,
    /// Partner/rival citizen ID if in an encounter (`ID_NONE` if none).
    pub social_partner: u32,
    /// Car entry/exit/driving phase.
    pub car_access: CarAccessPhase,
    /// Progress [0, 1] inside the current car-access phase.
    pub car_access_progress: f32,
    /// Associated vehicle `AgentInstance::id` (`ID_NONE` if none).
    pub vehicle_id: u32,
    /// Spatial audio cue bitflags (`AUDIO_EVENT_*`).
    pub audio_events: u32,
    /// World Y override when inside a walkable interior (`f32::NAN` = ground normally).
    pub interior_y: f32,
    /// Visual body archetype (adult, child, companion dog).
    pub body_kind: NpcBodyKind,
    /// (`--npc-life` dogs) A companion dog's action, for its clip and phase; `None` for
    /// people, and for every dog while the dogs are off (`LifeSim::enable_dogs`).
    pub dog: Option<DogState>,
    /// Per-NPC visibility multiplier `[0, 1]` (1.0 normally; ramps smoothly `1 -> 0` when
    /// stepping into a Tier-2 building portal so transitions dither-fade instead of popping).
    pub visibility: f32,
    /// (`--npc-behavior`) Opt-in predictive reaction, posture, anticipation, and trajectory cues.
    pub behavior: NpcBehaviorCue,
}

/// (`--npc-life` dogs) What a resident's leashed dog is doing: one clip of the rigged
/// dog each (`DogAction::clip_s`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DogAction {
    #[default]
    Idle = 0,
    Walk = 1,
    Run = 2,
    /// Lying low while its owner waits (more than 3 s at a kerb, in a chat, at the park).
    Crouch = 3,
    /// Three barks at another dog, the player or a startle (`DogState::target`); the owner stops.
    Bark = 4,
    /// A leg lifted at a pee spot, the spot on the dog's left (`DogState::target`).
    Pee = 5,
    /// A squat; the owner waits. The pieces are `DogState::droppings`.
    Poop = 6,
    /// A backflip, rarely, while its owner idles in a park.
    Flip = 7,
    /// A slide down steep park grass, rarely, along the fall; the owner waits.
    SlideDown = 8,
}

impl DogAction {
    pub const ALL: [DogAction; 9] = [
        DogAction::Idle,
        DogAction::Walk,
        DogAction::Run,
        DogAction::Crouch,
        DogAction::Bark,
        DogAction::Pee,
        DogAction::Poop,
        DogAction::Flip,
        DogAction::SlideDown,
    ];

    /// The clip's length in the dog model, s (30 fps: Idle 150 frames, Walk 64, Run 66,
    /// Crouch 120, Bark 78, Pee 210, Poop 285, Flip 72, SlideDown 105).
    pub const fn clip_s(self) -> f32 {
        match self {
            DogAction::Idle => 5.0,
            DogAction::Walk => 2.13,
            DogAction::Run => 2.2,
            DogAction::Crouch => 4.0,
            DogAction::Bark => 2.6,
            DogAction::Pee => 7.0,
            DogAction::Poop => 9.5,
            DogAction::Flip => 2.4,
            DogAction::SlideDown => 3.5,
        }
    }

    /// Whether the action lasts as long as its cause (the clip repeats: locomotion,
    /// Idle, Crouch) rather than playing once.
    pub const fn lasting(self) -> bool {
        matches!(self, DogAction::Idle | DogAction::Walk | DogAction::Run | DogAction::Crouch)
    }
}

/// (`--npc-life` dogs) Something a dog left on the ground: where (x, z relative to
/// `AgentBuffer::origin`) and from when (s, on `AgentBuffer::time`'s clock).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DogMark {
    pub pos: [f32; 2],
    pub time: f64,
}

/// (`--npc-life` dogs) A companion dog's action this step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DogState {
    pub action: DogAction,
    /// Seconds since the action began. A lasting action runs on (the clip repeats);
    /// a one-shot ends at `duration_s`, or earlier if the leash pulls the dog away.
    pub elapsed_s: f32,
    /// The action's clip length, s (`DogAction::clip_s`).
    pub duration_s: f32,
    /// What the action is aimed at, x and z relative to `AgentBuffer::origin`: the pee
    /// spot (while the dog goes to it, and during Pee), what it barks at, the droppings
    /// during Poop. `None` otherwise.
    pub target: Option<[f32; 2]>,
    /// The heading the action holds, radians, as `AgentInstance::heading` (Pee: the spot
    /// on the dog's left; Bark: towards what it barks at; SlideDown: down the fall).
    pub target_yaw: f32,
    /// The latest puddle: the spot's foot, from when the stream starts.
    pub puddle: Option<DogMark>,
    /// The latest droppings: behind the squat, from when the first piece lands.
    pub droppings: Option<DogMark>,
}

impl Default for NpcRichState {
    fn default() -> Self {
        Self {
            walker_id: ID_NONE,
            citizen_id: ID_NONE,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            valence: 0.0,
            arousal: 0.0,
            anger: 0.0,
            stress: 0.0,
            expression: ExpressionIntent::default(),
            look_at: [f32::NAN; 3],
            look_at_weight: 0.0,
            held_prop: HeldPropKind::None,
            activity_hint: NpcActivityHint::Walk,
            hint_progress: f32::NAN,
            set_down: [f32::NAN; 3],
            social_state: SocialState::None,
            social_partner: ID_NONE,
            car_access: CarAccessPhase::None,
            car_access_progress: 0.0,
            vehicle_id: ID_NONE,
            audio_events: AUDIO_EVENT_NONE,
            interior_y: f32::NAN,
            body_kind: NpcBodyKind::Adult,
            dog: None,
            visibility: 1.0,
            behavior: NpcBehaviorCue::default(),
        }
    }
}

/// Rich per-vehicle state side-channel for doors, seated driver, unlock flashes, and audio.
/// Emitted only when rich NPC vehicle features are enabled (empty on default `medium`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleRichState {
    /// Matches `AgentInstance::id` in `AgentBuffer::vehicles`.
    pub vehicle_id: u32,
    /// Persistent owner citizen ID (`ID_NONE` for ambient traffic).
    pub owner_citizen_id: u32,
    /// Seated driver citizen ID (`ID_NONE` when parked/unoccupied).
    pub seated_driver_citizen_id: u32,
    /// Optional avatar override for seated driver (`AVATAR_DEFAULT` = hash from citizen ID).
    pub driver_avatar_override: u16,
    /// Driver door open fraction [0, 1].
    pub driver_door_open: f32,
    /// Front passenger door open fraction [0, 1].
    pub passenger_door_open: f32,
    /// True while keyfob unlock/lock amber hazard double-flash is active.
    pub lock_flash: bool,
    /// True when parked in a curb/lot stall (headlamps/DRL off).
    pub parked: bool,
    /// Claimed parking stall ID (`STALL_NONE` if moving/none).
    pub stall_id: u64,
    /// Driver anger [0, 1].
    pub driver_anger: f32,
    /// Spatial audio cue bitflags (`AUDIO_EVENT_*`).
    pub audio_events: u32,
    /// Preferred vehicle body class reflecting owner wealth & occupation.
    pub body_hint: VehicleBodyHint,
}

impl Default for VehicleRichState {
    fn default() -> Self {
        Self {
            vehicle_id: ID_NONE,
            owner_citizen_id: ID_NONE,
            seated_driver_citizen_id: ID_NONE,
            driver_avatar_override: AVATAR_DEFAULT,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stall_id: STALL_NONE,
            driver_anger: 0.0,
            audio_events: AUDIO_EVENT_NONE,
            body_hint: VehicleBodyHint::Auto,
        }
    }
}

/// (`--npc-interact`) A player's discrete action on the simulation, applied on the
/// simulation thread before its next step (`AsyncSim::push_command`).
#[derive(Clone, Copy, Debug)]
pub enum SimCommand {
    Greet { walker_id:u32, player_pos:[f64;3] },
    /// The boarding animation owns this driver's pose until both feet land.
    TakeOccupied { key: u64, player_pos: [f64; 3], player_yaw: f64 },
    DriverLanded { key: u64, feet: [f64; 3], player_pos: [f64; 3] },
    /// The player takes a simulated car (a resident's, or a stopped traffic car): it
    /// leaves the simulation, its driver (if any) gets out, witnesses react.
    StealVehicle {
        vehicle_id: u32,
        player_pos: [f64; 3],
        player_yaw: f64,
    },
    /// A wreck nobody sees is cleared away: it leaves the simulation, with no thief and no
    /// witness. A resident's car stays its owner's.
    RemoveVehicle { vehicle_id: u32 },
    /// The player physically bumped a walker (from the Rapier contact).
    BumpNpc {
        walker_id: u32,
        player_pos: [f64; 3],
        impulse_speed: f32,
    },
    /// The player sounded a horn at `pos`, startling nearby walkers and drivers.
    PlayerHonk {
        pos: [f64; 3],
    },
    /// (`--npc-stories`) The player deliberately shoves a walker (feeds shove-to-brawl escalation).
    ShoveNpc {
        walker_id: u32,
        player_pos: [f64; 3],
        player_yaw: f64,
    },
    /// (`--npc-stories`) The player strikes/punches a walker (immediate brawl or panic flee).
    StrikeNpc {
        walker_id: u32,
        player_pos: [f64; 3],
        player_yaw: f64,
    },
    /// (`--npc-stories`) The player attempts to carjack a vehicle (occupied 3-way branch or theft).
    AttemptCarjack {
        vehicle_id: u32,
        player_pos: [f64; 3],
        player_yaw: f64,
        player_armed: bool,
    },
    /// (`--npc-stories`) The player initiates a store robbery inside a venue (cashiers + shoppers + silent alarm).
    RobStore {
        venue_id: u32,
        player_pos: [f64; 3],
        player_armed: bool,
    },
    /// (`--npc-stories`) The player brandishes a weapon / intimidates nearby citizens (aborts in-progress 911 calls).
    BrandishWeapon {
        player_pos: [f64; 3],
        player_yaw: f64,
    },
}

/// Optional presentation data from a server. Transport IDs remain
/// authoritative for tracking, collisions and handoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkerLook {
    pub id: u32,
    pub birth: u32,
    pub cast_page: bool,
}

/// One region's agents after a step.
#[derive(Clone, Debug, Default)]
pub struct AgentBuffer {
    pub activities: Vec<(u32,crate::activities::Performance)>,
    /// Local identity handoff for people who arrived as passing traffic.
    pub former_drivers: Vec<(u32, u64)>,
    pub origin: [f64; 2],
    pub time: f64,
    pub step: u64,
    pub vehicles: Vec<AgentInstance>,
    /// Optional per-vehicle incident FX sideband parallel to `vehicles` (`INCIDENT_FX_*`).
    /// Empty whenever no living-city incidents are active (zero overhead on baseline).
    pub vehicle_incident_fx: Vec<u8>,
    pub walkers: Vec<AgentInstance>,
    /// Optional online appearance keys parallel to walkers.
    /// Kept outside the packed simulation instances and empty for local frames.
    pub walker_looks: Vec<WalkerLook>,
    /// (`--npc-life`) Rich per-NPC side-channel; empty when off.
    pub npc_rich: Vec<NpcRichState>,
    /// (`--npc-life`) Rich per-vehicle side-channel; empty when off.
    pub vehicle_rich: Vec<VehicleRichState>,
    /// (`--npc-behavior`) Recent spoken NPC dialogue & lookahead pre-buffer events
    /// (retained for ~2 s, ordered by monotonic `utterance_id`); always empty when off.
    pub npc_dialogue: Vec<DialogueEvent>,
}

impl AgentBuffer {
    pub fn bytes(&self) -> (&[u8], &[u8]) {
        (bytemuck::cast_slice(&self.vehicles), bytemuck::cast_slice(&self.walkers))
    }

    #[inline]
    pub fn incident_fx_for(&self, index: usize) -> u8 {
        self.vehicle_incident_fx.get(index).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_ride_in_the_flags_and_are_zero_at_grade() {
        assert_eq!(level_flags(0), 0);
        for l in -8..=7i8 {
            let f = level_flags(l) | FLAG_BRAKING | FLAG_CORNERING;
            assert_eq!(level_of_flags(f), l);
            assert_eq!(f & !FLAG_LEVEL_MASK, FLAG_BRAKING | FLAG_CORNERING);
        }
        assert_eq!(level_of_flags(level_flags(9)), 7);
        assert_eq!(level_of_flags(level_flags(-20)), -8);
    }
}
