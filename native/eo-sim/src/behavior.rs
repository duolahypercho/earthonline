//! Opt-in predictive NPC routine, memory, intent, and reaction engine (`--npc-behavior`).
//!
//! Pure deterministic CPU simulation layered on top of `LifeSim` and `SocialEngine`
//! whenever `LifeSim::enable_behavior` (threaded from `RegionConfig::npc_behavior`) is
//! enabled. When disabled, nothing in this module runs and baseline output stays
//! bit-for-bit identical.
//!
//! Subsystems:
//! - **Episodic Memory Ring Buffer** (12 slots per citizen) with exponential decay and
//!   attenuated witness & friendly-chat gossip propagation.
//! - **Persistent Player Relationship** tracked in `SocialEngine::graph` under
//!   `PLAYER_ACTOR_ID`.
//! - **1.5 s Kinematic Intent Predictor**: Time-to-Closest-Approach (TTCA), closing speed,
//!   sustained stare timer, and tailing vigilance timer firing pre-contact awareness
//!   strictly before physical contact (`0.44 m`).
//! - **Extended Deterministic Personality & Boltzmann Utility Scorer**: hashes `courage`
//!   and `curiosity` alongside `Personality`, scores all 9 tactical `NpcReactionKind`
//!   options from continuous features, and samples deterministically via stress-scaled
//!   Boltzmann temperature using `rng::Key`.
//! - **Smart-Object Advertisements & Dynamic Need-Driven Replanning**: derives need
//!   affordances from `PlaceKind` and `activities::Site`, tracks continuous per-citizen
//!   drives, and triggers deadlock-free detours (rain shelter, storming home, player
//!   avoidance, incident inspection) with clean schedule resumption.

use std::collections::HashMap;

use eo_data::places::{Place, PlaceId, PlaceIndex, PlaceKind};

use crate::activities::Site;
use crate::geom::{self, P2, normalize_angle};
use crate::output::{
    ExpressionIntent, HeldPropKind, ID_NONE, NpcBehaviorCue, NpcReactionKind, SocialState,
};
use crate::rng::Key;
use crate::social::{
    EmotionState, FRIENDLY_AFFINITY_THRESHOLD, GrievanceKind, HOSTILE_AFFINITY_THRESHOLD,
    Personality, RelationKind, RelationshipEdge, RelationshipGraph, SocialEngine,
    in_vision_cone,
};

/// Canonical actor ID used in `RelationshipGraph` and episodic memories for the player.
pub const PLAYER_ACTOR_ID: u32 = u32::MAX - 1;

/// Fixed episodic memory ring buffer capacity per citizen.
pub const MEMORY_SLOTS: usize = 12;

/// Prediction horizon for kinematic Time-to-Closest-Approach (TTCA), seconds.
pub const KINEMATIC_HORIZON_S: f64 = 1.5;

/// Physical contact radius used as the hard pre-contact anticipation reference, metres.
pub const CONTACT_BUMP_DIST_M: f64 = 0.44;

/// Minimum seconds between replanning changes per citizen to prevent oscillation/thrashing.
pub const REPLAN_COOLDOWN_S: f64 = 18.0;

/// Minimum seconds between gossip transfers for the same citizen pair.
const GOSSIP_PAIR_COOLDOWN_S: f64 = 90.0;

/// Ordered list of all 9 active tactical reactions (excluding `NpcReactionKind::None`).
pub const ACTIVE_REACTIONS: [NpcReactionKind; 9] = [
    NpcReactionKind::WarmGreet,
    NpcReactionKind::BriefNod,
    NpcReactionKind::IgnoreRushed,
    NpcReactionKind::WarySidestep,
    NpcReactionKind::CrossStreetAvoid,
    NpcReactionKind::VerbalSnap,
    NpcReactionKind::PauseInspectOrFilm,
    NpcReactionKind::ConfrontOrFlee,
    NpcReactionKind::RainShelter,
];

// ---------------------------------------------------------------------------
// Episodic Memory Ring Buffer
// ---------------------------------------------------------------------------

/// Semantic category of an episodic memory stored in a citizen's ring buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryKind {
    FriendlyGreeting,
    WaveFromPlayer,
    BumpedByPlayer,
    AggressiveHonk,
    CarStolenByPlayer,
    WitnessedCrime,
    WitnessedBump,
    WitnessedArgument,
    TailedByPlayer,
    GossipWarning,
    GossipPraise,
    FriendlyChat,
    HostileArgument,
    RainCaught,
}

impl MemoryKind {
    /// Exponential salience half-life in seconds.
    /// High-salience social encounters persist across minutes to hours.
    pub const fn half_life_s(self) -> f64 {
        match self {
            MemoryKind::CarStolenByPlayer | MemoryKind::FriendlyGreeting => 3600.0,
            MemoryKind::WaveFromPlayer => 2400.0,
            MemoryKind::BumpedByPlayer | MemoryKind::HostileArgument => 1800.0,
            MemoryKind::WitnessedCrime | MemoryKind::TailedByPlayer => 1500.0,
            MemoryKind::GossipWarning | MemoryKind::WitnessedBump => 1200.0,
            MemoryKind::GossipPraise | MemoryKind::FriendlyChat => 1200.0,
            MemoryKind::AggressiveHonk => 900.0,
            MemoryKind::WitnessedArgument | MemoryKind::RainCaught => 420.0,
        }
    }

    /// True if this memory represents a direct or witnessed negative/threatening action.
    pub const fn is_negative(self) -> bool {
        matches!(
            self,
            MemoryKind::BumpedByPlayer
                | MemoryKind::AggressiveHonk
                | MemoryKind::CarStolenByPlayer
                | MemoryKind::WitnessedCrime
                | MemoryKind::WitnessedBump
                | MemoryKind::WitnessedArgument
                | MemoryKind::TailedByPlayer
                | MemoryKind::GossipWarning
                | MemoryKind::HostileArgument
        )
    }

    /// True if this memory represents firsthand severe trauma caused by the actor.
    pub const fn is_direct_trauma(self) -> bool {
        matches!(self, MemoryKind::BumpedByPlayer | MemoryKind::CarStolenByPlayer)
    }
}

/// One episodic memory record stored in a citizen's 12-slot ring buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryEntry {
    pub time: f64,
    pub actor_id: u32,
    pub kind: MemoryKind,
    pub place_id: PlaceId,
    /// Initial salience in `[0, 1]`.
    pub salience: f32,
    /// Emotional valence in `[-1, +1]` (negative = threat/resentment, positive = warmth).
    pub valence: f32,
    /// Epistemic confidence in `[0, 1]` (`1.0` firsthand, attenuated for witness/gossip).
    pub confidence: f32,
}

impl MemoryEntry {
    /// Current exponentially decayed salience at simulation time `now`.
    #[inline]
    pub fn decayed_salience(&self, now: f64) -> f32 {
        let dt = (now - self.time).max(0.0);
        let half = self.kind.half_life_s().max(1.0);
        let decay = (-std::f64::consts::LN_2 * dt / half).exp() as f32;
        (self.salience * decay).clamp(0.0, 1.0)
    }

    /// Effective impact weighting salience by epistemic confidence.
    #[inline]
    pub fn effective_weight(&self, now: f64) -> f32 {
        (self.decayed_salience(now) * self.confidence.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    }
}

/// Aggregated memory summary toward a specific actor at simulation time `now`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActorMemorySummary {
    pub count: usize,
    pub net_valence: f32,
    pub threat_salience: f32,
    pub warmth_salience: f32,
    pub direct_trauma: bool,
    pub has_gossip_warning: bool,
}

/// Fixed 12-slot episodic memory ring buffer per citizen.
#[derive(Clone, Debug, Default)]
pub struct MemoryRing {
    // Many distant residents have never witnessed a memorable event.
    // Keep the fixed slot order, allocating it on the first observation.
    slots: Option<Box<[Option<MemoryEntry>; MEMORY_SLOTS]>>,
    head: usize,
}

impl MemoryRing {
    /// Insert or refresh a memory entry.
    /// Recent duplicate `(actor_id, kind)` entries within 8 s refresh in place so sustained
    /// stimuli (e.g. tailing) never flood all 12 slots. When full, evicts the lowest
    /// decayed-salience slot (tie-breaking by oldest timestamp).
    pub fn push(&mut self, entry: MemoryEntry) {
        let slots = self.slots.get_or_insert_with(|| Box::new([None; MEMORY_SLOTS]));
        // Refresh an identical recent memory in place.
        for slot in slots.iter_mut() {
            if let Some(existing) = slot {
                if existing.actor_id == entry.actor_id
                    && existing.kind == entry.kind
                    && (entry.time - existing.time).abs() <= 8.0
                {
                    existing.time = entry.time;
                    existing.salience = existing.salience.max(entry.salience);
                    existing.confidence = existing.confidence.max(entry.confidence);
                    existing.valence = if entry.valence.abs() >= existing.valence.abs() {
                        entry.valence
                    } else {
                        existing.valence
                    };
                    existing.place_id = entry.place_id;
                    return;
                }
            }
        }

        // Fill next open slot in ring order if space remains.
        for offset in 0..MEMORY_SLOTS {
            let idx = (self.head + offset) % MEMORY_SLOTS;
            if slots[idx].is_none() {
                slots[idx] = Some(entry);
                self.head = (idx + 1) % MEMORY_SLOTS;
                return;
            }
        }

        // Ring is full: evict the weakest decayed entry (oldest on ties) so major trauma persists.
        let mut evict_idx = self.head;
        let mut worst_score = f32::INFINITY;
        let mut worst_time = f64::INFINITY;
        for (i, slot) in slots.iter().enumerate() {
            if let Some(m) = slot {
                let s = m.effective_weight(entry.time);
                if s < worst_score - 1e-4 || ((s - worst_score).abs() <= 1e-4 && m.time < worst_time) {
                    worst_score = s;
                    worst_time = m.time;
                    evict_idx = i;
                }
            }
        }
        slots[evict_idx] = Some(entry);
        self.head = (evict_idx + 1) % MEMORY_SLOTS;
    }

    /// Prune memories whose decayed salience dropped below `0.02`.
    pub fn prune(&mut self, now: f64) {
        let Some(slots) = self.slots.as_deref_mut() else { return };
        let mut occupied = false;
        for slot in slots.iter_mut() {
            if let Some(m) = slot {
                if m.decayed_salience(now) < 0.02 {
                    *slot = None;
                } else {
                    occupied = true;
                }
            }
        }
        if !occupied {
            self.slots = None;
        }
    }

    /// Number of active stored memories in this ring buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.iter().count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate over all active memory entries.
    pub fn iter(&self) -> impl Iterator<Item = &MemoryEntry> {
        self.slots.as_deref().into_iter().flatten().filter_map(Option::as_ref)
    }

    /// Aggregate active memories concerning `actor_id` at simulation time `now`.
    pub fn actor_summary(&self, actor_id: u32, now: f64) -> ActorMemorySummary {
        let mut out = ActorMemorySummary::default();
        let mut weighted_val = 0.0_f32;
        let mut total_w = 0.0_f32;
        for m in self.iter() {
            if m.actor_id != actor_id {
                continue;
            }
            let w = m.effective_weight(now);
            if w < 0.02 {
                continue;
            }
            out.count += 1;
            weighted_val += m.valence * w;
            total_w += w;
            if m.valence < 0.0 || m.kind.is_negative() {
                let neg = w * (-m.valence).max(0.35);
                out.threat_salience = out.threat_salience.max(neg).min(1.0);
                if m.kind.is_direct_trauma() && w >= 0.15 {
                    out.direct_trauma = true;
                }
                if m.kind == MemoryKind::GossipWarning {
                    out.has_gossip_warning = true;
                }
            } else if m.valence > 0.0 {
                let pos = w * m.valence;
                out.warmth_salience = out.warmth_salience.max(pos).min(1.0);
            }
        }
        if total_w > 1e-4 {
            out.net_valence = (weighted_val / total_w).clamp(-1.0, 1.0);
        }
        out
    }

    /// Highest-salience shareable memory about `actor_id` suitable for gossip propagation.
    pub fn strongest_gossip_candidate(&self, actor_id: u32, now: f64) -> Option<MemoryEntry> {
        let mut best: Option<(f32, MemoryEntry)> = None;
        for &m in self.iter() {
            if m.actor_id != actor_id || m.confidence < 0.45 {
                continue;
            }
            // Only share salient social/player events (not trivial weather memories).
            if matches!(m.kind, MemoryKind::RainCaught) {
                continue;
            }
            let w = m.effective_weight(now);
            if w < 0.24 {
                continue;
            }
            if best.is_none_or(|(bw, _)| w > bw) {
                best = Some((w, m));
            }
        }
        best.map(|(_, m)| m)
    }
}

// ---------------------------------------------------------------------------
// Extended Personality & Continuous Drives
// ---------------------------------------------------------------------------

/// Extended deterministic personality adding `courage` and `curiosity` to `Personality`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtendedPersonality {
    pub base: Personality,
    /// Willingness to hold ground / confront vs retreat / cross street `[0, 1]`.
    pub courage: f32,
    /// Tendency to pause, observe, or film unusual street events `[0, 1]`.
    pub curiosity: f32,
}

impl Default for ExtendedPersonality {
    fn default() -> Self {
        Self {
            base: Personality {
                sociability: 0.5,
                patience: 0.5,
                volatility: 0.5,
                punctuality: 0.5,
            },
            courage: 0.5,
            curiosity: 0.5,
        }
    }
}

impl ExtendedPersonality {
    /// Deterministically hash `courage` and `curiosity` for `(citizen_id, seed)`
    /// while preserving the citizen's live `Personality` traits.
    pub fn for_citizen(citizen_id: u32, seed: u32, base: Personality) -> Self {
        let draw = |salt: &str| {
            Key::new()
                .int(seed as u64)
                .str("-ext-")
                .int(citizen_id as u64)
                .sep()
                .str(salt)
                .draw() as f32
        };
        Self {
            base,
            courage: draw("courage"),
            curiosity: draw("curiosity"),
        }
    }
}

/// Continuous per-citizen motivational drives `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CitizenDrives {
    /// Physical energy / restfulness (`1.0` rested -> `0.0` fatigued).
    pub energy: f32,
    /// Hunger / coffee need (`0.0` satiated -> `1.0` hungry).
    pub hunger: f32,
    /// Rain exposure discomfort (`0.0` dry/sheltered -> `1.0` soaked).
    pub rain_discomfort: f32,
    /// Acute psychological strain (`0.0` calm -> `1.0` highly stressed).
    pub stress: f32,
    /// Situational curiosity drive (`0.0` disengaged -> `1.0` captivated).
    pub curiosity: f32,
    /// Commute / schedule urgency (`0.0` unhurried leisure -> `1.0` running late).
    pub schedule_pressure: f32,
}

impl Default for CitizenDrives {
    fn default() -> Self {
        Self {
            energy: 0.80,
            hunger: 0.25,
            rain_discomfort: 0.0,
            stress: 0.10,
            curiosity: 0.35,
            schedule_pressure: 0.30,
        }
    }
}

// ---------------------------------------------------------------------------
// Smart-Object Advertisements
// ---------------------------------------------------------------------------

/// Need deltas advertised by a city place or walkable activity site.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NeedDelta {
    pub energy: f32,
    pub hunger: f32,
    pub rain_shelter: f32,
    pub stress_relief: f32,
    pub curiosity: f32,
}

/// Need-satisfaction advertisement emitted by a `Place` or `activities::Site`.
#[derive(Clone, Debug, PartialEq)]
pub struct SmartAdvertisement {
    pub place_id: Option<PlaceId>,
    pub site_key: Option<String>,
    pub pos: P2,
    pub is_indoor: bool,
    pub delta: NeedDelta,
}

/// Automatically derive a smart-object need advertisement from a `PlaceKind`.
pub const fn need_delta_for_place_kind(kind: PlaceKind) -> (bool, NeedDelta) {
    match kind {
        PlaceKind::Home => (
            true,
            NeedDelta {
                energy: 0.90,
                hunger: 0.55,
                rain_shelter: 1.00,
                stress_relief: 0.85,
                curiosity: 0.05,
            },
        ),
        PlaceKind::Cafe => (
            true,
            NeedDelta {
                energy: 0.45,
                hunger: 0.78,
                rain_shelter: 0.95,
                stress_relief: 0.62,
                curiosity: 0.22,
            },
        ),
        PlaceKind::Restaurant => (
            true,
            NeedDelta {
                energy: 0.40,
                hunger: 0.95,
                rain_shelter: 0.92,
                stress_relief: 0.58,
                curiosity: 0.20,
            },
        ),
        PlaceKind::Supermarket => (
            true,
            NeedDelta {
                energy: 0.10,
                hunger: 0.68,
                rain_shelter: 0.88,
                stress_relief: 0.18,
                curiosity: 0.15,
            },
        ),
        PlaceKind::Convenience => (
            true,
            NeedDelta {
                energy: 0.15,
                hunger: 0.60,
                rain_shelter: 0.85,
                stress_relief: 0.15,
                curiosity: 0.10,
            },
        ),
        PlaceKind::Bar => (
            true,
            NeedDelta {
                energy: 0.20,
                hunger: 0.35,
                rain_shelter: 0.85,
                stress_relief: 0.70,
                curiosity: 0.30,
            },
        ),
        PlaceKind::ParkPlaza => (
            false,
            NeedDelta {
                energy: 0.30,
                hunger: 0.0,
                rain_shelter: 0.0,
                stress_relief: 0.72,
                curiosity: 0.48,
            },
        ),
        PlaceKind::Landmark => (
            false,
            NeedDelta {
                energy: 0.05,
                hunger: 0.0,
                rain_shelter: 0.0,
                stress_relief: 0.42,
                curiosity: 0.88,
            },
        ),
        PlaceKind::Workplace => (
            true,
            NeedDelta {
                energy: -0.10,
                hunger: 0.0,
                rain_shelter: 0.78,
                stress_relief: 0.0,
                curiosity: 0.05,
            },
        ),
        PlaceKind::School => (
            true,
            NeedDelta {
                energy: -0.05,
                hunger: 0.0,
                rain_shelter: 0.78,
                stress_relief: 0.05,
                curiosity: 0.25,
            },
        ),
        PlaceKind::ParkingGarage => (
            true,
            NeedDelta {
                energy: 0.0,
                hunger: 0.0,
                rain_shelter: 0.72,
                stress_relief: 0.05,
                curiosity: 0.0,
            },
        ),
    }
}

/// Build a `SmartAdvertisement` from a semantic `Place`.
pub fn advertise_place(place: &Place) -> SmartAdvertisement {
    let (is_indoor, delta) = need_delta_for_place_kind(place.kind);
    SmartAdvertisement {
        place_id: Some(place.id),
        site_key: None,
        pos: place.door.pos,
        is_indoor,
        delta,
    }
}

/// Automatically derive a `SmartAdvertisement` from a walkable `activities::Site`.
pub fn advertise_site(site: &Site) -> Option<SmartAdvertisement> {
    let (anchor, has_rest, has_curiosity, has_shelter) = site.affordance_summary()?;
    Some(SmartAdvertisement {
        place_id: None,
        site_key: Some(site.key().to_string()),
        pos: [anchor[0], anchor[2]],
        is_indoor: has_shelter,
        delta: NeedDelta {
            energy: if has_rest { 0.42 } else { 0.05 },
            hunger: 0.0,
            rain_shelter: if has_shelter { 0.75 } else { 0.0 },
            stress_relief: if has_rest { 0.48 } else { 0.15 },
            curiosity: if has_curiosity { 0.72 } else { 0.12 },
        },
    })
}

/// Score a `SmartAdvertisement` against a citizen's current drives and travel distance.
pub fn score_advertisement(ad: &SmartAdvertisement, drives: &CitizenDrives, dist_m: f64) -> f32 {
    let fatigue = (1.0 - drives.energy).clamp(0.0, 1.0);
    let benefit = fatigue * ad.delta.energy * 0.90
        + drives.hunger * ad.delta.hunger * 1.15
        + drives.rain_discomfort * ad.delta.rain_shelter * 1.85
        + drives.stress * ad.delta.stress_relief * 0.70
        + drives.curiosity * ad.delta.curiosity * 0.55;
    let dist_penalty = (dist_m as f32 / 140.0).min(2.5) * (0.45 + 0.55 * drives.schedule_pressure);
    benefit - dist_penalty
}

// ---------------------------------------------------------------------------
// 1.5 s Kinematic Intent Predictor
// ---------------------------------------------------------------------------

/// Tracked player kinematic state (from explicit `set_player_kinematics` or consecutive positions).
#[derive(Clone, Copy, Debug)]
pub struct PlayerKinematics {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub look_yaw: f64,
    pub explicit: bool,
    pub last_time: f64,
}

/// Output of the 1.5 s kinematic intent predictor for one citizen relative to the player.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KinematicPrediction {
    pub dist_m: f64,
    /// Time to closest approach within `[0.0, KINEMATIC_HORIZON_S]`.
    pub ttca_s: f64,
    /// Predicted minimum separation distance at `ttca_s`, metres.
    pub cpa_dist_m: f64,
    /// Line-of-sight closing speed, m/s (positive when approaching).
    pub closing_speed_mps: f64,
    /// Player horizontal ground speed, m/s.
    pub player_speed_mps: f64,
    /// Normalized collision/approach threat `[0, 1]` before contact.
    pub closing_threat: f32,
    /// Imminent TTCA urgency `[0, 1]`.
    pub ttca_urgency: f32,
    /// Signed lateral sidestep bias `[-1, +1]` (`+right`, `-left` in NPC local frame).
    pub dodge_side: f32,
    /// Whether the player is currently staring directly at this citizen.
    pub player_staring: bool,
    /// Whether the player is currently tailing behind this citizen.
    pub player_tailing: bool,
}

/// Compute 1.5 s kinematic intent metrics for an NPC at `(npc_pos, npc_vel, npc_yaw)`
/// relative to the tracked player kinematics.
pub fn predict_kinematic_intent(
    npc_pos: P2,
    npc_vel: P2,
    npc_yaw: f64,
    player: PlayerKinematics,
) -> KinematicPrediction {
    let rx = player.pos[0] - npc_pos[0];
    let rz = player.pos[2] - npc_pos[1];
    let dist = geom::hypot(rx, rz);

    let pvx = player.vel[0];
    let pvz = player.vel[2];
    let player_spd = geom::hypot(pvx, pvz);
    let rvx = pvx - npc_vel[0];
    let rvz = pvz - npc_vel[1];

    let closing_speed = if dist > 1e-4 {
        -(rx * rvx + rz * rvz) / dist
    } else {
        0.0
    };

    let rv_sq = rvx * rvx + rvz * rvz;
    let ttca_s = if rv_sq > 1e-4 {
        (-(rx * rvx + rz * rvz) / rv_sq).clamp(0.0, KINEMATIC_HORIZON_S)
    } else {
        0.0
    };
    let cpa_x = rx + rvx * ttca_s;
    let cpa_z = rz + rvz * ttca_s;
    let cpa_dist = geom::hypot(cpa_x, cpa_z);

    // Pre-contact sprint/fast-approach threat activates well before `CONTACT_BUMP_DIST_M` (0.44 m),
    // while keeping calm walking speeds (<= 2.15 m/s) non-threatening unless right at contact.
    let fast_fac = ((player_spd - 2.15) / 2.15).clamp(0.0, 1.0);
    let (closing_threat, ttca_urgency) = if fast_fac > 0.05
        && dist <= 11.5
        && closing_speed > 1.15
        && cpa_dist < 1.65
        && ttca_s > 0.0
    {
        let cpa_fac = (1.0 - (cpa_dist / 1.65)).clamp(0.0, 1.0);
        let time_fac = (1.0 - (ttca_s / KINEMATIC_HORIZON_S)).clamp(0.28, 1.0);
        let dist_fac = (1.0 - ((dist - 2.0).max(0.0) / 9.5)).clamp(0.28, 1.0);
        let threat = (fast_fac * (0.58 + 0.42 * cpa_fac) * (0.48 + 0.52 * time_fac) * dist_fac * 1.55)
            .clamp(0.0, 1.0) as f32;
        let urgency = (fast_fac * time_fac * (0.48 + 0.52 * cpa_fac) * 1.48).clamp(0.0, 1.0) as f32;
        (threat, urgency)
    } else if dist < 0.95 && closing_speed > 0.30 && cpa_dist < 0.65 {
        let close_fac = ((0.95 - dist) / 0.55).clamp(0.0, 1.0) as f32;
        (close_fac * 0.55, close_fac * 0.65)
    } else {
        (0.0, 0.0)
    };

    // NPC local frame: forward = (sin(yaw), cos(yaw)), right = (-cos(yaw), sin(yaw)).
    let (fs, fc) = npc_yaw.sin_cos();
    let right_x = -fc;
    let right_z = fs;

    // Sidestep strictly away from the player / closest approach side.
    let cpa_side = cpa_x * right_x + cpa_z * right_z;
    let cur_side = rx * right_x + rz * right_z;
    let threat_side = if cpa_side.abs() > 0.08 { cpa_side } else { cur_side };
    // If threat is on our right (+), dodge left (-1); if on our left (-), dodge right (+1).
    let dodge_side = if threat_side >= 0.0 { -1.0 } else { 1.0 };

    // Stare check: player's gaze points within 24 deg of the citizen inside 10 m.
    let player_staring = if dist > 0.2 && dist <= 10.0 && player.look_yaw.is_finite() {
        let (ls, lc) = player.look_yaw.sin_cos();
        let to_npc_x = -rx / dist;
        let to_npc_z = -rz / dist;
        (ls * to_npc_x + lc * to_npc_z) >= 24.0_f64.to_radians().cos()
    } else {
        false
    };

    // Tailing check: player is behind the citizen (rear hemisphere), within 0.9..9.0 m,
    // and moving in broadly the same travel direction.
    let npc_spd = geom::hypot(npc_vel[0], npc_vel[1]);
    let player_tailing = if (0.9..=9.0).contains(&dist) && player_spd > 0.35 {
        let along = (rx * fs + rz * fc) / dist.max(1e-4);
        let behind = along < -0.25;
        let same_dir = if npc_spd > 0.20 {
            (pvx * npc_vel[0] + pvz * npc_vel[1]) / (player_spd * npc_spd) > 0.35
        } else {
            (pvx * fs + pvz * fc) / player_spd > 0.35
        };
        behind && same_dir
    } else {
        false
    };

    KinematicPrediction {
        dist_m: dist,
        ttca_s,
        cpa_dist_m: cpa_dist,
        closing_speed_mps: closing_speed,
        player_speed_mps: player_spd,
        closing_threat,
        ttca_urgency,
        dodge_side,
        player_staring,
        player_tailing,
    }
}

// ---------------------------------------------------------------------------
// Boltzmann Temperature-Scaled Utility Scorer
// ---------------------------------------------------------------------------

/// Continuous feature vector fed into the tactical reaction utility scorer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReactionContext {
    pub personality: ExtendedPersonality,
    pub emotion: EmotionState,
    pub drives: CitizenDrives,
    pub player_dist: f32,
    pub player_visible: bool,
    pub closing_threat: f32,
    pub ttca_urgency: f32,
    pub stare_intensity: f32,
    pub tail_intensity: f32,
    pub wave_salience: f32,
    pub player_affinity: f32,
    pub player_threat_memory: f32,
    pub player_warmth_memory: f32,
    pub direct_provocation: f32,
    pub incident_salience: f32,
    pub crowd_backup: f32,
    /// Number of nearby materialized witnesses (within 12 m) already exhibiting each reaction kind.
    /// Drives gentle emergent spatial role dispersion during street incidents to prevent crowd cloning.
    pub peer_same_counts: [u8; 10],
    pub rain_intensity: f32,
    pub has_umbrella: bool,
    pub outdoors: bool,
}

/// Raw utility scores and eligibility flags indexed by `NpcReactionKind as usize` (`0..10`).
#[derive(Clone, Copy, Debug)]
pub struct ReactionScores {
    pub utilities: [f32; 10],
    pub eligible: [bool; 10],
}

impl Default for ReactionScores {
    fn default() -> Self {
        Self {
            utilities: [f32::NEG_INFINITY; 10],
            eligible: [false; 10],
        }
    }
}

impl ReactionScores {
    /// Compute Boltzmann softmax probabilities across eligible reactions at `temperature`.
    pub fn probabilities(&self, temperature: f32) -> [f32; 10] {
        let mut probs = [0.0_f32; 10];
        let mut max_u = f32::NEG_INFINITY;
        for k in 1..10 {
            if self.eligible[k] && self.utilities[k].is_finite() {
                max_u = max_u.max(self.utilities[k]);
            }
        }
        if !max_u.is_finite() {
            probs[0] = 1.0;
            return probs;
        }
        let tau = temperature.clamp(0.08, 1.0);
        let mut sum = 0.0_f32;
        for k in 1..10 {
            if self.eligible[k] && self.utilities[k].is_finite() {
                let w = ((self.utilities[k] - max_u) / tau).exp();
                probs[k] = w;
                sum += w;
            }
        }
        if sum > 1e-12 {
            for k in 1..10 {
                probs[k] /= sum;
            }
        } else {
            probs[0] = 1.0;
        }
        probs
    }
}

/// Stress-scaled Boltzmann temperature: calmer citizens explore softer choices;
/// stressed/startled citizens react sharply and decisively.
#[inline]
pub fn boltzmann_temperature(stress: f32) -> f32 {
    (0.36 - 0.20 * stress.clamp(0.0, 1.0)).clamp(0.14, 0.40)
}

/// Score all 9 tactical `NpcReactionKind` options from continuous features.
pub fn score_reactions(ctx: &ReactionContext) -> ReactionScores {
    let mut out = ReactionScores::default();
    let soc = ctx.personality.base.sociability.clamp(0.0, 1.0);
    let pat = ctx.personality.base.patience.clamp(0.0, 1.0);
    let vol = ctx.personality.base.volatility.clamp(0.0, 1.0);
    let punc = ctx.personality.base.punctuality.clamp(0.0, 1.0);
    let cour = ctx.personality.courage.clamp(0.0, 1.0);
    let cur = ctx.personality.curiosity.clamp(0.0, 1.0);

    let anger = ctx.emotion.anger.clamp(0.0, 1.0);
    let stress = ctx.drives.stress.max(ctx.emotion.stress).clamp(0.0, 1.0);
    let valence = ctx.emotion.valence.clamp(-1.0, 1.0);
    let sched = ctx.drives.schedule_pressure.clamp(0.0, 1.0);
    let rain_exp = if ctx.outdoors && !ctx.has_umbrella {
        ctx.rain_intensity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rain_discomfort = ctx.drives.rain_discomfort.clamp(0.0, 1.0);

    let player_near = ctx.player_dist <= 10.5;
    let player_aware = player_near
        && (ctx.player_visible
            || ctx.wave_salience > 0.10
            || ctx.closing_threat > 0.12
            || ctx.tail_intensity > 0.25
            || ctx.player_warmth_memory > 0.25
            || ctx.player_affinity > 0.35);
    let neg_aff = (-ctx.player_affinity).max(0.0);
    let pos_aff = ctx.player_affinity.max(0.0);

    let any_stimulus = player_aware
        || ctx.closing_threat > 0.08
        || ctx.tail_intensity > 0.20
        || ctx.stare_intensity > 0.30
        || ctx.direct_provocation > 0.10
        || ctx.incident_salience > 0.18
        || rain_exp >= 0.18;

    if !any_stimulus {
        return out;
    }

    // 1. WarmGreet
    if player_aware
        && ctx.player_affinity >= -0.20
        && ctx.player_threat_memory < 0.25
        && ctx.direct_provocation < 0.15
        && ctx.closing_threat < 0.45
    {
        let u = -0.10
            + 1.65 * pos_aff
            + 1.35 * ctx.wave_salience
            + 1.25 * ctx.player_warmth_memory
            + 0.65 * soc
            + 0.45 * valence.max(0.0)
            - 0.70 * sched
            - 0.55 * stress
            - 1.60 * ctx.closing_threat
            - 1.70 * ctx.player_threat_memory
            - 0.80 * ctx.incident_salience;
        out.eligible[NpcReactionKind::WarmGreet as usize] = true;
        out.utilities[NpcReactionKind::WarmGreet as usize] = u;
    }

    // 2. BriefNod
    if player_aware
        && ctx.player_affinity >= -0.35
        && ctx.player_threat_memory < 0.35
        && ctx.direct_provocation < 0.20
        && ctx.closing_threat < 0.50
    {
        let u = 0.24
            + 0.45 * pat
            + 0.35 * soc
            + 0.75 * ctx.player_affinity.clamp(-0.30, 0.65)
            + 0.45 * ctx.wave_salience
            + 0.65 * ctx.player_warmth_memory
            - 0.30 * sched
            - 0.55 * anger
            - 1.45 * ctx.closing_threat
            - 1.45 * ctx.player_threat_memory
            - 0.70 * ctx.incident_salience;
        out.eligible[NpcReactionKind::BriefNod as usize] = true;
        out.utilities[NpcReactionKind::BriefNod as usize] = u;
    }

    // 3. IgnoreRushed
    {
        let u = 0.42
            + 1.08 * sched
            + 0.58 * punc
            + 0.38 * (1.0 - soc)
            + 0.42 * (1.0 - cur)
            - 1.45 * vol
            - 0.75 * anger
            - 1.90 * ctx.closing_threat
            - 1.25 * ctx.direct_provocation
            - 0.30 * ctx.incident_salience
            - 0.85 * ctx.player_threat_memory
            - 0.80 * neg_aff
            - 0.80 * pos_aff
            - 0.95 * rain_exp;
        out.eligible[NpcReactionKind::IgnoreRushed as usize] = true;
        out.utilities[NpcReactionKind::IgnoreRushed as usize] = u;
    }

    // Spatial role dispersion during street incidents: gently discourages adjacent bystanders
    // from cloning the exact same reaction (zero effect when isolated or during non-incident routines).
    let peer_pen = |kind: NpcReactionKind| -> f32 {
        if ctx.incident_salience >= 0.25 && ctx.closing_threat < 0.35 {
            let n = ctx.peer_same_counts[kind as usize].min(4) as f32;
            let mult = if kind == NpcReactionKind::CrossStreetAvoid { 0.62 } else { 0.46 };
            mult * n
        } else {
            0.0
        }
    };

    // 4. WarySidestep (pre-contact sprint dodge, moderate-courage/patient incident dodge, or wary return)
    if ctx.closing_threat > 0.08
        || ctx.stare_intensity > 0.30
        || ctx.tail_intensity > 0.20
        || (player_near && (ctx.player_threat_memory > 0.14 || ctx.player_affinity < -0.14))
        || ctx.incident_salience > 0.20
        || ctx.direct_provocation > 0.12
    {
        let mid_courage = 1.0 - (cour - 0.5).abs() * 2.0;
        let u = 0.36
            + 2.35 * ctx.closing_threat
            + 1.30 * ctx.ttca_urgency
            + 1.05 * ctx.player_threat_memory
            + 0.90 * neg_aff
            + 0.78 * ctx.tail_intensity
            + 0.45 * ctx.stare_intensity
            + 0.95 * ctx.incident_salience
            + 0.65 * pat
            + 0.60 * mid_courage
            + 0.25 * stress
            - 0.88 * vol
            - 0.52 * cur
            - 1.20 * pos_aff
            - peer_pen(NpcReactionKind::WarySidestep);
        out.eligible[NpcReactionKind::WarySidestep as usize] = true;
        out.utilities[NpcReactionKind::WarySidestep as usize] = u;
    }

    // 5. CrossStreetAvoid (low-courage / low-curiosity / low-volatility cautious detour)
    if (player_near && (ctx.player_threat_memory > 0.22 || ctx.player_affinity < -0.22))
        || ctx.tail_intensity > 0.42
        || ctx.incident_salience > 0.30
        || ctx.direct_provocation > 0.22
    {
        let u = 0.20
            + 0.98 * ctx.player_threat_memory
            + 0.80 * neg_aff
            + 0.95 * ctx.tail_intensity
            + 0.92 * ctx.incident_salience
            + 1.38 * (1.0 - cour)
            + 0.42 * stress
            - 0.92 * vol
            - 0.68 * cur
            - 1.20 * pos_aff
            - peer_pen(NpcReactionKind::CrossStreetAvoid);
        out.eligible[NpcReactionKind::CrossStreetAvoid as usize] = true;
        out.utilities[NpcReactionKind::CrossStreetAvoid as usize] = u;
    }

    // 6. VerbalSnap (high-volatility, impatient vocal pushback; smoothly scaled by volatility)
    if ctx.direct_provocation > 0.12
        || (player_near && (ctx.player_threat_memory > 0.22 || ctx.player_affinity < -0.22))
        || ctx.stare_intensity > 0.40
        || ctx.tail_intensity > 0.42
        || ctx.incident_salience > 0.28
        || (ctx.closing_threat > 0.55 && vol > 0.55)
    {
        let u = -0.62
            + 2.65 * vol
            + 0.90 * anger
            + 0.62 * (1.0 - pat)
            + 0.82 * ctx.direct_provocation
            + 0.32 * ctx.player_threat_memory
            + 0.42 * ctx.incident_salience
            + 0.35 * ctx.stare_intensity
            + 0.25 * ctx.crowd_backup
            - 0.38 * cur
            - peer_pen(NpcReactionKind::VerbalSnap);
        out.eligible[NpcReactionKind::VerbalSnap as usize] = true;
        out.utilities[NpcReactionKind::VerbalSnap as usize] = u;
    }

    // 7. PauseInspectOrFilm (high-curiosity witness stops at safe standoff and films with phone)
    if ctx.incident_salience > 0.22 || (ctx.stare_intensity > 0.60 && ctx.closing_threat < 0.20) {
        let u = 0.32
            + 1.95 * cur
            + 0.96 * ctx.incident_salience
            + 0.35 * ctx.crowd_backup
            + 0.25 * (1.0 - sched)
            - 0.22 * stress
            - 0.42 * vol
            - 0.95 * ctx.closing_threat
            - 0.85 * ctx.direct_provocation
            - 0.45 * rain_exp
            - peer_pen(NpcReactionKind::PauseInspectOrFilm);
        out.eligible[NpcReactionKind::PauseInspectOrFilm as usize] = true;
        out.utilities[NpcReactionKind::PauseInspectOrFilm as usize] = u;
    }

    // 8. ConfrontOrFlee (extreme courage -> ConfrontThief, extreme fear + high vol/incident -> PanicFlee)
    if ctx.direct_provocation > 0.22
        || ctx.incident_salience > 0.32
        || (player_near && ctx.player_threat_memory > 0.42)
    {
        let extreme_courage_or_fear = (cour - 0.5).abs() * 2.0;
        let u = -0.78
            + 1.80 * vol
            + 0.68 * anger
            + 0.56 * ctx.direct_provocation
            + 1.12 * ctx.incident_salience
            + 0.25 * ctx.player_threat_memory
            + 1.48 * extreme_courage_or_fear
            + 0.25 * ctx.crowd_backup
            - 0.42 * pat
            - 0.42 * cur
            - peer_pen(NpcReactionKind::ConfrontOrFlee);
        out.eligible[NpcReactionKind::ConfrontOrFlee as usize] = true;
        out.utilities[NpcReactionKind::ConfrontOrFlee as usize] = u;
    }

    // 9. RainShelter
    if rain_exp >= 0.18 {
        let u = 0.28
            + 1.60 * rain_exp
            + 1.25 * rain_discomfort
            - 0.35 * sched
            - 0.22 * cour
            - 0.40 * ctx.closing_threat;
        out.eligible[NpcReactionKind::RainShelter as usize] = true;
        out.utilities[NpcReactionKind::RainShelter as usize] = u;
    }

    out
}

/// Deterministically sample a `NpcReactionKind` from `scores` using stress-scaled
/// Boltzmann softmax and uniform `draw` in `[0, 1)`.
pub fn sample_reaction(scores: &ReactionScores, stress: f32, draw: f64) -> NpcReactionKind {
    let probs = scores.probabilities(boltzmann_temperature(stress));
    if probs[0] >= 0.999 {
        return NpcReactionKind::None;
    }
    let u = (draw as f32).clamp(0.0, 0.999_999);
    let mut cdf = 0.0_f32;
    let mut best_k = 0usize;
    let mut best_p = -1.0_f32;
    for k in 1..10 {
        let p = probs[k];
        if p > best_p {
            best_p = p;
            best_k = k;
        }
        cdf += p;
        if p > 0.0 && u <= cdf {
            return reaction_from_index(k);
        }
    }
    reaction_from_index(best_k)
}

#[inline]
const fn reaction_from_index(idx: usize) -> NpcReactionKind {
    match idx {
        1 => NpcReactionKind::WarmGreet,
        2 => NpcReactionKind::BriefNod,
        3 => NpcReactionKind::IgnoreRushed,
        4 => NpcReactionKind::WarySidestep,
        5 => NpcReactionKind::CrossStreetAvoid,
        6 => NpcReactionKind::VerbalSnap,
        7 => NpcReactionKind::PauseInspectOrFilm,
        8 => NpcReactionKind::ConfrontOrFlee,
        9 => NpcReactionKind::RainShelter,
        _ => NpcReactionKind::None,
    }
}

// ---------------------------------------------------------------------------
// Dynamic Routine Replanning & Runtime State
// ---------------------------------------------------------------------------

/// Active need- or event-driven routine detour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetourKind {
    RainShelter,
    StormHome,
    AvoidPlayer,
    InspectIncident,
    HungerStop,
}

#[derive(Clone, Copy, Debug)]
pub struct ActiveDetour {
    pub kind: DetourKind,
    pub target_place: Option<PlaceId>,
    pub started_at_s: f64,
    pub min_duration_s: f64,
    pub max_duration_s: f64,
    pub resume_place: PlaceId,
}

/// Replanning directive emitted by `BehaviorEngine::step` for `LifeSim` to apply cleanly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReplanAction {
    None,
    /// Dynamically walk to `place_id` (shelter, home, cafe) starting smoothly from current position.
    DetourToPlace {
        kind: DetourKind,
        place_id: PlaceId,
    },
    /// Dynamically detour along walkable sidewalk/curb strictly away from `threat_pos`.
    AvoidWaypoint {
        threat_pos: P2,
    },
    /// Cleanly resume the citizen's normal scheduled destination.
    ResumeSchedule,
}

/// Transient street commotion / incident (bump, argument, car theft, loud honk).
#[derive(Clone, Copy, Debug)]
pub struct StreetCommotion {
    pub pos: [f64; 3],
    pub severity: f32,
    pub source_actor: u32,
    pub created_at_s: f64,
    pub expires_at_s: f64,
}

/// Per-citizen per-step behavioral steering & presentation directive consumed by `LifeSim`.
#[derive(Clone, Copy, Debug)]
pub struct BehaviorDirective {
    pub reaction: NpcReactionKind,
    pub hold_position: bool,
    pub desired_yaw: f64,
    pub speed_scale: f64,
    /// Signed lateral shift in metres along NPC right vector (`+right`, `-left`).
    pub lateral_shift_m: f64,
    /// Active threat world XZ position for pass-around clearance and curb-side steering.
    pub threat_pos: Option<P2>,
    /// When `Some(threat)`, motion must move strictly away from `threat` along walkable corridors.
    pub retreat_from: Option<P2>,
    /// Optional social state override (splits `ConfrontOrFlee` into `ConfrontThief` vs `PanicFlee`).
    pub social_state_override: Option<SocialState>,
    pub held_prop_override: Option<HeldPropKind>,
    pub expression_delta: ExpressionIntent,
    pub replan: ReplanAction,
}

impl Default for BehaviorDirective {
    fn default() -> Self {
        Self {
            reaction: NpcReactionKind::None,
            hold_position: false,
            desired_yaw: f64::NAN,
            speed_scale: 1.0,
            lateral_shift_m: 0.0,
            threat_pos: None,
            retreat_from: None,
            social_state_override: None,
            held_prop_override: None,
            expression_delta: ExpressionIntent::default(),
            replan: ReplanAction::None,
        }
    }
}

/// Aggregate diagnostics reported by `LifeSim::behavior_stats()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BehaviorStats {
    /// Counts of reaction selections indexed by `NpcReactionKind as usize`.
    pub reactions_by_kind: [u64; 10],
    /// Total episodic memories recorded across all citizens.
    pub memories_recorded: u64,
    /// Total memories propagated via witness gossip / friendly chat.
    pub gossip_propagations: u64,
    /// Total pre-contact anticipation alerts fired (`alert_weight > 0.5` before `0.44 m`).
    pub pre_contact_alerts: u64,
    /// Total dynamic detours initiated (rain shelter, storm home, player avoid, hunger).
    pub detours_started: u64,
    /// Total rain shelter detours initiated.
    pub rain_shelter_detours: u64,
    /// Total detours cleanly resumed back to normal schedule.
    pub replan_resumptions: u64,
    /// Total player waves / friendly greetings processed.
    pub player_waves: u64,
}

/// Input snapshot of one materialized citizen passed to `BehaviorEngine::step`.
#[derive(Clone, Copy, Debug)]
pub struct CitizenBehaviorInput {
    pub citizen_id: u32,
    pub pos: P2,
    pub y: f64,
    pub yaw: f64,
    pub speed: f64,
    pub cruise_speed: f64,
    pub personality: Personality,
    pub emotion: EmotionState,
    pub social_state: SocialState,
    pub social_partner: u32,
    /// True when visibly on foot (outdoors or inside walkable Tier-1 venue); false inside opaque portal or car.
    pub visible_on_foot: bool,
    pub outdoors: bool,
    pub on_foot_walking: bool,
    pub can_replan: bool,
    pub in_venue_or_indoor: bool,
    pub current_place_kind: PlaceKind,
    pub scheduled_place_id: PlaceId,
    pub home_place: PlaceId,
    pub favorite_cafe: PlaceId,
    pub is_work_or_shift: bool,
    pub held_prop: HeldPropKind,
}

/// Record of one witness/friendly gossip transfer emitted during `BehaviorEngine::step`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GossipTransfer {
    pub speaker_id: u32,
    pub listener_id: u32,
    pub memory: MemoryEntry,
    pub source_kind: MemoryKind,
}

/// Persistent per-citizen behavior state inside `BehaviorEngine`.
#[derive(Clone, Debug)]
struct CitizenMind {
    memories: MemoryRing,
    drives: CitizenDrives,
    carries_umbrella: bool,
    prev_rain_intensity: f32,
    rain_onset_timer_s: f64,
    last_pos: P2,
    stare_timer_s: f64,
    tail_timer_s: f64,
    last_closing_threat: f32,
    last_tail_intensity: f32,
    last_wave_time_s: f64,
    last_provocation_time_s: f64,
    last_provocation_sev: f32,
    reaction: NpcReactionKind,
    reaction_dwell_s: f64,
    reaction_epoch: u32,
    exertion: f32,
    posture_hunch: f32,
    tension: f32,
    startle: f32,
    glance_back: f32,
    sidestep_bias: f32,
    rain_wetness: f32,
    sweat_exertion: f32,
    alert_target_world: [f64; 3],
    alert_weight: f32,
    future_offsets_xz: [[f32; 2]; 3],
    active_detour: Option<ActiveDetour>,
    last_replan_s: f64,
    counted_pre_contact_for_approach: bool,
    /// Stored world-space cue target + finalized non-origin fields.
    directive: BehaviorDirective,
}

impl CitizenMind {
    fn new(seed: u32, cid: u32) -> Self {
        let umb_draw = Key::new()
            .int(seed as u64)
            .str("-umb-")
            .int(cid as u64)
            .draw();
        let energy_draw = Key::new()
            .int(seed as u64)
            .str("-nrg-")
            .int(cid as u64)
            .draw() as f32;
        let hunger_draw = Key::new()
            .int(seed as u64)
            .str("-hng-")
            .int(cid as u64)
            .draw() as f32;
        Self {
            memories: MemoryRing::default(),
            drives: CitizenDrives {
                energy: 0.65 + 0.30 * energy_draw,
                hunger: 0.15 + 0.35 * hunger_draw,
                rain_discomfort: 0.0,
                stress: 0.08,
                curiosity: 0.35,
                schedule_pressure: 0.30,
            },
            // ~20% carry an umbrella; ~80% shelter/hunch when rain starts.
            carries_umbrella: umb_draw < 0.20,
            prev_rain_intensity: 0.0,
            rain_onset_timer_s: 0.0,
            last_pos: [f64::NAN; 2],
            stare_timer_s: 0.0,
            tail_timer_s: 0.0,
            last_closing_threat: 0.0,
            last_tail_intensity: 0.0,
            last_wave_time_s: f64::NEG_INFINITY,
            last_provocation_time_s: f64::NEG_INFINITY,
            last_provocation_sev: 0.0,
            reaction: NpcReactionKind::None,
            reaction_dwell_s: 0.0,
            reaction_epoch: 0,
            exertion: 0.0,
            posture_hunch: 0.0,
            tension: 0.0,
            startle: 0.0,
            glance_back: 0.0,
            sidestep_bias: 0.0,
            rain_wetness: 0.0,
            sweat_exertion: 0.0,
            alert_target_world: [f64::NAN; 3],
            alert_weight: 0.0,
            future_offsets_xz: [[f32::NAN; 2]; 3],
            active_detour: None,
            last_replan_s: f64::NEG_INFINITY,
            counted_pre_contact_for_approach: false,
            directive: BehaviorDirective::default(),
        }
    }

    fn to_cue(&self, origin: [f64; 2]) -> NpcBehaviorCue {
        let san = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        let raw_w = san(self.alert_weight, 0.0, 1.0);
        let rel_ok = if raw_w > 0.02
            && self.alert_target_world.iter().all(|v| v.is_finite())
            && origin.iter().all(|v| v.is_finite())
        {
            let rx = (self.alert_target_world[0] - origin[0]) as f32;
            let ry = self.alert_target_world[1] as f32;
            let rz = (self.alert_target_world[2] - origin[1]) as f32;
            let non_degenerate = if self.last_pos[0].is_finite() && self.last_pos[1].is_finite() {
                let hdist = geom::hypot(
                    self.alert_target_world[0] - self.last_pos[0],
                    self.alert_target_world[2] - self.last_pos[1],
                );
                hdist >= 0.08 || self.alert_target_world[1] >= 2.2
            } else {
                true
            };
            if non_degenerate && rx.is_finite() && ry.is_finite() && rz.is_finite() {
                Some([rx, ry, rz])
            } else {
                None
            }
        } else {
            None
        };
        let (alert_target, alert_weight) = match rel_ok {
            Some(t) => (t, raw_w),
            None => ([f32::NAN; 3], 0.0),
        };
        let all_offsets_finite = self
            .future_offsets_xz
            .iter()
            .all(|o| o[0].is_finite() && o[1].is_finite());
        let future_offsets_xz = if all_offsets_finite {
            self.future_offsets_xz
        } else {
            [[f32::NAN; 2]; 3]
        };
        NpcBehaviorCue {
            reaction: self.reaction,
            exertion: san(self.exertion, 0.0, 1.0),
            posture_hunch: san(self.posture_hunch, 0.0, 1.0),
            tension: san(self.tension, 0.0, 1.0),
            startle: san(self.startle, 0.0, 1.0),
            glance_back: san(self.glance_back, 0.0, 1.0),
            sidestep_bias: san(self.sidestep_bias, -1.0, 1.0),
            alert_target,
            alert_weight,
            future_offsets_xz,
            is_speaking: false,
            speaking_emphasis: 0.0,
            listening_nod: 0.0,
            conversation_partner_pos: [f64::NAN; 3],
            rain_wetness: san(self.rain_wetness, 0.0, 1.0),
            sweat_exertion: san(self.sweat_exertion, 0.0, 1.0),
            ..NpcBehaviorCue::default()
        }
    }
}

/// Complete per-`LifeSim` opt-in predictive NPC behavior engine.
#[derive(Clone, Debug)]
pub struct BehaviorEngine {
    seed: u32,
    minds: HashMap<u32, CitizenMind>,
    player_kin: Option<PlayerKinematics>,
    commotions: Vec<StreetCommotion>,
    gossip_cooldowns: HashMap<(u32, u32), f64>,
    last_gossip_transfers: Vec<GossipTransfer>,
    pub stats: BehaviorStats,
}

impl BehaviorEngine {
    pub(crate) fn on_detour(&self, cid: u32) -> bool {
        self.minds.get(&cid).is_some_and(|m| m.active_detour.is_some())
    }

    pub(crate) fn schedule_resumed(&mut self, cid: u32, time: f64) {
        if let Some(mind) = self.minds.get_mut(&cid)
            && mind.active_detour.take().is_some()
        {
            mind.last_replan_s = time;
            self.stats.replan_resumptions += 1;
        }
    }

    pub fn new(seed: u32) -> Self {
        Self {
            seed,
            minds: HashMap::new(),
            player_kin: None,
            commotions: Vec::new(),
            gossip_cooldowns: HashMap::new(),
            last_gossip_transfers: Vec::new(),
            stats: BehaviorStats::default(),
        }
    }

    /// Gossip transfers executed on the most recent `BehaviorEngine::step`.
    pub fn last_gossip_transfers(&self) -> &[GossipTransfer] {
        &self.last_gossip_transfers
    }

    /// Strongest active episodic memory concerning `PLAYER_ACTOR_ID` for `cid` at `now`.
    pub fn strongest_player_memory(&self, cid: u32, now: f64) -> Option<MemoryEntry> {
        let mind = self.minds.get(&cid)?;
        let mut best: Option<(f32, MemoryEntry)> = None;
        for &m in mind.memories.iter() {
            if m.actor_id != PLAYER_ACTOR_ID {
                continue;
            }
            let w = m.effective_weight(now);
            if w < 0.05 {
                continue;
            }
            if best.is_none_or(|(bw, _)| w > bw) {
                best = Some((w, m));
            }
        }
        best.map(|(_, m)| m)
    }

    /// Latest kinematic `(closing_threat, tail_intensity)` tracked for `cid`.
    pub fn closing_threat_and_tail(&self, cid: u32) -> (f32, f32) {
        self.minds
            .get(&cid)
            .map_or((0.0, 0.0), |m| (m.last_closing_threat, m.last_tail_intensity))
    }

    fn mind_mut(&mut self, cid: u32) -> &mut CitizenMind {
        let seed = self.seed;
        self.minds.entry(cid).or_insert_with(|| CitizenMind::new(seed, cid))
    }

    /// Explicitly update player kinematics `(pos, vel, look_yaw)`.
    pub fn set_player_kinematics(&mut self, pos: [f64; 3], vel: [f64; 3], look_yaw: f64) {
        let last_time = self.player_kin.map_or(f64::NEG_INFINITY, |k| k.last_time);
        self.player_kin = Some(PlayerKinematics {
            pos,
            vel,
            look_yaw,
            explicit: true,
            last_time,
        });
    }

    /// Synchronize player kinematics with `LifeSim::player_pos`, deriving velocity smoothly
    /// from consecutive positions when `set_player_kinematics` was not explicitly called.
    pub fn sync_player_pos(&mut self, player_pos: Option<[f64; 3]>, time: f64, dt: f64) {
        let Some(pos) = player_pos else {
            self.player_kin = None;
            return;
        };
        if let Some(prev) = self.player_kin {
            let same_explicit = prev.explicit
                && (prev.pos[0] - pos[0]).abs() < 1e-6
                && (prev.pos[1] - pos[1]).abs() < 1e-6
                && (prev.pos[2] - pos[2]).abs() < 1e-6;
            if same_explicit {
                self.player_kin = Some(PlayerKinematics {
                    pos,
                    vel: prev.vel,
                    look_yaw: prev.look_yaw,
                    explicit: true,
                    last_time: time,
                });
                return;
            }
            let elapsed = if prev.last_time.is_finite() && time > prev.last_time {
                (time - prev.last_time).max(1e-4)
            } else {
                dt.max(1e-4)
            };
            let dx = pos[0] - prev.pos[0];
            let dy = pos[1] - prev.pos[1];
            let dz = pos[2] - prev.pos[2];
            let jump = geom::hypot(dx, dz);
            let vel = if jump <= 8.0 {
                let vx = (dx / elapsed).clamp(-15.0, 15.0);
                let vy = (dy / elapsed).clamp(-10.0, 10.0);
                let vz = (dz / elapsed).clamp(-15.0, 15.0);
                [vx, vy, vz]
            } else {
                [0.0, 0.0, 0.0]
            };
            let look_yaw = if geom::hypot(vel[0], vel[2]) > 0.15 {
                vel[0].atan2(vel[2])
            } else {
                prev.look_yaw
            };
            self.player_kin = Some(PlayerKinematics {
                pos,
                vel,
                look_yaw,
                explicit: false,
                last_time: time,
            });
        } else {
            self.player_kin = Some(PlayerKinematics {
                pos,
                vel: [0.0, 0.0, 0.0],
                look_yaw: f64::NAN,
                explicit: false,
                last_time: time,
            });
        }
    }

    /// Current player XZ velocity, m/s (for predictive pedestrian avoidance).
    pub fn player_vel_xz(&self) -> P2 {
        self.player_kin.map_or([0.0, 0.0], |k| [k.vel[0], k.vel[2]])
    }

    /// Number of active episodic memories stored for `cid`.
    pub fn memory_count(&self, cid: u32) -> usize {
        self.minds.get(&cid).map_or(0, |m| m.memories.len())
    }

    /// Snapshot of all active memories for `cid`.
    pub fn memories_of(&self, cid: u32) -> Vec<MemoryEntry> {
        self.minds
            .get(&cid)
            .map(|m| m.memories.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Current drives for `cid`.
    pub fn drives_of(&self, cid: u32) -> Option<CitizenDrives> {
        self.minds.get(&cid).map(|m| m.drives)
    }

    /// Whether `cid` carries an umbrella when rain starts.
    pub fn carries_umbrella(&mut self, cid: u32) -> bool {
        self.mind_mut(cid).carries_umbrella
    }

    /// Explicitly override whether `cid` carries an umbrella (useful in controlled tests).
    pub fn set_carries_umbrella(&mut self, cid: u32, carries: bool) {
        self.mind_mut(cid).carries_umbrella = carries;
    }

    /// Latest `NpcBehaviorCue` for `cid` relative to `origin`.
    pub fn cue_for(&self, cid: u32, origin: [f64; 2]) -> NpcBehaviorCue {
        self.minds
            .get(&cid)
            .map_or_else(NpcBehaviorCue::default, |m| m.to_cue(origin))
    }

    /// Latest `BehaviorDirective` for `cid`.
    pub fn directive_for(&self, cid: u32) -> BehaviorDirective {
        self.minds
            .get(&cid)
            .map_or_else(BehaviorDirective::default, |m| m.directive)
    }

    /// True if `cid` is currently executing a `DetourKind::RainShelter` detour.
    pub fn is_rain_sheltering(&self, cid: u32) -> bool {
        self.minds
            .get(&cid)
            .is_some_and(|m| m.active_detour.is_some_and(|d| d.kind == DetourKind::RainShelter))
    }

    /// Update predicted short-horizon XZ trajectory offsets `(+0.20, +0.40, +0.60 s)` for `cid`.
    pub fn set_future_offsets(&mut self, cid: u32, offsets: [[f32; 2]; 3]) {
        self.mind_mut(cid).future_offsets_xz = offsets;
    }

    /// Record an episodic memory for `cid` and update persistent player relationship when applicable.
    pub fn record_memory(
        &mut self,
        cid: u32,
        entry: MemoryEntry,
        graph: &mut RelationshipGraph,
    ) {
        self.mind_mut(cid).memories.push(entry);
        self.stats.memories_recorded += 1;
        if entry.actor_id == PLAYER_ACTOR_ID {
            apply_memory_to_player_relationship(cid, entry, graph);
        }
    }

    /// Register a transient street commotion (bump, car theft, argument, honk).
    pub fn record_commotion(&mut self, pos: [f64; 3], severity: f32, source_actor: u32, time: f64) {
        let sev = severity.clamp(0.15, 1.0);
        let dur = 8.0 + f64::from(sev) * 14.0;
        self.commotions.push(StreetCommotion {
            pos,
            severity: sev,
            source_actor,
            created_at_s: time,
            expires_at_s: time + dur,
        });
        if self.commotions.len() > 128 {
            self.commotions.remove(0);
        }
    }

    /// Process a friendly player wave/greeting toward `cid`.
    pub fn record_player_wave(
        &mut self,
        cid: u32,
        personality: Personality,
        player_pos: [f64; 3],
        place_id: PlaceId,
        time: f64,
        social: &mut SocialEngine,
    ) {
        self.record_wave(cid, personality, player_pos, place_id, time, social, false);
    }

    /// Remember the person without asking the movement planner to turn
    /// around or stop at a crossing or a doorway.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_wave(
        &mut self,
        cid: u32,
        personality: Personality,
        player_pos: [f64; 3],
        place_id: PlaceId,
        time: f64,
        social: &mut SocialEngine,
        passing: bool,
    ) {
        self.stats.player_waves += 1;
        let existing_aff = social
            .graph
            .get(cid, PLAYER_ACTOR_ID)
            .map_or(0.0, |e| e.effective_affinity());

        // Hostile / traumatized citizens do not instantly forgive a wave.
        if existing_aff <= HOSTILE_AFFINITY_THRESHOLD {
            if passing { return; }
            let mind = self.mind_mut(cid);
            mind.alert_target_world = [player_pos[0], player_pos[1] + 1.62, player_pos[2]];
            mind.alert_weight = mind.alert_weight.max(0.75);
            mind.tension = (mind.tension + 0.20).min(1.0);
            return;
        }

        let warmth_gain = 0.50 + 0.16 * personality.sociability;
        let edge = match social.graph.get(cid, PLAYER_ACTOR_ID).copied() {
            Some(mut e) => {
                e.affinity = (e.affinity + warmth_gain).max(0.52).clamp(-1.0, 1.0);
                e.familiarity = (e.familiarity + 0.25).min(1.0);
                e.grievance = (e.grievance - 0.18).max(0.0);
                e.last_interaction_s = time;
                if e.affinity >= 0.48 {
                    e.kind = RelationKind::Friend;
                } else if e.affinity >= 0.18 {
                    e.kind = RelationKind::Acquaintance;
                }
                e
            }
            None => RelationshipEdge {
                affinity: warmth_gain.max(0.52).clamp(-1.0, 1.0),
                familiarity: 0.40,
                kind: RelationKind::Friend,
                grievance: 0.0,
                last_interaction_s: time,
            },
        };
        social.graph.set_edge(cid, PLAYER_ACTOR_ID, edge);

        let em = social.emotion_mut(cid);
        em.valence = (em.valence + 0.45).max(0.42).clamp(-1.0, 1.0);
        em.stress = (em.stress - 0.20).max(0.0);
        em.anger = (em.anger - 0.15).max(0.0);

        let mind = self.mind_mut(cid);
        if !passing {
            mind.last_wave_time_s = time;
            mind.alert_target_world = [player_pos[0], player_pos[1] + 1.62, player_pos[2]];
            mind.alert_weight = mind.alert_weight.max(0.85);
            mind.reaction_dwell_s = 0.0;
        }
        mind.memories.push(MemoryEntry {
            time,
            actor_id: PLAYER_ACTOR_ID,
            kind: MemoryKind::FriendlyGreeting,
            place_id,
            salience: 0.88,
            valence: 0.85,
            confidence: 1.0,
        });
        self.stats.memories_recorded += 1;
    }

    /// Record a physical player bump on `victim_cid` plus attenuated witness memories.
    pub fn record_player_bump(
        &mut self,
        victim_cid: u32,
        witness_ids: &[(u32, f64, PlaceId)],
        player_pos: [f64; 3],
        intensity: f32,
        place_id: PlaceId,
        time: f64,
        graph: &mut RelationshipGraph,
    ) {
        let sev = intensity.clamp(0.4, 1.0);
        let _ = graph.record_grievance(victim_cid, PLAYER_ACTOR_ID, GrievanceKind::SidewalkBump);
        if let Some(mut e) = graph.get(victim_cid, PLAYER_ACTOR_ID).copied() {
            e.affinity = (e.affinity - 0.25 * sev).clamp(-1.0, 1.0);
            e.last_interaction_s = time;
            if e.effective_affinity() <= -0.60 {
                e.kind = RelationKind::Enemy;
            } else if e.effective_affinity() <= HOSTILE_AFFINITY_THRESHOLD {
                e.kind = RelationKind::Rival;
            }
            graph.set_edge(victim_cid, PLAYER_ACTOR_ID, e);
        }

        let mind = self.mind_mut(victim_cid);
        mind.startle = 1.0;
        mind.tension = (mind.tension + 0.65 * sev).min(1.0);
        mind.last_provocation_time_s = time;
        mind.last_provocation_sev = sev;
        mind.alert_target_world = [player_pos[0], player_pos[1] + 1.62, player_pos[2]];
        mind.alert_weight = 1.0;
        mind.reaction_dwell_s = 0.0;
        mind.memories.push(MemoryEntry {
            time,
            actor_id: PLAYER_ACTOR_ID,
            kind: MemoryKind::BumpedByPlayer,
            place_id,
            salience: (0.78 + 0.20 * sev).min(1.0),
            valence: -0.85,
            confidence: 1.0,
        });
        self.stats.memories_recorded += 1;

        self.record_commotion(player_pos, (0.55 + 0.35 * sev).min(1.0), PLAYER_ACTOR_ID, time);

        // Attenuated witness memories for nearby bystanders.
        for &(wid, dist, w_place) in witness_ids {
            if wid == victim_cid || dist > 16.0 {
                continue;
            }
            let atten = (1.0 - (dist / 18.0)).clamp(0.30, 0.85) as f32;
            let entry = MemoryEntry {
                time,
                actor_id: PLAYER_ACTOR_ID,
                kind: MemoryKind::WitnessedBump,
                place_id: w_place,
                salience: 0.62 * atten,
                valence: -0.55 * atten,
                confidence: 0.78,
            };
            self.record_memory(wid, entry, graph);
            let wm = self.mind_mut(wid);
            wm.startle = wm.startle.max(0.45 * atten);
            wm.alert_target_world = [player_pos[0], player_pos[1] + 1.55, player_pos[2]];
            wm.alert_weight = wm.alert_weight.max(0.75 * atten);
            wm.reaction_dwell_s = 0.0;
        }
    }

    /// Record a car theft victim memory, witness memories, and high-salience commotion.
    pub fn record_car_theft(
        &mut self,
        victim_cid: u32,
        owner_nearby: bool,
        witness_ids: &[(u32, f64, PlaceId)],
        player_pos: [f64; 3],
        place_id: PlaceId,
        time: f64,
        graph: &mut RelationshipGraph,
    ) {
        if owner_nearby {
            let entry = MemoryEntry {
                time,
                actor_id: PLAYER_ACTOR_ID,
                kind: MemoryKind::CarStolenByPlayer,
                place_id,
                salience: 1.0,
                valence: -1.0,
                confidence: 1.0,
            };
            self.record_memory(victim_cid, entry, graph);
            let mind = self.mind_mut(victim_cid);
            mind.startle = 1.0;
            mind.tension = 1.0;
            mind.last_provocation_time_s = time;
            mind.last_provocation_sev = 1.0;
            mind.alert_target_world = [player_pos[0], player_pos[1] + 1.55, player_pos[2]];
            mind.alert_weight = 1.0;
            mind.reaction_dwell_s = 0.0;
        }

        self.record_commotion(player_pos, 1.0, PLAYER_ACTOR_ID, time);

        for &(wid, dist, w_place) in witness_ids {
            if wid == victim_cid || dist > 24.0 {
                continue;
            }
            let atten = (1.0 - (dist / 26.0)).clamp(0.35, 0.90) as f32;
            let entry = MemoryEntry {
                time,
                actor_id: PLAYER_ACTOR_ID,
                kind: MemoryKind::WitnessedCrime,
                place_id: w_place,
                salience: 0.62 * atten,
                valence: -0.62 * atten,
                confidence: 0.80,
            };
            self.record_memory(wid, entry, graph);
            let wm = self.mind_mut(wid);
            wm.startle = wm.startle.max(0.65 * atten);
            wm.tension = (wm.tension + 0.35 * atten).min(1.0);
            wm.alert_target_world = [player_pos[0], player_pos[1] + 1.55, player_pos[2]];
            wm.alert_weight = wm.alert_weight.max(0.85 * atten);
            wm.reaction_dwell_s = 0.0;
        }
    }

    /// Record an aggressive player horn near pedestrians.
    pub fn record_player_honk(
        &mut self,
        affected: &[(u32, f64, PlaceId)],
        horn_pos: [f64; 3],
        time: f64,
        graph: &mut RelationshipGraph,
    ) {
        self.record_commotion(horn_pos, 0.65, PLAYER_ACTOR_ID, time);
        for &(cid, dist, place_id) in affected {
            let atten = (1.0 - (dist / 20.0)).clamp(0.25, 1.0) as f32;
            let entry = MemoryEntry {
                time,
                actor_id: PLAYER_ACTOR_ID,
                kind: MemoryKind::AggressiveHonk,
                place_id,
                salience: 0.58 * atten,
                valence: -0.50 * atten,
                confidence: 0.95,
            };
            self.record_memory(cid, entry, graph);
            let m = self.mind_mut(cid);
            m.startle = m.startle.max(0.65 * atten);
            m.tension = (m.tension + 0.35 * atten).min(1.0);
            m.last_provocation_time_s = time;
            m.last_provocation_sev = (0.45 * atten).max(m.last_provocation_sev);
            m.alert_target_world = [horn_pos[0], horn_pos[1] + 1.35, horn_pos[2]];
            m.alert_weight = m.alert_weight.max(0.80 * atten);
            m.reaction_dwell_s = 0.0;
        }
    }

    /// Advance memories, gossip propagation, drives, kinematic prediction, Boltzmann utility
    /// scoring, continuous cues, and need-driven detour replanning for all materialized citizens.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        inputs: &[CitizenBehaviorInput],
        places: &PlaceIndex,
        nearby_sites: &[Site],
        social: &mut SocialEngine,
        rain_intensity: f32,
        hour: f64,
        time: f64,
        dt: f64,
    ) {
        let dt_clamped = dt.clamp(0.0, 0.5);
        let dt_f32 = dt_clamped as f32;
        self.commotions.retain(|c| time < c.expires_at_s);
        self.last_gossip_transfers.clear();

        // Deterministic citizen ordering independent of map iteration.
        let mut sorted: Vec<CitizenBehaviorInput> = inputs.to_vec();
        sorted.sort_by_key(|c| c.citizen_id);

        // Ensure every active citizen has an initialized mind & prune expired memories periodically.
        for inp in &sorted {
            let m = self.mind_mut(inp.citizen_id);
            m.memories.prune(time);
            // Active heated confrontations register as observable street commotions, unless
            // they are already bystanders reacting to an active higher-severity incident nearby
            // (so a confronting bystander on the perimeter never creates a rival epicenter that
            // drives inner witnesses back toward the primary incident).
            if matches!(inp.social_state, SocialState::ArgueTalk | SocialState::ConfrontThief) {
                let covered_by_primary = self.commotions.iter().any(|cm| {
                    cm.severity >= 0.80
                        && geom::hypot(cm.pos[0] - inp.pos[0], cm.pos[2] - inp.pos[1]) < 22.0
                });
                let already = covered_by_primary
                    || self.commotions.iter().any(|cm| {
                        cm.source_actor == inp.citizen_id
                            && geom::hypot(cm.pos[0] - inp.pos[0], cm.pos[2] - inp.pos[1]) < 4.0
                    });
                if !already {
                    self.record_commotion(
                        [inp.pos[0], if inp.y.is_finite() { inp.y } else { 0.0 }, inp.pos[1]],
                        0.72,
                        inp.citizen_id,
                        time,
                    );
                }
            }
        }

        // 1. Witness gossip propagation among friendly chatting or close-passing citizens.
        self.propagate_gossip(&sorted, &mut social.graph, time);

        // Precompute site smart-object advertisements once per step.
        let site_ads: Vec<SmartAdvertisement> = nearby_sites.iter().filter_map(advertise_site).collect();

        // 2. Per-citizen kinematic prediction, drive update, utility scoring, cues & replanning.
        let player_kin = self.player_kin;
        let commotions_snap = self.commotions.clone();
        let seed = self.seed;

        for (idx, inp) in sorted.iter().enumerate() {
            let cid = inp.citizen_id;
            let ext = ExtendedPersonality::for_citizen(cid, seed, inp.personality);

            // Citizens inside opaque Tier-2 portals or seated inside vehicles only update
            // indoor drive recovery and check active detour resumption (no street perception).
            if !inp.visible_on_foot {
                {
                    let mind = self.minds.entry(cid).or_insert_with(|| CitizenMind::new(seed, cid));
                    update_drives(
                        &mut mind.drives,
                        inp,
                        ext,
                        rain_intensity,
                        true,
                        None,
                        0.0,
                        hour,
                        dt_f32,
                    );
                    mind.reaction = NpcReactionKind::None;
                    mind.alert_weight = 0.0;
                    mind.alert_target_world = [f64::NAN; 3];
                    mind.sidestep_bias = 0.0;
                    mind.last_closing_threat = 0.0;
                    mind.last_tail_intensity = 0.0;
                    mind.startle *= (-2.0 * dt_f32).exp();
                    mind.rain_wetness = (mind.rain_wetness - 0.022 * dt_f32).max(0.0);
                    if mind.rain_wetness < 0.001 {
                        mind.rain_wetness = 0.0;
                    }
                    mind.sweat_exertion = (mind.sweat_exertion - 0.040 * dt_f32).max(0.0);
                    if mind.sweat_exertion < 0.001 {
                        mind.sweat_exertion = 0.0;
                    }
                    mind.future_offsets_xz = [[f32::NAN; 2]; 3];
                    let mut dummy_d = 0u64;
                    let mut dummy_rd = 0u64;
                    let replan = evaluate_replanning(
                        mind,
                        inp,
                        ext,
                        places,
                        &site_ads,
                        None,
                        None,
                        ActorMemorySummary::default(),
                        0.0,
                        0.0,
                        0.0,
                        rain_intensity,
                        true,
                        hour,
                        time,
                        &mut dummy_d,
                        &mut dummy_rd,
                    );
                    mind.directive = BehaviorDirective {
                        replan,
                        ..BehaviorDirective::default()
                    };
                }
                continue;
            }

            // Crowd backup count & spatial role-dispersion peer reaction counts (within 12 m).
            let mut nearby_people = 0u32;
            let mut peer_same_counts = [0u8; 10];
            for (j, other) in sorted.iter().enumerate() {
                if j == idx || !other.outdoors {
                    continue;
                }
                let d_peer = geom::hypot(other.pos[0] - inp.pos[0], other.pos[1] - inp.pos[1]);
                if d_peer <= 10.0 {
                    nearby_people += 1;
                }
                if d_peer <= 14.0 {
                    if let Some(om) = self.minds.get(&other.citizen_id) {
                        let k = om.reaction as usize;
                        if k > 0 && k < 10 {
                            peer_same_counts[k] = peer_same_counts[k].saturating_add(1);
                        }
                    }
                }
            }
            let crowd_backup = (nearby_people as f32 / 5.0).clamp(0.0, 1.0);

            // Most salient active street commotion within 20 m (severity-weighted so a primary
            // major incident dominates minor peripheral shouting).
            let mut best_commotion: Option<(f64, StreetCommotion)> = None;
            let mut best_commotion_score = 0.0f32;
            for &cm in &commotions_snap {
                let d = geom::hypot(cm.pos[0] - inp.pos[0], cm.pos[2] - inp.pos[1]);
                if d <= 20.0 {
                    let score = cm.severity * (1.0 - (d / 24.0)).clamp(0.15, 1.0) as f32;
                    if score > best_commotion_score + 1e-4
                        || ((score - best_commotion_score).abs() <= 1e-4
                            && best_commotion.is_none_or(|(bd, _)| d < bd))
                    {
                        best_commotion_score = score;
                        best_commotion = Some((d, cm));
                    }
                }
            }
            let incident_salience = best_commotion.map_or(0.0, |(d, cm)| {
                let falloff = (1.0 - (d / 22.0)).clamp(0.15, 1.0) as f32;
                (cm.severity * falloff).clamp(0.0, 1.0)
            });

            // Persistent player relationship edge & episodic memory summary.
            let player_affinity = social
                .graph
                .get(cid, PLAYER_ACTOR_ID)
                .map_or(0.0, |e| e.effective_affinity());

            let (fs, fc) = inp.yaw.sin_cos();
            let npc_vel = [fs * inp.speed, fc * inp.speed];
            let kin = player_kin.map(|pk| predict_kinematic_intent(inp.pos, npc_vel, inp.yaw, pk));
            let player_visible = player_kin.is_some_and(|pk| {
                in_vision_cone(inp.pos, inp.yaw, [pk.pos[0], pk.pos[2]])
            });

            let mut recorded_tail_memory = false;
            let mut new_detour_count = 0u64;
            let mut new_rain_detour_count = 0u64;
            let mut new_pre_contact_alert = false;
            let mut picked_reaction_to_count: Option<NpcReactionKind> = None;
            let mut recalled_positive_valence: Option<f32> = None;
            let mut recalled_negative_emotion: Option<(f32, f32)> = None;

            {
                let mind = self.minds.entry(cid).or_insert_with(|| CitizenMind::new(seed, cid));
                mind.last_pos = inp.pos;
                let has_umbrella = (mind.carries_umbrella && inp.held_prop == HeldPropKind::Umbrella)
                    || (mind.carries_umbrella && rain_intensity > 0.15 && inp.outdoors);

                // Brief ~0.40 s rain-onset upward sky-glance beat when rain begins outdoors.
                if inp.outdoors && rain_intensity >= 0.18 && mind.prev_rain_intensity < 0.15 {
                    mind.rain_onset_timer_s = 0.40;
                } else {
                    mind.rain_onset_timer_s = (mind.rain_onset_timer_s - dt_clamped).max(0.0);
                }
                mind.prev_rain_intensity = rain_intensity;

                // Update stare and tailing timers.
                if let Some(k) = kin {
                    if k.player_staring {
                        mind.stare_timer_s = (mind.stare_timer_s + dt_clamped).min(20.0);
                    } else {
                        mind.stare_timer_s = (mind.stare_timer_s - 0.8 * dt_clamped).max(0.0);
                    }
                    if k.player_tailing {
                        mind.tail_timer_s = (mind.tail_timer_s + dt_clamped).min(30.0);
                    } else {
                        mind.tail_timer_s = (mind.tail_timer_s - 0.35 * dt_clamped).max(0.0);
                    }
                    if k.dist_m > 9.0 {
                        mind.counted_pre_contact_for_approach = false;
                    }
                } else {
                    mind.stare_timer_s = (mind.stare_timer_s - dt_clamped).max(0.0);
                    mind.tail_timer_s = (mind.tail_timer_s - 0.5 * dt_clamped).max(0.0);
                    mind.counted_pre_contact_for_approach = false;
                }

                // Sustained tailing records an episodic memory & shifts player relationship.
                if mind.tail_timer_s >= 5.0 {
                    let already_tailed = mind.memories.iter().any(|m| {
                        m.kind == MemoryKind::TailedByPlayer
                            && m.actor_id == PLAYER_ACTOR_ID
                            && time - m.time < 25.0
                    });
                    if !already_tailed {
                        recorded_tail_memory = true;
                        mind.memories.push(MemoryEntry {
                            time,
                            actor_id: PLAYER_ACTOR_ID,
                            kind: MemoryKind::TailedByPlayer,
                            place_id: inp.scheduled_place_id,
                            salience: 0.72,
                            valence: -0.62,
                            confidence: 1.0,
                        });
                    }
                }

                // Update continuous citizen drives.
                update_drives(
                    &mut mind.drives,
                    inp,
                    ext,
                    rain_intensity,
                    has_umbrella,
                    kin,
                    incident_salience,
                    hour,
                    dt_f32,
                );

                // Caught in heavy rain without an umbrella records a mild episodic memory.
                if inp.outdoors && !has_umbrella && rain_intensity >= 0.45 && mind.drives.rain_discomfort > 0.45 {
                    let recent_rain = mind.memories.iter().any(|m| {
                        m.kind == MemoryKind::RainCaught && time - m.time < 60.0
                    });
                    if !recent_rain {
                        mind.memories.push(MemoryEntry {
                            time,
                            actor_id: ID_NONE,
                            kind: MemoryKind::RainCaught,
                            place_id: inp.scheduled_place_id,
                            salience: 0.45 * rain_intensity,
                            valence: -0.35,
                            confidence: 1.0,
                        });
                    }
                }

                let pmem = mind.memories.actor_summary(PLAYER_ACTOR_ID, time);
                let wave_salience = if time - mind.last_wave_time_s <= 10.0 {
                    ((1.0 - (time - mind.last_wave_time_s) / 10.0) as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let direct_provocation = if time - mind.last_provocation_time_s <= 12.0 {
                    mind.last_provocation_sev
                        * ((1.0 - (time - mind.last_provocation_time_s) / 12.0) as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let stare_intensity = (mind.stare_timer_s / 4.0).clamp(0.0, 1.0) as f32;
                let tail_intensity = (mind.tail_timer_s / 6.0).clamp(0.0, 1.0) as f32;
                let player_dist = kin.map_or(f32::INFINITY, |k| k.dist_m as f32);
                let player_calm_walk = kin.is_some_and(|k| k.player_speed_mps <= 2.25);

                // Suppress false collision threat when a friendly recognized player walks calmly nearby.
                let friendly_recognized = (player_affinity >= 0.30 || pmem.warmth_salience >= 0.25)
                    && pmem.threat_salience < 0.15
                    && player_dist <= 11.5;
                let closing_threat = if friendly_recognized && player_calm_walk {
                    0.0
                } else {
                    kin.map_or(0.0, |k| k.closing_threat)
                };
                let ttca_urgency = if friendly_recognized && player_calm_walk {
                    0.0
                } else {
                    kin.map_or(0.0, |k| k.ttca_urgency)
                };

                // Episodic emotional recall when spotting a remembered player on a later encounter!
                let mut eff_emotion = inp.emotion;
                if friendly_recognized && (player_visible || player_dist <= 9.5) {
                    let target_val = (0.30 + 0.22 * player_affinity.max(pmem.warmth_salience)).clamp(0.28, 0.55);
                    if eff_emotion.valence < target_val {
                        eff_emotion.valence = target_val;
                    }
                    eff_emotion.stress = eff_emotion.stress.min(0.18);
                    eff_emotion.anger = eff_emotion.anger.min(0.05);
                    recalled_positive_valence = Some(target_val);
                } else if player_dist <= 10.5
                    && (pmem.threat_salience >= 0.30 || player_affinity <= HOSTILE_AFFINITY_THRESHOLD)
                {
                    let neg_v = -(0.30 + 0.30 * pmem.threat_salience.max((-player_affinity).max(0.0))).clamp(0.28, 0.72);
                    let min_ang = (0.24 + 0.25 * pmem.threat_salience).clamp(0.22, 0.55);
                    eff_emotion.valence = eff_emotion.valence.min(neg_v);
                    eff_emotion.anger = eff_emotion.anger.max(min_ang);
                    recalled_negative_emotion = Some((neg_v, min_ang));
                }

                // Unified primary threat position (player OR street commotion) so avoidance is ALWAYS threat-away!
                let player_is_threat = player_kin.is_some()
                    && (closing_threat >= 0.15
                        || tail_intensity >= 0.25
                        || direct_provocation >= 0.15
                        || pmem.threat_salience >= 0.18
                        || player_affinity <= -0.18);
                let active_threat_pos: Option<P2> = if let Some((_, cm)) = best_commotion {
                    if incident_salience >= closing_threat && incident_salience >= 0.20 {
                        Some([cm.pos[0], cm.pos[2]])
                    } else if player_is_threat {
                        player_kin.map(|pk| [pk.pos[0], pk.pos[2]])
                    } else {
                        Some([cm.pos[0], cm.pos[2]])
                    }
                } else if player_is_threat {
                    player_kin.map(|pk| [pk.pos[0], pk.pos[2]])
                } else {
                    None
                };

                // Signed lateral dodge side strictly away from `active_threat_pos`.
                let right_x = -fc;
                let right_z = fs;
                let threat_dodge_side: f32 = if let Some(tp) = active_threat_pos {
                    let away_x = inp.pos[0] - tp[0];
                    let away_z = inp.pos[1] - tp[1];
                    if closing_threat >= 0.20 {
                        kin.map_or_else(
                            || if away_x * right_x + away_z * right_z >= 0.0 { 1.0 } else { -1.0 },
                            |k| k.dodge_side,
                        )
                    } else if away_x * right_x + away_z * right_z >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                } else {
                    0.0
                };

                let rctx = ReactionContext {
                    personality: ext,
                    emotion: eff_emotion,
                    drives: mind.drives,
                    player_dist,
                    player_visible,
                    closing_threat,
                    ttca_urgency,
                    stare_intensity,
                    tail_intensity,
                    wave_salience,
                    player_affinity,
                    player_threat_memory: pmem.threat_salience,
                    player_warmth_memory: pmem.warmth_salience,
                    direct_provocation,
                    incident_salience,
                    crowd_backup,
                    peer_same_counts,
                    rain_intensity,
                    has_umbrella,
                    outdoors: inp.outdoors,
                };

                // Hysteresis dwell + urgent stimulus preemption so reactions never flicker.
                mind.reaction_dwell_s = (mind.reaction_dwell_s - dt_clamped).max(0.0);
                let urgent_override = (closing_threat >= 0.45 && mind.reaction != NpcReactionKind::WarySidestep)
                    || (incident_salience >= 0.25 && mind.reaction == NpcReactionKind::None)
                    || (friendly_recognized
                        && player_calm_walk
                        && matches!(mind.reaction, NpcReactionKind::WarySidestep | NpcReactionKind::None))
                    || (rain_intensity >= 0.25
                        && !has_umbrella
                        && inp.outdoors
                        && mind.drives.rain_discomfort >= 0.35
                        && mind.reaction == NpcReactionKind::None);

                if mind.reaction_dwell_s <= 0.0 || urgent_override {
                    let scores = score_reactions(&rctx);
                    mind.reaction_epoch = mind.reaction_epoch.wrapping_add(1);
                    let draw = Key::new()
                        .int(seed as u64)
                        .str("-breact-")
                        .int(cid as u64)
                        .sep()
                        .int(mind.reaction_epoch as u64)
                        .draw();
                    let next_r = sample_reaction(&scores, mind.drives.stress.max(eff_emotion.stress), draw);
                    if next_r != mind.reaction || next_r != NpcReactionKind::None {
                        if next_r != mind.reaction {
                            picked_reaction_to_count = Some(next_r);
                        }
                        mind.reaction = next_r;
                        mind.reaction_dwell_s = match next_r {
                            NpcReactionKind::None => 0.5,
                            NpcReactionKind::WarySidestep => if incident_salience >= 0.25 { 3.2 } else { 1.6 },
                            NpcReactionKind::BriefNod | NpcReactionKind::WarmGreet => 2.2,
                            NpcReactionKind::VerbalSnap => 3.2,
                            NpcReactionKind::PauseInspectOrFilm => 5.5,
                            NpcReactionKind::ConfrontOrFlee => 4.2,
                            NpcReactionKind::CrossStreetAvoid => 4.5,
                            NpcReactionKind::RainShelter => 6.0,
                            NpcReactionKind::IgnoreRushed => 3.0,
                        };
                    }
                }

                // Update continuous physiological, anticipation, and postural cues.
                mind.last_closing_threat = closing_threat;
                mind.last_tail_intensity = tail_intensity;

                let speed_ratio = (inp.speed / inp.cruise_speed.max(0.6)).clamp(0.0, 2.5) as f32;
                let exertion_target = ((speed_ratio - 0.55).max(0.0) * 0.48
                    + eff_emotion.arousal * 0.30
                    + eff_emotion.anger * 0.22
                    + ((0.45 - mind.drives.energy).max(0.0) / 0.45) * 0.25
                    + closing_threat * 0.20)
                    .clamp(0.0, 1.0);
                let ex_rate = if exertion_target > mind.exertion { 2.8 } else { 0.45 };
                mind.exertion += (exertion_target - mind.exertion) * (1.0 - (-ex_rate * dt_f32).exp());

                // Rain wetness [0, 1]: ramps when outdoors in rain without umbrella;
                // caps low under an umbrella; dries smoothly indoors, under awnings, or once rain clears.
                if inp.outdoors && rain_intensity > 0.10 {
                    if has_umbrella {
                        let umb_cap = (0.14 * rain_intensity).clamp(0.0, 0.20);
                        if mind.rain_wetness < umb_cap {
                            mind.rain_wetness = (mind.rain_wetness + 0.012 * rain_intensity * dt_f32).min(umb_cap);
                        } else {
                            mind.rain_wetness = (mind.rain_wetness - 0.008 * dt_f32).max(umb_cap);
                        }
                    } else {
                        let wet_cap = rain_intensity.clamp(0.0, 1.0);
                        let rate = 0.048 * rain_intensity;
                        if mind.rain_wetness < wet_cap {
                            mind.rain_wetness = (mind.rain_wetness + rate * dt_f32).min(wet_cap);
                        }
                    }
                } else {
                    let dry_rate = if inp.in_venue_or_indoor { 0.022 } else { 0.010 };
                    mind.rain_wetness = (mind.rain_wetness - dry_rate * dt_f32).max(0.0);
                    if mind.rain_wetness < 0.001 {
                        mind.rain_wetness = 0.0;
                    }
                }

                // Physiological exertion sweat sheen [0, 1]: builds during sprinting/fleeing,
                // high-adrenaline confrontations, or sustained heavy exertion; cools down smoothly at rest.
                let speed_push = ((speed_ratio - 1.08).max(0.0) * 0.68).clamp(0.0, 0.85);
                let adrenaline_push = (eff_emotion.anger * 0.36
                    + eff_emotion.arousal * 0.28
                    + closing_threat * 0.22)
                    .clamp(0.0, 0.70);
                let exertion_push = ((mind.exertion - 0.35).max(0.0) * 0.72).clamp(0.0, 0.60);
                let sweat_target = (speed_push + adrenaline_push * 0.65 + exertion_push * 0.50).clamp(0.0, 1.0);
                if sweat_target > mind.sweat_exertion {
                    mind.sweat_exertion =
                        (mind.sweat_exertion + (sweat_target - mind.sweat_exertion) * (1.0 - (-0.28 * dt_f32).exp()))
                            .clamp(0.0, 1.0);
                } else {
                    mind.sweat_exertion = (mind.sweat_exertion - 0.035 * dt_f32).max(sweat_target).max(0.0);
                    if mind.sweat_exertion < 0.001 {
                        mind.sweat_exertion = 0.0;
                    }
                }

                // Dry fresh citizens keep posture_hunch == 0.0; fatigue hunch only below 0.45 energy.
                let rain_hunch = if inp.outdoors && !has_umbrella {
                    (rain_intensity * 0.42 + mind.drives.rain_discomfort * 0.36).clamp(0.0, 0.78)
                } else {
                    0.0
                };
                let fatigue_hunch = ((0.45 - mind.drives.energy).max(0.0) / 0.45) * 0.28;
                let hunch_target = (rain_hunch
                    + fatigue_hunch
                    + if mind.reaction == NpcReactionKind::CrossStreetAvoid { 0.14 } else { 0.0 }
                    + if mind.reaction == NpcReactionKind::RainShelter { 0.12 } else { 0.0 })
                .clamp(0.0, 0.95);
                if hunch_target <= 1e-4 && mind.posture_hunch <= 0.01 {
                    mind.posture_hunch = 0.0;
                } else {
                    mind.posture_hunch += (hunch_target - mind.posture_hunch) * (1.0 - (-2.6 * dt_f32).exp());
                }

                let tension_target = (mind.drives.stress * 0.46
                    + eff_emotion.anger * 0.45
                    + closing_threat * 0.65
                    + tail_intensity * 0.58
                    + stare_intensity * 0.35
                    + pmem.threat_salience * 0.52
                    + incident_salience * 0.30)
                    .clamp(0.0, 1.0);
                mind.tension += (tension_target - mind.tension) * (1.0 - (-4.0 * dt_f32).exp());

                // Startle impulse decays crisply unless refreshed by sudden threat.
                let startle_impulse = if closing_threat >= 0.48 && ttca_urgency >= 0.42 {
                    (closing_threat * 0.90).min(0.95)
                } else {
                    0.0
                };
                if startle_impulse > mind.startle {
                    mind.startle = startle_impulse;
                } else {
                    mind.startle *= (-1.6 * dt_f32).exp();
                    if mind.startle < 0.01 {
                        mind.startle = 0.0;
                    }
                }

                // Periodic pre-cut over-the-shoulder glance-back windows when tailed (> 2.5 s):
                // ~0.85 s clear shoulder-check every 1.80 s with glance_back >= 0.85!
                let tail_glance_window = mind.tail_timer_s >= 2.5
                    && ((mind.tail_timer_s - 2.5) % 1.80) < 0.85;
                let (glance_base, glance_rate) = if tail_glance_window {
                    (0.94_f32, 16.0_f32)
                } else if mind.tail_timer_s >= 2.5 {
                    (0.16_f32, 6.0_f32)
                } else if tail_intensity > 0.20 {
                    ((0.30 + 0.50 * tail_intensity).clamp(0.0, 0.85), 4.5_f32)
                } else if matches!(
                    mind.reaction,
                    NpcReactionKind::CrossStreetAvoid | NpcReactionKind::ConfrontOrFlee
                ) || inp.social_state == SocialState::StormOff
                {
                    (0.45 + 0.35 * mind.tension, 3.5_f32)
                } else if mind.reaction == NpcReactionKind::WarySidestep && pmem.threat_salience > 0.25 {
                    (0.32, 3.5_f32)
                } else {
                    (0.0, 4.0_f32)
                };
                mind.glance_back += (glance_base - mind.glance_back) * (1.0 - (-glance_rate * dt_f32).exp());
                if tail_glance_window {
                    mind.glance_back = mind.glance_back.max(0.88);
                }

                // Signed lateral sidestep bias `[-1, +1]` (+right, -left) strictly away from active threat.
                let sidestep_target = match mind.reaction {
                    NpcReactionKind::WarySidestep => {
                        let mag = (0.55 + 0.45 * closing_threat.max(pmem.threat_salience).max(incident_salience))
                            .clamp(0.45, 1.0);
                        threat_dodge_side * mag
                    }
                    NpcReactionKind::CrossStreetAvoid => threat_dodge_side * 0.95,
                    _ if closing_threat > 0.28 => threat_dodge_side * closing_threat * 0.80,
                    _ => 0.0,
                };
                mind.sidestep_bias += (sidestep_target - mind.sidestep_bias) * (1.0 - (-6.5 * dt_f32).exp());

                // Pre-contact, tailing-glance, rain-onset sky-glance, and event anticipation target.
                let mut target_world = [f64::NAN; 3];
                let mut target_weight = 0.0_f32;
                let mut snap_alert = false;

                if let (Some(pk), Some(k)) = (player_kin, kin) {
                    let player_eye = [pk.pos[0], pk.pos[1] + 1.62, pk.pos[2]];
                    if closing_threat >= 0.18 {
                        target_world = player_eye;
                        target_weight = (0.58 + 0.42 * closing_threat.max(ttca_urgency)).clamp(0.0, 1.0);
                        snap_alert = true;
                        if target_weight > 0.5
                            && k.dist_m > CONTACT_BUMP_DIST_M
                            && !mind.counted_pre_contact_for_approach
                        {
                            mind.counted_pre_contact_for_approach = true;
                            new_pre_contact_alert = true;
                        }
                    } else if tail_glance_window {
                        target_world = player_eye;
                        target_weight = 0.92;
                        snap_alert = true;
                    } else if tail_intensity > 0.25 || stare_intensity > 0.35 || wave_salience > 0.15 {
                        target_world = player_eye;
                        target_weight = (0.45
                            + 0.45 * tail_intensity.max(stare_intensity).max(wave_salience))
                            .clamp(0.0, 0.95);
                    } else if k.dist_m <= 11.0
                        && (pmem.threat_salience > 0.18
                            || pmem.warmth_salience > 0.25
                            || player_affinity.abs() > 0.22)
                    {
                        target_world = player_eye;
                        let proximity = (1.0 - (k.dist_m / 12.0)).clamp(0.35, 1.0) as f32;
                        let sal = pmem
                            .threat_salience
                            .max(pmem.warmth_salience)
                            .max(player_affinity.abs());
                        target_weight = (0.48 + 0.48 * sal * proximity).clamp(0.0, 0.96);
                        if pmem.threat_salience >= 0.35 && k.dist_m <= 10.0 {
                            target_weight = target_weight.max(0.82);
                            snap_alert = true;
                        }
                    }
                }
                if let Some((_, cm)) = best_commotion {
                    let cm_w = (0.48 + 0.48 * incident_salience).clamp(0.0, 0.95);
                    if cm_w > target_weight {
                        target_world = [cm.pos[0], cm.pos[1] + 1.45, cm.pos[2]];
                        target_weight = cm_w;
                    }
                }
                // Brief rain-onset upward sky-glance beat (~0.40 s) when no urgent threat overrides.
                if target_weight < 0.35 && mind.rain_onset_timer_s > 0.0 && inp.outdoors {
                    let base_y = if inp.y.is_finite() { inp.y } else { 0.0 };
                    target_world = [inp.pos[0] + fs * 2.5, base_y + 4.8, inp.pos[1] + fc * 2.5];
                    target_weight = 0.78;
                    snap_alert = true;
                }
                // IgnoreRushed clears lingering low-priority gaze cleanly so it never produces degenerate look-at.
                if mind.reaction == NpcReactionKind::IgnoreRushed && closing_threat < 0.25 && !tail_glance_window {
                    mind.alert_weight = 0.0;
                    mind.alert_target_world = [f64::NAN; 3];
                } else if target_weight > 0.02 && target_world.iter().all(|v| v.is_finite()) {
                    mind.alert_target_world = target_world;
                    mind.alert_weight += (target_weight - mind.alert_weight) * (1.0 - (-9.0 * dt_f32).exp());
                    if snap_alert {
                        mind.alert_weight = mind.alert_weight.max(target_weight);
                    }
                } else {
                    mind.alert_weight *= (-4.0 * dt_f32).exp();
                    if mind.alert_weight <= 0.025 {
                        mind.alert_weight = 0.0;
                        mind.alert_target_world = [f64::NAN; 3];
                    }
                }

                // Dynamic need-driven routine replanning (deadlock-free, cooldown-gated, wall-safe).
                let replan = evaluate_replanning(
                    mind,
                    inp,
                    ext,
                    places,
                    &site_ads,
                    active_threat_pos,
                    kin,
                    pmem,
                    player_affinity,
                    incident_salience,
                    tail_intensity,
                    rain_intensity,
                    has_umbrella,
                    hour,
                    time,
                    &mut new_detour_count,
                    &mut new_rain_detour_count,
                );

                // Assemble per-step steering & presentation directive.
                let mut dir = BehaviorDirective {
                    reaction: mind.reaction,
                    threat_pos: active_threat_pos,
                    replan,
                    ..BehaviorDirective::default()
                };
                match mind.reaction {
                    NpcReactionKind::WarmGreet => {
                        dir.speed_scale = 0.84;
                        dir.expression_delta.smile = 0.78;
                        dir.expression_delta.speaking = 0.40;
                        if let Some(pk) = player_kin {
                            if kin.is_some_and(|k| k.dist_m < 3.6) && wave_salience > 0.35 {
                                dir.hold_position = true;
                                dir.desired_yaw = (pk.pos[0] - inp.pos[0]).atan2(pk.pos[2] - inp.pos[1]);
                            }
                        }
                    }
                    NpcReactionKind::BriefNod => {
                        dir.speed_scale = 0.94;
                        dir.expression_delta.smile = if friendly_recognized { 0.55 } else { 0.38 };
                    }
                    NpcReactionKind::IgnoreRushed => {
                        dir.speed_scale = 1.08 + 0.10 * f64::from(mind.drives.schedule_pressure);
                        // Even a rushed commuter skirts outside an active carjacking/commotion instead of
                        // walking straight through the middle of the threat.
                        if incident_salience >= 0.25 {
                            if let Some(tp) = active_threat_pos {
                                if geom::hypot(tp[0] - inp.pos[0], tp[1] - inp.pos[1]) < 6.5 {
                                    dir.retreat_from = Some(tp);
                                }
                            }
                        }
                    }
                    NpcReactionKind::WarySidestep => {
                        dir.speed_scale = 1.08 + 0.14 * f64::from(closing_threat);
                        dir.lateral_shift_m = f64::from(mind.sidestep_bias) * 1.25;
                        // During any active street commotion, keep wary bystanders from ever stepping inward into it.
                        if incident_salience >= 0.15 {
                            dir.retreat_from = active_threat_pos;
                        }
                        dir.expression_delta.surprise = 0.45 * closing_threat;
                        dir.expression_delta.anger = 0.35 * pmem.threat_salience;
                    }
                    NpcReactionKind::CrossStreetAvoid => {
                        // Calm negative-memory return uses a realistic visible wide-berth curve;
                        // active incidents / tailing retreat strictly away from threat!
                        let urgent_incident = incident_salience >= 0.15 || tail_intensity >= 0.45;
                        dir.speed_scale = if urgent_incident { 1.24 } else { 1.12 };
                        dir.lateral_shift_m = f64::from(mind.sidestep_bias) * 1.35;
                        if urgent_incident {
                            dir.retreat_from = active_threat_pos;
                        }
                        dir.expression_delta.sadness = 0.20;
                        dir.expression_delta.anger = (0.45 * pmem.threat_salience).max(0.25);
                        dir.expression_delta.sneer = 0.32 * pmem.threat_salience;
                    }
                    NpcReactionKind::VerbalSnap => {
                        dir.speed_scale = 0.85;
                        dir.expression_delta.anger = 0.85;
                        dir.expression_delta.sneer = 0.50;
                        dir.expression_delta.speaking = 0.85;
                        dir.expression_delta.flush = 0.55;
                        if let Some(tp) = active_threat_pos {
                            let td = geom::hypot(tp[0] - inp.pos[0], tp[1] - inp.pos[1]);
                            if td <= 12.0 && (direct_provocation > 0.20 || incident_salience > 0.25) {
                                // Hold ground facing threat rather than walking inward into an incident!
                                dir.hold_position = true;
                                dir.desired_yaw = (tp[0] - inp.pos[0]).atan2(tp[1] - inp.pos[1]);
                            }
                        }
                    }
                    NpcReactionKind::PauseInspectOrFilm => {
                        dir.social_state_override = Some(SocialState::BystanderLook);
                        if inp.held_prop != HeldPropKind::ShoppingCart {
                            dir.held_prop_override = Some(HeldPropKind::Phone);
                        }
                        if let Some((d, cm)) = best_commotion {
                            if (2.2..=18.0).contains(&d) {
                                dir.hold_position = true;
                                dir.desired_yaw = (cm.pos[0] - inp.pos[0]).atan2(cm.pos[2] - inp.pos[1]);
                                dir.expression_delta.surprise = 0.62;
                            }
                        }
                    }
                    NpcReactionKind::ConfrontOrFlee => {
                        if ext.courage >= 0.48 {
                            // Confront: assertive stance facing threat without charging blindly inside it.
                            dir.social_state_override = Some(SocialState::ConfrontThief);
                            dir.speed_scale = 1.05;
                            dir.expression_delta.anger = 0.92;
                            dir.expression_delta.speaking = 0.85;
                            dir.expression_delta.flush = 0.72;
                            if let Some(tp) = active_threat_pos {
                                let td = geom::hypot(tp[0] - inp.pos[0], tp[1] - inp.pos[1]);
                                dir.desired_yaw = (tp[0] - inp.pos[0]).atan2(tp[1] - inp.pos[1]);
                                if td <= 16.0 {
                                    dir.hold_position = true;
                                }
                            }
                        } else {
                            // Flee: urgent retreat strictly AWAY from threat!
                            dir.social_state_override = Some(SocialState::PanicFlee);
                            dir.speed_scale = 1.55;
                            dir.lateral_shift_m = f64::from(mind.sidestep_bias) * 1.15;
                            dir.retreat_from = active_threat_pos;
                            dir.expression_delta.surprise = 0.88;
                            dir.expression_delta.sadness = 0.30;
                        }
                    }
                    NpcReactionKind::RainShelter => {
                        dir.speed_scale = 1.26;
                        dir.expression_delta.sadness = 0.35;
                    }
                    NpcReactionKind::None => {}
                }
                mind.directive = dir;
            }

            if let Some(val) = recalled_positive_valence {
                let em = social.emotion_mut(cid);
                em.valence = em.valence.max(val);
                em.stress = em.stress.min(0.18);
                em.anger = em.anger.min(0.05);
            }
            if let Some((neg_v, min_ang)) = recalled_negative_emotion {
                let em = social.emotion_mut(cid);
                em.valence = em.valence.min(neg_v);
                em.anger = em.anger.max(min_ang);
            }
            if recorded_tail_memory {
                self.stats.memories_recorded += 1;
                let _ = social.graph.record_grievance(
                    cid,
                    PLAYER_ACTOR_ID,
                    GrievanceKind::PersonalSpaceInvasion,
                );
            }
            if new_pre_contact_alert {
                self.stats.pre_contact_alerts += 1;
            }
            if let Some(r) = picked_reaction_to_count {
                self.stats.reactions_by_kind[r as usize] += 1;
            }
            self.stats.detours_started += new_detour_count;
            self.stats.rain_shelter_detours += new_rain_detour_count;
        }
    }

    /// Propagate high-salience memories about `PLAYER_ACTOR_ID` between friendly citizens
    /// who are chatting or passing close by, with attenuated confidence and pair cooldowns.
    fn propagate_gossip(
        &mut self,
        sorted: &[CitizenBehaviorInput],
        graph: &mut RelationshipGraph,
        time: f64,
    ) {
        let mut transfers: Vec<(u32, u32, MemoryEntry, MemoryKind)> = Vec::new();
        let n = sorted.len();

        for i in 0..n {
            let a = sorted[i];
            if !a.visible_on_foot {
                continue;
            }
            for j in (i + 1)..n {
                let b = sorted[j];
                if !b.visible_on_foot {
                    continue;
                }
                let dist = geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
                if dist > 5.0 {
                    continue;
                }
                let chatting = (matches!(
                    a.social_state,
                    SocialState::ChatTalk | SocialState::ChatListen | SocialState::Greeting | SocialState::Laugh
                ) && a.social_partner == b.citizen_id)
                    || (matches!(
                        b.social_state,
                        SocialState::ChatTalk | SocialState::ChatListen | SocialState::Greeting | SocialState::Laugh
                    ) && b.social_partner == a.citizen_id);

                let friendly_edge = graph
                    .get(a.citizen_id, b.citizen_id)
                    .is_some_and(|e| e.effective_affinity() >= FRIENDLY_AFFINITY_THRESHOLD);

                if !chatting && !friendly_edge {
                    continue;
                }

                let pair = if a.citizen_id <= b.citizen_id {
                    (a.citizen_id, b.citizen_id)
                } else {
                    (b.citizen_id, a.citizen_id)
                };
                if self
                    .gossip_cooldowns
                    .get(&pair)
                    .is_some_and(|&t| time - t < GOSSIP_PAIR_COOLDOWN_S)
                {
                    continue;
                }

                let cand_a = self
                    .minds
                    .get(&a.citizen_id)
                    .and_then(|m| m.memories.strongest_gossip_candidate(PLAYER_ACTOR_ID, time));
                let cand_b = self
                    .minds
                    .get(&b.citizen_id)
                    .and_then(|m| m.memories.strongest_gossip_candidate(PLAYER_ACTOR_ID, time));

                let mut transferred = false;
                if let Some(ma) = cand_a {
                    let b_already = self.minds.get(&b.citizen_id).is_some_and(|m| {
                        m.memories.actor_summary(PLAYER_ACTOR_ID, time).threat_salience
                            >= ma.effective_weight(time) * 0.65
                            && ma.kind.is_negative()
                    });
                    if !b_already {
                        transfers.push((b.citizen_id, a.citizen_id, attenuate_for_gossip(ma, time), ma.kind));
                        transferred = true;
                    }
                }
                if let Some(mb) = cand_b {
                    let a_already = self.minds.get(&a.citizen_id).is_some_and(|m| {
                        m.memories.actor_summary(PLAYER_ACTOR_ID, time).threat_salience
                            >= mb.effective_weight(time) * 0.65
                            && mb.kind.is_negative()
                    });
                    if !a_already {
                        transfers.push((a.citizen_id, b.citizen_id, attenuate_for_gossip(mb, time), mb.kind));
                        transferred = true;
                    }
                }
                if transferred {
                    self.gossip_cooldowns.insert(pair, time);
                }
            }
        }

        for (listener, speaker, mem, source_kind) in transfers {
            self.record_memory(listener, mem, graph);
            let m = self.mind_mut(listener);
            if mem.kind == MemoryKind::GossipWarning {
                m.tension = (m.tension + 0.25 * mem.salience).min(1.0);
                m.reaction_dwell_s = 0.0;
            }
            self.last_gossip_transfers.push(GossipTransfer {
                speaker_id: speaker,
                listener_id: listener,
                memory: mem,
                source_kind,
            });
            self.stats.gossip_propagations += 1;
        }
    }
}

fn attenuate_for_gossip(src: MemoryEntry, now: f64) -> MemoryEntry {
    let w = src.decayed_salience(now);
    let kind = if src.kind.is_negative() || src.valence < 0.0 {
        MemoryKind::GossipWarning
    } else {
        MemoryKind::GossipPraise
    };
    MemoryEntry {
        time: now,
        actor_id: src.actor_id,
        kind,
        place_id: src.place_id,
        salience: (w * 0.72).clamp(0.18, 0.85),
        valence: (src.valence * 0.75).clamp(-1.0, 1.0),
        confidence: (src.confidence * 0.68).clamp(0.25, 0.75),
    }
}

fn apply_memory_to_player_relationship(
    cid: u32,
    entry: MemoryEntry,
    graph: &mut RelationshipGraph,
) {
    let impact = (entry.salience * entry.confidence).clamp(0.05, 1.0);
    let mut edge = graph.get(cid, PLAYER_ACTOR_ID).copied().unwrap_or(RelationshipEdge {
        affinity: 0.0,
        familiarity: 0.15,
        kind: RelationKind::Stranger,
        grievance: 0.0,
        last_interaction_s: entry.time,
    });
    edge.familiarity = (edge.familiarity + 0.16 * impact).min(1.0);
    edge.last_interaction_s = entry.time;
    if entry.valence < 0.0 || entry.kind.is_negative() {
        let severity = match entry.kind {
            MemoryKind::CarStolenByPlayer => 0.95,
            MemoryKind::BumpedByPlayer => 0.58,
            MemoryKind::WitnessedCrime => 0.48,
            MemoryKind::GossipWarning => 0.50,
            MemoryKind::TailedByPlayer => 0.38,
            MemoryKind::AggressiveHonk => 0.32,
            _ => 0.25,
        } * impact;
        edge.affinity = (edge.affinity - severity * 0.85).clamp(-1.0, 1.0);
        edge.grievance = (edge.grievance + severity * 0.80).clamp(0.0, 1.0);
        if edge.effective_affinity() <= -0.60 {
            edge.kind = RelationKind::Enemy;
        } else if edge.effective_affinity() <= HOSTILE_AFFINITY_THRESHOLD {
            edge.kind = RelationKind::Rival;
        }
    } else if entry.valence > 0.0 {
        let boost = 0.24 * entry.valence * impact;
        edge.affinity = (edge.affinity + boost).clamp(-1.0, 1.0);
        edge.grievance = (edge.grievance - boost * 0.3).max(0.0);
        if edge.affinity >= 0.48 {
            edge.kind = RelationKind::Friend;
        } else if edge.affinity >= 0.18 {
            edge.kind = RelationKind::Acquaintance;
        }
    }
    graph.set_edge(cid, PLAYER_ACTOR_ID, edge);
}

#[allow(clippy::too_many_arguments)]
fn update_drives(
    drives: &mut CitizenDrives,
    inp: &CitizenBehaviorInput,
    ext: ExtendedPersonality,
    rain_intensity: f32,
    has_umbrella: bool,
    kin: Option<KinematicPrediction>,
    incident_salience: f32,
    hour: f64,
    dt: f32,
) {
    // 1. Energy: drains gently while walking/exerting, recovers indoors at home or cafe.
    if inp.in_venue_or_indoor {
        let rec = match inp.current_place_kind {
            PlaceKind::Home => 0.0014,
            PlaceKind::Cafe | PlaceKind::Restaurant => 0.0007,
            _ => 0.0002,
        };
        drives.energy = (drives.energy + rec * dt).clamp(0.0, 1.0);
    } else {
        let pace = (inp.speed / inp.cruise_speed.max(0.6)).clamp(0.0, 2.5) as f32;
        drives.energy = (drives.energy - 0.00018 * (0.4 + pace) * dt).clamp(0.05, 1.0);
    }

    // 2. Hunger: climbs steadily outdoors/at work, satisfied at cafes/restaurants/home.
    let h = ((hour % 24.0) + 24.0) % 24.0;
    let meal_peak = if (11.5..=13.5).contains(&h) || (18.0..=20.5).contains(&h) {
        1.8
    } else {
        1.0
    };
    if inp.in_venue_or_indoor
        && matches!(
            inp.current_place_kind,
            PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Home | PlaceKind::Supermarket | PlaceKind::Convenience
        )
    {
        drives.hunger = (drives.hunger - 0.015 * dt).clamp(0.0, 1.0);
    } else {
        drives.hunger = (drives.hunger + 0.00014 * meal_peak * dt).clamp(0.0, 1.0);
    }

    // 3. Rain discomfort: spikes quickly when exposed outdoors without an umbrella.
    if inp.outdoors && rain_intensity > 0.15 {
        if has_umbrella {
            let cap = 0.22 * rain_intensity;
            drives.rain_discomfort = (drives.rain_discomfort + 0.018 * rain_intensity * dt).min(cap);
        } else {
            drives.rain_discomfort = (drives.rain_discomfort + 0.22 * rain_intensity * dt).clamp(0.0, 1.0);
        }
    } else {
        drives.rain_discomfort = (drives.rain_discomfort - 0.12 * dt).max(0.0);
    }

    // 4. Stress: blends social emotion, threat anticipation, rain exposure, and crowd incidents.
    let threat = kin.map_or(0.0, |k| k.closing_threat);
    let stress_target = (inp.emotion.stress * 0.72
        + inp.emotion.anger * 0.45
        + threat * 0.55
        + drives.rain_discomfort * 0.35
        + incident_salience * 0.28)
        .clamp(0.0, 1.0);
    let s_rate = if stress_target > drives.stress { 1.6 } else { 0.22 };
    drives.stress += (stress_target - drives.stress) * (1.0 - (-s_rate * dt).exp());

    // 5. Curiosity: baseline trait + spike from nearby commotion.
    let cur_target = (ext.curiosity * 0.65 + incident_salience * 0.55).clamp(0.0, 1.0);
    drives.curiosity += (cur_target - drives.curiosity) * (1.0 - (-1.4 * dt).exp());

    // 6. Schedule pressure: higher for commutes to work/school, scaled by punctuality.
    let base_press = if inp.is_work_or_shift {
        0.52 + 0.42 * ext.base.punctuality
    } else if matches!(inp.current_place_kind, PlaceKind::ParkPlaza | PlaceKind::Cafe | PlaceKind::Home) {
        0.10 + 0.22 * ext.base.punctuality
    } else {
        0.24 + 0.30 * ext.base.punctuality
    };
    drives.schedule_pressure += (base_press - drives.schedule_pressure) * (1.0 - (-0.8 * dt).exp());
}

#[allow(clippy::too_many_arguments)]
fn evaluate_replanning(
    mind: &mut CitizenMind,
    inp: &CitizenBehaviorInput,
    ext: ExtendedPersonality,
    places: &PlaceIndex,
    site_ads: &[SmartAdvertisement],
    active_threat_pos: Option<P2>,
    kin: Option<KinematicPrediction>,
    pmem: ActorMemorySummary,
    _player_affinity: f32,
    incident_salience: f32,
    tail_intensity: f32,
    rain_intensity: f32,
    has_umbrella: bool,
    hour: f64,
    time: f64,
    detours_started: &mut u64,
    rain_detours_started: &mut u64,
) -> ReplanAction {
    // 1. Check active detour expiry / clean resumption back to normal schedule.
    if let Some(detour) = mind.active_detour {
        let elapsed = time - detour.started_at_s;
        let should_resume = elapsed >= detour.max_duration_s
            || (elapsed >= detour.min_duration_s
                && match detour.kind {
                    DetourKind::RainShelter => rain_intensity < 0.15,
                    DetourKind::StormHome => inp.emotion.anger < 0.25 && inp.emotion.stress < 0.30,
                    DetourKind::AvoidPlayer => kin.is_none_or(|k| k.dist_m > 18.0),
                    DetourKind::InspectIncident => mind.reaction != NpcReactionKind::PauseInspectOrFilm,
                    DetourKind::HungerStop => mind.drives.hunger < 0.35,
                });
        // Keep the detour until LifeSim can actually replace the route. A
        // crossing, a story or a higher priority reaction may defer this.
        if should_resume && (inp.can_replan || inp.in_venue_or_indoor) {
            return ReplanAction::ResumeSchedule;
        }
        return ReplanAction::None;
    }

    // Only initiate new route detours when on foot & safe to replan, respecting cooldown.
    if !inp.can_replan || time - mind.last_replan_s < REPLAN_COOLDOWN_S {
        return ReplanAction::None;
    }

    // 2. Rain onset without umbrella -> dynamic shelter/cafe detour via smart-object advertisements.
    if inp.outdoors
        && !has_umbrella
        && rain_intensity >= 0.22
        && (mind.drives.rain_discomfort >= 0.30 || mind.reaction == NpcReactionKind::RainShelter)
    {
        if let Some(shelter_id) = pick_best_shelter_place(places, inp, &mind.drives, hour) {
            mind.active_detour = Some(ActiveDetour {
                kind: DetourKind::RainShelter,
                target_place: Some(shelter_id),
                started_at_s: time,
                min_duration_s: 15.0,
                max_duration_s: 180.0,
                resume_place: inp.scheduled_place_id,
            });
            mind.last_replan_s = time;
            *detours_started += 1;
            *rain_detours_started += 1;
            return ReplanAction::DetourToPlace {
                kind: DetourKind::RainShelter,
                place_id: shelter_id,
            };
        }
    }

    // 3. Shaken / furious after confrontation or trauma -> cancel leisure and storm home.
    if !inp.is_work_or_shift
        && inp.home_place != ID_NONE
        && inp.scheduled_place_id != inp.home_place
        && (inp.emotion.anger >= 0.68 || (pmem.direct_trauma && inp.emotion.stress >= 0.62))
    {
        mind.active_detour = Some(ActiveDetour {
            kind: DetourKind::StormHome,
            target_place: Some(inp.home_place),
            started_at_s: time,
            min_duration_s: 25.0,
            max_duration_s: 240.0,
            resume_place: inp.scheduled_place_id,
        });
        mind.last_replan_s = time;
        *detours_started += 1;
        return ReplanAction::DetourToPlace {
            kind: DetourKind::StormHome,
            place_id: inp.home_place,
        };
    }

    // 4. Urgent active incident or sustained tailing -> safe sidewalk/curb detour strictly AWAY from threat.
    //    (Calm negative-memory encounters use a visible wide-berth curb curve instead of bolting off-screen.)
    let urgent_avoid = (mind.reaction == NpcReactionKind::CrossStreetAvoid
        && (incident_salience >= 0.30 || tail_intensity >= 0.50))
        || (mind.reaction == NpcReactionKind::ConfrontOrFlee
            && ext.courage < 0.48
            && incident_salience >= 0.30);
    if urgent_avoid {
        if let Some(threat_pos) = active_threat_pos {
            let td = geom::hypot(inp.pos[0] - threat_pos[0], inp.pos[1] - threat_pos[1]);
            if td <= 16.0 {
                mind.active_detour = Some(ActiveDetour {
                    kind: DetourKind::AvoidPlayer,
                    target_place: None,
                    started_at_s: time,
                    min_duration_s: 10.0,
                    max_duration_s: 28.0,
                    resume_place: inp.scheduled_place_id,
                });
                mind.last_replan_s = time;
                *detours_started += 1;
                return ReplanAction::AvoidWaypoint { threat_pos };
            }
        }
    }

    // 5. High hunger during unhurried leisure -> stop by an open nearby café/restaurant.
    if mind.drives.hunger >= 0.84 && mind.drives.schedule_pressure < 0.38 {
        if let Some(food_place) = pick_best_need_place(places, site_ads, inp, &mind.drives, hour) {
            mind.active_detour = Some(ActiveDetour {
                kind: DetourKind::HungerStop,
                target_place: Some(food_place),
                started_at_s: time,
                min_duration_s: 20.0,
                max_duration_s: 150.0,
                resume_place: inp.scheduled_place_id,
            });
            mind.last_replan_s = time;
            *detours_started += 1;
            return ReplanAction::DetourToPlace {
                kind: DetourKind::HungerStop,
                place_id: food_place,
            };
        }
    }

    ReplanAction::None
}

fn pick_best_shelter_place(
    places: &PlaceIndex,
    inp: &CitizenBehaviorInput,
    drives: &CitizenDrives,
    hour: f64,
) -> Option<PlaceId> {
    let mut best: Option<(f32, PlaceId)> = None;
    for kind in [
        PlaceKind::Cafe,
        PlaceKind::Supermarket,
        PlaceKind::Convenience,
        PlaceKind::Restaurant,
        PlaceKind::Home,
    ] {
        for pid in places.places_of_kind_in_radius(kind, inp.pos[0], inp.pos[1], 260.0).into_iter().take(6) {
            let Some(p) = places.get(pid) else { continue };
            if !p.is_open(hour) {
                continue;
            }
            let dist = geom::hypot(p.door.pos[0] - inp.pos[0], p.door.pos[1] - inp.pos[1]);
            let ad = advertise_place(p);
            if !ad.is_indoor {
                continue;
            }
            let score = score_advertisement(&ad, drives, dist);
            if best.is_none_or(|(bs, _)| score > bs) {
                best = Some((score, pid));
            }
        }
    }
    best.map(|(_, pid)| pid).or_else(|| {
        if inp.favorite_cafe != ID_NONE && places.get(inp.favorite_cafe).is_some() {
            Some(inp.favorite_cafe)
        } else if inp.home_place != ID_NONE && places.get(inp.home_place).is_some() {
            Some(inp.home_place)
        } else {
            None
        }
    })
}

fn pick_best_need_place(
    places: &PlaceIndex,
    _site_ads: &[SmartAdvertisement],
    inp: &CitizenBehaviorInput,
    drives: &CitizenDrives,
    hour: f64,
) -> Option<PlaceId> {
    let mut best: Option<(f32, PlaceId)> = None;
    for kind in [PlaceKind::Cafe, PlaceKind::Restaurant, PlaceKind::Convenience] {
        for pid in places.places_of_kind_in_radius(kind, inp.pos[0], inp.pos[1], 140.0).into_iter().take(4) {
            if pid == inp.scheduled_place_id {
                continue;
            }
            let Some(p) = places.get(pid) else { continue };
            if !p.is_open(hour) {
                continue;
            }
            let dist = geom::hypot(p.door.pos[0] - inp.pos[0], p.door.pos[1] - inp.pos[1]);
            let ad = advertise_place(p);
            let score = score_advertisement(&ad, drives, dist);
            if score > 0.35 && best.is_none_or(|(bs, _)| score > bs) {
                best = Some((score, pid));
            }
        }
    }
    best.map(|(_, pid)| pid)
}

/// Predict short-horizon world XZ offsets at `+0.20, +0.40, +0.60 s` relative to `cur_pos`
/// given a forward direction, effective ground speed, optional goal clamp, and signed lateral sidestep.
pub fn project_future_offsets_linear(
    cur_pos: P2,
    fwd_yaw: f64,
    speed: f64,
    goal: Option<P2>,
    sidestep_bias: f32,
) -> [[f32; 2]; 3] {
    const HORIZONS: [f64; 3] = [0.20, 0.40, 0.60];
    let (fs, fc) = fwd_yaw.sin_cos();
    let right_x = -fc;
    let right_z = fs;
    let max_d = goal.map_or(f64::INFINITY, |g| geom::hypot(g[0] - cur_pos[0], g[1] - cur_pos[1]));
    let mut out = [[0.0_f32; 2]; 3];
    for (i, &t) in HORIZONS.iter().enumerate() {
        let adv = (speed.max(0.0) * t).min(max_d);
        let lat = f64::from(sidestep_bias) * (0.45 * (t / 0.60));
        out[i] = [(fs * adv + right_x * lat) as f32, (fc * adv + right_z * lat) as f32];
    }
    out
}

/// Helper: smooth yaw blend helper exported for `life.rs` callers.
#[inline]
pub fn blend_yaw(cur: f64, target: f64, max_step: f64) -> f64 {
    normalize_angle(cur + normalize_angle(target - cur).clamp(-max_step, max_step))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_ring_refresh_decay_and_reuse_preserve_the_residents_own_history() {
        let mut ring = MemoryRing::default();
        ring.prune(10.);
        assert!(ring.is_empty());
        let event = MemoryEntry {
            actor_id: 7,
            kind: MemoryKind::FriendlyChat,
            time: 10.,
            place_id: 1,
            salience: 0.8,
            valence: 0.6,
            confidence: 1.,
        };
        ring.push(event);
        ring.push(MemoryEntry { time: 12., place_id: 2, salience: 0.2, ..event });
        assert_eq!(ring.len(), 1);
        let snapshot = ring.clone();
        ring.prune(12. + 32. * event.kind.half_life_s());
        assert!(ring.is_empty());
        ring.push(MemoryEntry { actor_id: 17, time: 90000., ..event });
        assert_eq!(ring.iter().next().unwrap().actor_id, 17);
        assert_eq!(snapshot.iter().copied().collect::<Vec<_>>(), [MemoryEntry {
            time: 12., place_id: 2, ..event
        }]);
    }

    #[test]
    fn memory_ring_caps_at_12_and_preserves_high_salience_trauma() {
        let mut ring = MemoryRing::default();
        ring.push(MemoryEntry {
            time: 10.0,
            actor_id: PLAYER_ACTOR_ID,
            kind: MemoryKind::CarStolenByPlayer,
            place_id: 1,
            salience: 1.0,
            valence: -1.0,
            confidence: 1.0,
        });
        for i in 0..16u32 {
            ring.push(MemoryEntry {
                time: 20.0 + i as f64 * 12.0,
                actor_id: 100 + i,
                kind: MemoryKind::RainCaught,
                place_id: 2,
                salience: 0.30,
                valence: -0.2,
                confidence: 1.0,
            });
        }
        assert_eq!(ring.len(), MEMORY_SLOTS);
        let sum = ring.actor_summary(PLAYER_ACTOR_ID, 240.0);
        assert!(sum.direct_trauma, "high-salience trauma must survive low-salience ring pressure");
        assert!(sum.threat_salience > 0.80);
    }

    #[test]
    fn kinematic_predictor_detects_pre_contact_sprint_well_before_bump() {
        let player = PlayerKinematics {
            pos: [0.0, 0.0, 0.0],
            vel: [0.0, 0.0, 4.8],
            look_yaw: 0.0,
            explicit: true,
            last_time: 1.0,
        };
        let pred = predict_kinematic_intent([0.15, 4.2], [0.0, -1.2], std::f64::consts::PI, player);
        assert!(pred.dist_m > CONTACT_BUMP_DIST_M * 8.0);
        assert!(pred.ttca_s > 0.0 && pred.ttca_s < 1.2);
        assert!(pred.closing_speed_mps > 5.5);
        assert!(pred.closing_threat > 0.65);
        assert!(pred.ttca_urgency > 0.45);
    }

    #[test]
    fn boltzmann_temperature_sharpens_under_stress_and_probabilities_sum_to_one() {
        assert!(boltzmann_temperature(0.95) < boltzmann_temperature(0.05));
        let ctx = ReactionContext {
            personality: ExtendedPersonality::for_citizen(7, 42, Personality::for_citizen(7, 42)),
            player_dist: 4.0,
            player_visible: true,
            incident_salience: 0.80,
            crowd_backup: 0.60,
            outdoors: true,
            ..Default::default()
        };
        let scores = score_reactions(&ctx);
        let p_calm = scores.probabilities(boltzmann_temperature(0.0));
        let p_stress = scores.probabilities(boltzmann_temperature(1.0));
        let sum_calm: f32 = p_calm.iter().sum();
        let sum_stress: f32 = p_stress.iter().sum();
        assert!((sum_calm - 1.0).abs() < 1e-4);
        assert!((sum_stress - 1.0).abs() < 1e-4);
        let max_calm = p_calm.iter().copied().fold(0.0_f32, f32::max);
        let max_stress = p_stress.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_stress >= max_calm, "higher stress must sharpen Boltzmann distribution");
    }

    #[test]
    fn smart_object_advertisements_derive_from_place_and_site() {
        let mut site = Site::new("plaza-bench");
        let n0 = site.point([10.0, 0.0, 20.0]);
        site.action(n0, crate::activities::Pose::Sit, 0.0, 30.0, [0.0, 24.0]);
        site.start(n0);
        let ad = advertise_site(&site).expect("site advertisement");
        assert!(ad.delta.energy > 0.3 && ad.delta.stress_relief > 0.3);

        let (indoor, cafe_delta) = need_delta_for_place_kind(PlaceKind::Cafe);
        assert!(indoor && cafe_delta.rain_shelter > 0.8 && cafe_delta.hunger > 0.7);
    }
}
