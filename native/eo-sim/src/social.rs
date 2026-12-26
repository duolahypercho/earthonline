//! Social awareness, sparse deterministic Relationship Graph, per-NPC
//! emotional state, friendly conversations, and hostile confrontations
//! ("hate each other -> aware -> pissed off").
//!
//! Pure deterministic simulation: every relationship seed, encounter roll, and
//! turn-taking timer uses keyed hashes (`rng::Key`), never nondeterministic
//! map iteration order.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::geom::{self, P2};
use crate::output::{
    AUDIO_EVENT_ARGUE_SHOUT, AUDIO_EVENT_CHAT_MURMUR, AUDIO_EVENT_GREET, AUDIO_EVENT_LAUGH,
    AUDIO_EVENT_NONE, AUDIO_EVENT_SCOFF, ExpressionIntent, ID_NONE, SocialState,
};
use crate::rng::Key;

/// Forward recognition cone half-angle: 55 deg each side = 110 deg total FOV.
pub const VISION_HALF_FOV_RAD: f64 = 55.0 * std::f64::consts::PI / 180.0;
/// Maximum visual recognition distance, metres.
pub const VISION_RANGE_M: f64 = 15.0;
/// Maximum auditory awareness distance (horns, arguments, door slams), metres.
pub const HEARING_RANGE_M: f64 = 18.0;
/// Radius within which nearby strangers glance toward and steer around an argument.
pub const BYSTANDER_RANGE_M: f64 = 8.5;

/// Threshold above which two citizens recognize each other warmly.
pub const FRIENDLY_AFFINITY_THRESHOLD: f32 = 0.35;
/// Threshold below which two citizens actively dislike / hate each other.
pub const HOSTILE_AFFINITY_THRESHOLD: f32 = -0.35;
/// Minimum cooldown between repeated encounters for the same pair, seconds.
pub const PAIR_COOLDOWN_S: f64 = 90.0;

#[inline]
pub fn canonical_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Stable social relationship classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelationKind {
    Stranger,
    Acquaintance,
    Neighbor,
    Coworker,
    Friend,
    Family,
    Rival,
    Enemy,
}

/// Sparse directed-symmetric edge between two citizens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelationshipEdge {
    /// Long-term affinity in `[-1.0, +1.0]`.
    pub affinity: f32,
    /// Familiarity in `[0.0, 1.0]`.
    pub familiarity: f32,
    pub kind: RelationKind,
    /// Acute grievance intensity `[0.0, 1.0]` from recent slights (decays slowly).
    pub grievance: f32,
    /// Last sim time this pair began an encounter (`f64::NEG_INFINITY` if never).
    pub last_interaction_s: f64,
}

impl RelationshipEdge {
    /// Effective affinity combining long-term attitude and acute grievance.
    #[inline]
    pub fn effective_affinity(&self) -> f32 {
        (self.affinity - self.grievance * 0.85).clamp(-1.0, 1.0)
    }
}

/// Dynamic provocation creating or deepening a grievance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrievanceKind {
    SidewalkBump,
    QueueCut,
    TrafficCutoff,
    AggressiveHonk,
    PersonalSpaceInvasion,
}

impl GrievanceKind {
    pub const fn severity(self) -> f32 {
        match self {
            GrievanceKind::SidewalkBump => 0.35,
            GrievanceKind::PersonalSpaceInvasion => 0.40,
            GrievanceKind::AggressiveHonk => 0.50,
            GrievanceKind::TrafficCutoff => 0.65,
            GrievanceKind::QueueCut => 0.72,
        }
    }
}

/// Personality traits modulating encounter escalation, patience, and emotional decay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Personality {
    /// Tendency to initiate friendly chats `[0, 1]`.
    pub sociability: f32,
    /// Tolerance before snapping in queues or traffic `[0, 1]`.
    pub patience: f32,
    /// Tendency to escalate hostile encounters into loud arguments `[0, 1]`.
    pub volatility: f32,
    /// Schedule punctuality `[0, 1]`.
    pub punctuality: f32,
}

impl Personality {
    pub fn for_citizen(citizen_id: u32, seed: u32) -> Self {
        let draw = |salt: &str| Key::new().int(seed as u64).str("-pers-").int(citizen_id as u64).sep().str(salt).draw() as f32;
        Self {
            sociability: draw("soc"),
            patience: draw("pat"),
            volatility: draw("vol"),
            punctuality: draw("punc"),
        }
    }
}

/// Continuous emotional state for one NPC.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmotionState {
    /// Positive (+1) to negative (-1) mood.
    pub valence: f32,
    /// Calm (0) to intensely activated (1).
    pub arousal: f32,
    /// Calm (0) to furious (1). Lingers for minutes after a confrontation.
    pub anger: f32,
    /// Relaxed (0) to stressed/rushed (1).
    pub stress: f32,
}

impl EmotionState {
    /// Exponentially relax toward neutral mood over time.
    /// Anger lingers noticeably (~3-4 minutes half-life) so angry aftermath reads clearly.
    pub fn decay(&mut self, dt: f64, patience: f32) {
        let dt = dt.max(0.0) as f32;
        let calm_rate = 0.0045 * (0.7 + 0.6 * patience);
        self.anger = (self.anger - calm_rate * dt).max(0.0);
        self.arousal = (self.arousal - 0.015 * dt).max(self.anger * 0.45);
        self.stress = (self.stress - 0.008 * dt).max(self.anger * 0.35);
        if self.valence > 0.0 {
            self.valence = (self.valence - 0.006 * dt).max(0.0);
        } else {
            let floor = -self.anger * 0.75;
            self.valence = (self.valence + 0.005 * dt).min(0.0).min(floor.min(0.0));
        }
    }

    /// Map emotional state + active social state to facial blendshape & flush intent.
    pub fn expression_intent(&self, social: SocialState) -> ExpressionIntent {
        let mut expr = ExpressionIntent::default();
        match social {
            SocialState::Greeting => {
                expr.smile = (0.65 + 0.25 * self.valence.max(0.0)).clamp(0.0, 1.0);
                expr.speaking = 0.45;
            }
            SocialState::ChatTalk => {
                expr.smile = (0.45 + 0.35 * self.valence.max(0.0)).clamp(0.0, 1.0);
                expr.speaking = 0.65;
            }
            SocialState::ChatListen => {
                expr.smile = (0.35 + 0.35 * self.valence.max(0.0)).clamp(0.0, 1.0);
            }
            SocialState::Laugh => {
                expr.smile = 0.95;
                expr.speaking = 0.55;
                expr.flush = 0.25;
            }
            SocialState::Glare => {
                expr.anger = self.anger.max(0.75).clamp(0.0, 1.0);
                expr.sneer = 0.55;
                expr.flush = (0.45 + 0.35 * self.anger).clamp(0.0, 1.0);
                expr.stare_lock = true;
            }
            SocialState::ColdAvoid => {
                expr.anger = self.anger.max(0.55).clamp(0.0, 1.0);
                expr.sneer = 0.45;
                expr.flush = (0.30 + 0.30 * self.anger).clamp(0.0, 1.0);
            }
            SocialState::ArgueTalk => {
                expr.anger = self.anger.max(0.90).clamp(0.0, 1.0);
                expr.sneer = 0.60;
                expr.speaking = 0.95;
                expr.flush = (0.70 + 0.30 * self.anger).clamp(0.0, 1.0);
                expr.stare_lock = true;
            }
            SocialState::ArgueListen => {
                expr.anger = self.anger.max(0.82).clamp(0.0, 1.0);
                expr.sneer = 0.68;
                expr.speaking = 0.12;
                expr.flush = (0.60 + 0.30 * self.anger).clamp(0.0, 1.0);
                expr.stare_lock = true;
            }
            SocialState::StormOff => {
                expr.anger = self.anger.max(0.70).clamp(0.0, 1.0);
                expr.sneer = 0.35;
                expr.flush = (0.45 + 0.35 * self.anger).clamp(0.0, 1.0);
            }
            SocialState::BystanderLook => {
                expr.surprise = 0.45;
                expr.sadness = 0.15;
            }
            SocialState::PanicFlee => {
                expr.surprise = 0.92;
                expr.sadness = 0.35;
                expr.speaking = 0.55;
                expr.flush = 0.45;
                expr.stare_lock = true;
            }
            SocialState::ConfrontThief => {
                expr.anger = 0.98;
                expr.sneer = 0.65;
                expr.surprise = 0.35;
                expr.speaking = 0.95;
                expr.flush = 0.90;
                expr.stare_lock = true;
            }
            SocialState::None => {
                if self.anger > 0.25 {
                    expr.anger = self.anger;
                    expr.sneer = self.anger * 0.35;
                    expr.flush = self.anger * 0.5;
                } else if self.valence > 0.25 {
                    expr.smile = self.valence * 0.55;
                } else if self.valence < -0.25 {
                    expr.sadness = (-self.valence) * 0.5;
                }
            }
        }
        expr
    }
}

#[test]
fn grievances_survive_distance_then_decay_once_per_pair() {
    let mut life = SocialEngine::new(5);
    let distant = 0x0100_0010;
    let peaceful = RelationshipEdge {
        affinity: 0.3, familiarity: 0.6, kind: RelationKind::Stranger,
        grievance: 0., last_interaction_s: 5.,
    };
    for other in 2..4002 {
        life.graph.set_edge(distant, other, peaceful);
    }
    life.graph.set_edge(2, distant, RelationshipEdge { grievance: 0.75, ..peaceful });
    life.graph.record_grievance(3, distant, GrievanceKind::QueueCut);
    let original = life.graph.get(3, distant).unwrap().grievance;
    life.graph.decay_grievances(10.);
    assert!((life.graph.get(distant, 2).unwrap().grievance - 0.725).abs() < 1e-6);
    assert!((life.graph.get(distant, 3).unwrap().grievance - (original - 0.025)).abs() < 1e-6);
    life.graph.set_edge(distant, 3, peaceful);
    life.graph.record_grievance(4, distant, GrievanceKind::SidewalkBump);
    life.forget(4);
    life.graph.decay_grievances(1000.);
    assert_eq!(life.graph.get(2, distant), Some(&peaceful));
    assert_eq!(life.graph.get(3, distant), Some(&peaceful));
    assert_eq!(life.graph.get(5, distant), Some(&peaceful));
    assert!(life.graph.get(distant, 4).is_none());
    assert_eq!(life.graph.len(), 3999);
}

#[test]
fn retired_visitor_removes_only_incident_relationships_and_grievances() {
    let mut life = SocialEngine::new(5);
    let (a, b, resident, friend) = (0x0800_0010, 0x0800_0011, 0x0100_0010, 23);
    let acquaintance = RelationshipEdge {
        affinity: 0.7, familiarity: 0.6, kind: RelationKind::Friend,
        grievance: 0., last_interaction_s: 5.,
    };
    life.graph.set_edge(resident, friend, acquaintance);
    life.graph.set_edge(b, a, acquaintance);
    life.graph.record_grievance(a, resident, GrievanceKind::SidewalkBump);
    life.graph.record_grievance(friend, b, GrievanceKind::QueueCut);
    life.graph.record_grievance(a, b, GrievanceKind::QueueCut);
    life.graph.set_edge(a, b, acquaintance);
    let remaining = *life.graph.get(b, friend).unwrap();
    life.forget(a);
    assert!(life.graph.get(a, b).is_none() && life.graph.get(resident, a).is_none());
    assert_eq!(life.graph.get(friend, b), Some(&remaining));
    assert_eq!(life.graph.get(friend, resident), Some(&acquaintance));
    assert_eq!(life.graph.len(), 2);
    assert_eq!(life.graph.aggrieved.len(), 1);
    assert_eq!(life.graph.visitor_neighbors[&b], BTreeSet::from([friend]));
    // The surviving visitor may meet the same resident again later.
    life.graph.set_edge(b, resident, acquaintance);
    life.forget(resident);
    assert_eq!(life.graph.visitor_neighbors[&b], BTreeSet::from([friend]));
    life.forget(b);
    assert!(life.graph.is_empty() && life.graph.aggrieved.is_empty());
    assert!(life.graph.visitor_neighbors.is_empty());
}

/// Sparse deterministic relationship graph between citizens.
#[derive(Clone, Debug, Default)]
pub struct RelationshipGraph {
    edges: HashMap<(u32, u32), RelationshipEdge>,
    // Only acute feelings decay every tick. Most edges, especially for
    // offscreen residents, retain their long-term affinity unchanged.
    aggrieved: BTreeSet<(u32, u32)>,
    // Only reusable activity proxies need incident-edge lookup. Ordinary
    // residents keep their relationships across district changes.
    visitor_neighbors: HashMap<u32, BTreeSet<u32>>,
}

impl RelationshipGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    pub fn get(&self, a: u32, b: u32) -> Option<&RelationshipEdge> {
        if a == b {
            return None;
        }
        self.edges.get(&canonical_pair(a, b))
    }

    pub fn set_edge(&mut self, a: u32, b: u32, edge: RelationshipEdge) {
        if a == b {
            return;
        }
        let key = canonical_pair(a, b);
        if edge.grievance > 0.0 {
            self.aggrieved.insert(key);
        } else {
            self.aggrieved.remove(&key);
        }
        if self.edges.insert(key, edge).is_none() {
            self.index_visitors(key);
        }
    }

    fn index_visitors(&mut self, (a, b): (u32, u32)) {
        for (id, other) in [(a, b), (b, a)] {
            if crate::activities::is_visitor_id(id) {
                self.visitor_neighbors.entry(id).or_default().insert(other);
            }
        }
    }

    fn forget(&mut self, id: u32) {
        if !crate::activities::is_visitor_id(id) {
            self.edges.retain(|&(a, b), _| a != id && b != id);
            self.aggrieved.retain(|&(a, b)| a != id && b != id);
            self.visitor_neighbors.retain(|_, neighbors| {
                neighbors.remove(&id);
                !neighbors.is_empty()
            });
            return;
        }
        let Some(neighbors) = self.visitor_neighbors.remove(&id) else { return };
        for other in neighbors {
            let pair = canonical_pair(id, other);
            self.edges.remove(&pair);
            self.aggrieved.remove(&pair);
            if let Some(reverse) = self.visitor_neighbors.get_mut(&other) {
                reverse.remove(&id);
                if reverse.is_empty() {
                    self.visitor_neighbors.remove(&other);
                }
            }
        }
    }

    /// Deterministically seed friends, coworkers, neighbors, and rivals/enemies for a citizen roster.
    /// `roster`: `(citizen_id, home_place_id, work_place_id)`.
    pub fn seed_roster(&mut self, roster: &[(u32, u32, u32)], seed: u32) {
        let mut by_home: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut by_work: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &(cid, home, work) in roster {
            by_home.entry(home).or_default().push(cid);
            by_work.entry(work).or_default().push(cid);
        }

        // Neighbors sharing an apartment building.
        for members in by_home.values() {
            let cap = members.len().min(8);
            for i in 0..cap {
                for j in (i + 1)..cap {
                    let (a, b) = (members[i], members[j]);
                    let r = Key::new().int(seed as u64).str("-nb-").int(a as u64).sep().int(b as u64).draw() as f32;
                    let (kind, affinity) = if r < 0.22 {
                        (RelationKind::Rival, -0.48 - (r / 0.22) * 0.42)
                    } else if r < 0.65 {
                        (RelationKind::Neighbor, 0.20 + r * 0.45)
                    } else {
                        (RelationKind::Friend, 0.55 + (r - 0.65) * 1.1)
                    };
                    self.set_edge(
                        a,
                        b,
                        RelationshipEdge {
                            affinity: affinity.clamp(-1.0, 1.0),
                            familiarity: 0.65,
                            kind,
                            grievance: 0.0,
                            last_interaction_s: f64::NEG_INFINITY,
                        },
                    );
                }
            }
        }

        // Coworkers sharing a workplace.
        for members in by_work.values() {
            let cap = members.len().min(10);
            for i in 0..cap {
                for j in (i + 1)..cap {
                    let (a, b) = (members[i], members[j]);
                    if self.get(a, b).is_some() {
                        continue;
                    }
                    let r = Key::new().int(seed as u64).str("-cw-").int(a as u64).sep().int(b as u64).draw() as f32;
                    let (kind, affinity) = if r < 0.18 {
                        (RelationKind::Enemy, -0.58 - (r / 0.18) * 0.37)
                    } else if r < 0.72 {
                        (RelationKind::Coworker, 0.38 + r * 0.35)
                    } else {
                        (RelationKind::Friend, 0.65 + (r - 0.72) * 1.1)
                    };
                    self.set_edge(
                        a,
                        b,
                        RelationshipEdge {
                            affinity: affinity.clamp(-1.0, 1.0),
                            familiarity: 0.75,
                            kind,
                            grievance: 0.0,
                            last_interaction_s: f64::NEG_INFINITY,
                        },
                    );
                }
            }
        }

        // Cross-city friends & bitter enemies so street walks encounter lively social moments.
        let n = roster.len();
        if n >= 2 {
            for (idx, &(cid, _, _)) in roster.iter().enumerate() {
                for slot in 0..4u32 {
                    let h = Key::new().int(seed as u64).str("-soc-").int(cid as u64).sep().int(slot as u64).draw();
                    let other_idx = ((h * n as f64) as usize).min(n - 1);
                    let other = roster[other_idx].0;
                    if other == cid || self.get(cid, other).is_some() {
                        continue;
                    }
                    let roll = Key::new().int(seed as u64).str("-aff-").int(idx as u64).sep().int(slot as u64).draw() as f32;
                    let (kind, affinity) = if roll < 0.30 {
                        (RelationKind::Enemy, -0.50 - (roll / 0.30) * 0.45)
                    } else {
                        (RelationKind::Friend, 0.45 + ((roll - 0.30) / 0.70) * 0.50)
                    };
                    self.set_edge(
                        cid,
                        other,
                        RelationshipEdge {
                            affinity: affinity.clamp(-1.0, 1.0),
                            familiarity: 0.70,
                            kind,
                            grievance: 0.0,
                            last_interaction_s: f64::NEG_INFINITY,
                        },
                    );
                }
            }
        }
    }

    /// Deterministically seed sparse relationships among ambient street walkers so a realistic
    /// fraction recognize each other without turning every sidewalk into a full clique of chats.
    pub fn seed_ambient_sparse(&mut self, keys: &[u32], seed: u32) {
        self.seed_ambient_sparse_against(keys, keys, seed);
    }

    /// Seed sparse relationships from `new_keys` into the currently active walker `pool`
    /// so walkers streamed or respawned individually still recognize neighbors already on the street.
    /// The per-walker link chance scales inversely with the surveyed street area enclosed by the
    /// fixed-radius crowd bubble (`(1.25 / groundscale)^2`) so 1:1 true scale keeps the same
    /// sidewalk encounter rate as the 1.25x plan without changing 1.25x behaviour.
    pub fn seed_ambient_sparse_against(&mut self, new_keys: &[u32], pool: &[u32], seed: u32) {
        let n = pool.len();
        if new_keys.is_empty() || n < 2 {
            return;
        }
        let area_scale = (1.25 / eo_data::groundscale::scale().max(0.5)).powi(2);
        let chance_cap = (0.28 * area_scale).min(0.60);
        for (idx, &cid) in new_keys.iter().enumerate() {
            let chance = Key::new().int(seed as u64).str("-amb-ch-").int(cid as u64).draw();
            if chance >= chance_cap {
                continue;
            }
            let h = Key::new().int(seed as u64).str("-amb-to-").int(cid as u64).draw();
            let other = pool[((h * n as f64) as usize).min(n - 1)];
            if other == cid || self.get(cid, other).is_some() {
                continue;
            }
            let roll = Key::new().int(seed as u64).str("-amb-aff-").int(idx as u64).sep().int(cid as u64).draw() as f32;
            let (kind, affinity) = if roll < 0.25 {
                (RelationKind::Enemy, -0.50 - (roll / 0.25) * 0.42)
            } else {
                (RelationKind::Friend, 0.45 + ((roll - 0.25) / 0.75) * 0.45)
            };
            self.set_edge(
                cid,
                other,
                RelationshipEdge {
                    affinity: affinity.clamp(-1.0, 1.0),
                    familiarity: 0.65,
                    kind,
                    grievance: 0.0,
                    last_interaction_s: f64::NEG_INFINITY,
                },
            );
        }
    }

    /// Record a dynamic grievance between `victim` and `offender`.
    pub fn record_grievance(&mut self, victim: u32, offender: u32, kind: GrievanceKind) -> f32 {
        if victim == offender {
            return 0.0;
        }
        let sev = kind.severity();
        let key = canonical_pair(victim, offender);
        if !self.edges.contains_key(&key) {
            self.index_visitors(key);
        }
        self.aggrieved.insert(key);
        let edge = self.edges.entry(key).or_insert(RelationshipEdge {
            affinity: 0.0,
            familiarity: 0.25,
            kind: RelationKind::Stranger,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        });
        edge.grievance = (edge.grievance + sev).min(1.0);
        edge.affinity = (edge.affinity - sev * 0.55).clamp(-1.0, 1.0);
        edge.familiarity = (edge.familiarity + 0.2).min(1.0);
        if edge.effective_affinity() < HOSTILE_AFFINITY_THRESHOLD {
            edge.kind = if edge.effective_affinity() < -0.65 { RelationKind::Enemy } else { RelationKind::Rival };
        }
        edge.effective_affinity()
    }

    /// Decay acute grievances slowly over time.
    pub fn decay_grievances(&mut self, dt: f64) {
        let drop = (dt.max(0.0) as f32) * 0.0025;
        self.aggrieved.retain(|pair| {
            let Some(edge) = self.edges.get_mut(pair) else { return false };
            edge.grievance = (edge.grievance - drop).max(0.0);
            edge.grievance > 0.0
        });
    }
}

// ---------------------------------------------------------------------------
// Perception & Social Encounter Engine
// ---------------------------------------------------------------------------

/// Whether `observer` at `(pos, yaw)` can visually recognize `target` inside the 110 deg, 15 m cone.
#[inline]
pub fn in_vision_cone(observer_pos: P2, observer_yaw: f64, target_pos: P2) -> bool {
    let dx = target_pos[0] - observer_pos[0];
    let dz = target_pos[1] - observer_pos[1];
    let d2 = dx * dx + dz * dz;
    if d2 > VISION_RANGE_M * VISION_RANGE_M {
        return false;
    }
    if d2 < 1e-6 {
        return true;
    }
    let d = d2.sqrt();
    let (fx, fz) = observer_yaw.sin_cos();
    (dx * fx + dz * fz) / d >= VISION_HALF_FOV_RAD.cos()
}

/// Whether `observer` can hear a sound source (horns, argument shouts, door slams) within 18 m.
#[inline]
pub fn in_hearing_radius(observer_pos: P2, source_pos: P2, loudness: f64) -> bool {
    within_hearing_range(observer_pos, source_pos, 0., loudness).is_some()
}

#[inline]
fn within_hearing_range(observer_pos: P2, source_pos: P2, dy: f64, loudness: f64) -> Option<f64> {
    let r = HEARING_RANGE_M * loudness.clamp(0.25, 1.5);
    let dx = source_pos[0] - observer_pos[0];
    let dz = source_pos[1] - observer_pos[1];
    let d2 = dx * dx + dz * dz + dy * dy;
    (d2 <= r * r).then_some(d2)
}

/// Snapshot of a materialized NPC passed into the social engine each tick.
#[derive(Clone, Copy, Debug)]
pub struct SocialActorInput {
    pub citizen_id: u32,
    pub pos: P2,
    pub y: f64,
    pub yaw: f64,
    pub busy_in_vehicle: bool,
    pub personality: Personality,
}

/// Transient loud noise event in the world (car horn, shout, door slam).
#[derive(Clone, Copy, Debug)]
pub struct SoundImpulse {
    pub pos: P2,
    pub y: f64,
    pub loudness: f64,
    pub source_citizen: u32,
}

/// Per-NPC output produced by `SocialEngine::step`.
#[derive(Clone, Copy, Debug)]
pub struct SocialDirective {
    pub citizen_id: u32,
    pub state: SocialState,
    pub partner_id: u32,
    pub emotion: EmotionState,
    pub expression: ExpressionIntent,
    /// Absolute world-space look-at target `[x, y, z]` (`[f64::NAN; 3]` if none).
    pub look_at_world: [f64; 3],
    pub look_at_weight: f32,
    /// True if the NPC should stop walking to converse/argue/glare.
    pub hold_position: bool,
    /// Desired body facing yaw (`f64::NAN` = keep travel yaw).
    pub desired_yaw: f64,
    /// Desired lateral avoidance shift in metres (for cold avoidance or bystanders steering around an argument).
    pub avoidance_shift_m: f64,
    /// Walk speed multiplier (`> 1.0` during `StormOff`).
    pub speed_scale: f64,
    /// Emitted spatial audio flags (`AUDIO_EVENT_*`).
    pub audio_events: u32,
}

impl Default for SocialDirective {
    fn default() -> Self {
        Self {
            citizen_id: ID_NONE,
            state: SocialState::None,
            partner_id: ID_NONE,
            emotion: EmotionState::default(),
            expression: ExpressionIntent::default(),
            look_at_world: [f64::NAN; 3],
            look_at_weight: 0.0,
            hold_position: false,
            desired_yaw: f64::NAN,
            avoidance_shift_m: 0.0,
            speed_scale: 1.0,
            audio_events: AUDIO_EVENT_NONE,
        }
    }
}

/// Read-only public classification of an active pairwise social encounter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SocialEncounterKind {
    FriendlyChat,
    FriendlyWaveOnly,
    HostileColdAvoid,
    HostileConfrontation,
}

/// Read-only snapshot of an active pairwise encounter for downstream dialogue orchestration.
#[derive(Clone, Copy, Debug)]
pub struct SocialEncounterSnapshot {
    pub a: u32,
    pub b: u32,
    pub kind: SocialEncounterKind,
    pub elapsed_s: f64,
    pub duration_s: f64,
    pub speaker_is_a: bool,
    pub turn_remaining_s: f64,
    pub mid: P2,
    pub mid_y: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncounterKind {
    FriendlyChat,
    FriendlyWaveOnly,
    HostileColdAvoid,
    HostileConfrontation,
}

#[derive(Clone, Copy, Debug)]
struct ActiveEncounter {
    a: u32,
    b: u32,
    kind: EncounterKind,
    elapsed_s: f64,
    duration_s: f64,
    turn_timer_s: f64,
    speaker_is_a: bool,
    laugh_timer_s: f64,
    mid: P2,
    mid_y: f64,
}

/// Active reaction to a player-triggered event (physical bump, car theft, carjack, aggressive horn).
#[derive(Clone, Copy, Debug)]
pub struct PlayerReaction {
    pub state: SocialState,
    pub target_pos: [f64; 3],
    pub until_s: f64,
    pub audio_pending: u32,
}

/// Runtime social perception, relationship, and confrontation manager.
#[derive(Clone, Debug, Default)]
pub struct SocialEngine {
    pub graph: RelationshipGraph,
    pub respect_floors: bool,
    emotions: HashMap<u32, EmotionState>,
    storm_off_until: HashMap<u32, f64>,
    player_reactions: HashMap<u32, PlayerReaction>,
    encounters: Vec<ActiveEncounter>,
    /// Last seen `(pos, time)` per actor to distinguish moving collisions from stationary queues.
    prev_pos: HashMap<u32, (P2, f64)>,
    seed: u32,
}

impl SocialEngine {
    pub fn new(seed: u32) -> Self {
        Self {
            graph: RelationshipGraph::new(),
            respect_floors: false,
            emotions: HashMap::new(),
            storm_off_until: HashMap::new(),
            player_reactions: HashMap::new(),
            encounters: Vec::new(),
            prev_pos: HashMap::new(),
            seed,
        }
    }

    pub(crate) fn forget(&mut self, id: u32) {
        self.graph.forget(id);
        self.emotions.remove(&id);
        self.storm_off_until.remove(&id);
        self.player_reactions.remove(&id);
        self.prev_pos.remove(&id);
        self.encounters.retain(|e|e.a!=id && e.b!=id);
    }

    pub fn greet(&mut self, id: u32, feet: [f64;3], time: f64) {
        if self.active_player_reaction(id, time).is_some() { return; }
        self.player_reactions.insert(id, PlayerReaction {
            state: SocialState::Greeting, target_pos: feet, until_s: time + 1.8, audio_pending: AUDIO_EVENT_NONE,
        });
    }

    /// Trigger an immediate anger/glare/scoff reaction when the player bumps into an NPC.
    pub fn record_player_bump(&mut self, citizen_id: u32, player_pos: [f64; 3], intensity: f32, time: f64) {
        let sev = intensity.clamp(0.35, 1.0);
        let em = self.emotions.entry(citizen_id).or_default();
        em.anger = (em.anger + 0.55 * sev).clamp(0.0, 1.0);
        em.arousal = (em.arousal + 0.60 * sev).clamp(0.0, 1.0);
        em.stress = (em.stress + 0.40 * sev).clamp(0.0, 1.0);
        em.valence = (em.valence - 0.65 * sev).clamp(-1.0, 1.0);
        let shout = em.anger >= 0.72 || sev >= 0.75;
        let state = if shout { SocialState::ArgueTalk } else { SocialState::Glare };
        let audio = if shout { AUDIO_EVENT_ARGUE_SHOUT } else { AUDIO_EVENT_SCOFF };
        self.player_reactions.insert(
            citizen_id,
            PlayerReaction {
                state,
                target_pos: player_pos,
                until_s: time + if shout { 3.4 } else { 2.0 },
                audio_pending: audio,
            },
        );
        self.storm_off_until.insert(citizen_id, time + 35.0);
    }

    /// (`--npc-behavior`) Personality-modulated player bump reaction allowing calm, high-patience
    /// citizens to sidestep or glare while volatile citizens escalate into `ArgueTalk`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_player_bump_modulated(
        &mut self,
        citizen_id: u32,
        player_pos: [f64; 3],
        state: SocialState,
        anger_delta: f32,
        arousal_delta: f32,
        stress_delta: f32,
        valence_delta: f32,
        time: f64,
    ) {
        let em = self.emotions.entry(citizen_id).or_default();
        em.anger = (em.anger + anger_delta).clamp(0.0, 1.0);
        em.arousal = (em.arousal + arousal_delta).clamp(0.0, 1.0);
        em.stress = (em.stress + stress_delta).clamp(0.0, 1.0);
        em.valence = (em.valence + valence_delta).clamp(-1.0, 1.0);
        let (dur, audio) = match state {
            SocialState::ArgueTalk => (3.0, AUDIO_EVENT_ARGUE_SHOUT),
            SocialState::Glare => (1.8, AUDIO_EVENT_SCOFF),
            _ => (1.4, AUDIO_EVENT_NONE),
        };
        self.player_reactions.insert(
            citizen_id,
            PlayerReaction {
                state,
                target_pos: player_pos,
                until_s: time + dur,
                audio_pending: audio,
            },
        );
        if state == SocialState::ArgueTalk {
            self.storm_off_until.insert(citizen_id, time + 30.0);
        }
    }

    /// Trigger victim & witness reactions when the player steals/carjacks an NPC vehicle.
    pub fn record_car_theft(
        &mut self,
        victim_id: Option<u32>,
        victim_confronts: bool,
        witness_ids: &[u32],
        thief_pos: [f64; 3],
        time: f64,
    ) {
        if let Some(vid) = victim_id {
            let em = self.emotions.entry(vid).or_default();
            em.anger = 0.98;
            em.arousal = 0.98;
            em.stress = 0.95;
            em.valence = -0.95;
            let state = if victim_confronts {
                SocialState::ConfrontThief
            } else {
                SocialState::PanicFlee
            };
            self.player_reactions.insert(
                vid,
                PlayerReaction {
                    state,
                    target_pos: thief_pos,
                    until_s: time + if victim_confronts { 9.0 } else { 8.0 },
                    audio_pending: AUDIO_EVENT_ARGUE_SHOUT,
                },
            );
            self.storm_off_until.insert(vid, time + 120.0);
        }
        for &wid in witness_ids {
            if Some(wid) == victim_id {
                continue;
            }
            let em = self.emotions.entry(wid).or_default();
            em.arousal = em.arousal.max(0.75);
            em.stress = em.stress.max(0.70);
            em.valence = em.valence.min(-0.45);
            let flee = (wid % 3) == 0;
            self.player_reactions.insert(
                wid,
                PlayerReaction {
                    state: if flee { SocialState::PanicFlee } else { SocialState::BystanderLook },
                    target_pos: thief_pos,
                    until_s: time + if flee { 6.5 } else { 5.0 },
                    audio_pending: if flee { AUDIO_EVENT_SCOFF } else { AUDIO_EVENT_NONE },
                },
            );
        }
    }

    /// Startle nearby pedestrians when a loud horn sounds close by.
    pub fn record_honk_startle(&mut self, actor_ids: &[u32], horn_pos: [f64; 3], time: f64) {
        for &cid in actor_ids {
            if self.player_reactions.contains_key(&cid) {
                continue;
            }
            let em = self.emotions.entry(cid).or_default();
            em.arousal = (em.arousal + 0.35).min(1.0);
            em.stress = (em.stress + 0.25).min(1.0);
            em.anger = (em.anger + 0.20).min(1.0);
            self.player_reactions.insert(
                cid,
                PlayerReaction {
                    state: SocialState::BystanderLook,
                    target_pos: horn_pos,
                    until_s: time + 2.2,
                    audio_pending: AUDIO_EVENT_SCOFF,
                },
            );
        }
    }

    /// True if `citizen_id` currently has an active crime/bump reaction.
    pub fn active_player_reaction(&self, citizen_id: u32, time: f64) -> Option<PlayerReaction> {
        self.player_reactions.get(&citizen_id).copied().filter(|r| time < r.until_s)
    }

    pub fn emotion(&self, citizen_id: u32) -> EmotionState {
        self.emotions.get(&citizen_id).copied().unwrap_or_default()
    }

    pub fn emotion_mut(&mut self, citizen_id: u32) -> &mut EmotionState {
        self.emotions.entry(citizen_id).or_default()
    }

    /// Record a dynamic grievance and immediately spike the victim's anger/stress.
    pub fn trigger_grievance(&mut self, victim: u32, offender: u32, kind: GrievanceKind) {
        let _ = self.graph.record_grievance(victim, offender, kind);
        let sev = kind.severity();
        let em = self.emotions.entry(victim).or_default();
        em.anger = (em.anger + sev * 0.95).clamp(0.0, 1.0);
        em.arousal = (em.arousal + sev * 0.80).clamp(0.0, 1.0);
        em.stress = (em.stress + sev * 0.65).clamp(0.0, 1.0);
        em.valence = (em.valence - sev * 0.90).clamp(-1.0, 1.0);
    }

    /// Number of currently active pairwise encounters.
    pub fn active_encounter_count(&self) -> usize {
        self.encounters.len()
    }

    /// Number of currently active heated confrontations.
    pub fn active_confrontation_count(&self) -> usize {
        self.encounters
            .iter()
            .filter(|e| e.kind == EncounterKind::HostileConfrontation)
            .count()
    }

    /// Read-only snapshot of active pairwise social encounters for spoken dialogue orchestration.
    pub fn active_encounters(&self) -> Vec<SocialEncounterSnapshot> {
        self.encounters
            .iter()
            .map(|e| SocialEncounterSnapshot {
                a: e.a,
                b: e.b,
                kind: match e.kind {
                    EncounterKind::FriendlyChat => SocialEncounterKind::FriendlyChat,
                    EncounterKind::FriendlyWaveOnly => SocialEncounterKind::FriendlyWaveOnly,
                    EncounterKind::HostileColdAvoid => SocialEncounterKind::HostileColdAvoid,
                    EncounterKind::HostileConfrontation => SocialEncounterKind::HostileConfrontation,
                },
                elapsed_s: e.elapsed_s,
                duration_s: e.duration_s,
                speaker_is_a: e.speaker_is_a,
                turn_remaining_s: e.turn_timer_s.max(0.0),
                mid: e.mid,
                mid_y: e.mid_y,
            })
            .collect()
    }

    /// Advance perception, encounters, emotions, and bystander reactions for all materialized actors.
    /// Deterministic: iterates in ascending `citizen_id` order.
    pub fn step(
        &mut self,
        time: f64,
        dt: f64,
        actors: &[SocialActorInput],
        sounds: &[SoundImpulse],
        player_pos: Option<[f64; 3]>,
    ) -> HashMap<u32, SocialDirective> {
        self.graph.decay_grievances(dt);

        // Index actors deterministically by citizen_id.
        let mut sorted: Vec<SocialActorInput> = actors.to_vec();
        sorted.sort_by_key(|a| a.citizen_id);
        let pos_map: HashMap<u32, SocialActorInput> = sorted.iter().map(|a| (a.citizen_id, *a)).collect();

        // Decay emotions for present actors and record whether each actor actually moved since the last step.
        let mut is_moving: Vec<bool> = Vec::with_capacity(sorted.len());
        for a in &sorted {
            let em = self.emotions.entry(a.citizen_id).or_default();
            em.decay(dt, a.personality.patience);
            let moved = self.prev_pos.get(&a.citizen_id).is_some_and(|&(p, pt)| {
                let elapsed = (time - pt).max(dt).max(1e-4);
                geom::hypot(a.pos[0] - p[0], a.pos[1] - p[1]) / elapsed >= 0.30
            });
            is_moving.push(moved);
        }
        self.prev_pos.clear();
        for a in &sorted {
            self.prev_pos.insert(a.citizen_id, (a.pos, time));
        }

        // Advance active encounters and retire completed or separated ones.
        let mut in_encounter: HashMap<u32, usize> = HashMap::new();
        let mut finished_hostiles: Vec<(u32, u32)> = Vec::new();
        let mut keep = Vec::with_capacity(self.encounters.len());
        for mut enc in self.encounters.drain(..) {
            let (Some(ia), Some(ib)) = (pos_map.get(&enc.a), pos_map.get(&enc.b)) else { continue };
            if ia.busy_in_vehicle || ib.busy_in_vehicle {
                continue;
            }
            let dist = geom::hypot(ia.pos[0] - ib.pos[0], ia.pos[1] - ib.pos[1]);
            if dist > VISION_RANGE_M + 4.0 || (self.respect_floors && (ia.y-ib.y).abs()>1.4) {
                continue;
            }
            enc.elapsed_s += dt;
            enc.turn_timer_s -= dt;
            if enc.turn_timer_s <= 0.0 {
                enc.speaker_is_a = !enc.speaker_is_a;
                let turn_roll = Key::new()
                    .int(self.seed as u64)
                    .str("-turn-")
                    .int(enc.a as u64)
                    .sep()
                    .int((enc.elapsed_s * 10.0) as u64)
                    .draw();
                enc.turn_timer_s = match enc.kind {
                    EncounterKind::HostileConfrontation => 2.4 + turn_roll * 1.8,
                    _ => 3.2 + turn_roll * 2.2,
                };
                if enc.kind == EncounterKind::FriendlyChat && turn_roll > 0.72 {
                    enc.laugh_timer_s = 1.6;
                }
            }
            if enc.laugh_timer_s > 0.0 {
                enc.laugh_timer_s = (enc.laugh_timer_s - dt).max(0.0);
            }
            enc.mid = [(ia.pos[0] + ib.pos[0]) * 0.5, (ia.pos[1] + ib.pos[1]) * 0.5];
            enc.mid_y = (ia.y + ib.y) * 0.5;

            if enc.elapsed_s >= enc.duration_s {
                if matches!(enc.kind, EncounterKind::HostileConfrontation | EncounterKind::HostileColdAvoid) {
                    finished_hostiles.push((enc.a, enc.b));
                }
                continue;
            }
            let idx = keep.len();
            in_encounter.insert(enc.a, idx);
            in_encounter.insert(enc.b, idx);
            keep.push(enc);
        }
        self.encounters = keep;

        // Lingering angry aftermath ("StormOff") after hostile encounters conclude.
        for (a, b) in finished_hostiles {
            self.storm_off_until.insert(a, time + 120.0);
            self.storm_off_until.insert(b, time + 120.0);
            for cid in [a, b] {
                let em = self.emotions.entry(cid).or_default();
                em.anger = em.anger.max(0.76);
                em.arousal = em.arousal.max(0.65);
                em.valence = em.valence.min(-0.65);
            }
        }

        self.player_reactions.retain(|_, r| time < r.until_s);

        // Pairwise visual awareness scan among free, on-foot near-field actors.
        let n = sorted.len();
        for i in 0..n {
            let a = sorted[i];
            if a.busy_in_vehicle || in_encounter.contains_key(&a.citizen_id) {
                continue;
            }
            for j in (i + 1)..n {
                let b = sorted[j];
                if b.busy_in_vehicle || in_encounter.contains_key(&b.citizen_id) {
                    continue;
                }
                let dist = geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
                if dist > VISION_RANGE_M || (self.respect_floors && (a.y-b.y).abs()>1.4) {
                    continue;
                }
                // Automatic close-contact sidewalk bump detection between non-friendly moving walkers:
                // requires genuine close contact while at least one walker is moving (never stationary
                // queues) and records one grievance per pair with full cooldown to avoid jam cascades.
                if dist < 0.44 && (is_moving[i] || is_moving[j]) {
                    let existing_aff = self.graph.get(a.citizen_id, b.citizen_id).map(|e| e.effective_affinity());
                    let last_t = self
                        .graph
                        .get(a.citizen_id, b.citizen_id)
                        .map_or(f64::NEG_INFINITY, |e| e.last_interaction_s);
                    if existing_aff.is_none_or(|aff| aff < FRIENDLY_AFFINITY_THRESHOLD)
                        && time - last_t >= PAIR_COOLDOWN_S
                    {
                        self.trigger_grievance(a.citizen_id, b.citizen_id, GrievanceKind::SidewalkBump);
                        let em_b = self.emotions.entry(b.citizen_id).or_default();
                        em_b.anger = (em_b.anger + 0.25).min(1.0);
                        em_b.arousal = (em_b.arousal + 0.25).min(1.0);
                        if let Some(e) = self.graph.edges.get_mut(&canonical_pair(a.citizen_id, b.citizen_id)) {
                            e.last_interaction_s = time;
                        }
                    }
                }
                let Some(edge) = self.graph.get(a.citizen_id, b.citizen_id).copied() else { continue };
                if time - edge.last_interaction_s < PAIR_COOLDOWN_S {
                    continue;
                }
                let a_sees_b = in_vision_cone(a.pos, a.yaw, b.pos);
                let b_sees_a = in_vision_cone(b.pos, b.yaw, a.pos);
                if !a_sees_b && !b_sees_a {
                    continue;
                }

                let mid = [(a.pos[0] + b.pos[0]) * 0.5, (a.pos[1] + b.pos[1]) * 0.5];
                // Keep at most one stationary (hold_position) encounter within 6 m so chats and
                // arguments never stack into a sidewalk-blocking wall.
                let near_hold = self.encounters.iter().any(|e| {
                    matches!(e.kind, EncounterKind::FriendlyChat | EncounterKind::HostileConfrontation)
                        && geom::hypot(e.mid[0] - mid[0], e.mid[1] - mid[1]) < 6.0
                });

                let eff = edge.effective_affinity();
                let roll = Key::new()
                    .int(self.seed as u64)
                    .str("-enc-")
                    .int(a.citizen_id as u64)
                    .sep()
                    .int(b.citizen_id as u64)
                    .sep()
                    .int((time / 30.0) as u64)
                    .draw() as f32;

                let encounter = if eff <= HOSTILE_AFFINITY_THRESHOLD {
                    // Hostile recognition: "hate each other -> aware -> pissed off"!
                    let combined_vol = 0.5 * (a.personality.volatility + b.personality.volatility);
                    let acute = edge.grievance >= 0.35;
                    let escalate = acute || eff <= -0.55 || combined_vol + (-eff) * 0.6 > 0.85;
                    let (kind, dur) = if escalate && dist <= 4.2 && !near_hold {
                        (EncounterKind::HostileConfrontation, 12.0 + (roll as f64) * 8.0)
                    } else {
                        (EncounterKind::HostileColdAvoid, 4.5 + (roll as f64) * 3.0)
                    };
                    // Immediate anger & arousal spike upon recognizing the hated rival!
                    for cid in [a.citizen_id, b.citizen_id] {
                        let em = self.emotions.entry(cid).or_default();
                        em.anger = em.anger.max((0.68 + (-eff) * 0.30).clamp(0.0, 1.0));
                        em.arousal = em.arousal.max(0.70);
                        em.stress = em.stress.max(0.55);
                        em.valence = em.valence.min(-0.65);
                    }
                    Some((kind, dur))
                } else if eff >= FRIENDLY_AFFINITY_THRESHOLD {
                    let chat = 0.5 * (a.personality.sociability + b.personality.sociability) + eff * 0.4 > 0.65
                        && dist <= 4.2
                        && !near_hold;
                    let (kind, dur) = if chat {
                        (EncounterKind::FriendlyChat, 14.0 + (roll as f64) * 10.0)
                    } else {
                        (EncounterKind::FriendlyWaveOnly, 2.6)
                    };
                    for cid in [a.citizen_id, b.citizen_id] {
                        let em = self.emotions.entry(cid).or_default();
                        em.valence = (em.valence + 0.45).clamp(-1.0, 1.0);
                        em.arousal = (em.arousal + 0.25).clamp(0.0, 1.0);
                        em.stress = (em.stress - 0.20).max(0.0);
                    }
                    Some((kind, dur))
                } else {
                    None
                };

                if let Some((kind, duration_s)) = encounter {
                    if let Some(e) = self.graph.edges.get_mut(&canonical_pair(a.citizen_id, b.citizen_id)) {
                        e.last_interaction_s = time;
                    }
                    let idx = self.encounters.len();
                    self.encounters.push(ActiveEncounter {
                        a: a.citizen_id,
                        b: b.citizen_id,
                        kind,
                        elapsed_s: 0.0,
                        duration_s,
                        turn_timer_s: 2.2,
                        speaker_is_a: roll < 0.5,
                        laugh_timer_s: 0.0,
                        mid: [(a.pos[0] + b.pos[0]) * 0.5, (a.pos[1] + b.pos[1]) * 0.5],
                        mid_y: (a.y + b.y) * 0.5,
                    });
                    in_encounter.insert(a.citizen_id, idx);
                    in_encounter.insert(b.citizen_id, idx);
                    break;
                }
            }
        }

        // Build per-actor directives (encounter participants, bystanders, auditory/visual attention).
        let mut out: HashMap<u32, SocialDirective> = HashMap::with_capacity(sorted.len());
        for a in &sorted {
            let cid = a.citizen_id;
            let em = self.emotion(cid);
            let mut dir = SocialDirective {
                citizen_id: cid,
                emotion: em,
                ..SocialDirective::default()
            };

            if let Some(react) = self.player_reactions.get_mut(&cid).filter(|r| time < r.until_s) {
                let to_target = (react.target_pos[0] - a.pos[0]).atan2(react.target_pos[2] - a.pos[1]);
                dir.state = react.state;
                dir.look_at_world = [react.target_pos[0], react.target_pos[1] + 1.55, react.target_pos[2]];
                dir.look_at_weight = 1.0;
                dir.audio_events |= std::mem::take(&mut react.audio_pending);
                match react.state {
                    SocialState::PanicFlee => {
                        dir.hold_position = false;
                        dir.desired_yaw = geom::normalize_angle(to_target + std::f64::consts::PI);
                        dir.speed_scale = 1.85;
                    }
                    SocialState::ConfrontThief => {
                        dir.hold_position = false;
                        dir.desired_yaw = to_target;
                        dir.speed_scale = 1.55;
                    }
                    SocialState::Greeting | SocialState::ArgueTalk | SocialState::Glare => {
                        dir.hold_position = true;
                        dir.desired_yaw = to_target;
                    }
                    _ => {
                        dir.hold_position = false;
                    }
                }
            } else if let Some(&enc_idx) = in_encounter.get(&cid) {
                let enc = self.encounters[enc_idx];
                let is_a = enc.a == cid;
                let partner_id = if is_a { enc.b } else { enc.a };
                let partner = pos_map[&partner_id];
                let to_partner_yaw = (partner.pos[0] - a.pos[0]).atan2(partner.pos[1] - a.pos[1]);
                let is_speaker = (is_a && enc.speaker_is_a) || (!is_a && !enc.speaker_is_a);

                dir.partner_id = partner_id;
                dir.look_at_world = [partner.pos[0], partner.y + 1.62, partner.pos[1]];
                dir.look_at_weight = 1.0;

                match enc.kind {
                    EncounterKind::FriendlyWaveOnly => {
                        dir.state = SocialState::Greeting;
                        dir.hold_position = false;
                        if enc.elapsed_s < 0.4 {
                            dir.audio_events |= AUDIO_EVENT_GREET;
                        }
                    }
                    EncounterKind::FriendlyChat => {
                        dir.hold_position = true;
                        dir.desired_yaw = to_partner_yaw;
                        if enc.elapsed_s < 1.8 {
                            dir.state = SocialState::Greeting;
                            if enc.elapsed_s < 0.35 {
                                dir.audio_events |= AUDIO_EVENT_GREET;
                            }
                        } else if enc.laugh_timer_s > 0.0 {
                            dir.state = SocialState::Laugh;
                            dir.audio_events |= AUDIO_EVENT_LAUGH;
                        } else if is_speaker {
                            dir.state = SocialState::ChatTalk;
                            dir.audio_events |= AUDIO_EVENT_CHAT_MURMUR;
                        } else {
                            dir.state = SocialState::ChatListen;
                        }
                    }
                    EncounterKind::HostileColdAvoid => {
                        if enc.elapsed_s < 1.6 {
                            dir.state = SocialState::Glare;
                            if enc.elapsed_s < 0.35 {
                                dir.audio_events |= AUDIO_EVENT_SCOFF;
                            }
                        } else {
                            dir.state = SocialState::ColdAvoid;
                        }
                        dir.hold_position = false;
                        // Steer away laterally from the hated rival.
                        let (fx, fz) = a.yaw.sin_cos();
                        let side = (partner.pos[0] - a.pos[0]) * (-fz) + (partner.pos[1] - a.pos[1]) * fx;
                        dir.avoidance_shift_m = if side >= 0.0 { -0.55 } else { 0.55 };
                        dir.speed_scale = 1.12;
                    }
                    EncounterKind::HostileConfrontation => {
                        dir.hold_position = true;
                        dir.desired_yaw = to_partner_yaw;
                        if enc.elapsed_s < 1.5 {
                            dir.state = SocialState::Glare;
                            if enc.elapsed_s < 0.35 {
                                dir.audio_events |= AUDIO_EVENT_SCOFF;
                            }
                        } else if is_speaker {
                            dir.state = SocialState::ArgueTalk;
                            dir.audio_events |= AUDIO_EVENT_ARGUE_SHOUT;
                        } else {
                            dir.state = SocialState::ArgueListen;
                        }
                    }
                }
            } else {
                // Check angry storm-off aftermath.
                if self.storm_off_until.get(&cid).is_some_and(|&until| time < until) && em.anger >= 0.45 {
                    dir.state = SocialState::StormOff;
                    dir.speed_scale = 1.24;
                }

                // Bystander reaction to nearby heated arguments (vision or hearing).
                let mut noticed_arg: Option<(f64, ActiveEncounter)> = None;
                for enc in &self.encounters {
                    if enc.kind != EncounterKind::HostileConfrontation {
                        continue;
                    }
                    let d = geom::hypot(enc.mid[0] - a.pos[0], enc.mid[1] - a.pos[1]);
                    if d <= BYSTANDER_RANGE_M || in_hearing_radius(a.pos, enc.mid, 1.0) {
                        if noticed_arg.is_none_or(|(bd, _)| d < bd) {
                            noticed_arg = Some((d, *enc));
                        }
                    }
                }
                if let Some((d, arg)) = noticed_arg {
                    if d <= BYSTANDER_RANGE_M && dir.state == SocialState::None {
                        dir.state = SocialState::BystanderLook;
                        let (fx, fz) = a.yaw.sin_cos();
                        let side = (arg.mid[0] - a.pos[0]) * (-fz) + (arg.mid[1] - a.pos[1]) * fx;
                        dir.avoidance_shift_m = if side >= 0.0 { -0.45 } else { 0.45 };
                    }
                    dir.look_at_world = [arg.mid[0], arg.mid_y + 1.62, arg.mid[1]];
                    dir.look_at_weight = (1.0 - (d / HEARING_RANGE_M) as f32).clamp(0.35, 0.95);
                } else {
                    // Auditory reaction to nearby loud sound impulses (horns, slams).
                    if let Some((_, snd)) = sounds
                        .iter()
                        .filter(|s| s.source_citizen != cid)
                        .filter_map(|s| {
                            let dy = if self.respect_floors { s.y - a.y } else { 0. };
                            within_hearing_range(a.pos, s.pos, dy, s.loudness).map(|d2| (d2, s))
                        })
                        .min_by(|(u, _), (v, _)| u.total_cmp(v))
                    {
                        dir.look_at_world = [snd.pos[0], snd.y + 1.3, snd.pos[1]];
                        dir.look_at_weight = 0.75;
                    } else if let Some(p) = player_pos {
                        // Subtle natural glance toward nearby player inside vision cone.
                        let d = geom::hypot(p[0] - a.pos[0], p[2] - a.pos[1]);
                        if (!self.respect_floors || (p[1]-a.y).abs()<1.4) && d <= 8.0 && in_vision_cone(a.pos, a.yaw, [p[0], p[2]]) {
                            dir.look_at_world = [p[0], p[1] + 1.62, p[2]];
                            dir.look_at_weight = (1.0 - (d / 8.0) as f32).clamp(0.25, 0.85);
                        }
                    }
                }
            }

            dir.expression = em.expression_intent(dir.state);
            out.insert(cid, dir);
        }

        out
    }
}
