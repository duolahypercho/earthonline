//! From the simulation's instance buffers to the renderer's: one thread that
//! grounds every agent on the drawn street surface (agents carry y = 0),
//! picks each car's body and paint, each walker's family and clip, tilts cars
//! to the grade under their axles, derives the front-wheel steer from the
//! heading rate, and hands the render thread a ready `GpuAgent` array.
//!
//! With the grade-separated roads (`--structures`) a car whose lane is on a
//! structure level (`eo_sim::output::level_of_flags`, 0 without them) stands
//! on that level's deck profile (`StructureWorld::deck_at` at each axle),
//! not on the street under it (`car_ground`). With the tunnels (`--tunnels`)
//! a car on a lane under grade inside a bore carries `AGENT_IN_BORE` and its
//! depth in from the portal (`in_bore`, `bore_flags`): the renderer lights it
//! by the bore, not by the sun and sky.

use crate::catalog::AgentsJs;
use crate::library::Library;
pub use crate::pose_pool::LiveCitizenSpeechCue;
use crate::pose_pool::{EvaluatedHero, LIVE_POSE_RADIUS_M, LiveHeroRequest, LivePosePool};
use crate::{AGENT_BLINK_ON, AGENT_STROBE_KIND_SHIFT, AGENT_STROBE_PHASE, CLIP_IDLE, CLIP_PHONE, CLIP_TALK, GpuAgent, HERO_MAX_SLOTS, HeroFrameOutput, hex_packed};
use eo_sim::output::{FLAG_CROSSING, FLAG_EMERGENCY_STROBE, FLAG_LEVEL_MASK, FLAG_PARTY, FLAG_PARTY_SLOT_MASK, FLAG_PARTY_SLOT_SHIFT, FLAG_SURFACE_Y, FLAG_TURN_LEFT, FLAG_TURN_RIGHT, KIND_AMBULANCE, KIND_POLICE, KIND_TOW_TRUCK, KIND_WALKER_BASE, level_of_flags};
use eo_sim::output::{AVATAR_DEFAULT, CarAccessPhase, DogAction, FLAG_HAZARDS, HeldPropKind, ID_NONE, NpcActivityHint, NpcBodyKind, NpcRichState, SocialState, VehicleBodyHint, VehicleRichState};
use eo_sim::world::Frame;
use glam::{Quat, Vec3};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// (`--npc-life`) What the feed draws for the residents beyond their bodies
/// (all off by default; the sim's side channels are empty without it anyway).
/// The near-field hero renderer adds its own configuration beside this one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FeedLifeConfig {
    /// Socketed handheld props in the residents' hands (`props::emit_handheld_prop`).
    pub handheld_props: bool,
    /// The companion dogs as the skinned bulldog (`creatures::BULLDOG`, installed
    /// with `CookOptions::creatures`) on a leash from the owner's right hand
    /// (`emit_dogs`); off (`--no-npc-dogs`), or without the bulldog: the box dog as before.
    pub skinned_dogs: bool,
    /// True when the user explicitly disabled NPC dogs (`eo-app` `NpcOptions::no_dogs`),
    /// suppressing citywide ambient leashed dogs even when `--play-look` is active.
    pub no_npc_dogs: bool,
    /// Smooth screen-space dither fade-in/out for live-spawned NPCs & building portal transitions.
    pub npc_fade: bool,
}

/// (`--npc-hero`) The near-field hero: live poses, the facial
/// controller and the hero renderer's per-frame output (all off by default:
/// without it the feed does what it did, and `Feeder::hero_output` stays empty).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedHeroConfig {
    /// The near-field `LivePosePool` (IK, upper-body layers, car entry and exit),
    /// the `FacialController` and `HeroFrameOutput`.
    pub live_pose: bool,
    /// The most people posed live at once (24 by default, 64 on `--quality hyper`).
    pub max_live_slots: usize,
    /// How far from the camera a person is posed live (metres).
    pub live_radius_m: f32,
    /// (with `--npc-life`'s residents' cars) a seated driver in an occupied car near the camera.
    pub seated_drivers: bool,
    /// Emit bound strands when the imported head includes a groom.
    pub strand_hair: bool,
}

impl Default for FeedHeroConfig {
    fn default() -> Self {
        Self { live_pose: false, max_live_slots: HERO_MAX_SLOTS, live_radius_m: LIVE_POSE_RADIUS_M, seated_drivers: false, strand_hair: false }
    }
}

/// The player uses the live animation path shared with nearby residents.
#[derive(Clone, Debug)]
pub struct PlayerHeroInput {
    pub feet: [f64; 3],
    pub yaw: f64,
    pub speed: f64,
    pub walk_phase: f64,
    pub time: f64,
    /// A world-space point the head and eyes look at.
    pub look_target_world: Option<[f32; 3]>,
    /// Speaking energy `[0..1]`.
    pub speaking: f32,
    pub visible: bool,
    /// (`--hero-locomotion`) Optional pre-evaluated 6-layer locomotion pose.
    pub pose_override: Option<Arc<crate::pose_pool::BipPose>>,
}

impl Default for PlayerHeroInput {
    fn default() -> Self {
        Self { feet: [0.0; 3], yaw: 0.0, speed: 0.0, walk_phase: 0.0, time: 0.0, look_target_world: None, speaking: 0.0, visible: false, pose_override: None }
    }
}

/// An existing person asset placed by an author, without a simulated citizen or contacts.
/// The object key stays stable as the author moves the person or changes the clip.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedPerson {
    pub id: String,
    pub body: GpuAgent,
    pub frozen: bool,
}

/// (`--npc-hero`) The camera and the air the live poses and the facial controller read.
#[derive(Clone, Debug)]
pub struct FeedContext {
    pub cam_pos: [f32; 3],
    /// The drawn view, in the same local metre frame as the walkers.
    pub cam_planes: Option<[glam::Vec4; 6]>,
    /// Optional camera budget. The rest of the population keeps its baked animation.
    pub live_pose_limit: Option<usize>,
    /// Sorted spawn IDs for named roles in the local population.
    /// Explicit portrait shots leave this unset for camera selection.
    pub local_cast: Option<Arc<[u64]>>,
    /// Optional explicit placements that share live slots with the player and residents.
    pub placed: Option<Arc<[PlacedPerson]>>,
    pub ev100: f32,
    pub cold_fog: f32,
    pub rain_wetness: f32,
    pub wind_world: [f32; 3],
    /// Playable character for the near-actor pool.
    pub player: Option<PlayerHeroInput>,
    /// `cam_pos` stands on the ground at eye height: its y is the ground's under (x, z) plus
    /// `GROUND_EYE_M`, found by the feed's thread (the street surface's lookup can take tens of
    /// milliseconds, too long for the render thread).
    pub cam_on_ground: bool,
    /// (`--struck-joints`) The walkers (`WalkerSlot::id`) whom a car knocked down: posed live
    /// before anyone nearer.
    pub struck: Vec<u64>,
}

/// (`FeedContext::cam_on_ground`) The eye's height over the ground.
pub const GROUND_EYE_M: f64 = 1.65;

impl Default for FeedContext {
    fn default() -> Self {
        Self { cam_pos: [0.0; 3], cam_planes: None, live_pose_limit: None, local_cast: None, placed: None, ev100: 13.0, cold_fog: 0.0, rain_wetness: 0.0, wind_world: [0.0; 3], player: None, cam_on_ground: false, struck: Vec::new() }
    }
}

impl FeedContext {
    /// `cam_pos` with its height found on `ground` when it stands on it (`cam_on_ground`).
    pub fn grounded(mut self, ground: &Ground) -> Self {
        if self.cam_on_ground {
            let [x, _, z] = self.cam_pos;
            self.cam_pos[1] = (ground.y(f64::from(x), f64::from(z)) + GROUND_EYE_M) as f32;
            self.cam_on_ground = false;
        }
        self
    }
}

/// (`--crowd`) The paved plazas' outlines, gridded (32 m cells): a walker
/// on one, off the street's own paving, stands on the plaza's paving, which
/// the landmarks lay at the footway datum (the ground plus the street's
/// footway lift, eo-app main.rs `add_plazas_with`), not on the open ground's
/// carpet under it.
pub struct Plazas {
    rings: Vec<Vec<[f64; 2]>>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl Plazas {
    pub fn new(rings: Vec<Vec<[f64; 2]>>) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, r) in rings.iter().enumerate() {
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for p in r {
                for a in 0..2 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            if r.len() < 3 {
                continue;
            }
            for gx in (lo[0] / 32.0).floor() as i32..=(hi[0] / 32.0).floor() as i32 {
                for gz in (lo[1] / 32.0).floor() as i32..=(hi[1] / 32.0).floor() as i32 {
                    cells.entry((gx, gz)).or_default().push(i as u32);
                }
            }
        }
        Self { rings, cells }
    }

    /// Whether (x, z) lies inside a plaza's outline (even-odd).
    pub fn contains(&self, x: f64, z: f64) -> bool {
        let Some(list) = self.cells.get(&((x / 32.0).floor() as i32, (z / 32.0).floor() as i32)) else { return false };
        list.iter().any(|&i| {
            let r = &self.rings[i as usize];
            let mut inside = false;
            let mut j = r.len() - 1;
            for k in 0..r.len() {
                let (a, b) = (r[k], r[j]);
                if (a[1] > z) != (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0] {
                    inside = !inside;
                }
                j = k;
            }
            inside
        })
    }
}

/// (`--crowd`) The walkable paving the landmarks lay above the ground (the
/// quay's apron along the seawall at the wall's crest, the pier decks, the
/// plazas' paving: eo-landmarks `Structure::footway`), as triangles facing up,
/// gridded (16 m cells). A walker over one stands on its top, not on the
/// carpet the paving was laid over (the Embarcadero's apron stands up to a
/// metre over the pressed ground behind the wall).
pub struct Decks {
    tris: Vec<[[f64; 3]; 3]>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

/// The least upward share of a deck triangle's normal (steeper faces are not stood on).
pub const DECK_UP_MIN: f32 = 0.7;
const DECK_CELL_M: f64 = 16.0;
/// Maximum single step in the crowd's walkable-surface query.
const WALKER_STEP_M: f64 = 0.30;

impl Decks {
    pub fn new(tris: Vec<[[f32; 3]; 3]>) -> Self {
        Self::from_world_triangles(tris.into_iter().map(|tri| tri.map(|p| p.map(f64::from))))
    }

    /// Keep surveyed world coordinates through the support query. Rounding a
    /// tower plate to f32 can open a crack where a shorter edge meets it.
    pub fn from_world_triangles(tris: impl IntoIterator<Item = [[f64; 3]; 3]>) -> Self {
        let mut kept = vec![];
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for t in tris {
            let (a, b, c) = (glam::DVec3::from(t[0]), glam::DVec3::from(t[1]), glam::DVec3::from(t[2]));
            let n = (b - a).cross(c - a);
            let len = n.length();
            if !(len > 1e-6) || n.y.abs() / len < f64::from(DECK_UP_MIN) {
                continue;
            }
            let id = kept.len() as u32;
            let (lo_x, hi_x) = (a.x.min(b.x).min(c.x), a.x.max(b.x).max(c.x));
            let (lo_z, hi_z) = (a.z.min(b.z).min(c.z), a.z.max(b.z).max(c.z));
            for gx in (lo_x / DECK_CELL_M).floor() as i32..=(hi_x / DECK_CELL_M).floor() as i32 {
                for gz in (lo_z / DECK_CELL_M).floor() as i32..=(hi_z / DECK_CELL_M).floor() as i32 {
                    cells.entry((gx, gz)).or_default().push(id);
                }
            }
            kept.push(t);
        }
        Self { tris: kept, cells }
    }

    pub fn len(&self) -> usize {
        self.tris.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// The highest deck top over (x, z), if a deck triangle covers it.
    pub fn top(&self, x: f64, z: f64) -> Option<f64> {
        self.support(x, z, f64::INFINITY)
    }

    /// Highest walkable triangle reachable from this vertical level.
    pub fn support(&self, x: f64, z: f64, ceiling: f64) -> Option<f64> {
        let list = self.cells.get(&((x / DECK_CELL_M).floor() as i32, (z / DECK_CELL_M).floor() as i32))?;
        let mut best: Option<f64> = None;
        for &i in list {
            let [a, b, c] = self.tris[i as usize];
            let (ax, az, bx, bz, cx, cz) = (a[0], a[2], b[0], b[2], c[0], c[2]);
            let d = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if d.abs() < 1e-9 {
                continue;
            }
            let u = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / d;
            let v = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / d;
            let w = 1.0 - u - v;
            if u < -1e-6 || v < -1e-6 || w < -1e-6 {
                continue;
            }
            let y = u * a[1] + v * b[1] + w * c[1];
            if y <= ceiling { best = Some(best.map_or(y, |b: f64| b.max(y))); }
        }
        best
    }

    /// Lowest walkable triangle at or above `floor_y`: lets a fresh ground-level walker
    /// spawning inside a multi-level concourse land on the 1st-floor deck rather than
    /// snapping up onto an overhead 2nd-floor mezzanine bridge.
    pub fn lowest_above(&self, x: f64, z: f64, floor_y: f64) -> Option<f64> {
        let list = self.cells.get(&((x / DECK_CELL_M).floor() as i32, (z / DECK_CELL_M).floor() as i32))?;
        let mut best: Option<f64> = None;
        for &i in list {
            let [a, b, c] = self.tris[i as usize];
            let (ax, az, bx, bz, cx, cz) = (a[0], a[2], b[0], b[2], c[0], c[2]);
            let d = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if d.abs() < 1e-9 {
                continue;
            }
            let u = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / d;
            let v = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / d;
            let w = 1.0 - u - v;
            if u < -1e-6 || v < -1e-6 || w < -1e-6 {
                continue;
            }
            let y = u * a[1] + v * b[1] + w * c[1];
            if y >= floor_y {
                best = Some(best.map_or(y, |b: f64| b.min(y)));
            }
        }
        best
    }
}

/// What the agents stand on.
#[derive(Clone)]
pub enum Ground {
    /// The street surface the renderer draws (`drawnSurfaceAt`), else the ground carpet.
    Street(Arc<eo_street::StreetWorld>),
    Elevation(Arc<eo_data::ElevationGrid>),
    Flat,
}

impl Ground {
    pub fn y(&self, x: f64, z: f64) -> f64 {
        match self {
            Ground::Street(w) => w.surface_at(x, z, None),
            Ground::Elevation(g) => g.ground(x, z),
            Ground::Flat => 0.0,
        }
    }
}

/// The drawn carriageways, gridded (32 m cells): (a, b, half width, footway widths left/right).
pub struct Carriageways {
    cells: HashMap<(i32, i32), Vec<u32>>,
    pieces: Vec<([f64; 2], [f64; 2], f64, [f64; 2])>,
}

impl Carriageways {
    pub fn build(w: &eo_street::StreetWorld) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut pieces = vec![];
        for e in &w.plan.entries {
            for s in e.points.windows(2) {
                let (a, b) = (s[0], s[1]);
                let id = pieces.len() as u32;
                pieces.push((a, b, e.half, e.walks));
                let r = e.half;
                for gz in ((a[1].min(b[1]) - r) / 32.0).floor() as i32..=((a[1].max(b[1]) + r) / 32.0).floor() as i32 {
                    for gx in ((a[0].min(b[0]) - r) / 32.0).floor() as i32..=((a[0].max(b[0]) + r) / 32.0).floor() as i32 {
                        cells.entry((gx, gz)).or_default().push(id);
                    }
                }
            }
        }
        Self { cells, pieces }
    }

    /// A point on a drawn carriageway band moved across it onto the middle of
    /// the drawn footway on its nearer side (None when not on a carriageway or
    /// that side has no footway).
    pub fn footway_beside(&self, x: f64, z: f64) -> Option<[f64; 2]> {
        let list = self.cells.get(&((x / 32.0).floor() as i32, (z / 32.0).floor() as i32))?;
        for &id in list {
            let (a, b, half, walks) = self.pieces[id as usize];
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len2 = dx * dx + dz * dz;
            if len2 < 1e-12 {
                continue;
            }
            let t = ((x - a[0]) * dx + (z - a[1]) * dz) / len2;
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
            let len = len2.sqrt();
            // Left normal, as `walk_level_beside` sides the footways.
            let (nx, nz) = (-dz / len, dx / len);
            let lat = (x - px) * nx + (z - pz) * nz;
            if lat.abs() >= half {
                continue;
            }
            let (side, walk) = if lat > 0.0 { (1.0, walks[0]) } else { (-1.0, walks[1]) };
            if walk < 0.5 {
                return None;
            }
            // Keep the walker's place across the street as a place across the
            // footway (a quarter to three quarters of it), so a file of walkers
            // does not collapse onto one line.
            let to = side * (half + walk * (0.25 + 0.5 * (lat.abs() / half)));
            return Some([px + nx * to, pz + nz * to]);
        }
        None
    }
}

/// Probe a level-1 bridge deck directly under `(px, pz)` or within `7.0 m` laterally/along
/// (covering widened bus-stop curb lanes and mouth flares at bridge ends) when that deck sits
/// within `0.85 m` of `ref_y`. Never lifts a car travelling under a bridge (`|dy - ref_y| >> 0.85`).
fn bridge_seam_deck_y(
    sw: &eo_structures::StructureWorld,
    px: f64,
    pz: f64,
    f: [f64; 2],
    ref_y: f64,
) -> Option<f64> {
    let right = [-f[1], f[0]];
    let probes = [
        [px, pz],
        [px + right[0] * 2.5, pz + right[1] * 2.5],
        [px - right[0] * 2.5, pz - right[1] * 2.5],
        [px + right[0] * 5.0, pz + right[1] * 5.0],
        [px - right[0] * 5.0, pz - right[1] * 5.0],
        [px + right[0] * 7.0, pz + right[1] * 7.0],
        [px - right[0] * 7.0, pz - right[1] * 7.0],
        [px + f[0] * 3.0, pz + f[1] * 3.0],
        [px - f[0] * 3.0, pz - f[1] * 3.0],
        [px + f[0] * 6.0, pz + f[1] * 6.0],
        [px - f[0] * 6.0, pz - f[1] * 6.0],
    ];
    for [qx, qz] in probes {
        if let Some(d) = sw.deck_at(qx, qz, 1) {
            let dy = sw.deck_top(d.chain, qx, qz).unwrap_or(d.y);
            if (dy - ref_y).abs() <= 0.85 {
                return Some(dy);
            }
        }
    }
    None
}

/// Level a dipping axle at an overhead bridge mouth when one axle steps onto a depressed
/// underpass cut slope (`|yf - yb| > 0.24 * half_base`) while an elevated bridge deck
/// matches the upper axle's elevation.
#[inline]
fn level_bridge_seam_axles(
    structures: Option<&eo_structures::StructureWorld>,
    xf: f64,
    zf: f64,
    xb: f64,
    zb: f64,
    f: [f64; 2],
    half_base: f64,
    yf: &mut f64,
    yb: &mut f64,
) {
    if (*yf - *yb).abs() <= 0.24 * half_base {
        return;
    }
    let Some(sw) = structures else { return };
    if *yf < *yb {
        if let Some(dy) = bridge_seam_deck_y(sw, xf, zf, f, *yb) {
            *yf = dy;
        }
    } else if let Some(dy) = bridge_seam_deck_y(sw, xb, zb, f, *yf) {
        *yb = dy;
    }
}

/// Where a car stands: its height (the mean of its two axles') and pitch
/// (from their difference), the car centred at (x, z) heading along the unit
/// plan direction `f`, its axles `half_base` either side. On a structure
/// level (`level != 0`, with `structures`) each axle stands on the deck of
/// that level under the car's centre (`StructureWorld::deck_at`), as drawn
/// (`deck_top`: the profile, and the street's crown blended in toward a
/// paved end), an axle past that deck on the level's deck under it, else
/// on the ground as before; at grade both on `ground`, so a car under a deck
/// is never lifted onto it.
#[allow(clippy::too_many_arguments)]
pub fn car_ground(ground: &Ground, structures: Option<&eo_structures::StructureWorld>, level: i8, x: f64, z: f64, f: [f64; 2], half_base: f64) -> (f64, f32) {
    let (xf, zf, xb, zb) = (x + f[0] * half_base, z + f[1] * half_base, x - f[0] * half_base, z - f[1] * half_base);
    // the deck the car is on (at its centre): both axles on it while it is
    // under them (a neighbouring deck of the level nearer an axle is not the
    // car's road), on the deck as drawn (`StructureWorld::deck_top`).
    let deck = structures.filter(|_| level != 0).and_then(|s| s.deck_at(x, z, level).map(|d| (s, d.chain)));
    let at = |px: f64, pz: f64| -> f64 {
        let Some((s, own)) = deck else { return ground.y(px, pz) };
        if let Some(y) = s.deck_top(own, px, pz) {
            return y;
        }
        match s.deck_at(px, pz, level) {
            Some(d) => s.deck_top(d.chain, px, pz).unwrap_or(d.y),
            None => ground.y(px, pz),
        }
    };
    let (mut yf, mut yb) = (at(xf, zf), at(xb, zb));
    level_bridge_seam_axles(structures, xf, zf, xb, zb, f, half_base, &mut yf, &mut yb);
    (0.5 * (yf + yb), ((yf - yb) / (2.0 * half_base)).atan() as f32)
}

/// Ground each axle on the surface nearest the vehicle's own route height.
/// A lane end can pass directly under another paved surface with level zero.
#[allow(clippy::too_many_arguments)]
pub fn car_ground_on_route(
    ground: &Ground,
    structures: Option<&eo_structures::StructureWorld>,
    level: i8,
    x: f64,
    z: f64,
    f: [f64; 2],
    half_base: f64,
    route_y: Option<f64>,
) -> (f64, f32) {
    let Some(y) = route_y.filter(|y| y.is_finite()) else {
        return car_ground(ground, structures, level, x, z, f, half_base);
    };
    let deck = structures.filter(|_| level != 0)
        .and_then(|sw| sw.deck_at(x, z, level).map(|d| (sw, d.chain)));
    // An axle is half a wheelbase away from this route sample (~1.4 m). Allowing a
    // full `half_base` jump accepts a 100% (45 deg) drop into an adjacent underpass
    // cut at bridge mouths; 0.36 * half_base (min 0.42 m) covers San Francisco's
    // steepest ~31.5% hills while keeping turning axles flush across bridge seams.
    let max_step = (0.36 * half_base).max(0.42);
    let at = |px, pz| {
        let paved = match ground {
            Ground::Street(streets) => streets.carriageway_near(px, pz, y),
            _ => None,
        };
        let deck_y = deck
            .and_then(|(sw, chain)| sw.deck_top(chain, px, pz))
            .or_else(|| {
                structures.and_then(|sw| {
                    let d = sw.deck_at(px, pz, if level != 0 { level } else { 1 })?;
                    sw.deck_top(d.chain, px, pz).or(Some(d.y))
                })
            });
        [paved, deck_y].into_iter().flatten()
            .filter(|height| (height - y).abs() <= max_step)
            .min_by(|a, b| (a - y).abs().total_cmp(&(b - y).abs()))
            .unwrap_or(y)
    };
    let (xf, zf, xb, zb) = (x + f[0] * half_base, z + f[1] * half_base, x - f[0] * half_base, z - f[1] * half_base);
    let (mut yf, mut yb) = (at(xf, zf), at(xb, zb));
    level_bridge_seam_axles(structures, xf, zf, xb, zb, f, half_base, &mut yf, &mut yb);
    (0.5 * (yf + yb), ((yf - yb) / (2.0 * half_base)).atan() as f32)
}

/// The loaded model's axle spacing for sampling the road under the drawn car.
pub fn car_half_base(model: &crate::GpuModel) -> f64 {
    let wheelbase = (model.wheel[0][2] - model.wheel[2][2]).abs() as f64;
    let half = if wheelbase > 0.5 { wheelbase / 2.0 } else { 1.4 };
    half * eo_data::groundscale::vehicles()
}

/// How far into a tunnel's bore a car stands (metres in from the nearer
/// portal; infinite with no portal), when it does: only a car on a lane under
/// grade (`level < 0`, the levels the bores' chains carry) is looked up, at a
/// point a metre over its datum `y` (inside the bore's section, not on its
/// floor's edge: `StructureWorld::bore_at`). None without structures or bores,
/// and for every car at grade or on a deck.
pub fn in_bore(structures: Option<&eo_structures::StructureWorld>, level: i8, x: f64, y: f64, z: f64) -> Option<f64> {
    if level >= 0 {
        return None;
    }
    let s = structures?;
    if s.bores().is_empty() {
        return None;
    }
    s.bore_at(x, y + 1.0, z).map(|h| h.depth)
}

// For player cars only, the lamp switch normally occupies bits 20..28.
// In a bore the full 12 bits belong to distance. Pack the switch and four
// damage bits into the high byte of this car's opaque RGB paint instead.
// Pedestrians use that byte for fade. Emergency and turn flags stay put.
const PLAYER_DRIVEN: u32 = 1 << 20;
const PLAYER_MODES: [u32; 7] = [
    0, 1 << 23, 5 << 21, 6 << 21, 1 << 28,
    1 << 21, 1 << 22, // older low/high records without side lamps
];

/// The vehicle's original lamp word, with the bore marker retained for
/// automatic lamps. Mirrors eo-render lamp_flags.wgsl.
pub fn vehicle_lamp_flags(flags: u32, color: u32) -> u32 {
    if flags & crate::AGENT_IN_BORE == 0 {
        return flags;
    }
    let base = flags & ((1 << crate::BORE_DEPTH_SHIFT) - 1);
    let tag = color >> 24;
    if flags & crate::AGENT_PLAYER == 0 || tag & 128 == 0 || tag & 7 == 7 {
        return base;
    }
    base | PLAYER_DRIVEN | PLAYER_MODES[(tag & 7) as usize] | (((tag >> 3) & 15) << 24)
}

/// Apply or clear a portal depth on a vehicle record, including a repeated
/// update of the same car. A missing tunnel renderer uses the clearing path.
pub fn vehicle_bore(a: &mut GpuAgent, depth: Option<f64>) {
    if a.flags & crate::AGENT_IN_BORE != 0 {
        a.flags = vehicle_lamp_flags(a.flags, a.color) & !crate::AGENT_IN_BORE;
        if a.flags & PLAYER_DRIVEN != 0 {
            a.color |= 0xff00_0000;
        }
    }
    let Some(depth) = depth else { return };
    if a.flags & crate::AGENT_PLAYER != 0 && a.flags & PLAYER_DRIVEN != 0
        && a.color >> 24 == 255
        && let Some(mode) = PLAYER_MODES.iter().position(|&m| m == a.flags & 0x10e0_0000)
    {
        let tag = 128 | (((a.flags >> 24) & 15) << 3) | mode as u32;
        a.color = (a.color & 0x00ff_ffff) | (tag << 24);
    }
    a.flags = (a.flags & ((1 << crate::BORE_DEPTH_SHIFT) - 1)) | crate::bore_flags(depth);
}

pub fn mark_vehicle_in_bore(a: &mut GpuAgent, structures: Option<&eo_structures::StructureWorld>) {
    let depth = structures.filter(|s| !s.bores().is_empty())
        .and_then(|s| s.bore_at(a.pos[0] as f64, a.pos[1] as f64 + 1.0, a.pos[2] as f64))
        .map(|h| h.depth);
    vehicle_bore(a, depth);
}

#[cfg(test)]
#[test]
fn controlled_vehicle_bore_roundtrip_preserves_lights_depth_and_paint() {
    let paint = crate::hex_packed("#0fab52");
    let strobe = u32::from(eo_sim::output::FLAG_EMERGENCY_STROBE)
        | crate::AGENT_STROBE_PHASE | crate::AGENT_STROBE_KIND_MASK;
    for mode in PLAYER_MODES {
        for damage in 0..16 {
            for indicators in 0..4 {
                for flashing in [0, crate::AGENT_BLINK_ON] {
                    for other in [0, strobe, crate::CAR_EMPTY, 1 | 16] {
                        let flags = crate::AGENT_PLAYER | PLAYER_DRIVEN | mode | (damage << 24)
                            | (indicators << 2) | flashing | other;
                        let mut a = GpuAgent { flags, color: paint, clip: 0xfeed_face, ..Default::default() };
                        for d in [0., 0.25, 12.75, 1023.75, f64::INFINITY] {
                            vehicle_bore(&mut a, Some(d));
                            assert_eq!(vehicle_lamp_flags(a.flags, a.color), flags | crate::AGENT_IN_BORE);
                            assert_eq!(a.flags, (flags & 0x000f_ffff) | crate::bore_flags(d));
                            assert_eq!(a.color & 0xffffff, paint & 0xffffff);
                            assert_eq!(a.clip, 0xfeed_face);
                        }
                        vehicle_bore(&mut a, None);
                        assert_eq!((a.flags, a.color), (flags, paint));
                    }
                }
            }
        }
    }
    for flags in [0, strobe, crate::AGENT_PLAYER, crate::AGENT_PLAYER | crate::CAR_EMPTY] {
        for q in 0..=crate::BORE_DEPTH_MAX_Q {
            let mut a = GpuAgent { flags, color: paint, ..Default::default() };
            vehicle_bore(&mut a, Some(q as f64 / crate::BORE_DEPTH_QUANT));
            assert_eq!(vehicle_lamp_flags(a.flags, a.color), flags | crate::AGENT_IN_BORE);
            vehicle_bore(&mut a, None);
            assert_eq!((a.flags, a.color), (flags, paint));
        }
    }
}

/// The player's body or an uncontrolled extra. Player vehicles use
/// mark_vehicle_in_bore to preserve their lamp controls. Marked
/// `AGENT_IN_BORE` with its depth when a point a metre over its datum lies
/// inside a tunnel's bore. Nothing without bores.
pub fn mark_in_bore(a: &mut GpuAgent, structures: Option<&eo_structures::StructureWorld>) {
    let Some(s) = structures.filter(|s| !s.bores().is_empty()) else { return };
    if let Some(h) = s.bore_at(a.pos[0] as f64, a.pos[1] as f64 + 1.0, a.pos[2] as f64) {
        a.flags |= crate::bore_flags(h.depth);
    }
}

/// (`--crowd`, `Feeder::separate`) the people's bodies kept apart: a body is
/// a disc of this radius on the ground (Fruin's body ellipse, 0.61 x 0.46 m
/// with clothing, by its mean half axis), relaxed this many times a frame.
pub const BODY_RADIUS_M: f64 = 0.27;
/// (`--crowd`) Minimum horizontal distance from a building wall to a walker's
/// centre (Fruin's 0.61 m shoulder breadth half-axis plus arm-swing clearance),
/// keeping bodies clear of facades and foundation skirts.
pub const WALL_CLEARANCE_M: f64 = 0.40;

/// Exterior correction for a convex, closed ground-floor wall. Projecting
/// radially onto the offset polygon preserves continuity when two sides
/// exchange which one constrains the walker's motion.
pub struct PavilionWall {
    center: glam::DVec2,
    extent: glam::DVec2,
    // Outward normals divided by the offset support distance.
    planes: Vec<glam::DVec2>,
}

impl PavilionWall {
    pub fn new(ring: &[[f64; 2]]) -> Option<Self> {
        use glam::DVec2;
        if ring.len() < 3 { return None; }
        let center = ring.iter().map(|&p| DVec2::from_array(p)).sum::<DVec2>() / ring.len() as f64;
        if !center.is_finite() { return None; }
        let points: Vec<_> = ring.iter().map(|&p| DVec2::from_array(p) - center).collect();
        let extent = points.iter().fold(DVec2::ZERO, |r, p| r.max(p.abs()));
        let eps = 32. * f64::EPSILON * extent.max_element().max(1.);
        let mut planes = Vec::with_capacity(points.len());
        let mut inner = f64::INFINITY;
        let mut winding = 0.;
        for (i, &a) in points.iter().enumerate() {
            let mut normal = (points[(i + 1) % points.len()] - a).perp().try_normalize()?;
            let signed = normal.dot(a);
            if signed.abs() <= eps || signed * winding < 0. { return None; }
            winding = signed.signum();
            normal *= winding;
            let h = signed.abs();
            // A concavity or crossed ring cannot be represented by these
            // half planes. Leave the ordinary building check in charge.
            if points.iter().any(|&p| normal.dot(p) > h + eps) { return None; }
            inner = inner.min(h);
            planes.push(normal / (h + WALL_CLEARANCE_M));
        }
        // An expanded copy of the footprint encloses every offset edge,
        // including the joins, even at a sharp corner.
        Some(Self { center, extent: extent * (1. + WALL_CLEARANCE_M / inner), planes })
    }

    pub fn clear(&self, point: [f64; 2]) -> [f64; 2] {
        let mut d = glam::DVec2::from_array(point) - self.center;
        if d.abs().cmpgt(self.extent).any() || !d.is_finite() { return point; }
        if d.length_squared() <= f64::EPSILON {
            // The center has no preferred direction. Use a stable wall ray.
            d = self.planes[0].normalize() * (0.5 * WALL_CLEARANCE_M);
        }
        let k = self.planes.iter().fold(0.0f64, |best, &v| best.max(d.dot(v)));
        if k >= 1. || k <= 0. { point } else { (self.center + d / k).to_array() }
    }
}

/// One bird's own draws: bits 0..3 its plumage (`ag_plumage`: 1 blue-bar as
/// the model is painted, 2 checkered, 3 dark, 4 red, 5 pied), 4..11 a tone,
/// 12..19 a wing-beat phase, 16..23 a size.
pub(crate) fn bird_look(id: u32) -> u32 {
    let mut x = id.wrapping_mul(0x9E37_79B9);
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    // of a city flock: half blue-bar, three in ten checkered, then dark, red and pied
    let morph = match (u64::from(x) * 100) >> 32 {
        0..50 => 1,
        50..80 => 2,
        80..92 => 3,
        92..96 => 4,
        _ => 5,
    };
    (x & 0x00ff_fff0) | morph
}

#[cfg(test)]
mod bird_look_tests {
    /// A city flock's mix, and no two neighbours in it beating together.
    #[test]
    fn a_flock_is_mostly_blue_bar_and_checkered_and_not_in_step() {
        let looks: Vec<u32> = (0..4000).map(|k| super::bird_look(0x4000_0000 + k)).collect();
        let share = |m| looks.iter().filter(|&&l| l & 15 == m).count() as f64 / 4000.0;
        assert!((share(1) - 0.5).abs() < 0.04 && (share(2) - 0.3).abs() < 0.04 && share(3) > 0.08 && share(4) + share(5) < 0.12, "{:?}", (1..6).map(share).collect::<Vec<_>>());
        assert!(looks.windows(2).filter(|w| (w[0] >> 12 & 255) == (w[1] >> 12 & 255)).count() < 60);
    }
}

#[cfg(test)]
#[test]
fn crowd_relaxation_preserves_party_order_and_floor_contacts() {
    let ground = HeightSpan { bottom: 0., top: 1.7 };
    let deck = HeightSpan { bottom: 3., top: 4.7 };
    let contacts = CrowdContacts {
        heights: &[ground, ground, ground, deck, ground],
        anchored: &[true, false, false, false, false],
    };
    let mut pos = [[0., 0.], [0.2, 0.], [0.3, 0.], [0.2, 0.], [0.46, 0.]];
    space_walkers(&mut pos, &[7, 7, 0, 0, 0], &contacts);
    separate_bodies(&mut pos, &[], &contacts, |_, _| true);
    assert_eq!(pos[0], [0., 0.]);
    assert_eq!(pos[3], [0.2, 0.]);
    // The first stranger gets displaced again by the next one in the
    // same cell. Reversing visits swaps the two walkers' final positions.
    assert!((0.63..0.68).contains(&pos[1][0]));
    assert!(pos[4][0] > 1.45);
    assert!(pos[2][0] - pos[4][0] > 0.89);
}

#[cfg(test)]
#[test]
fn crowd_walls_validate_both_windings_and_guard_the_center() {
    let mut ring = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
    for _ in 0..2 {
        let wall = PavilionWall::new(&ring).unwrap();
        let limit = 1. + WALL_CLEARANCE_M;
        let center = wall.clear([0., 0.]);
        assert!(center.into_iter().all(f64::is_finite));
        assert!((center[0].abs().max(center[1].abs()) - limit).abs() < 1e-12);
        assert!(wall.clear([0.2, 0.2]).iter().all(|&x| (x - limit).abs() < 1e-12));
        assert_eq!(wall.clear([100., 0.1]), [100., 0.1]);
        ring.reverse();
    }
    ring[2] = [0., -0.3];
    assert!(PavilionWall::new(&ring).is_none());
    ring[2] = ring[1];
    assert!(PavilionWall::new(&ring).is_none());
}

const SEPARATE_ITERATIONS: usize = 4;
/// (`--crowd`) no two people in the same body within this of each other
/// when a walker first appears (its first `TWIN_DRAWS` keyed draws tried).
pub const TWIN_RADIUS_M: f64 = 30.0;
const TWIN_DRAWS: u32 = 8;
/// (`--people-variety`) Walkers who have come within this of their own double
/// take another body where nobody sees it happen.
pub const TWIN_NEAR_M: f64 = 12.0;
/// Farther than this a body changes unseen even in view.
const TWIN_UNSEEN_M: f32 = 70.0;
/// A person's height draw, in units of 4 %: even over +-1, or with
/// `--people-variety` normal (people_variety.rs).
fn height_shape(k: &str) -> f64 {
    let u = eo_sim::rng::keyed_random(k, "civilian-height");
    if crate::people_variety::on() {
        crate::people_variety::height_shape(u, eo_sim::rng::keyed_random(k, "civilian-height-2"))
    } else {
        u * 2.0 - 1.0
    }
}

/// A vehicle's footprint for the people standing clear of it, from its model
/// (its wheels and bounding sphere: the body's half length the larger of the
/// sphere's radius by this share, the sphere standing for the body's length
/// and height together, and the wheelbase's half plus a wheel; its half width
/// the wheels' track plus this share of a wheel's radius, the tyre and the
/// body over it).
const BODY_LENGTH_OF_RADIUS: f64 = 0.9;
const BODY_WIDTH_PAST_WHEEL: f64 = 0.6;

#[derive(Clone, Copy)]
struct HeightSpan {
    bottom: f32,
    top: f32,
}

impl HeightSpan {
    fn overlaps(self, other: Self) -> bool {
        self.bottom < other.top && other.bottom < self.top
    }
}

#[derive(Default)]
struct CrowdContacts<'a> {
    heights: &'a [HeightSpan],
    anchored: &'a [bool],
}

impl CrowdContacts<'_> {
    // At an edge the person with room to move makes up the other's share.
    fn shares(&self, i: usize, j: usize) -> Option<(f64, f64)> {
        if !self.heights.is_empty() && !self.heights[i].overlaps(self.heights[j]) {
            return None;
        }
        match (self.anchored.get(i), self.anchored.get(j)) {
            (Some(true), Some(true)) => None,
            (Some(true), _) => Some((0., 1.)),
            (_, Some(true)) => Some((1., 0.)),
            _ => Some((0.5, 0.5)),
        }
    }
}

/// Contact inputs in the same order as the feed's walker slots.
#[derive(Default)]
struct CrowdFrame {
    vehicles: Vec<VehicleFootprint>,
    heights: Vec<HeightSpan>,
    parties: Vec<u64>,
    /// (`--npc-life`) The walkers inside a walkable interior, by index: kept
    /// out of no building and not re-grounded. Empty without it.
    interior: Vec<usize>,
}

impl CrowdFrame {
    fn add_walker(&mut self, lib: &Library, walker: Walker, feet_y: f32, party: u64, inside: bool) {
        let height = lib.meta.family_heights.get(walker.pool).copied()
            .unwrap_or(crate::gait::REFERENCE_HEIGHT_M as f32);
        self.heights.push(HeightSpan { bottom: feet_y, top: feet_y + height * walker.scale });
        self.parties.push(party);
        if inside {
            self.interior.push(self.heights.len() - 1);
        }
    }
}

#[derive(Clone, Copy)]
struct VehicleFootprint {
    x: f64,
    z: f64,
    forward: [f64; 2],
    half_length: f64,
    half_width: f64,
    height: HeightSpan,
}

impl VehicleFootprint {
    fn local(&self, p: [f64; 2]) -> [f64; 2] {
        let [s, c] = self.forward;
        let (dx, dz) = (p[0] - self.x, p[1] - self.z);
        [dx * s + dz * c, dx * c - dz * s]
    }

    fn contains(&self, p: [f64; 2]) -> bool {
        let [forward, right] = self.local(p);
        forward.abs() < self.half_length + BODY_RADIUS_M && right.abs() < self.half_width + BODY_RADIUS_M
    }

    /// Project the local chassis box about the same datum and orientation as the drawn car.
    fn from_chassis(min: glam::Vec3, max: glam::Vec3, pos: [f32; 3], rot: Quat, lane: [f64; 2]) -> Self {
        use glam::{Vec2, Vec3};
        let scale = eo_data::groundscale::vehicles() as f32;
        let center = Vec3::from_array(pos) + rot * ((max + min) * (0.5 * scale));
        let half = (max - min) * (0.5 * scale);
        let forward = rot * Vec3::Z;
        let heading = Vec2::new(forward.x, forward.z).try_normalize()
            .unwrap_or_else(|| Vec2::new(lane[0] as f32, lane[1] as f32));
        let inverse = rot.conjugate();
        let extent = |axis: Vec3| (inverse * axis).abs().dot(half);
        let half_y = extent(Vec3::Y);
        Self {
            x: center.x.into(), z: center.z.into(), forward: heading.to_array().map(f64::from),
            half_length: extent(Vec3::new(heading.x, 0., heading.y)).into(),
            half_width: extent(Vec3::new(heading.y, 0., -heading.x)).into(),
            height: HeightSpan { bottom: center.y - half_y, top: center.y + half_y },
        }
    }
}

/// (`--people-space`, with `--crowd`) the room each person keeps from the
/// others: Fruin's no-touch zone (Pedestrian Planning and Design, 1971: a
/// waiting pedestrian keeps a circle of 0.3-0.45 m radius free of others
/// where the space allows, the touch zone being under 0.3 m), its outer
/// radius, so strangers stand and pass 0.9 m apart centre to centre, about
/// half a metre between shoulders, and a dense spot settles between that and
/// the bodies' own breadth.
pub const PERSONAL_RADIUS_M: f64 = 0.45;
/// (`--people-space`) Minimum arm/elbow-clear spacing (m) between members of
/// the same social group (`< GROUP_ABREAST_M = 0.75 m` so normal abreast pairs
/// keep their exact formation, while compressed standing/turning pairs never
/// clip elbows through a companion's torso).
pub const PARTY_MIN_SPACE_M: f64 = 0.72;
/// Minimum vertical headroom (m) required for a pedestrian to stand beneath an
/// overhead walkable deck (`Decks`). Any walkable paving slab (`waterfront:quay-fill`,
/// `plaza-paving`, `ferry-building:floor`) sitting within this height above
/// lower terrain/verge buries the lower surface and lifts the walker cleanly
/// onto its top so no pedestrian sinks knee- or waist-deep in solid concrete.
pub const DECK_HEADROOM_M: f64 = 2.0;
/// `keep_personal_space`'s relaxation passes a frame (Gauss-Seidel: each
/// pair's correction applied at once, so a clump spreads in a few passes).
const PERSONAL_ITERATIONS: usize = 8;

static PERSONAL_SPACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--people-space`: the feed keeps each person's personal room
/// (`keep_personal_space`) before it keeps the bodies apart (`separate`,
/// with `--crowd`). Off, the bodies are kept apart as before.
pub fn set_personal_space(on: bool) {
    PERSONAL_SPACE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn personal_space() -> bool {
    PERSONAL_SPACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--people-space`) Keep the people's personal room: each walker a disc of
/// `PERSONAL_RADIUS_M`, every overlapping pair pushed apart along the line
/// between them by half the overlap each (position-based dynamics,
/// `PERSONAL_ITERATIONS` Gauss-Seidel passes over a grid of the discs'
/// diameter). Positions in `pos` in place; deterministic in the input order.
/// `separate` follows it (the bodies and the vehicles).
pub fn keep_personal_space(pos: &mut [[f64; 2]]) {
    keep_personal_space_with(pos, &[]);
}

/// `keep_personal_space`, with each walker's social group (`party`, one a
/// walker; 0 for none, else the same nonzero value for a group's members,
/// `--people-groups`): members of one group keep their own formation's
/// spacing (eo-sim `GROUP_ABREAST_M`, `GROUP_TALK_GAP_M`), inside a stranger's
/// no-touch zone, so only strangers are kept to it. An empty `party` is
/// `keep_personal_space`.
pub fn keep_personal_space_with(pos: &mut [[f64; 2]], party: &[u64]) {
    space_walkers(pos, party, &CrowdContacts::default());
}

/// Keep a single link per walker. Reverse insertion preserves the old
/// ascending order within each cell, including coincident bodies. Reuse both
/// allocations across passes while their positions change.
struct WalkerGrid {
    first: HashMap<(i32, i32), usize>,
    next: Vec<Option<usize>>,
    dense: Vec<usize>,
    origin: (i32, i32),
    width: usize,
    height: usize,
}

impl WalkerGrid {
    fn new(n: usize) -> Self {
        Self {
            first: HashMap::new(),
            next: vec![None; n],
            dense: Vec::new(),
            origin: (0, 0),
            width: 0,
            height: 0,
        }
    }

    fn fill(&mut self, pos: &[[f64; 2]], cell: impl Fn([f64; 2]) -> (i32, i32)) {
        let (mut x0, mut z0) = (i32::MAX, i32::MAX);
        let (mut x1, mut z1) = (i32::MIN, i32::MIN);
        for &p in pos {
            let (x, z) = cell(p);
            x0 = x0.min(x);
            z0 = z0.min(z);
            x1 = x1.max(x);
            z1 = z1.max(z);
        }
        let width = u64::from(x1.abs_diff(x0)) + 1;
        let height = u64::from(z1.abs_diff(z0)) + 1;
        let area = width.saturating_mul(height);
        // A crowded block fits a small array. Sparse walkers may be miles apart.
        let limit = pos.len().saturating_mul(64).min(isize::MAX as usize / size_of::<usize>());
        if area <= limit as u64 {
            self.origin = (x0, z0);
            self.width = width as usize;
            self.height = height as usize;
            self.dense.clear();
            self.dense.resize(area as usize, usize::MAX);
            for (i, &p) in pos.iter().enumerate().rev() {
                let (x, z) = cell(p);
                let slot = z.abs_diff(z0) as usize * self.width + x.abs_diff(x0) as usize;
                let first = std::mem::replace(&mut self.dense[slot], i);
                self.next[i] = (first != usize::MAX).then_some(first);
            }
        } else {
            self.width = 0;
            self.first.clear();
            self.first.reserve(pos.len());
            for (i, &p) in pos.iter().enumerate().rev() {
                self.next[i] = self.first.insert(cell(p), i);
            }
        }
    }

    fn occupants(&self, cell: (i32, i32)) -> impl Iterator<Item = usize> + '_ {
        let head = if self.width == 0 {
            self.first.get(&cell).copied()
        } else {
            let x = cell.0.wrapping_sub(self.origin.0) as u32 as usize;
            let z = cell.1.wrapping_sub(self.origin.1) as u32 as usize;
            if x >= self.width || z >= self.height {
                None
            } else {
                let first = self.dense[z * self.width + x];
                (first != usize::MAX).then_some(first)
            }
        };
        std::iter::successors(head, |&i| self.next[i])
    }
}

#[cfg(test)]
#[test]
fn walker_grid_preserves_order_across_dense_and_sparse_passes() {
    let mut grid = WalkerGrid::new(5);
    let cell = |[x, z]: [f64; 2]| (x as i32, z as i32);
    let dense = [[-2., -1.], [-1., 0.], [-2., -1.], [-2., 0.], [-2., -1.]];
    grid.fill(&dense, cell);
    assert_eq!(grid.width, 2);
    assert!(grid.occupants((-2, -1)).eq([0, 2, 4]));
    // Crossing a row boundary must not alias a cell in the next or previous row.
    for outside in [(0, -1), (-3, 0), (-2, -2), (-1, 1), (-2, i32::MAX), (i32::MIN, -1)] {
        assert_eq!(grid.occupants(outside).next(), None);
    }

    let lo = f64::from(i32::MIN);
    let hi = f64::from(i32::MAX);
    let sparse = [[lo, lo], [hi, hi], [hi, hi], [lo, lo], [lo, lo]];
    grid.fill(&sparse, cell);
    assert_eq!(grid.width, 0);
    assert!(grid.occupants((i32::MIN, i32::MIN)).eq([0, 3, 4]));
    assert!(grid.occupants((i32::MAX, i32::MAX)).eq([1, 2]));
    assert_eq!(grid.occupants((-2, -1)).next(), None);

    grid.fill(&[[hi, lo], [hi - 1., lo], [hi, lo], [hi, lo], [hi - 1., lo]], cell);
    assert_eq!(grid.width, 2);
    assert!(grid.occupants((i32::MAX, i32::MIN)).eq([0, 2, 3]));
    assert!(grid.occupants((i32::MAX - 1, i32::MIN)).eq([1, 4]));
    assert_eq!(grid.occupants((i32::MIN, i32::MIN)).next(), None);
    assert_eq!(grid.occupants((i32::MAX, i32::MAX)).next(), None);
}

fn space_walkers(pos: &mut [[f64; 2]], party: &[u64], contacts: &CrowdContacts) {
    let n = pos.len();
    let same = |i: usize, j: usize| party.len() == n && party[i] != 0 && party[i] == party[j];
    let r2 = 2.0 * PERSONAL_RADIUS_M;
    let cell = |p: [f64; 2]| ((p[0] / r2).floor() as i32, (p[1] / r2).floor() as i32);
    let mut grid = WalkerGrid::new(n);
    for _ in 0..PERSONAL_ITERATIONS {
        grid.fill(pos, cell);
        let mut any = false;
        for i in 0..n {
            let (cx, cz) = cell(pos[i]);
            for gx in cx - 1..=cx + 1 {
                for gz in cz - 1..=cz + 1 {
                    for j in grid.occupants((gx, gz)) {
                        if j <= i {
                            continue;
                        }
                        let min_gap = if same(i, j) { PARTY_MIN_SPACE_M } else { r2 };
                        let (dx, dz) = (pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]);
                        let d = dx.hypot(dz);
                        if d >= min_gap {
                            continue;
                        }
                        let (ux, uz) = if d > 1e-6 { (dx / d, dz / d) } else { let a = (i * 7 + j * 13) as f64; (a.cos(), a.sin()) };
                        let Some((wi, wj)) = contacts.shares(i, j) else { continue };
                        let overlap = min_gap - d;
                        pos[i][0] -= ux * overlap * wi;
                        pos[i][1] -= uz * overlap * wi;
                        pos[j][0] += ux * overlap * wj;
                        pos[j][1] += uz * overlap * wj;
                        any = true;
                    }
                }
            }
        }
        if !any {
            break;
        }
    }
}

/// (`--crowd`) Push any walker inside a building footprint or closer than
/// `clearance` to a wall out into the open (`BuildingIndex::push_outside`).
pub fn keep_out_of_buildings(pos: &mut [[f64; 2]], buildings: &eo_street::BuildingIndex, clearance: f64) {
    for p in pos.iter_mut() {
        if let Some(q) = buildings.push_outside(p[0], p[1], clearance) {
            *p = q;
        }
    }
}

/// (`--crowd`) Keep the people's bodies apart and out of the vehicles: each
/// walker a disc of `BODY_RADIUS_M`, every overlapping pair pushed apart
/// along the line between them by half the overlap each (position-based
/// dynamics, `SEPARATE_ITERATIONS` Jacobi passes over a 1 m grid), a walker
/// inside a vehicle's footprint (`cars`: x, z, heading sin and cos, half
/// length and width) pushed out across its nearest side. The simulation does
/// not see the bodies (its walkers are lines' offsets, as the JS ambient pool,
/// whose separation lived in a physics bridge not ported), so this is where
/// they get their room. Positions in `pos` in place; deterministic in the
/// input order.
pub fn separate(pos: &mut [[f64; 2]], cars: &[(f64, f64, f64, f64, f64, f64)]) {
    let footprints: Vec<_> = cars.iter().map(|&(x, z, sin, cos, half_length, half_width)| VehicleFootprint {
        x, z, forward: [sin, cos], half_length, half_width,
        height: HeightSpan { bottom: f32::NEG_INFINITY, top: f32::INFINITY },
    }).collect();
    separate_bodies(pos, &footprints, &CrowdContacts::default(), |_, _| true);
}

fn separate_bodies(pos: &mut [[f64; 2]], cars: &[VehicleFootprint], contacts: &CrowdContacts, can_reach: impl Fn(usize, [f64; 2]) -> bool) {
    let n = pos.len();
    if n == 0 {
        return;
    }
    let r2 = 2.0 * BODY_RADIUS_M;
    let cell = |p: [f64; 2]| ((p[0] / r2).floor() as i32, (p[1] / r2).floor() as i32);
    let mut push = vec![[0.0f64; 2]; n];
    let mut grid = WalkerGrid::new(n);
    for _ in 0..SEPARATE_ITERATIONS {
        grid.fill(pos, cell);
        push.iter_mut().for_each(|d| *d = [0.0; 2]);
        let mut any = false;
        for i in 0..n {
            let (cx, cz) = cell(pos[i]);
            for gx in cx - 1..=cx + 1 {
                for gz in cz - 1..=cz + 1 {
                    for j in grid.occupants((gx, gz)) {
                        if j <= i {
                            continue;
                        }
                        let (dx, dz) = (pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]);
                        let d = dx.hypot(dz);
                        if d >= r2 {
                            continue;
                        }
                        // coincident bodies part along a direction fixed by their order
                        let (ux, uz) = if d > 1e-6 { (dx / d, dz / d) } else { let a = (i * 7 + j * 13) as f64; (a.cos(), a.sin()) };
                        let Some((wi, wj)) = contacts.shares(i, j) else { continue };
                        let overlap = r2 - d;
                        push[i][0] -= ux * overlap * wi;
                        push[i][1] -= uz * overlap * wi;
                        push[j][0] += ux * overlap * wj;
                        push[j][1] += uz * overlap * wj;
                        any = true;
                    }
                }
            }
        }
        for i in 0..n {
            pos[i][0] += push[i][0];
            pos[i][1] += push[i][1];
        }
        if !any {
            break;
        }
    }
    if cars.is_empty() {
        return;
    }
    // Include nearby people who could already occupy a chassis exit.
    const CAR_CELL: f64 = 8.0;
    let car_cell = |p: [f64; 2]| ((p[0] / CAR_CELL).floor() as i32, (p[1] / CAR_CELL).floor() as i32);
    let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    let mut nearby: Vec<Vec<usize>> = Vec::new();
    for (k, c) in cars.iter().enumerate() {
        let reach = (c.half_length + BODY_RADIUS_M).hypot(c.half_width + BODY_RADIUS_M) + 2. * BODY_RADIUS_M;
        for gx in ((c.x - reach) / CAR_CELL).floor() as i32..=((c.x + reach) / CAR_CELL).floor() as i32 {
            for gz in ((c.z - reach) / CAR_CELL).floor() as i32..=((c.z + reach) / CAR_CELL).floor() as i32 {
                grid.entry((gx, gz)).or_default().push(k as u32);
            }
        }
    }
    for i in 0..pos.len() {
        let mut p = pos[i];
        if contacts.anchored.get(i) == Some(&true) { continue; }
        let Some(list) = grid.get(&car_cell(p)) else { continue };
        for &k in list {
            let car = cars[k as usize];
            if !contacts.heights.is_empty() && !contacts.heights[i].overlaps(car.height) { continue; }
            let [s, c] = car.forward;
            // body frame: forward (sin, cos), right (cos, -sin)
            let [lf, lr] = car.local(p);
            let (ef, er) = (car.half_length + BODY_RADIUS_M - lf.abs(), car.half_width + BODY_RADIUS_M - lr.abs());
            if ef <= 0.0 || er <= 0.0 {
                continue;
            }
            if nearby.is_empty() {
                nearby.resize_with(cars.len(), Vec::new);
                for (j, &person) in pos.iter().enumerate() {
                    if let Some(ids) = grid.get(&car_cell(person)) {
                        for &id in ids { nearby[id as usize].push(j); }
                    }
                }
            }
            // Try the nearest face first. At a raised platform its outside
            // edge may have no floor, while the opposite side is accessible.
            let width = car.half_width + BODY_RADIUS_M;
            let length = car.half_length + BODY_RADIUS_M;
            let mut exits = [(width - lr, c, -s, length), (width + lr, -c, s, length),
                (length - lf, s, c, width), (length + lf, -s, -c, width)];
            exits.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (distance, ux, uz, half_face) in exits {
                let candidate = [p[0] + distance * ux, p[1] + distance * uz];
                let tangent = [-uz, ux];
                let along = (candidate[0] - car.x) * tangent[0] + (candidate[1] - car.z) * tangent[1];
                let neighbours = nearby[k as usize].iter().copied()
                    .filter(|&j| i != j && (contacts.heights.is_empty() || contacts.heights[i].overlaps(contacts.heights[j])))
                    .map(|j| pos[j]);
                let reachable = |point| {
                    if let Some(ids) = grid.get(&car_cell(point)) {
                        for &id in ids {
                            let other = cars[id as usize];
                            if id != k && (contacts.heights.is_empty() || contacts.heights[i].overlaps(other.height)) && other.contains(point) {
                                return false;
                            }
                        }
                    }
                    can_reach(i, point)
                };
                if let Some(exit) = vacant_exit(candidate, tangent, [-half_face - along, half_face - along], neighbours, reachable) {
                    if car_cell(p) != car_cell(exit) && let Some(ids) = grid.get(&car_cell(exit)) {
                        for &id in ids {
                            let people = &mut nearby[id as usize];
                            if !people.contains(&i) { people.push(i); }
                        }
                    }
                    p = exit;
                    pos[i] = exit;
                    break;
                }
            }
        }
    }
}

/// Find room along this chassis face for the walker's disc. Each nearby person
/// excludes an interval on the face. Test the nearest point in each open gap
/// against the floor before committing either person's position.
fn vacant_exit(point: [f64; 2], tangent: [f64; 2], [lo, hi]: [f64; 2],
    neighbours: impl Iterator<Item = [f64; 2]>, can_reach: impl Fn([f64; 2]) -> bool) -> Option<[f64; 2]> {
    let diameter = 2. * BODY_RADIUS_M;
    let mut occupied = Vec::new();
    for other in neighbours {
        let (dx, dz) = (other[0] - point[0], other[1] - point[1]);
        let normal = dx * tangent[1] - dz * tangent[0];
        if normal.abs() >= diameter { continue; }
        let along = dx * tangent[0] + dz * tangent[1];
        let radius = (diameter * diameter - normal * normal).sqrt();
        if along + radius > lo && along - radius < hi {
            occupied.push((along - radius, along + radius));
        }
    }
    if occupied.is_empty() { return can_reach(point).then_some(point); }
    occupied.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut gaps = Vec::new();
    let mut left = lo;
    for (start, end) in occupied {
        if left <= start { gaps.push(0.0_f64.clamp(left, start)); }
        left = left.max(end);
    }
    if left <= hi { gaps.push(0.0_f64.clamp(left, hi)); }
    gaps.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    gaps.into_iter().map(|s| [point[0] + tangent[0] * s, point[1] + tangent[1] * s])
        .find(|&p| can_reach(p))
}

/// Turn signals blink at 1.5 Hz (CA Vehicle Code 24952: 60-120 flashes a minute).
pub const BLINK_HZ: f64 = 1.5;
/// Emergency lightbar strobe alternation cadence (~5 Hz, CPU clock).
pub const STROBE_HZ: f64 = 5.0;
/// Steer is limited to the catalogue's arcade lock.
pub const MAX_STEER_RAD: f32 = 0.6;

/// Pack `eo_sim::output::AgentInstance::flags` into `GpuAgent::flags`:
/// strips structure level (`FLAG_LEVEL_MASK`) and `FLAG_SURFACE_Y`, preserves all live
/// vehicle lamp bits (`FLAG_BRAKING`, `FLAG_STOPPED`, `FLAG_TURN_LEFT/RIGHT`/`FLAG_HAZARDS`,
/// `FLAG_REVERSE`, `FLAG_HEADLAMPS`, `FLAG_EMERGENCY_STROBE`, `FLAG_PARKED`, `FLAG_HORN`),
/// and writes `AGENT_BLINK_ON`, `AGENT_STROBE_PHASE`, `AGENT_STROBE_KIND`, `AGENT_CORRIDOR`,
/// and `bore_flags` into their disjoint bit ranges.
pub fn pack_vehicle_gpu_flags(
    inst_flags: u16,
    kind: u16,
    blink_on: bool,
    strobe_phase: bool,
    bore: Option<f64>,
    corridor: bool,
    incident_fx: u8,
) -> u32 {
    let mut flags = (inst_flags & !(FLAG_LEVEL_MASK | FLAG_SURFACE_Y)) as u32;
    if blink_on && inst_flags & (FLAG_TURN_LEFT | FLAG_TURN_RIGHT) != 0 {
        flags |= AGENT_BLINK_ON;
    }
    if incident_fx & eo_sim::output::INCIDENT_FX_SMOKE != 0 {
        flags |= crate::AGENT_INCIDENT_SMOKE;
    }
    if incident_fx & eo_sim::output::INCIDENT_FX_DEBRIS != 0 {
        flags |= crate::AGENT_INCIDENT_DEBRIS;
    }
    if inst_flags & FLAG_EMERGENCY_STROBE != 0 {
        if strobe_phase {
            flags |= AGENT_STROBE_PHASE;
        }
        let strobe_kind: u32 = match kind {
            KIND_POLICE => 0,
            KIND_AMBULANCE => 1,
            KIND_TOW_TRUCK => 2,
            _ => 3,
        };
        flags |= strobe_kind << AGENT_STROBE_KIND_SHIFT;
    }
    if corridor {
        flags |= crate::AGENT_CORRIDOR;
    }
    if let Some(depth) = bore {
        flags |= crate::bore_flags(depth);
    }
    flags
}

#[derive(Clone, Copy)]
struct Car {
    kind: u16,
    /// (`--npc-life`) a resident's car's body class; `Auto` for traffic.
    body_hint: VehicleBodyHint,
    model: u32,
    color: u32,
    wheel_radius: f64,
    half_base: f64,
    heading: f32,
    time: f64,
    steer: f32,
}

#[derive(Clone, Copy)]
struct Walker {
    model: u32,
    /// Stable clothing code, before the visibility fade.
    outfit: u32,
    scale: f32,
    offset: f32,
    /// its place in the people pool, its walk.
    pool: usize,
    /// (`--people-unique`) the code it is drawn with, where `outfit` has a twin about.
    look: u32,
    motion: crate::motion::WalkerMotion,
    /// (`--people-gait`) unified biomechanical locomotion state.
    loco: crate::locomotion::LocomotionState,
    /// (`--crowd`) where it was last drawn and when (the no-twin rule, the cleanup).
    at: [f64; 2],
    support_y: Option<f64>,
    seen: f64,
    /// (`--npc-fade`) simulation time when this walker entered the visible population.
    first_seen: f64,
    /// (`--npc-life`) visually smoothed body yaw (rad), ground speed (m/s), and gentle turn bank (rad).
    vis_yaw: Option<f32>,
    vis_speed: Option<f32>,
    vis_bank: f32,
}

/// Local traffic bodies keyed by region and simulation id, or top bit plus corridor id.
pub type TrafficPoses = HashMap<u64, ([f32; 3], [f32; 4], f32)>;

/// A vehicle simulation identity and its draw instance in this particular feed result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VehicleSlot {
    pub id: u64,
    pub index: usize,
}

/// `DamageMark::kind`: an entry of the car's crash record (a hit over the bumper threshold).
pub const MARK_SCUFF: u32 = 0;
/// `DamageMark::kind`: a settled dent.
pub const MARK_DENT: u32 = 1;

/// One crash mark on a drawn car (`--car-damage`, CM11; eo-player damage.rs), in a side list
/// beside the cars' `GpuAgent`s, which have no room for it: the car's draw instance, then the
/// mark in the car's own frame (the drawn model's: datum on the road under its centre, +x
/// left, +y up, +z forward, m). Built from the record by car id; empty when off. The dented
/// and scuffed cars' blocks carry them to the fragment stage (eo-render agents_marks.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DamageMark {
    /// The car's draw instance (`VehicleSlot::index`).
    pub instance: u32,
    /// `MARK_SCUFF` or `MARK_DENT`.
    pub kind: u32,
    pub point: [f32; 3],
    /// A dent's crush at its centre, m (0 for a scuff).
    pub depth_m: f32,
    /// The unit direction it pushed the car.
    pub dir: [f32; 3],
    /// A dent's footprint radius; a scuff's half length across the face (half the width of a
    /// dent of the same hit; 0 when none), m.
    pub radius_m: f32,
    /// A scuff: the pair's loss; a dent: this car's share, J.
    pub energy_j: f32,
    /// A dent's crush zone, m (`crash_marks::Dent::zone_m`; 0 for a scuff).
    pub zone_m: f32,
    /// A scuff: how far the other surface slid across the car (`DamageHit::slide`), m; its
    /// scratches run along it.
    pub slide: [f32; 3],
    /// A scuff: the other car's paint as it is drawn (`GpuAgent::color`'s sRGB bytes) in the
    /// low 24 bits, bit 24 set; 0: none known (the fixed world, or a car not drawn).
    pub paint: u32,
}

/// `DamageMark::paint` of a car drawn in `color` (`GpuAgent::color`).
pub fn mark_paint(color: u32) -> u32 {
    (color & 0x00ff_ffff) | 1 << 24
}

/// Both indices belong to the same publication, before draw-list filtering.
#[derive(Clone, Copy, Debug)]
pub struct HeldSlot {
    pub index: usize,
    pub kind: HeldPropKind,
    pub live: bool,
}

/// A simulation identity and its draw instance in this particular feed result.
#[derive(Clone, Copy, Debug)]
pub struct WalkerSlot {
    pub held: Option<HeldSlot>,
    pub action: Option<eo_sim::activities::Performance>,
    pub id: u64,
    pub index: usize,
    /// Route target before cosmetic crowd separation.
    pub feet: [f32; 3],
    pub style: usize,
    pub phase: f32,
    pub stride_m: f32,
}

impl WalkerSlot {
    /// Sample the same socket as the feed after physics changes the stride
    /// or a filtered list switches a live actor to the baked pose.
    pub fn baked_prop(&self, lib: &Library, body: &GpuAgent) -> Option<GpuAgent> {
        let held = self.held?;
        if let Some(action) = self.action {
            return person_held_phone_instance(lib, body, visit_motion(action.pose)?);
        }
        crate::props::emit_handheld_prop(lib, body, held.kind, None, body.pos[1])
    }
}

/// One drawn companion dog in `FeedOutput::agents`, paired with its owner and
/// leash slice so `eo-player::dog_contact::DogBodies` can simulate its rigid body
/// and keep the visual leash attached to its physical collar.
#[derive(Clone, Copy, Debug)]
pub struct DogSlot {
    /// Stable identity `((region as u64) << 32) | walker_id as u64`.
    pub id: u64,
    /// Owner's `WalkerSlot::id` (0 if unowned / unknown).
    pub owner_id: u64,
    /// Index of the dog `GpuAgent` in `FeedOutput::agents`.
    pub index: usize,
    /// Index of the owner `GpuAgent` in `FeedOutput::agents` (`usize::MAX` if none).
    pub owner_index: usize,
    /// First leash segment index in `FeedOutput::agents`, and segment count (0 = no leash).
    pub leash_start: usize,
    pub leash_count: u8,
    /// Route/simulation feet position.
    pub feet: [f32; 3],
    /// Owner right hand world position (leash anchor), if leashed.
    pub owner_hand: Option<[f32; 3]>,
    /// Owner horizontal velocity (m/s) for taut-leash relative velocity damping.
    pub owner_vel: [f32; 3],
    /// Collar attachment offset relative to the dog's feet in local space (already scaled).
    pub collar_offset: [f32; 3],
    /// Taut leash length in metres (already scaled).
    pub leash_length: f32,
    /// Current locomotion loop stride in metres (already scaled).
    pub stride_m: f32,
    pub phase: f32,
    pub running: bool,
    pub action_in_place: bool,
    pub heading: f32,
    pub speed: f32,
}

/// (`FeedLifeConfig::skinned_dogs`) A dog the walkers' pass found, drawn
/// after it once its owner's body is placed.
#[derive(Clone, Copy, Debug)]
struct PendingDog {
    key: (usize, u32),
    owner: (usize, u32),
    pos: [f32; 3],
    heading: f32,
    speed: f32,
    /// (`--npc-life` dogs) what the sim has it doing beyond walking (None: walking as before).
    state: Option<eo_sim::output::DogState>,
    /// The region's origin (the state's target and marks are relative to it).
    origin: [f64; 2],
}

/// (`FeedLifeConfig::skinned_dogs`) A dog's legs: where it is in its walk
/// or run loop, whether it runs, and when it was last drawn.
#[derive(Clone, Copy, Debug, Default)]
struct DogGait {
    time: f64,
    phase: f64,
    running: bool,
}

/// (`FeedLifeConfig::skinned_dogs`) A drawn dog's clip and where it is in
/// it, for its sounds (eo-app hands them to eo-audio `animals`, which plays
/// each paw, bark and the rest when the clip reaches it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DogSound {
    /// Stable while the dog lives.
    pub key: u64,
    /// Its feet, m.
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    /// Its clip, an index into [`DOG_SOUND_CLIPS`].
    pub clip: u8,
    /// Seconds into the clip (a loop's wrap back to 0).
    pub t: f32,
    /// A loop's length, s; 0 for a clip played once.
    pub len: f32,
    /// Its walk weight (how much its steps sound), 0..1.
    pub weight: f32,
}

/// The bulldog's clips as [`DogSound::clip`] numbers them (eo-audio
/// `animals::DOG_CLIPS`, the same order).
pub const DOG_SOUND_CLIPS: [&str; 9] = ["Idle", "Walk", "Run", "Crouch", "Bark", "Pee", "Poop", "Flip", "SlideDown"];

fn dog_sound_clip(name: &str) -> u8 {
    DOG_SOUND_CLIPS.iter().position(|c| *c == name).unwrap_or(0) as u8
}

/// A dog breaks into its run above this speed and drops back to its walk
/// below `DOG_WALK_BELOW` (m/s) when its clips give no speeds of their own
/// (`dog_gait_speeds`).
pub const DOG_RUN_ABOVE: f32 = 2.1;
pub const DOG_WALK_BELOW: f32 = 1.9;

/// The speeds (m/s) a dog breaks into its run above and drops back to its
/// walk below: 10 % either side of the geometric mean of the two clips' own
/// speeds (each loop's stride over its length, at the instance scale), so
/// each clip plays near the pace it was made at (the bulldog's walk carries
/// it 0.41 m/s, its run 1.43 m/s: it trots beside a walking owner). Without
/// two distinct speeds, `DOG_RUN_ABOVE` and `DOG_WALK_BELOW`.
pub fn dog_gait_speeds(walk: &crate::creatures::Loop, run: &crate::creatures::Loop, scale: f32) -> (f32, f32) {
    let v = |l: &crate::creatures::Loop| l.stride_m * scale / l.seconds.max(1e-3);
    let (vw, vr) = (v(walk), v(run));
    if vw > 0.05 && vr > 1.2 * vw {
        let mid = (vw * vr).sqrt();
        (1.1 * mid, 0.9 * mid)
    } else {
        (DOG_RUN_ABOVE, DOG_WALK_BELOW)
    }
}
/// The leash, hand to collar (m, real size; a common 6 ft lead), its
/// segments and its webbing's half thickness.
pub const LEASH_M: f32 = 1.8;
pub const LEASH_SEGMENTS: usize = 8;
pub const LEASH_RADIUS_M: f32 = 0.006;

/// The points of a leash from `hand` to `collar`, `length` long, hanging in
/// a parabola whose drawn length is the leash's (its sag found by bisection;
/// straight when the span is the length or more), never below `floor`.
pub fn leash_points(hand: glam::Vec3, collar: glam::Vec3, length: f32, floor: f32) -> [glam::Vec3; LEASH_SEGMENTS + 1] {
    let at = |sag: f32| -> [glam::Vec3; LEASH_SEGMENTS + 1] {
        std::array::from_fn(|i| {
            let t = i as f32 / LEASH_SEGMENTS as f32;
            hand.lerp(collar, t) - glam::Vec3::Y * (4.0 * sag * t * (1.0 - t))
        })
    };
    let drawn = |p: &[glam::Vec3; LEASH_SEGMENTS + 1]| p.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
    let mut p = at(0.0);
    if drawn(&p) < length {
        let (mut lo, mut hi) = (0.0f32, length);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if drawn(&at(mid)) < length { lo = mid } else { hi = mid }
        }
        p = at(lo);
    }
    for q in &mut p {
        q.y = q.y.max(floor);
    }
    p
}

/// A leash's segments as stretched instances of the leash model (eo-agents
/// `CREATURE_STRETCH`: its steer the segment's length, its scale its thickness).
pub fn leash_instances(model: u32, points: &[glam::Vec3], radius: f32, flags: u32, out: &mut Vec<GpuAgent>) {
    for w in points.windows(2) {
        let v = w[1] - w[0];
        let len = v.length();
        if len < 1e-4 {
            continue;
        }
        out.push(GpuAgent {
            pos: w[0].to_array(),
            model,
            rot: Quat::from_rotation_arc(glam::Vec3::Z, v / len).to_array(),
            color: 0xffffffff,
            flags: crate::AGENT_PLAYER | flags,
            steer: len,
            scale: radius,
            ..Default::default()
        });
    }
}

/// How long a dog's puddle stays on the pavement, and its droppings before
/// the owner has bagged them (s after the mark was left).
pub const DOG_PUDDLE_S: f64 = 40.0;
pub const DOG_DROPPINGS_S: f64 = 20.0;

/// How an action's clip plays: on repeat, once (held at its end), or into
/// the pose at a point of the clip and held there while the action lasts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ClipPlay {
    Repeat,
    Once,
    HoldAt(f64),
}

/// (`--npc-life` dogs) The bulldog's loop for `action`, how it plays and
/// whether the dog turns to the action's heading; None while it walks or
/// stands (its gait plays). Crouch eases down and holds the lowest pose (the
/// clip rises again after it) for as long as the owner waits.
fn dog_action_loop(dog: &crate::creatures::CreatureMeta, action: DogAction) -> Option<(usize, ClipPlay, bool)> {
    let (name, play, aimed) = match action {
        DogAction::Idle | DogAction::Walk | DogAction::Run => return None,
        DogAction::Crouch => ("Crouch", ClipPlay::HoldAt(0.45), false),
        DogAction::Bark => ("Bark", ClipPlay::Once, true),
        DogAction::Pee => ("Pee", ClipPlay::Once, true),
        DogAction::Poop => ("Poop", ClipPlay::Once, false),
        DogAction::Flip => ("Flip", ClipPlay::Once, false),
        DogAction::SlideDown => ("SlideDown", ClipPlay::Once, true),
    };
    dog.find(name).map(|l| (l, play, aimed))
}

/// (`--pigeons`) A bird's loop for its sim clip and whether it repeats.
fn bird_loop(m: &crate::creatures::CreatureMeta, clip: eo_sim::fauna::BirdClip) -> Option<(usize, bool)> {
    use eo_sim::fauna::BirdClip as C;
    let (name, wrap) = match clip {
        C::Walk => ("Walk", true),
        C::Idle => ("Idle", true),
        C::Eat => ("Eat", true),
        C::TakeOff => ("TakeOff", false),
        C::Fly => ("Fly", true),
        C::Land => ("Land", false),
    };
    m.find(name).map(|l| (l, wrap))
}

pub struct Feeder {
    /// One persistent walker per imported model, in the installed cast's order.
    portraits: Vec<PortraitFeed>,
    portrait_slots: Vec<usize>,
    pub walk_map: Option<Arc<eo_sim::navigation::WalkMap>>,
    last_feet: HashMap<u64, ([f32;3], f64)>,
    /// Vehicle key to its occupant in this publication. Never infer identity from proximity.
    pub drivers: HashMap<u64, usize>,
    /// Close driver candidates are selected on the feed worker at simulation publication rate.
    pub driver_eye: Option<glam::Vec3>,
    /// (`--all-drivers`) Every driven car within this (m) of `driver_eye` has its driver. None:
    /// the nearest `MAX_NPC_DRIVERS` within `DRIVER_RADIUS_M`.
    pub driver_far: Option<f32>,
    /// (`--parked-occupants`) Parked traffic has someone at the wheel too.
    pub parked_occupants: bool,
    pub walker_slots: Vec<WalkerSlot>,
    pub vehicle_slots: Vec<VehicleSlot>,
    pub dog_slots: Vec<DogSlot>,
    physical: TrafficPoses,
    lib: Arc<Library>,
    js: AgentsJs,
    ground: Ground,
    /// The grade-separated roads beside the ground, when the world has them
    /// (`--structures`): cars on a structure level stand on their decks.
    structures: Option<Arc<eo_structures::StructureWorld>>,
    seed_int: u32,
    /// Cars the last build stood on a structure level's deck.
    pub on_decks: usize,
    /// Cars the last build found inside a tunnel's bore (`AGENT_IN_BORE`).
    pub in_bores: usize,
    cars: HashMap<(usize, u32), Car>,
    chassis_bounds: HashMap<u32, (glam::Vec3, glam::Vec3)>,
    walkers: HashMap<(usize, u32), Walker>,
    /// Distances squared by adult pool slot, reused when a new walker matches a neighbour.
    model_distances: Vec<f64>,
    outfit_slots: Vec<usize>,
    /// The drawn carriageways (built on the feed thread on first use).
    carriageways: Option<Carriageways>,
    /// Walkers moved off a drawn carriageway onto its footway, last build.
    pub moved_to_footway: usize,
    pub last_ms: f64,
    measure_live_pose: bool,
    last_live_pose_ms: Option<f64>,
    /// (`--crowd`; false as before) keep the people's bodies apart and out of
    /// the vehicles (`separate`).
    pub separate: bool,
    /// (`--crowd`; None as before) the paved plazas a walker stands on (`Plazas`).
    pub plazas: Option<Arc<Plazas>>,
    /// (`--crowd`; None as before) covered open colonnade / arcade gallery footprints
    /// that lie inside an OSM building ring: walkers inside them stay on the gallery
    /// floor (`decks`) instead of being ejected outside the building by `keep_out_of_buildings`.
    pub open_arcades: Option<Arc<Plazas>>,
    /// Extra closed ground walls on models that bulge beyond the survey chords.
    pub crowd_walls: Option<Arc<[PavilionWall]>>,
    /// (`--crowd`; None as before) the landmarks' walkable paving (`Decks`).
    pub decks: Option<Arc<Decks>>,
    /// Elevated corridor paving, reachable from a known route height.
    pub bridge_walk: Option<Arc<Decks>>,
    /// (`--npc-life`) What is drawn for the residents beyond their bodies.
    pub life: FeedLifeConfig,
    /// (`--no-corridor-life`) Slope-aware uphill/downhill gait & pace scaling and carry-arm styles for outdoor walkers.
    pub corridor_life: bool,
    /// (`FeedLifeConfig::skinned_dogs`) each drawn dog's gait, by (region, id).
    dogs: HashMap<(usize, u32), DogGait>,
    /// (`FeedLifeConfig::skinned_dogs`) each dog drawn this build, for its sounds.
    pub dog_sounds: Vec<DogSound>,
    /// (`--npc-fade`) Previous frame's simulation time and primary region origin,
    /// used to distinguish camera cuts / initial warmup frames from live incremental spawns.
    last_build_time: Option<f64>,
    last_origin: Option<[f64; 2]>,
    /// (`--npc-hero`) The near-field hero; all off by default.
    pub hero: FeedHeroConfig,
    /// (`--npc-hero`) The camera and the air for the live poses.
    pub context: FeedContext,
    /// (`--npc-hero`) This frame's near-field hero output (empty without it).
    pub hero_output: HeroFrameOutput,
    pose_pool: LivePosePool,
    /// (`--npc-live-motion` / `--npc-voice`) Per-citizen live audio viseme, conversational,
    /// and physiological cues keyed by `citizen_id`. Ignored when `npc_live_motion::enabled()` is false.
    pub live_speech: HashMap<u64, LiveCitizenSpeechCue>,
    /// (`--npc-hero`) Each car model's roof height over its driver's seat (the seated drivers).
    cabin_roof_cache: HashMap<u32, f32>,
}

/// Where a walker stands at (x, z) (`Feeder::walker_y`), from the parts it reads
/// (so the live poses and post-feed clamps can ask while the feeder is borrowed).
/// The grade a walker leans and picks its walk by: only a real street's. A
/// step, a kerb, a floor's edge or the ground under a hall's floor makes the
/// three heights bend or too steep for any street (the steepest are 32 %), and
/// the walker stays upright.
fn street_grade(behind: f64, here: f64, ahead: f64, grade: f32) -> f32 {
    if (behind + ahead - 2.0 * here).abs() > 0.03 || grade.abs() > 0.33 { 0.0 } else { grade }
}

#[test]
fn people_alive_walkers_lean_only_to_a_real_slope() {
    assert_eq!(street_grade(9.89, 10.0, 10.11, 0.2), 0.2);
    assert_eq!(street_grade(10.0, 10.0, 10.3, 0.27), 0.0); // a step ahead
    assert_eq!(street_grade(9.45, 10.0, 10.55, 0.65), 0.0); // no street is this steep
}

pub fn walker_y_parts(ground: &Ground, plazas: Option<&Plazas>, decks: Option<&Decks>, bridge_walk: Option<&Decks>, x: f64, z: f64, previous: Option<([f64; 2], f64)>) -> f64 {
    // Under `--streetscape`, tucked `Layer::Verge` skirts slope beneath plazas and
    // waterfront quay aprons; only true street paving (carriageway, sidewalk, curb top,
    // ramp) counts as street surface that blocks landmark footway decks from seating a
    // walker. When `--streetscape` is off, preserve exact legacy `paved_at` semantics.
    let has_surface_paving = |sw: &eo_street::StreetWorld| {
        if !sw.o.streetscape {
            return sw.paved_at(x, z).is_some();
        }
        matches!(
            sw.paved_layer_at(x, z),
            Some(eo_street::Layer::Carriageway | eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::Ramp)
        )
    };
    let mut y = ground.y(x, z);
    if let (Some(p), Ground::Street(sw)) = (plazas, ground) {
        if p.contains(x, z) && !has_surface_paving(sw) {
            y = y.max(sw.ground(x, z) + sw.o.footway_lift);
        }
    }
    // (`--crowd`) on the landmarks' paving where one is laid over the ground.
    let ceiling = match previous {
        Some(([px, pz], h)) => h + WALKER_STEP_M + (x - px).hypot(z - pz),
        None if matches!(ground, Ground::Street(sw) if has_surface_paving(sw)) => y + WALKER_STEP_M,
        None => f64::INFINITY,
    };
    if let Some(d) = decks {
        // When a ground-level walker freshly spawns over multi-storey walkable decks (e.g., 1F
        // marketplace floor underneath a 2F mezzanine bridge), cap the search ceiling to the
        // lowest reachable floor + `DECK_HEADROOM_M` so 1F shoppers never snap upstairs to 2F,
        // while single elevated decks / piers over water still resolve identically.
        let eff_ceiling = if ceiling.is_infinite() {
            d.lowest_above(x, z, y - DECK_HEADROOM_M)
                .map_or(ceiling, |lo| lo + DECK_HEADROOM_M)
        } else {
            ceiling
        };
        if let Some(top) = d.support(x, z, eff_ceiling) {
            y = y.max(top);
        }
        // Never entomb a walker knee- or waist-deep beneath a solid at-grade landmark
        // paving slab (quay-fill, plaza apron, forecourt floor) that sits within
        // `DECK_HEADROOM_M` above buried terrain/verge; elevated bridges (`> 2.0 m`) stay overhead.
        if let Some(top) = d.support(x, z, y + DECK_HEADROOM_M) {
            y = y.max(top);
        }
    }
    if let Some(walk) = bridge_walk {
        // A newly seen street walker can be underneath the bridge. A corridor
        // walker starts a correction at the height supplied by its own route.
        let reachable = if previous.is_some() { ceiling } else { y + WALKER_STEP_M };
        if let Some(top) = walk.support(x, z, reachable) {
            y = y.max(top);
        }
    }
    y
}

/// Ground height for a walker explicitly riding an elevated walkway deck (such as a 2F
/// Great Nave mezzanine gallery at `deck_offset_m` above the ground/1F floor).
/// Snaps flush onto a matching elevated walkable deck slab when one exists within `±0.60 m`
/// of the expected elevation, and otherwise preserves the elevated target so upper-level
/// visitors never drop to 1F while 1F shoppers stay locked to `walker_y_parts`.
pub fn walker_y_elevated(
    ground: &Ground,
    plazas: Option<&Plazas>,
    decks: Option<&Decks>,
    x: f64,
    z: f64,
    deck_offset_m: f64,
) -> f64 {
    let base_floor = walker_y_parts(ground, plazas, None, None, x, z, None);
    let mut target = base_floor + deck_offset_m;
    if let Some(d) = decks {
        if let Some(lo) = d.lowest_above(x, z, base_floor - DECK_HEADROOM_M)
            && (lo - base_floor).abs() <= DECK_HEADROOM_M
        {
            target = lo + deck_offset_m;
        }
        if let Some(top) = d.support(x, z, target + 0.60)
            && (top - target).abs() <= 0.60
        {
            return top;
        }
    }
    target
}

fn fract(x: f64) -> f64 {
    x - x.floor()
}

/// The shader's smoothstep (agents_common.wgsl's walk ramp).
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Duration (seconds) over which live-spawned or portal-exiting NPCs dither-fade in.
const NPC_FADE_IN_S: f64 = 0.65;

fn pack_npc_fade_color(alpha: f32) -> u32 {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u32;
    0x00ff_ffff | (a << 24)
}

pub fn visit_motion(p:eo_sim::activities::Pose)->Option<crate::motion::Family> {
    use eo_sim::activities::Pose as P;
    use crate::motion::Family as F;
    Some(match p {
        P::Walk=>return None, P::Wait=>F::Wait,P::Talk=>F::Talk,P::Listen=>F::Listen,
        P::Idle=>F::Idle,P::Call=>F::Call,P::Photo=>F::Photo,P::Wave=>F::Wave,P::Browse=>F::PhoneBrowse,
        P::Sit=>F::SitBench,P::SitPhone=>F::SitBenchPhone,P::SitDown=>F::SitDown,P::StandUp=>F::StandUp,
        P::Lean=>F::LeanWall,P::Tap=>F::FaregateTap,P::Ticket=>F::TvmUse,P::Lounge=>F::SitLounge,
        P::LieBack=>F::LieBack,P::LieSide=>F::LieSide,P::LieStomach=>F::LieStomach,
    })
}

/// A log line for each visitor whose action is a seat, and each live-posed one standing still
/// below ground: once a walker, twelve walkers in all.
fn say_seats(slots: &[WalkerSlot], out: &[GpuAgent], posed: &HashMap<usize, EvaluatedHero>) {
    static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap();
    for slot in slots {
        if said.len() >= 12 {
            return;
        }
        let Some(a) = out.get(slot.index) else { continue };
        let family = slot.action.and_then(|p| visit_motion(p.pose));
        let seat = family.is_some_and(|f| format!("{f:?}").starts_with("Sit"));
        let hero = posed.get(&slot.index);
        if !(seat || hero.is_some() && a.pos[1] < -2.0 && a.speed < 0.05) || said.contains(&slot.id) {
            continue;
        }
        said.push(slot.id);
        eprintln!(
            "seat: walker {} at ({:.3}, {:.3}, {:.3}) action {:?} family {family:?} clip {} phase {:.3} speed {:.2} live {} pelvis {:?}",
            slot.id, a.pos[0], a.pos[1], a.pos[2], slot.action.map(|p| p.pose), a.clip, a.clip_phase, a.speed,
            hero.is_some(), hero.map(|h| h.pelvis_world.y - a.pos[1]),
        );
    }
}

/// What stands in for `family` in a library without it, nearest first. A seat stays a seat: a
/// sitter drawn with the standing clip stands in the bench.
fn visit_fallbacks(family: crate::motion::Family) -> &'static [crate::motion::Family] {
    use crate::motion::Family as F;
    match family {
        F::SitBenchPhone | F::SitDown | F::StandUp => &[F::SitBench, F::SitChair],
        F::SitBench => &[F::SitChair, F::Sit],
        F::SitLounge => &[F::SitBench, F::SitChair, F::Sit],
        F::PhoneBrowse => &[F::Text, F::Call],
        F::LeanWall | F::FaregateTap | F::TvmUse => &[F::Wait, F::Idle],
        _ => &[],
    }
}

/// Puts `agent` in `family`'s motion (at `progress` for a one-shot), or in its stand-in's; the
/// family drawn, None when the library has neither (the agent keeps its clip).
fn apply_visit_motion(lib: &Library, agent: &mut GpuAgent, family: crate::motion::Family, key: &str, time_s: f64, phase: f64, progress: Option<f64>) -> Option<crate::motion::Family> {
    let own = match progress {
        Some(p) => lib.apply_motion_transition(agent, family, key, p),
        None => lib.apply_motion_loop(agent, family, key, time_s, phase),
    };
    if own {
        return Some(family);
    }
    // (a stand-in is a loop: a one-shot's progress means nothing in it)
    visit_fallbacks(family).iter().copied().find(|&f| lib.apply_motion_loop(agent, f, key, time_s, phase))
}

#[cfg(test)]
mod visit_motion_tests {
    use super::*;
    use crate::motion::{Family, LoopMeta};

    /// A basic motion palette: a bench seat, no phone on it and no sit-down.
    #[test]
    fn a_sitter_stays_seated_where_the_library_has_only_the_plain_seat() {
        let mut lib = Library::default();
        let slot = crate::CLIP_PHONE as usize;
        lib.meta.motion.loops[slot].push(LoopMeta { family: Family::SitBench, first: 0, frames: 1, seconds: 1.0, ..Default::default() });
        for (family, progress) in [(Family::SitBench, None), (Family::SitBenchPhone, None), (Family::SitLounge, None), (Family::SitDown, Some(0.5)), (Family::StandUp, Some(0.5))] {
            let mut a = GpuAgent { clip: crate::CLIP_IDLE, ..Default::default() };
            assert_eq!(apply_visit_motion(&lib, &mut a, family, "k", 3.0, 0.2, progress), Some(Family::SitBench), "{family:?}");
            assert_eq!(a.clip, crate::CLIP_PHONE, "{family:?}");
        }
        let mut a = GpuAgent { clip: crate::CLIP_IDLE, ..Default::default() };
        assert_eq!(apply_visit_motion(&lib, &mut a, Family::Wave, "k", 3.0, 0.2, None), None);
        assert_eq!(a.clip, crate::CLIP_IDLE);
    }
}

fn wrap_angle_f32(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

/// A resident keeps the same body, clothes and height on foot, on a bike
/// and in either seated pose. Passing traffic has its own range of IDs.
#[derive(Clone, Copy)]
struct Person {
    id: u32,
    avatar: u16,
    outfit: u32,
}

impl Person {
    fn resident(lib: &Library, region: usize, id: u32, avatar: u16) -> Self {
        Self { id, avatar, outfit: lib.generator.map_or(u32::MAX, |g| g.citizen(region, id)) }
    }

    fn traffic(lib: &Library, region: usize, id: u32) -> Self {
        Self { id, avatar: AVATAR_DEFAULT, outfit: lib.generator.map_or(u32::MAX, |g| g.driver(region, id)) }
    }

    fn corridor(lib: &Library, id: u32) -> Self {
        Self { id, avatar: AVATAR_DEFAULT, outfit: lib.generator.map_or(u32::MAX, |g| g.corridor(id)) }
    }

    fn driver_scale(self, lib: &Library, pool: usize) -> f32 {
        let shape = eo_sim::rng::keyed_random(&format!("citizen-{}", self.id), "civilian-height") * 2.0 - 1.0;
        // Preserve the walking model's stature through the handoff to its seat.
        ((1.0 + 0.04 * shape) * lib.meta.person_scale(pool)) as f32
    }
}

#[derive(Clone, Copy)]
struct DriverCandidate {
    id: u64,
    distance: f32,
    car: GpuAgent,
    person: Person,
}

fn resident_model(lib: &Library, person: Person) -> Option<(u32, usize)> {
    let count = lib.meta.resident_count();
    let key = if person.avatar != AVATAR_DEFAULT {
        usize::from(person.avatar)
    } else if let Some(wardrobe) = lib.generator {
        wardrobe.model(person.outfit, count)
    } else {
        let id = format!("citizen-{}", person.id);
        (eo_sim::rng::keyed_random(&id, "civilian-family") * count as f64) as usize
    };
    let pool = lib.meta.resident_pool(key)?;
    Some((lib.meta.people_models[pool], pool))
}

/// (`--parked-occupants`) Someone at the wheel of a parked car the feed does not hold (the
/// street's own, eo-app): the same person for the same `id`, among the everyday outfits.
pub fn parked_occupant(lib: &Library, car: &GpuAgent, id: u32) -> Option<GpuAgent> {
    let person = Person::traffic(lib, 0, id);
    let (_, pool) = resident_model(lib, person)?;
    let mut body = crate::occupants::seated(lib, car, lib.meta.people_models[pool], person.driver_scale(lib, pool))?;
    body.color = person.outfit;
    body.clip = crate::occupants::CABIN_CLIP;
    Some(body)
}

/// Keep at most the nearest eight (`far`: all within it), before avatar lookup or skinning.
#[allow(clippy::too_many_arguments)]
fn consider_driver(nearest: &mut Vec<DriverCandidate>, id: u64, eye: glam::Vec3, car: GpuAgent, person: Person, far: Option<f32>) {
    use crate::occupants::{DRIVER_RADIUS_M, MAX_NPC_DRIVERS};
    let (radius, most) = far.map_or((DRIVER_RADIUS_M, MAX_NPC_DRIVERS), |far| (far.max(DRIVER_RADIUS_M), usize::MAX));
    let distance = eye.distance_squared(car.pos.into());
    if !(distance <= radius * radius) { return; }
    let at = nearest.partition_point(|item| (item.distance, item.person.id) <= (distance, person.id));
    if at == most { return; }
    if nearest.len() == most { nearest.pop(); }
    nearest.insert(at, DriverCandidate { id, distance, car, person });
}

// Most walkers never reach a live slot. Borrow their simulation records
// through view selection. Only generated or adjusted records need storage.
enum PendingRich<'a> {
    Borrowed(&'a NpcRichState),
    Owned(Box<NpcRichState>),
}

impl PendingRich<'_> {
    fn as_ref(&self) -> &NpcRichState {
        match self {
            Self::Borrowed(nr) => nr,
            Self::Owned(nr) => nr,
        }
    }
}

/// (`--npc-hero`) One person the live poses may take this frame.
struct PendingPerson<'a> {
    citizen_key: u64,
    // A generated outfit seeds the motion state. Speech comes from the
    // simulation's regional walker or the seated driver's citizen ID.
    speaker: Option<u64>,
    agent_index: usize,
    rich: Option<PendingRich<'a>>,
    region_origin: [f64; 2],
    /// A seated driver's steering wheel in its body frame.
    seated_wheel_local: Option<Vec3>,
    seated_steer_rad: f32,
    /// (`--hero-locomotion`) optional pre-evaluated 6-layer locomotion pose.
    pose_override: Option<Arc<crate::pose_pool::BipPose>>,
}

impl PendingPerson<'_> {
    fn rich(&self) -> Option<&NpcRichState> {
        self.rich.as_ref().map(PendingRich::as_ref)
    }

    fn speech(&self, cues: &HashMap<u64, LiveCitizenSpeechCue>) -> Option<LiveCitizenSpeechCue> {
        let speaker = self.speaker?;
        cues.get(&speaker).or_else(|| {
            let rich = self.rich()?;
            // An ambient social record repeats the local walker ID. Its
            // unqualified alias may name a speaker in another region.
            if rich.citizen_id == ID_NONE || rich.citizen_id == rich.walker_id {
                return None;
            }
            cues.get(&u64::from(rich.citizen_id))
        }).copied()
    }
}

/// The simulation's choice before player contact and GPU selection.
/// An absent walker retains the identity, but has no current agent index.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PortraitFeed {
    pub walker_id: Option<u64>,
    pub agent_index: Option<usize>,
    pub camera_m: Option<[f32; 3]>,
    pub radius_m: f32,
    /// These search counts apply while choosing, before the identity is fixed.
    pub eligible: usize,
    pub in_radius: usize,
    pub heads_in_view: usize,
    pub nearest: Option<PortraitWalker>,
    pub nearest_in_view: Option<PortraitWalker>,
    /// The selected walker's actual emitted hand socket in this feed.
    /// The app reports it only after verifying the accepted upload.
    #[serde(skip)]
    pub held: Option<PortraitHeld>,
}

#[derive(Clone, Copy, Debug)]
pub struct PortraitHeld {
    pub owner_slot: usize,
    pub item: HeldSlot,
    pub emission: crate::props::HandheldEmission,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PortraitWalker {
    pub walker_id: u64,
    pub feet_m: [f32; 3],
    pub distance_m: f32,
}

impl Feeder {
    /// Identity checks use simulation records, but the view must use the
    /// settled feet. Crowd separation can move a walker across a view edge.
    fn select_portraits(&mut self, out: &[GpuAgent], eye: Vec3) {
        let radius = self.hero.live_radius_m.max(4.);
        let planes = self.context.cam_planes.as_ref();
        let mut free = 0;
        for choice in &mut self.portraits {
            *choice = PortraitFeed {
                walker_id: choice.walker_id, camera_m: planes.map(|_| eye.to_array()),
                radius_m: radius, ..Default::default()
            };
            if choice.walker_id.is_none() { free += 1; }
        }
        let mut candidates = Vec::new();
        for &i in &self.portrait_slots {
            let slot = &self.walker_slots[i];
            if let Some(choice) = self.portraits.iter_mut().find(|p| p.walker_id == Some(slot.id)) {
                choice.agent_index = Some(slot.index);
                continue;
            }
            if free == 0 || slot.action.is_some() { continue; }
            let primary = &mut self.portraits[0];
            let searching = primary.walker_id.is_none();
            if searching { primary.eligible += 1; }
            let Some(planes) = planes else { continue };
            let a = &out[slot.index];
            let feet = Vec3::from(a.pos);
            let Some(d) = crate::pose_pool::hero_view_distance(eye, None, feet, a.scale, f32::INFINITY) else { continue };
            let sample = PortraitWalker { walker_id: slot.id, feet_m: a.pos, distance_m: d };
            let closer = |prev: PortraitWalker| (d, slot.id) < (prev.distance_m, prev.walker_id);
            if searching {
                if primary.nearest.is_none_or(closer) { primary.nearest = Some(sample); }
                if d <= radius { primary.in_radius += 1; }
            }
            let head = feet + Vec3::Y * (1.62 * a.scale);
            if !planes.iter().all(|p| p.truncate().dot(head) + p.w >= 0.) { continue; }
            if crate::pose_pool::hero_view_distance(eye, Some(planes), feet, a.scale, f32::INFINITY).is_none() { continue; }
            if searching {
                primary.heads_in_view += 1;
                if primary.nearest_in_view.is_none_or(closer) { primary.nearest_in_view = Some(sample); }
            }
            if d <= radius { candidates.push((d, slot.id, slot.index)); }
        }
        // Bind once, even across missing frames. An absent actor's slot cannot
        // be reclaimed by a nearer walker or an index reused in the next feed.
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, id, index) in candidates {
            if self.portraits.iter().any(|p| p.walker_id == Some(id)) { continue; }
            let Some(choice) = self.portraits.iter_mut().find(|p| p.walker_id.is_none()) else { break };
            choice.walker_id = Some(id);
            choice.agent_index = Some(index);
        }
    }

    /// (`--npc-hero`) Where the live poses measure from: the camera, else (a
    /// headless build with no camera) the first region's centre.
    fn camera_reference(&self, frame: &Frame) -> Vec3 {
        let cam = Vec3::from(self.context.cam_pos);
        if cam == Vec3::ZERO {
            if let Some(r) = frame.regions.first() {
                let [ox, oz] = r.origin;
                if ox.abs() > 1.0 || oz.abs() > 1.0 {
                    return Vec3::new(ox as f32, 1.6, oz as f32);
                }
            }
        }
        cam
    }

    /// (`--npc-hero` with `--npc-life`) A seated driver in `vr`'s car: its body on the
    /// driver's seat (under the roof), its pose left to the live pool.
    #[allow(clippy::too_many_arguments)]
    fn seat_driver(&mut self, lib: &Library, region: usize, vr: &VehicleRichState, rich: Option<&NpcRichState>, car_model: u32, pos: [f32; 3], rotation: [f32; 4], steer: f32, bore: Option<f64>, origin: [f64; 2], out: &mut Vec<GpuAgent>, pending: &mut Vec<PendingPerson>) {
        let cid = vr.seated_driver_citizen_id;
        let driver = Person::resident(lib, region, cid, vr.driver_avatar_override);
        let Some((model, pool)) = resident_model(lib, driver) else { return };
        let cabin = lib.cabin(car_model).copied().unwrap_or_default();
        let mut seat = if cabin.driver_seat != [0.0; 3] { Vec3::from(cabin.driver_seat) } else { Vec3::new(0.37, 0.46, 0.04) };
        let wheel = if cabin.steering_wheel != [0.0; 3] { Vec3::from(cabin.steering_wheel) } else { seat + Vec3::new(0.0, 0.46, 0.31) };
        let veh_scale = eo_data::groundscale::vehicles() as f32;
        let p_scale = if lib.generator.is_some() { driver.driver_scale(lib, pool) } else { eo_data::groundscale::people() as f32 };
        // The crown clears the cabin's roof by 14 cm or more on every body.
        if let Some(roof_y) = self.cabin_roof_y(lib, car_model, seat) {
            let crown = crate::pose_pool::SEATED_CROWN_ABOVE_SEAT_M * (p_scale / veh_scale.max(0.2));
            seat.y = seat.y.min(roof_y - 0.14 - crown);
        }
        let world = Vec3::from(pos) + Quat::from_array(rotation).normalize() * (seat * veh_scale);
        let agent_index = out.len();
        out.push(GpuAgent {
            pos: world.to_array(),
            model,
            rot: rotation,
            color: driver.outfit,
            flags: bore.map_or(0, crate::bore_flags),
            anim: 0.0,
            steer: 0.0,
            speed: 0.0,
            scale: p_scale,
            clip_phase: 0.0,
            clip: CLIP_IDLE,
        });
        let mut nr = rich.copied().unwrap_or_default();
        nr.citizen_id = cid;
        nr.anger = nr.anger.max(vr.driver_anger);
        nr.car_access = CarAccessPhase::Driving;
        nr.activity_hint = NpcActivityHint::SeatedDriver;
        pending.push(PendingPerson {
            citizen_key: if lib.generator.is_some() { u64::from(driver.outfit & 0xffffff) } else { (1u64 << 62) | u64::from(cid) },
            speaker: (cid != ID_NONE).then_some(u64::from(cid)),
            agent_index,
            rich: Some(PendingRich::Owned(Box::new(nr))),
            region_origin: origin,
            seated_wheel_local: Some((wheel - seat) * (veh_scale / p_scale.max(0.2))),
            seated_steer_rad: steer,
            pose_override: None,
        });
    }

    /// The lead and the resident pack share the live pose queue.
    fn add_player(&mut self, lib: &Library, p: PlayerHeroInput, out: &mut Vec<GpuAgent>, pending: &mut Vec<PendingPerson>) {
        let Some(body) = player_body(lib, p.feet, p.yaw, p.speed, p.walk_phase, p.time) else { return };
        let agent_index = out.len();
        out.push(body);
        let rich = (p.look_target_world.is_some() || p.speaking > 0.01).then(|| {
            let mut nr = NpcRichState::default();
            nr.expression.speaking = p.speaking.clamp(0.0, 1.0);
            if let Some(t) = p.look_target_world {
                nr.look_at = [t[0], t[1] - p.feet[1] as f32, t[2]];
                nr.look_at_weight = 1.0;
            }
            nr
        });
        let citizen_key = lib.generator.map_or(0, |g| u64::from(g.player() & 0xffffff));
        pending.push(PendingPerson {
            citizen_key, speaker: None, agent_index,
            rich: rich.map(|nr| PendingRich::Owned(Box::new(nr))),
            region_origin: [0.0, 0.0], seated_wheel_local: None, seated_steer_rad: 0.0,
            pose_override: p.pose_override,
        });
    }

    /// (`--npc-hero`) Pose the people within the live radius (seated drivers a little
    /// further): this frame's `hero_output`, and each posed person by agent index.
    fn pose_live(&mut self, lib: &Library, frame: &Frame, out: &[GpuAgent], pending: &[PendingPerson], cam: Vec3, attached: &[(usize, HeldPropKind, usize)]) -> HashMap<usize, EvaluatedHero> {
        let radius = self.hero.live_radius_m.max(4.0);
        let wind = Vec3::from(self.context.wind_world);
        let emit_strands = self.hero.strand_hair && !lib.strand_grooms.is_empty();
        let cast = lib.meta.metahuman_actor.as_ref();
        self.pose_pool.first.clear();
        if !self.context.struck.is_empty() {
            self.pose_pool.first.extend(self.walker_slots.iter().filter(|s| self.context.struck.contains(&s.id)).map(|s| s.index as u32));
        }
        let first = |p: &PendingPerson, d: f32| d <= crate::pose_pool::STRUCK_RADIUS_M && self.pose_pool.first.contains(&(p.agent_index as u32));
        let reqs: Vec<LiveHeroRequest<'_>> = pending
            .iter()
            .filter_map(|p| {
                let a = &out[p.agent_index];
                // Only an on-screen portrait may reserve a live slot. Match
                // the renderer's torso sphere at the radius boundary.
                let d = if cast.is_some_and(|c| c.models.contains(&a.model)) {
                    // The regular pass owns both the dithered silhouette and
                    // shadow until the walker is fully visible.
                    if self.context.cam_planes.is_none() || (self.life.npc_fade && a.color >> 24 != 255) { return None; }
                    crate::pose_pool::hero_view_distance(cam, self.context.cam_planes.as_ref(), a.pos.into(), a.scale, radius)?
                } else if self.context.live_pose_limit.is_some()
                    && self.context.cam_planes.is_some() && p.seated_wheel_local.is_none()
                    && a.flags & crate::AGENT_PLAYER == 0
                    && !self.pose_pool.first.contains(&(p.agent_index as u32))
                {
                    // An off-camera bystander must not take the last live slot
                    // from the face the player can see. Keep the body and its shadow.
                    crate::pose_pool::hero_view_distance(cam, self.context.cam_planes.as_ref(), a.pos.into(), a.scale, radius)?
                } else {
                    (Vec3::from(a.pos) - cam).length()
                };
                (d <= radius || p.seated_wheel_local.is_some() && d <= radius * 1.4 || first(p, d)).then(|| LiveHeroRequest {
                    citizen_key: p.citizen_key,
                    agent_index: p.agent_index as u32,
                    agent: a,
                    rich: p.rich(),
                    region_origin: p.region_origin,
                    dist_to_cam: d,
                    seated_wheel_local: p.seated_wheel_local,
                    seated_steer_rad: p.seated_steer_rad,
                    ev100: self.context.ev100,
                    cold_fog: self.context.cold_fog,
                    rain_wetness: self.context.rain_wetness,
                    wind_world: wind,
                    emit_strands,
                    pose_override: p.pose_override.as_deref(),
                })
            })
            .collect();
        self.pose_pool.max_slots = self.hero.max_live_slots
            .min(self.context.live_pose_limit.unwrap_or(HERO_MAX_SLOTS)).clamp(1, HERO_MAX_SLOTS);
        let mut speech = HashMap::new();
        if !crate::npc_live_motion::enabled() || self.live_speech.is_empty() {
            self.pose_pool.clear_live_cues();
        } else if lib.generator.is_some() {
            for person in pending {
                if let Some(cue) = person.speech(&self.live_speech) {
                    speech.insert(person.agent_index as u32, cue);
                }
            }
        } else {
            self.pose_pool.set_live_cues(self.live_speech.clone());
        }
        let speech = lib.generator.is_some().then_some(&speech);
        let (ground, plazas, decks, bridge_walk) = (&self.ground, self.plazas.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref());
        let (mut hero_out, mut evaluated) = self.pose_pool.evaluate_with_feed(lib, &reqs, frame.time, attached, radius, speech, |wx, wz| walker_y_parts(ground, plazas, decks, bridge_walk, wx, wz, None));
        if crate::npc_live_motion::enabled() {
            for (slot, ev) in evaluated.iter_mut().enumerate() {
                let flush = if ev.facial.flush.is_finite() {
                    ev.facial.flush.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                if let Some(inst) = hero_out.instances.get_mut(slot) {
                    inst.physiology[0] = flush;
                    ev.instance.physiology[0] = flush;
                }
                let mouth_ao = if ev.facial.mouth_open_ao.is_finite() {
                    ev.facial.mouth_open_ao.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if mouth_ao > 0.0
                    && !out.get(ev.instance.mesh_slice[3] as usize)
                        .is_some_and(|a| crate::pose_pool::portrait_speech_rig(lib, a.model))
                {
                    let jaw_idx = slot
                        .saturating_mul(crate::HERO_MORPH_WEIGHTS)
                        .saturating_add(crate::morphs::AK_JAW_OPEN);
                    if let Some(w) = hero_out.morph_weights.get_mut(jaw_idx) {
                        *w = (*w).max(mouth_ao);
                    }
                }
            }
        }
        self.hero_output = hero_out;
        self.pose_pool.prune(frame.time);
        evaluated.into_iter().map(|ev| (ev.instance.mesh_slice[3] as usize, ev)).collect()
    }
}

impl Feeder {
    /// `structures`: the grade-separated roads beside `ground` (None without `--structures`).
    pub fn new(lib: Arc<Library>, ground: Ground, structures: Option<Arc<eo_structures::StructureWorld>>, seed_int: u32) -> anyhow::Result<Self> {
        Ok(Self {
            walk_map: None,
            last_feet: HashMap::new(),
            drivers: HashMap::new(),
            driver_eye: None,
            driver_far: None,
            parked_occupants: false,
            portraits: vec![PortraitFeed::default(); lib.meta.metahuman_actor.as_ref().map_or(0, |c| c.models.len())],
            portrait_slots: vec![],
            walker_slots: vec![],
            vehicle_slots: vec![],
            dog_slots: vec![],
            physical: Default::default(),
            model_distances: vec![0.0; lib.meta.people_models.len()],
            outfit_slots: Self::outfit_slots(&lib),
            lib,
            js: AgentsJs::load()?,
            ground,
            structures,
            seed_int,
            on_decks: 0,
            in_bores: 0,
            cars: HashMap::new(),
            chassis_bounds: HashMap::new(),
            walkers: HashMap::new(),
            carriageways: None,
            moved_to_footway: 0,
            last_ms: 0.0,
            measure_live_pose: false,
            last_live_pose_ms: None,
            separate: false,
            plazas: None,
            open_arcades: None,
            crowd_walls: None,
            decks: None,
            bridge_walk: None,
            life: FeedLifeConfig::default(),
            corridor_life: false,
            dogs: HashMap::new(),
            dog_sounds: vec![],
            last_build_time: None,
            last_origin: None,
            hero: FeedHeroConfig::default(),
            context: FeedContext::default(),
            hero_output: HeroFrameOutput::default(),
            pose_pool: LivePosePool::new(HERO_MAX_SLOTS),
            live_speech: HashMap::new(),
            cabin_roof_cache: HashMap::new(),
        })
    }

    /// (`--npc-live-motion` / `--npc-voice`) Replace per-citizen live audio viseme & physiological
    /// cues for the next build. Strictly a no-op on output when `npc_live_motion::enabled()` is false.
    pub fn set_live_speech(&mut self, cues: HashMap<u64, LiveCitizenSpeechCue>) {
        self.live_speech = cues;
    }

    /// (`--npc-live-motion` / `--npc-voice`) Set one citizen's audio-synchronized viseme frame.
    pub fn set_citizen_viseme(&mut self, citizen_id: u64, viseme: crate::morphs::SpeechVisemeInput) {
        self.live_speech.entry(citizen_id).or_default().speech_viseme = Some(viseme);
    }

    /// Clear all per-citizen live speech & physiological cues.
    pub fn clear_live_speech(&mut self) {
        self.live_speech.clear();
    }

    /// (`--npc-live-motion`) Return the last biomechanical pose telemetry recorded for `citizen_key`.
    pub fn last_live_motion_telemetry(&self, citizen_key: u64) -> Option<crate::npc_live_motion::NpcPoseTelemetry> {
        self.pose_pool.last_live_motion_telemetry(citizen_key)
    }

    /// (`--npc-hero`) The roof height over `seat_local` in a car model's LOD 0
    /// (its sheet metal, not the rails or a lightbar), measured once per model.
    fn cabin_roof_y(&mut self, lib: &Library, model: u32, seat_local: Vec3) -> Option<f32> {
        if let Some(&y) = self.cabin_roof_cache.get(&model) {
            return (y > 0.0).then_some(y);
        }
        let m = lib.models.get(model as usize)?;
        let mesh = lib.meshes.get(m.meshes[0] as usize)?;
        let base = mesh.base_vertex as usize;
        let first = mesh.first_index as usize;
        let end = (first + mesh.index_count as usize).min(lib.indices.len());
        let mut ys: Vec<f32> = lib.indices[first..end]
            .iter()
            .filter_map(|&ix| lib.vertices.get(base + ix as usize))
            .filter(|v| (v.pos[0] - seat_local.x).abs() < 0.22 && (v.pos[2] - seat_local.z).abs() < 0.30 && v.pos[1] > seat_local.y + 0.30)
            .map(|v| v.pos[1])
            .collect();
        let roof = if ys.is_empty() {
            0.0
        } else {
            ys.sort_by(|a, b| a.total_cmp(b));
            ys[(ys.len() * 95) / 100]
        };
        self.cabin_roof_cache.insert(model, roof);
        (roof > 0.0).then_some(roof)
    }

    /// Resolve the same registered model for a resident on foot, in a vehicle
    /// or at work. The pool excludes the named portrait and all its other looks.
    fn outfit_slots(lib: &Library) -> Vec<usize> {
        // A second cut of the same imported face shares a spacing group.
        let mut slots: Vec<_> = (0..lib.meta.people_models.len()).collect();
        if let Some(cast) = &lib.meta.metahuman_crowd {
            for i in 0..cast.models.len() {
                if let (Some(dst), Some(target)) = (slots.get_mut(cast.first_pool + i), cast.target_index(i)) {
                    *dst = cast.first_pool + target;
                }
            }
        }
        slots
    }

    /// Pick once at spawn. Walking past somebody in the same outfit must never
    /// change an existing walker's appearance.
    fn crowd_model(&mut self, region: usize, at: [f64; 2], key: &str, first: (u32, usize)) -> (u32, usize) {
        let models = &self.lib.meta.people_models;
        let outfits = &self.outfit_slots;
        let space_outfits = self.life.handheld_props;
        let near = |(model, slot): (u32, usize)| self.walkers.iter().any(|(&(ri, _), w)| {
            ri == region
                && (w.model == model || (space_outfits && outfits.get(w.pool) == Some(&outfits[slot])))
                && (w.at[0] - at[0]).hypot(w.at[1] - at[1]) < TWIN_RADIUS_M
        });
        if models.len() < 2 || !near(first) {
            return first;
        }

        // With --npc-life, measure the nearest wearer of each model in one
        // pass. The keyed draws still have first choice. In a dense crowd all
        // eight can collide, even when the pool still has unworn models.
        let distances = &mut self.model_distances;
        let radius_sq = TWIN_RADIUS_M * TWIN_RADIUS_M;
        if space_outfits {
            distances.fill(radius_sq);
            for (&(ri, _), w) in &self.walkers {
                if ri == region && models.get(w.pool) == Some(&w.model) {
                    let dx = w.at[0] - at[0];
                    let dz = w.at[1] - at[1];
                    let slot = outfits[w.pool];
                    distances[slot] = distances[slot].min(dx * dx + dz * dz);
                }
            }
        }
        let everyday_ok = |i: usize| self.lib.meta.resident_slots.as_ref().is_none_or(|slots| slots.contains(&i));
        let salt = eo_sim::rng::Key::new().str(key).sep().str("civilian-family-");
        for n in 1..TWIN_DRAWS {
            let i = (salt.int(u64::from(n)).draw() * models.len() as f64) as usize;
            if !everyday_ok(i) {
                continue;
            }
            let available = if space_outfits { distances[outfits[i]] == radius_sq } else { !near((models[i], i)) };
            if available {
                return (models[i], i);
            }
        }
        if !space_outfits {
            return first;
        }

        // If a repeat is unavoidable, put it as far from its nearest match
        // as possible. Break ties from the walker's initial choice in pool order.
        let mut best = first.1;
        for i in (first.1 + 1..models.len()).chain(0..first.1) {
            if !everyday_ok(i) {
                continue;
            }
            if distances[outfits[i]] > distances[outfits[best]] {
                best = i;
                if distances[outfits[i]] == radius_sq {
                    break;
                }
            }
        }
        (models[best], best)
    }

    /// (`--people-variety`) Bodies are picked when a walker first appears, and
    /// walkers then walk into each other: every walker out of the camera's view
    /// (or too far to tell) who now has a double within `TWIN_NEAR_M` takes the
    /// body whose nearest wearer is farthest. Nobody changes while seen.
    fn respace(&mut self, time: f64) {
        let Some(planes) = self.context.cam_planes else { return };
        let cam = glam::Vec3::from(self.context.cam_pos);
        let models = &self.lib.meta.people_models;
        let mut keys: Vec<(usize, u32)> = self.walkers.iter().filter(|(_, w)| w.seen == time && models.get(w.pool) == Some(&w.model)).map(|(&k, _)| k).collect();
        keys.sort_unstable();
        let mut here: Vec<([f64; 2], usize)> = keys.iter().map(|k| (self.walkers[k].at, self.walkers[k].pool)).collect();
        let mut nearest = vec![0.0f64; models.len()];
        for (n, key) in keys.iter().enumerate() {
            let (at, pool) = here[n];
            let apart = |o: [f64; 2]| (o[0] - at[0]).hypot(o[1] - at[1]);
            if !here.iter().enumerate().any(|(m, &(o, p))| m != n && p == pool && apart(o) < TWIN_NEAR_M) {
                continue;
            }
            let y = self.walkers[key].support_y.map_or(cam.y - 1.6, |y| y as f32);
            let body = glam::Vec3::new(at[0] as f32, y + 0.9, at[1] as f32);
            let seen = body.distance(cam) < TWIN_UNSEEN_M && planes.iter().all(|q| q.truncate().dot(body) + q.w >= -1.5);
            if seen {
                continue;
            }
            nearest.fill(f64::INFINITY);
            for (m, &(o, p)) in here.iter().enumerate() {
                if m != n {
                    nearest[p] = nearest[p].min(apart(o));
                }
            }
            let everyday = |i: usize| self.lib.meta.resident_slots.as_ref().is_none_or(|slots| slots.contains(&i));
            // from a start of this walker's own, so a street does not all turn into one body
            let start = key.1 as usize % models.len();
            let Some(best) = (0..models.len()).map(|i| (start + i) % models.len()).filter(|&i| everyday(i)).reduce(|b, i| if nearest[i] > nearest[b] { i } else { b }) else { continue };
            if nearest[best] <= nearest[pool] {
                continue;
            }
            let (model, was, now) = (models[best], self.lib.meta.person_scale(pool), self.lib.meta.person_scale(best));
            if let Some(w) = self.walkers.get_mut(key) {
                (w.model, w.pool, w.motion, w.look) = (model, best, Default::default(), 0);
                w.scale *= (now / was) as f32;
            }
            here[n].1 = best;
        }
    }

    /// (`--people-unique`) Give the walkers not yet dressed their own height and
    /// a code no walker of the same face within `TWIN_M` shares a top with.
    fn dress(&mut self) {
        if !crate::unique::on() {
            return;
        }
        let mut new: Vec<(usize, u32)> = self.walkers.iter().filter(|(_, w)| w.look == 0 && w.outfit != u32::MAX).map(|(&k, _)| k).collect();
        if new.is_empty() {
            return;
        }
        new.sort_unstable();
        let face = |pool: usize| self.outfit_slots.get(pool).copied().unwrap_or(pool);
        let mut worn: Vec<([f64; 2], usize, u32)> = self.walkers.values().filter(|w| w.look != 0).map(|w| (w.at, face(w.pool), w.look)).collect();
        for key in new {
            let (at, pool, outfit) = { let w = &self.walkers[&key]; (w.at, w.pool, w.outfit) };
            let f = face(pool);
            let mut code = outfit;
            for _ in 0..24 {
                if !worn.iter().any(|&(o, g, c)| crate::unique::alike(f, code, g, c) && (o[0] - at[0]).hypot(o[1] - at[1]) < crate::unique::TWIN_M) {
                    break;
                }
                code = crate::unique::redraw(code);
            }
            worn.push((at, f, code));
            let female = self.lib.meta.person_female(pool).unwrap_or(false);
            let grown = f64::from(crate::unique::height_m(female, code)) / self.lib.meta.drawn_height(pool).max(0.1);
            if let Some(w) = self.walkers.get_mut(&key) {
                w.look = code;
                w.scale = (self.lib.meta.person_scale(pool) * grown) as f32;
            }
        }
    }

    /// Where a walker stands at (x, z): the street's drawn surface, or on a
    /// paved plaza (`plazas`, off the street's paving) the plaza's paving.
    fn walker_y(&self, x: f64, z: f64, previous: Option<([f64; 2], f64)>) -> f64 {
        walker_y_parts(&self.ground, self.plazas.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref(), x, z, previous)
    }

    /// Check the actual change in floor height. Split an ambiguous interval
    /// to distinguish a continuous grade from a vertical step at its edge.
    fn supported_segment(&self, from: [f64; 3], x: f64, z: f64) -> ([f64; 3], bool) {
        let [px, h, pz] = from;
        let height = self.walker_y(x, z, Some(([px, pz], h)));
        let rise = (height - h).abs();
        if rise <= WALKER_STEP_M { return ([x, height, z], true); }
        if rise > WALKER_STEP_M + (x - px).hypot(z - pz) { return (from, false); }
        let (mx, mz) = ((px + x) * 0.5, (pz + z) * 0.5);
        let middle = (mx as f32, mz as f32);
        if middle == (px as f32, pz as f32) || middle == (x as f32, z as f32) { return (from, false); }
        let (halfway, reached) = self.supported_segment(from, mx, mz);
        if !reached { return (halfway, false); }
        self.supported_segment(halfway, x, z)
    }

    /// Check the intervening support as well as the correction's endpoint.
    fn supported_adjustment(&self, from: [f32; 3], to: [f64; 2]) -> ([f64; 3], bool) {
        let [x, y, z] = from.map(f64::from);
        let mut last = [x, y, z];
        if (to[0] as f32, to[1] as f32) == (from[0], from[2]) { return (last, true); }
        let (dx, dz) = (to[0] - x, to[1] - z);
        let distance = dx.hypot(dz);
        let steps = (distance / (2.0 * BODY_RADIUS_M)).ceil().max(1.0) as usize;
        for step in 1..=steps {
            let fraction = step as f64 / steps as f64;
            let (next, reached) = self.supported_segment(last, x + fraction * dx, z + fraction * dz);
            if !reached { return (next, false); }
            last = next;
        }
        (last, true)
    }

    fn separate_crowd(&self, out: &mut [GpuAgent], crowd: &mut CrowdFrame) {
        let mut feet: Vec<_> = self.walker_slots.iter().map(|walker| out[walker.index].pos).collect();
        let mut pos: Vec<_> = feet.iter().map(|p| [f64::from(p[0]), f64::from(p[2])]).collect();
        let mut anchored = vec![false; feet.len()];
        let CrowdFrame { heights, parties, vehicles, interior } = crowd;
        let buildings = match &self.ground {
            Ground::Street(sw) => Some(&sw.buildings),
            _ => None,
        };
        // (`--npc-life`) the walkers inside a walkable interior; none without it.
        let mut inside = vec![];
        if !interior.is_empty() {
            inside = vec![false; pos.len()];
            for &i in interior.iter() {
                if let Some(v) = inside.get_mut(i) {
                    *v = true;
                }
            }
        }
        let is_inside = |i: usize| inside.get(i).copied().unwrap_or(false);
        let open_arcades = self.open_arcades.as_deref();
        let keep_out = |pos: &mut [[f64; 2]]| {
            // Resolve curved ground walls before the survey chords.
            // A nearest-edge chord projection can jump across a corner.
            if let Some(walls) = &self.crowd_walls {
                for (i, p) in pos.iter_mut().enumerate() {
                    if !is_inside(i) {
                        for wall in walls.iter() { *p = wall.clear(*p); }
                    }
                }
            }
            let Some(b) = buildings else { return; };
            if inside.is_empty() && open_arcades.is_none() {
                keep_out_of_buildings(pos, b, WALL_CLEARANCE_M);
            } else {
                for (i, p) in pos.iter_mut().enumerate() {
                    if is_inside(i) || open_arcades.is_some_and(|a| a.contains(p[0], p[1])) {
                        continue;
                    }
                    if let Some(q) = b.push_outside(p[0], p[1], WALL_CLEARANCE_M) {
                        *p = q;
                    }
                }
            }
        };
        let social = personal_space();
        for _ in 0..SEPARATE_ITERATIONS {
            keep_out(&mut pos);
            let contacts = CrowdContacts { heights, anchored: &anchored };
            if social { space_walkers(&mut pos, parties, &contacts); }
            separate_bodies(&mut pos, vehicles, &contacts, |i, candidate| is_inside(i) || self.supported_adjustment(feet[i], candidate).1);
            // Personal spacing can press the walker back against a wall.
            keep_out(&mut pos);
            let mut blocked = false;
            for (i, target) in pos.iter_mut().enumerate() {
                if is_inside(i) {
                    // (`--npc-life`) inside an interior: on the venue's floor, as the sim puts it.
                    feet[i] = [target[0] as f32, feet[i][1], target[1] as f32];
                    continue;
                }
                let (supported, reached) = self.supported_adjustment(feet[i], *target);
                feet[i] = supported.map(|v| v as f32);
                heights[i].top += feet[i][1] - heights[i].bottom;
                heights[i].bottom = feet[i][1];
                *target = [supported[0], supported[2]];
                if !reached {
                    anchored[i] = true;
                    blocked = true;
                }
            }
            if !blocked { break; }
        }
        for (walker, p) in self.walker_slots.iter().zip(feet) { out[walker.index].pos = p; }
    }

    /// The grade-separated roads it was given.
    pub fn structures(&self) -> Option<&Arc<eo_structures::StructureWorld>> {
        self.structures.as_ref()
    }

    /// The car drawn for `key`: its body, paint and wheel, kept while its kind
    /// and (`--npc-life`, a resident's car) its body class hold.
    #[allow(clippy::too_many_arguments)]
    fn car_entry(&mut self, lib: &Library, key: (usize, u32), id: u32, kind: u16, body_hint: VehicleBodyHint, heading: f32, time: f64) -> Option<Car> {
        if let Some(c) = self.cars.get(&key) {
            if c.kind == kind && c.body_hint == body_hint {
                return Some(*c);
            }
        }
        let (model, color, wheel_radius, half_base) = if kind == eo_sim::output::KIND_BICYCLE && let Some(bike) = &lib.meta.bicycle {
            let paint = &bike.palette[(id.wrapping_add(self.seed_int) as usize) % bike.palette.len()];
            let rig = &bike.anchors;
            (bike.index, hex_packed(&paint.hex), f64::from(bike.wheel_radius), f64::from(rig.front_axle[2] - rig.rear_axle[2]) * 0.5)
        } else {
            let (body, model) = AgentsJs::hinted(body_hint.body_name())
                .and_then(|name| lib.model(name).map(|m| (name, m)))
                .or_else(|| lib.traffic_model(&self.js, self.seed_int, id, kind))?;
            let mut paint = self.js.pick_paint(self.seed_int, id, body);
            // (`--car-street-mix`) a civilian body's colour by the counted shares
            let mix = crate::car_mix::street_mix();
            let set = self.js.specs.get(body).map_or("civilian", |s| s.paint_set.as_str());
            if mix && set == "civilian" {
                paint = crate::car_mix::civilian_paint(self.seed_int, id);
            }
            let m = &lib.models[model as usize];
            // (`--bus-livery`) a bus that carries the paint schemes has one of its own
            let color = if crate::bus_livery::first_row(m).is_some() { crate::bus_livery::drawn_color(self.seed_int, id) } else if mix && set != "livery" {
                // ... and its paint under its own dust and years
                let rgb = u32::from_str_radix(paint.hex.trim_start_matches('#'), 16).unwrap_or(0xffffff);
                hex_packed(&format!("{:06x}", crate::car_mix::weathered(rgb, id, set == "commercial")))
            } else {
                hex_packed(&paint.hex)
            };
            (model, color, f64::from(m.wheel_radius).max(0.2), car_half_base(m))
        };
        let c = Car {
            kind,
            body_hint,
            model,
            color,
            wheel_radius,
            half_base,
            heading,
            time,
            steer: 0.0,
        };
        self.cars.insert(key, c);
        Some(c)
    }

    /// The exposed rider is part of the bicycle's silhouette and uses the same
    /// citizen identity as a walking person. Parked frames have no rider.
    fn emit_cyclist(&self, lib: &Library, car: &Car, mut body: GpuAgent, travel: f32, citizen: Option<Person>, out: &mut Vec<GpuAgent>) -> bool {
        let Some(bike) = &lib.meta.bicycle else { return false };
        if car.model != bike.index { return false }
        let crank = (travel / (bike.wheel_radius * 2.55)).rem_euclid(std::f32::consts::TAU);
        body.scale = 1.0;
        body.clip = crate::bicycle::VEHICLE_CLIP;
        body.clip_phase = crank;
        out.push(body);
        if let Some(person) = citizen && let Some((model, pool)) = resident_model(lib, person) {
            let position = glam::Vec3::from(body.pos) + Quat::from_array(body.rot) * glam::Vec3::from(bike.anchors.saddle);
            let scale = if lib.generator.is_some() { person.driver_scale(lib, pool) } else { 1.0 };
            let mut rider = GpuAgent { pos: position.to_array(), rot: body.rot, model, scale,
                color: person.outfit, flags: body.flags & !(crate::AGENT_IN_BORE - 1), ..Default::default() };
            if crate::occupants::Posture::Pedal(crank / std::f32::consts::TAU).apply(lib, &mut rider) {
                bike.steer_rider(&mut rider, body.steer);
                out.push(rider);
            }
        }
        true
    }

    fn vehicle_footprint(&mut self, lib: &Library, car: Car, pos: [f32; 3], rot: [f32; 4], heading: [f64; 2]) -> VehicleFootprint {
        let (min, max) = *self.chassis_bounds.entry(car.model).or_insert_with(|| {
            lib.vehicle_chassis_bounds(car.model).unwrap_or_else(|| {
                let m = &lib.models[car.model as usize];
                let track = m.wheel.iter().map(|w| w[0].abs()).fold(0.0f32, f32::max) as f64;
                let hl = (m.radius as f64 * BODY_LENGTH_OF_RADIUS).max(car.half_base + car.wheel_radius);
                let hw = track + BODY_WIDTH_PAST_WHEEL * car.wheel_radius;
                let height = (m.center[1] * 2.).max(m.wheel_radius * 2.);
                (glam::Vec3::new(-hw as f32, 0., -hl as f32), glam::Vec3::new(hw as f32, height, hl as f32))
            })
        });
        VehicleFootprint::from_chassis(min, max, pos, Quat::from_array(rot), heading)
    }

    /// The corridor walker drawn for `key`: family, clothing, height and clip offset.
    fn walker_entry(&mut self, lib: &Library, key: (usize, u32), id: u32) -> Option<Walker> {
        if let Some(&w) = self.walkers.get(&key) {
            return Some(w);
        }
        let k = format!("ambient-{}", id);
        let person = Person::corridor(lib, id);
        let outfit = person.outfit;
        let (model, f) = resident_model(lib, person)?;
        // `NPC_HEIGHT_SHAPE_RANGE`: height x (1 +- 0.04 shape).
        let shape = height_shape(&k);
        let mut loco = crate::locomotion::LocomotionState::default();
        let offset = eo_sim::rng::keyed_random(&k, "civilian-clip") as f32;
        loco.seed_phase(offset as f64);
        let w = Walker { look: 0, model, outfit, scale: ((1.0 + 0.04 * shape) * lib.meta.person_scale(f)) as f32, offset, pool: f, motion: Default::default(), loco, at: [0.0; 2], support_y: None, seen: 0.0, first_seen: -10.0, vis_yaw: None, vis_speed: None, vis_bank: 0.0 }; // * person_scale: the mean stature of its sex, times the trial's people scale
        self.walkers.insert(key, w);
        self.dress();
        self.walkers.get(&key).copied()
    }

    fn remember_walker(&mut self, key: (usize, u32), id: u64, index: usize, feet: [f32; 3], speed: f32, anim: f32, active: Option<(usize, f32, f32)>) {
        let w = &self.walkers[&key];
        let motion = &self.lib.meta.motion;
        let (style, phase, stride_m) = if let Some((st, ph, sm)) = active {
            (st, ph, sm)
        } else {
            let style = w.motion.style.unwrap_or(0);
            let (phase, stride_m) = if motion.styled() {
                (w.motion.phase as f32, motion.walk_of(w.pool, style)[0] * w.scale)
            } else {
                let height = f64::from(w.scale) * crate::gait::REFERENCE_HEIGHT_M;
                (anim, crate::gait::stride(f64::from(speed.max(1.0)), height) as f32)
            };
            (style, phase, stride_m)
        };
        self.walker_slots.push(WalkerSlot { held: None, action:None, id, index, feet, style, phase, stride_m });
    }

    /// The corridor layer's vehicles and walkers (eo-sim `corridor`): placed
    /// where the corridor puts them (its centreline carries the height and
    /// grade). Walkers use the drawn sidewalk at that level. Both carry `AGENT_CORRIDOR`.
    fn build_corridor(&mut self, frame: &Frame, lib: &Library, blink: bool, out: &mut Vec<GpuAgent>, crowd: &mut CrowdFrame, drivers: &mut Vec<DriverCandidate>) {
        const REGION: usize = usize::MAX;
        for a in &frame.corridor {
            let key = (REGION, a.id);
            let (x, y, z) = (a.pos[0], a.pos[1], a.pos[2]);
            if a.kind < KIND_WALKER_BASE {
                let Some(car) = self.car_entry(lib, key, a.id, a.kind, VehicleBodyHint::Auto, a.heading, frame.time) else { continue };
                if let Some(cs) = self.cars.get_mut(&key) {
                    cs.heading = a.heading;
                    cs.time = frame.time;
                }
                let rot = Quat::from_rotation_y(a.heading) * Quat::from_rotation_x(-a.pitch);
                let spin = wheel_angle(a.anim as f64, car.wheel_radius).rem_euclid(std::f64::consts::TAU) as f32;
                let strobe = fract(frame.time * STROBE_HZ) < 0.5;
                let flags = pack_vehicle_gpu_flags(a.flags, a.kind, blink, strobe, None, true, 0);
                let id = (1u64 << 63) | u64::from(a.id);
                let (pos, rot, speed) = self.physical.get(&id).copied().unwrap_or(([x,y,z], rot.to_array(), a.speed));
                if self.separate {
                    let (s, c) = f64::from(a.heading).sin_cos();
                    crowd.vehicles.push(self.vehicle_footprint(lib, car, pos, rot, [s, c]));
                }
                self.vehicle_slots.push(VehicleSlot { id, index: out.len() });
                let body = GpuAgent {
                    pos,
                    model: car.model,
                    rot,
                    color: car.color,
                    flags,
                    anim: spin,
                    steer: 0.0,
                    speed,
                    scale: eo_data::groundscale::vehicles() as f32,
                    clip_phase: 0.0,
                    clip: 0,
                };
                if a.kind == eo_sim::output::KIND_BICYCLE && self.emit_cyclist(lib, &car, body, a.anim, (a.flags & eo_sim::output::FLAG_PARKED == 0).then(|| Person::corridor(lib, a.id)), out) { continue; }
                out.push(body);
                if let Some(eye) = self.driver_eye && (self.parked_occupants || a.flags & eo_sim::output::FLAG_PARKED == 0) {
                    consider_driver(drivers, id, eye, *out.last().unwrap(), Person::corridor(lib, a.id), self.driver_far);
                }
            } else if lib.meta.resident_count() != 0 {
                let route_y = f64::from(y);
                let y = self.bridge_walk.as_ref()
                    .and_then(|walk| walk.support(x.into(), z.into(), route_y + WALKER_STEP_M))
                    .filter(|h| (h - route_y).abs() <= WALKER_STEP_M)
                    .map_or(y, |h| h as f32);
                let Some(w) = self.walker_entry(lib, key, a.id) else { continue };
                let prev_seen = w.seen;
                let dt_c = if prev_seen > 0.0 { (frame.corridor_time - prev_seen).clamp(0.0, 0.25) } else { 0.0 };
                let secs = lib.meta.clip_seconds[CLIP_IDLE as usize].max(0.1) as f64;
                let mut anim = fract(a.anim as f64 / std::f64::consts::TAU) as f32;
                // the corridor layer's own clock (it replays; the regions' may drop time).
                let mut clip_phase = fract(frame.corridor_time / secs + w.offset as f64) as f32;
                let mut clip = CLIP_IDLE;
                let mut steer = 0.0f32;
                let mut rot = Quat::from_rotation_y(a.heading).to_array();
                let mut active_slot = None;
                let mo = &lib.meta.motion;
                if mo.any() && mo.styled() {
                    if let Some(ws) = self.walkers.get_mut(&key) {
                        ws.seen = frame.corridor_time;
                        if mo.realistic_gait || mo.npc_hero_gait {
                            let wk = crate::motion::walker_key(a.id);
                            let base_style = *ws.motion.style.get_or_insert_with(|| {
                                mo.pick_style(w.pool, (a.speed as f64).clamp(0.85, 2.0), w.scale, false, &wk)
                            });
                            let (stand_clip, stand_phase) = match crate::motion::standing(mo, &mut ws.motion, 0, a.flags as u32, a.id) {
                                Some((slot, l)) => (slot as u32, mo.clip_phase(slot, l, frame.corridor_time / mo.loop_seconds(slot, l).max(0.1) + w.offset as f64)),
                                None => (CLIP_IDLE, clip_phase),
                            };
                            let lout = ws.loco.step(
                                mo,
                                &crate::locomotion::LocomotionInput {
                                    pos_xz: [x as f64, z as f64],
                                    yaw: a.heading as f64,
                                    speed: a.speed as f64,
                                    dt: dt_c,
                                    scale: w.scale,
                                    pool: w.pool,
                                    walk_style: base_style,
                                    jog_style: Some(mo.pick_jog_style(&wk)),
                                    run_style: Some(mo.pick_run_style(&wk)),
                                    sprint_style: Some(mo.pick_sprint_style(&wk)),
                                    stand_clip,
                                    stand_phase,
                                    crouch_idle: None,
                                    crouching: false,
                                    airborne: false,
                                    allow_turn_step: true,
                                    allow_lean: true,
                                },
                            );
                            anim = lout.anim;
                            steer = lout.steer;
                            clip = lout.clip;
                            clip_phase = lout.clip_phase;
                            rot = lout.rot;
                            ws.motion.phase = lout.phase;
                            active_slot = Some((lout.active_style, lout.phase as f32, lout.stride_m));
                        } else {
                            let gait = a.anim as f64 / std::f64::consts::TAU;
                            anim = crate::motion::walk_step(mo, &mut ws.motion, w.pool, a.id, gait, a.speed as f64, w.scale, false);
                        }
                    }
                }
                if self.separate {
                    crowd.add_walker(lib, w, y, 0, false);
                }
                self.remember_walker(key, (1 << 63) | u64::from(a.id), out.len(), [x,y,z], a.speed, anim, active_slot);
                out.push(GpuAgent {
                    pos: [x, y, z],
                    model: w.model,
                    rot,
                    color: if w.look != 0 { w.look } else { w.outfit },
                    flags: a.flags as u32 | crate::AGENT_CORRIDOR,
                    anim,
                    steer,
                    speed: a.speed,
                    scale: w.scale,
                    clip_phase,
                    clip,
                });
            }
        }
    }

    // Ambient IDs start over in a replacement world. Keep immutable scene
    // data and the expensive lazy carriageway index on this worker.
    fn reset_world(&mut self) {
        self.portraits.fill(PortraitFeed::default());
        self.pose_pool = LivePosePool::new(HERO_MAX_SLOTS);
        self.live_speech.clear();
        self.walkers.clear();
        self.cars.clear();
        self.dogs.clear();
        self.last_feet.clear();
        self.last_origin = None;
        self.last_build_time = None;
        self.context = FeedContext::default();
    }

    /// Build the instances of one simulation frame (appended to `out`).
    pub fn build(&mut self, frame: &Frame, out: &mut Vec<GpuAgent>) {
        self.walker_slots.clear();
        self.vehicle_slots.clear();
        self.drivers.clear();
        self.dog_slots.clear();
        self.dog_sounds.clear();
        let t0 = Instant::now();
        let lib = self.lib.clone();
        let blink = fract(frame.time * BLINK_HZ) < 0.5;
        let strobe = fract(frame.time * STROBE_HZ) < 0.5;
        if self.carriageways.is_none() {
            if let Ground::Street(w) = &self.ground {
                self.carriageways = Some(Carriageways::build(w));
            }
        }
        self.moved_to_footway = 0;
        self.on_decks = 0;
        self.in_bores = 0;
        let dt_frame = self.last_build_time.map_or(f64::INFINITY, |t| frame.time - t);
        let cur_origin = frame.regions.first().map(|r| r.origin);
        let origin_jump = self.last_origin.zip(cur_origin).is_some_and(|([lx, lz], [cx, cz])| (cx - lx).hypot(cz - lz) > 40.0);
        let is_cut_or_init = self.walkers.is_empty() || dt_frame < -1e-6 || dt_frame > 2.5 || origin_jump;
        if is_cut_or_init { self.last_feet.clear(); }
        let spawn_first_seen = if is_cut_or_init { frame.time - 10.0 } else { frame.time };
        let mut crowd = CrowdFrame::default();
        // (`--npc-life`) the residents whose hands hold a prop: (agent index, prop, walker slot).
        let mut held: Vec<(usize, HeldPropKind, usize)> = vec![];
        let mut set_down: Vec<GpuAgent> = vec![];
        // (`FeedLifeConfig::skinned_dogs`) the dogs, drawn once their owners are, and the owners by (region, citizen).
        let mut dogs: Vec<PendingDog> = vec![];
        let mut owners: HashMap<(usize, u32), (usize, u64)> = HashMap::new();
        let mut drivers = Vec::new();
        // (`--npc-hero`) the people the live poses may take: walkers, seated drivers, the player.
        let live = self.hero.live_pose;
        self.last_live_pose_ms = self.measure_live_pose.then_some(0.0);
        if live {
            self.hero_output = HeroFrameOutput::default();
        }
        let mut pending = Vec::new();
        if live {
            pending.reserve(frame.regions.iter().map(|r| r.walkers.len()).sum());
        }
        // When a player owns the lead, keep the same residents even while the
        // player is hidden by a first-person camera or inside a vehicle.
        let cast = lib.meta.metahuman_actor.as_ref().filter(|_| self.context.player.is_none());
        self.portrait_slots.clear();
        let cam_ref = if live || cast.is_some() { self.camera_reference(frame) } else { Vec3::ZERO };
        let seated_max_dist = self.hero.live_radius_m.max(4.0) * 1.35;
        for (ri, r) in frame.regions.iter().enumerate() {
            let [ox, oz] = r.origin;
            // Share the seated resident's casting decision with the standing pose.
            let seated_rich: HashMap<u32, &NpcRichState> = if ((live && self.hero.seated_drivers) || self.walk_map.is_some()) && !r.npc_rich.is_empty() {
                r.npc_rich.iter().filter(|nr| nr.walker_id == ID_NONE && nr.citizen_id != ID_NONE).map(|nr| (nr.citizen_id, nr)).collect()
            } else {
                HashMap::new()
            };
            // (`--npc-life`) the residents' side channels by id; empty without it.
            let veh_rich: HashMap<u32, &VehicleRichState> =
                if r.vehicle_rich.is_empty() { HashMap::new() } else { r.vehicle_rich.iter().map(|vr| (vr.vehicle_id, vr)).collect() };
            let npc_rich: HashMap<u32, &NpcRichState> = if r.npc_rich.is_empty() {
                HashMap::new()
            } else {
                r.npc_rich.iter().filter(|nr| nr.walker_id != ID_NONE).map(|nr| (nr.walker_id, nr)).collect()
            };
            let mut transferring_cars = HashMap::new();
            for (vi, a) in r.vehicles.iter().enumerate() {
                let key = (ri, a.id);
                let vrich = if veh_rich.is_empty() { None } else { veh_rich.get(&a.id).copied() };
                let hint = vrich.map_or(VehicleBodyHint::Auto, |vr| vr.body_hint);
                let Some(car) = self.car_entry(&lib, key, a.id, a.kind, hint, a.heading, frame.time) else { continue };
                let (x, z) = (ox + a.pos[0] as f64, oz + a.pos[2] as f64);
                let (s, c) = (a.heading as f64).sin_cos();
                let level = level_of_flags(a.flags);
                let (y, pitch) = car_ground_on_route(
                    &self.ground, self.structures.as_deref(), level, x, z, [s, c], car.half_base, a.vehicle_surface_y(),
                );
                if level != 0 && self.structures.is_some() {
                    self.on_decks += 1;
                }
                // a car on a lane under grade inside a tunnel's bore (`--tunnels`):
                // the renderer lights it as the bore is lit (`AGENT_IN_BORE`).
                let bore = in_bore(self.structures.as_deref(), level, x, y, z);
                if bore.is_some() {
                    self.in_bores += 1;
                }
                // Steer from the heading rate: the bicycle model, tan(steer) = wheelbase * yaw rate / speed.
                let dt = frame.time - car.time;
                let mut steer = car.steer;
                if dt > 1e-4 {
                    let mut dh = a.heading - car.heading;
                    while dh > std::f32::consts::PI {
                        dh -= std::f32::consts::TAU;
                    }
                    while dh < -std::f32::consts::PI {
                        dh += std::f32::consts::TAU;
                    }
                    let rate = dh as f64 / dt;
                    let target = if a.speed > 0.3 { ((2.0 * car.half_base * rate) / a.speed as f64).atan() as f32 } else { car.steer };
                    let target = target.clamp(-MAX_STEER_RAD, MAX_STEER_RAD);
                    let k = (dt / 0.15).min(1.0) as f32;
                    steer += (target - steer) * k;
                }
                if let Some(cs) = self.cars.get_mut(&key) {
                    cs.heading = a.heading;
                    cs.time = frame.time;
                    cs.steer = steer;
                }
                let id = ((ri as u64) << 32) | u64::from(a.id);
                let route_rot = Quat::from_rotation_y(a.heading) * Quat::from_rotation_x(-pitch);
                let (pos, rotation, speed) = self.physical.get(&id).copied()
                    .unwrap_or(([x as f32,y as f32,z as f32], route_rot.to_array(), a.speed));
                if self.separate {
                    crowd.vehicles.push(self.vehicle_footprint(&lib, car, pos, rotation, [s, c]));
                }
                let spin = wheel_angle(a.anim as f64, car.wheel_radius).rem_euclid(std::f64::consts::TAU) as f32;
                // (`--npc-life`) a resident's car: its keyfob flash on the hazards, its driver's door open.
                let (sim_flags, door_open) = match vrich {
                    Some(vr) => (if vr.lock_flash { a.flags | FLAG_HAZARDS } else { a.flags }, vr.driver_door_open.clamp(0.0, 1.0)),
                    None => (a.flags, 0.0),
                };
                // (the level rides in the instance flags; the renderer gets the lamp, strobe & incident FX flags.)
                let flags = pack_vehicle_gpu_flags(sim_flags, a.kind, blink, strobe, bore, false, r.incident_fx_for(vi));
                self.vehicle_slots.push(VehicleSlot { id, index: out.len() });
                let body = GpuAgent {
                    pos,
                    model: car.model,
                    rot: rotation,
                    color: car.color,
                    flags,
                    anim: spin,
                    steer,
                    speed,
                    scale: eo_data::groundscale::vehicles() as f32, // the trial's visual vehicle scale, 1.0 unless set
                    clip_phase: door_open,
                    clip: 0,
                };
                if a.kind == eo_sim::output::KIND_BICYCLE {
                    let cyclist = match vrich {
                        Some(v) => (v.seated_driver_citizen_id != ID_NONE).then(|| Person::resident(&lib, ri, v.seated_driver_citizen_id, v.driver_avatar_override)),
                        None => (a.flags & eo_sim::output::FLAG_PARKED == 0).then(|| Person::traffic(&lib, ri, a.id)),
                    };
                    if self.emit_cyclist(&lib, &car, body, a.anim, cyclist, out) { continue; }
                }
                out.push(body);
                let mut hero_seated = false;
                // (`--npc-hero` with `--npc-life`) a seated driver in an occupied car near the camera,
                // posed live (no unposed standing driver through a far car's roof).
                if live && self.hero.seated_drivers && !lib.meta.people_models.is_empty() && (Vec3::from(pos) - cam_ref).length() <= seated_max_dist {
                    if let Some(vr) = vrich.filter(|vr| vr.seated_driver_citizen_id != ID_NONE) {
                        self.seat_driver(&lib, ri, vr, seated_rich.get(&vr.seated_driver_citizen_id).copied(), car.model, pos, rotation, steer, bore, r.origin, out, &mut pending);
                        hero_seated = true;
                    }
                }
                if !hero_seated && let Some(eye) = self.driver_eye {
                    let drawn = body;
                    if let Some(v) = vrich {
                        if v.seated_driver_citizen_id != ID_NONE {
                            consider_driver(&mut drivers, id, eye, drawn, Person::resident(&lib, ri, v.seated_driver_citizen_id, v.driver_avatar_override), self.driver_far);
                        } else if self.parked_occupants && a.flags & eo_sim::output::FLAG_PARKED != 0
                            && !r.npc_rich.iter().any(|n| n.vehicle_id == a.id && n.car_access != CarAccessPhase::None) {
                            // (nobody is getting in or out of it)
                            consider_driver(&mut drivers, id, eye, drawn, Person::traffic(&lib, ri, a.id), self.driver_far);
                        } else if eye.distance_squared(drawn.pos.into()) <= crate::occupants::DRIVER_RADIUS_M.powi(2) {
                            transferring_cars.insert(a.id, drawn);
                        }
                    } else if (self.parked_occupants || a.flags & eo_sim::output::FLAG_PARKED == 0) && !matches!(a.kind, eo_sim::output::KIND_BICYCLE | eo_sim::output::KIND_MOTORCYCLE) {
                        consider_driver(&mut drivers, id, eye, drawn, Person::traffic(&lib, ri, a.id), self.driver_far);
                    }
                }
            }
            if lib.meta.people_models.is_empty() {
                continue;
            }
            let activities: HashMap<_,_> = r.activities.iter().copied().collect();
            for (walker_index, a) in r.walkers.iter().enumerate() {
                let key = (ri, a.id);
                // An online recipe survives transport ID remapping. Never
                // use the appearance key for tracking, ground or collisions.
                let remote = r.walker_looks.get(walker_index).filter(|p| p.id == a.id);
                let look = remote.map(|p| p.birth);
                let appearance = look.unwrap_or(a.id);
                let outfit_for_walk = || lib.generator.map_or(u32::MAX, |g| {
                    look.map_or_else(|| g.walker(ri, a.id), |id| g.network_walker(id))
                });
                // A bad sample must not erase a person for one frame. Reuse
                // only that actor's recent feet, in this region's coordinates.
                let mut recovered;
                let a = if self.walk_map.is_some() && (!a.pos[0].is_finite() || !a.pos[2].is_finite() || !a.heading.is_finite() || !a.speed.is_finite()) {
                    let id = ((ri as u64) << 32) | u64::from(a.id);
                    let Some(&(p,_)) = self.last_feet.get(&id).filter(|(_,t)| (0.0..=0.5).contains(&(frame.time - *t))) else { continue };
                    recovered = *a;
                    recovered.pos = [(p[0] as f64 - ox) as f32, p[1], (p[2] as f64 - oz) as f32];
                    recovered.speed = 0.0;
                    if !recovered.heading.is_finite() { recovered.heading = self.walkers.get(&key).and_then(|w|w.vis_yaw).unwrap_or_default(); }
                    if !recovered.anim.is_finite() { recovered.anim = 0.0; }
                    &recovered
                } else { a };
                let (sx, sz) = (ox + a.pos[0] as f64, oz + a.pos[2] as f64);
                if !(sx.is_finite() && sz.is_finite()) {
                    // A walker the simulation has at NaN (a standing group's members whose leader's
                    // heading is NaN; it happens on main too) is not drawn this frame: the footing
                    // search below (`supported_segment`) halves its segment until the halves meet,
                    // which with NaN they never do, and the feed thread's stack overflowed.
                    continue;
                }
                let rich = if npc_rich.is_empty() { None } else { npc_rich.get(&a.id).copied() };
                // With only a lead installed, render solely the explicitly
                // assigned role. Simulated walkers retain their state unseen.
                let assigned = if lib.meta.resident_count() == 0 {
                    let id = (ri as u64) << 32 | u64::from(a.id);
                    let ordinal = match remote {
                        Some(s) => s.cast_page.then_some(usize::from(s.birth as u16)),
                        None => self.context.local_cast.as_deref().and_then(|v| v.binary_search(&id).ok()),
                    };
                    ordinal.and_then(|slot| {
                        let cast = cast?;
                        let model = *cast.models.get(slot)?;
                        Some((model, cast.first_pool + slot))
                    })
                } else {
                    None
                };
                if let Some(nr) = rich {
                    // (`--npc-life`) a companion dog: its own procedural body, no human rig.
                    if nr.body_kind == NpcBodyKind::CompanionDog {
                        if self.life.skinned_dogs && lib.creature(crate::creatures::BULLDOG.name).is_some() {
                            let y = self.walker_y(sx, sz, None) as f32;
                            dogs.push(PendingDog { key: (ri, a.id), owner: (ri, nr.citizen_id), pos: [sx as f32, y, sz as f32], heading: a.heading, speed: a.speed, state: nr.dog, origin: [ox, oz] });
                            continue;
                        }
                        if let Some(dm) = lib.meta.dog_model {
                            let y = self.walker_y(sx, sz, None) as f32;
                            let bob = if a.speed > 0.1 { a.anim.sin().abs() * 0.032 } else { 0.0 };
                            let dog_color = if self.life.npc_fade { pack_npc_fade_color(nr.visibility) } else { 0xffffffff };
                            let scale = eo_data::groundscale::people() as f32;
                            let dog_index = out.len();
                            out.push(GpuAgent {
                                pos: [sx as f32, y + bob, sz as f32],
                                model: dm,
                                rot: Quat::from_rotation_y(a.heading).to_array(),
                                color: dog_color,
                                flags: 0,
                                anim: 0.0,
                                steer: 0.0,
                                speed: a.speed,
                                scale,
                                clip_phase: 0.0,
                                clip: 0,
                            });
                            self.dog_slots.push(DogSlot {
                                id: ((ri as u64) << 32) | u64::from(a.id),
                                owner_id: 0,
                                index: dog_index,
                                owner_index: usize::MAX,
                                leash_start: 0,
                                leash_count: 0,
                                feet: [sx as f32, y, sz as f32],
                                owner_hand: None,
                                owner_vel: [0.0; 3],
                                collar_offset: [0.0; 3],
                                leash_length: 0.0,
                                stride_m: 0.42 * scale,
                                phase: 0.0,
                                running: a.speed > DOG_RUN_ABOVE,
                                action_in_place: false,
                                heading: a.heading,
                                speed: a.speed,
                            });
                        }
                        continue;
                    }
                    // No child rig is installed. Scaling down an adult would
                    // introduce an unrelated face, body and gait.
                    if nr.body_kind == NpcBodyKind::Child { continue; }
                    // Region's ambient social records repeat the walker ID as citizen_id.
                    // Keep them in the ambient population, including on social state changes.
                    let ambient = nr.citizen_id == ID_NONE || (nr.citizen_id == a.id && a.id < eo_sim::life::RESIDENT_WALKER_ID_BASE);
                    let former = r.former_drivers.iter().find(|(walker,_)| *walker==a.id);
                    let person = if let Some(&(_,key)) = former {
                        if key >> 63 != 0 {
                            Person::corridor(&lib, key as u32)
                        } else if key as u32 == eo_sim::life::RESIDENT_VEHICLE_ID_BASE + nr.citizen_id {
                            Person::resident(&lib, ri, nr.citizen_id, nr.avatar_override)
                        } else {
                            Person::traffic(&lib, ri, key as u32)
                        }
                    } else if ambient {
                        Person { id: appearance, avatar: nr.avatar_override, outfit: outfit_for_walk() }
                    } else {
                        Person::resident(&lib, ri, nr.citizen_id, nr.avatar_override)
                    };
                    if self.walkers.get(&key).is_none_or(|w| w.outfit != person.outfit) {
                        let cid = person.id;
                        let k = if ambient && lib.generator.is_some() { format!("ambient-{cid}") } else { format!("citizen-{cid}") };
                        let shape = height_shape(&k);
                        let offset = eo_sim::rng::keyed_random(&k, "civilian-clip") as f32;
                        let Some((mut m, mut pool)) = resident_model(&lib, person).or(assigned) else { continue };
                            if former.is_none() && (self.walk_map.is_none() || ambient) && (lib.generator.is_none() || crate::people_variety::on()) && (self.driver_eye.is_none() || nr.vehicle_id == ID_NONE) && nr.avatar_override == AVATAR_DEFAULT && self.separate && lib.meta.people_models.len() > 1 {
                                (m, pool) = self.crowd_model(ri, [sx, sz], &k, (m, pool));
                            }
                        let model = m;
                        let scale = ((1.0 + 0.04 * shape) * lib.meta.person_scale(pool)) as f32;
                        let mut loco = crate::locomotion::LocomotionState::default();
                        loco.seed_phase(offset as f64);
                        let w = Walker { look: 0, model, outfit: person.outfit, scale, offset, pool, motion: Default::default(), loco, at: [sx, sz], support_y: None, seen: frame.time, first_seen: spawn_first_seen, vis_yaw: None, vis_speed: None, vis_bank: 0.0 };
                        self.walkers.insert(key, w);
                    }
                }
                // The rich path already selected or refreshed this walker.
                if rich.is_none() && self.walkers.get(&key).is_none_or(|w| look.is_some() && w.outfit != outfit_for_walk()) {
                    let k = format!("ambient-{appearance}");
                    let fams = &lib.meta.people_models;
                    let outfit = outfit_for_walk();
                    let count = lib.meta.resident_count();
                    let key_index = lib.generator.map_or_else(
                        || (eo_sim::rng::keyed_random(&k, "civilian-family") * count as f64) as usize,
                        |g| g.model(outfit, count),
                    );
                    let Some(mut f) = lib.meta.resident_pool(key_index).or_else(|| assigned.map(|(_, p)| p)) else { continue };
                    if self.separate && (lib.generator.is_none() || crate::people_variety::on()) {
                        f = self.crowd_model(ri, [sx, sz], &k, (fams[f], f)).1;
                    }
                    // `NPC_HEIGHT_SHAPE_RANGE`: height x (1 +- 0.04 shape).
                    let shape = height_shape(&k);
                    let mut loco = crate::locomotion::LocomotionState::default();
                    let offset = eo_sim::rng::keyed_random(&k, "civilian-clip") as f32;
                    loco.seed_phase(offset as f64);
                    let w = Walker { look: 0, model: fams[f], outfit, scale: ((1.0 + 0.04 * shape) * lib.meta.person_scale(f)) as f32, offset, pool: f, motion: Default::default(), loco, at: [sx, sz], support_y: None, seen: frame.time, first_seen: spawn_first_seen, vis_yaw: None, vis_speed: None, vis_bank: 0.0 }; // * person_scale: the mean stature of its sex, times the trial's people scale
                    self.walkers.insert(key, w);
                }
                self.dress(); // (`--people-unique`) before the walker is read
                let smooth_motion = self.life.handheld_props || self.life.npc_fade;
                let (w, walker_first_seen, out_yaw, out_bank, out_speed) = {
                    let e = self.walkers.get_mut(&key).expect("inserted above");
                    let previous = *e;
                    let dt = frame.time - previous.seen;
                    let re_emerged = !is_cut_or_init && dt > 0.5;
                    // A walker can disappear for one snapshot and return
                    // with a fresh simulation phase. Continuity filtering
                    // would mistake that reset for backwards packet jitter.
                    // Keep the chosen style, re-anchor only its phase.
                    if is_cut_or_init || re_emerged
                        || self.last_build_time.is_some_and(|last| previous.seen < last - 1e-6)
                    {
                        e.motion.seen = false;
                    }
                    if re_emerged {
                        // Re-emerging from an indoor portal or recycled ID: fade in smoothly.
                        e.first_seen = frame.time;
                    } else if is_cut_or_init {
                        e.first_seen = frame.time - 10.0;
                    }
                    let (oy, ob, os) = if !smooth_motion || is_cut_or_init || re_emerged || !(dt > 0.0 && dt <= 0.5) || e.vis_yaw.is_none() || e.vis_speed.is_none() || !a.heading.is_finite() {
                        e.vis_yaw = Some(a.heading);
                        e.vis_speed = Some(a.speed);
                        e.vis_bank = 0.0;
                        (a.heading, 0.0, a.speed)
                    } else {
                        let dtf = dt as f32;
                        let prev_speed = e.vis_speed.unwrap_or(a.speed);
                        let tau_s = if a.speed >= prev_speed { 0.14 } else { 0.20 };
                        let ks = 1.0 - (-dtf / tau_s).exp();
                        let mut ns = prev_speed + (a.speed - prev_speed) * ks;
                        if a.speed <= 0.01 && ns < 0.04 {
                            ns = 0.0;
                        }
                        let prev_yaw = e.vis_yaw.unwrap_or(a.heading);
                        let diff = wrap_angle_f32(a.heading - prev_yaw);
                        let walking_now = ns > 0.25 || a.speed > 0.25;
                        let tau_y = if walking_now { 0.11 } else { 0.15 };
                        let max_rate = if walking_now { 5.5 } else { 3.6 };
                        let ky = 1.0 - (-dtf / tau_y).exp();
                        let step = (diff * ky).clamp(-max_rate * dtf, max_rate * dtf);
                        let ny = wrap_angle_f32(prev_yaw + step);
                        let yaw_rate = step / dtf;
                        let lean_weight = ((ns - 0.35) / 1.0).clamp(0.0, 1.0);
                        let target_bank = (-yaw_rate * 0.022 * lean_weight).clamp(-0.061, 0.061);
                        let kb = 1.0 - (-dtf / 0.14).exp();
                        let nb = e.vis_bank + (target_bank - e.vis_bank) * kb;
                        e.vis_yaw = Some(ny);
                        e.vis_speed = Some(ns);
                        e.vis_bank = nb;
                        (ny, nb, ns)
                    };
                    e.at = [sx, sz];
                    e.seen = frame.time;
                    (previous, e.first_seen, oy, ob, os)
                };
                let (mut x, mut z) = (sx, sz);
                // (`--npc-life`) a resident inside a walkable interior, or getting into or out of its car.
                let interior_y = rich.map(|nr| nr.interior_y).filter(|y| y.is_finite());
                // under umbrellas the walkers do not file one behind another: each
                // keeps their own side of the line, up to 0.45 m
                if interior_y.is_none() && rich.is_some_and(|nr| nr.held_prop == HeldPropKind::Umbrella) {
                    let side = (f64::from(a.id.wrapping_mul(0x9E37_79B9) >> 24) / 255.0 - 0.5) * 0.9;
                    let (s, c) = f64::from(a.heading).sin_cos();
                    (x, z) = (x + c * side, z - s * side);
                }
                // Elevated upper-storey walkway deck (e.g., 2F Great Nave mezzanine gallery).
                let deck_offset = (level_of_flags(a.flags) > 0 && a.pos[1].is_finite() && a.pos[1] > 0.5)
                    .then_some(f64::from(a.pos[1]));
                let in_car_access = rich.is_some_and(|nr| matches!(nr.car_access, CarAccessPhase::EnterCar | CarAccessPhase::ExitCar));
                // The simulation's footways come from the class street model
                // (eo-sim `native`), narrower than the surveyed street the
                // renderer draws: a walker it puts on a drawn carriageway away
                // from a crossing is drawn on the drawn footway beside it.
                if a.flags & FLAG_CROSSING == 0 && interior_y.is_none() && deck_offset.is_none() && !in_car_access {
                    // Do not eject riders standing on a raised walkable deck (such as a 6-inch
                    // concrete rail boarding island in the street median) onto a distant sidewalk.
                    let on_raised_deck = self.decks.as_ref().is_some_and(|d| {
                        let gy = self.ground.y(x, z);
                        d.support(x, z, gy + WALKER_STEP_M).is_some_and(|top| top > gy + 0.05)
                    });
                    if !on_raised_deck
                        && let Some(p) = self.carriageways.as_ref().and_then(|c| c.footway_beside(x, z))
                    {
                        x = p[0];
                        z = p[1];
                        self.moved_to_footway += 1;
                    }
                }
                let y = match (interior_y, deck_offset) {
                    (Some(iy), _) => f64::from(iy),
                    (None, Some(off)) => walker_y_elevated(&self.ground, self.plazas.as_deref(), self.decks.as_deref(), x, z, off),
                    (None, None) => {
                        let previous = w.support_y.filter(|_| (sx-w.at[0]).hypot(sz-w.at[1]) < 4.0).map(|h| (w.at,h));
                        self.walker_y(x, z, previous)
                    }
                };
                if let Some(w) = self.walkers.get_mut(&key) { w.support_y = Some(y); }
                if (self.separate || self.walk_map.is_some()) && !in_car_access {
                    let party = if a.flags & FLAG_PARTY != 0 {
                        let slot = ((a.flags & FLAG_PARTY_SLOT_MASK) >> FLAG_PARTY_SLOT_SHIFT) as u32;
                        ((ri as u64) << 32 | a.id.wrapping_sub(slot) as u64) + 1
                    } else {
                        0
                    };
                    crowd.add_walker(&lib, w, y as f32, party, interior_y.is_some() || deck_offset.is_some());
                }
                let activity = a.kind.saturating_sub(KIND_WALKER_BASE);
                let live_phone_cue = crate::npc_live_motion::enabled()
                    .then(|| rich.map(|nr| nr.behavior.action_cue))
                    .flatten()
                    .filter(|cue| {
                        matches!(
                            cue,
                            eo_sim::output::NpcActionCue::Dial911 | eo_sim::output::NpcActionCue::FilmPhone
                        )
                    });
                let clip = if live_phone_cue.is_some() {
                    CLIP_PHONE
                } else {
                    match activity {
                        2 => CLIP_TALK,
                        3 => CLIP_PHONE,
                        _ => CLIP_IDLE,
                    }
                };
                let secs = lib.meta.clip_seconds[clip as usize].max(0.1) as f64;
                let mut anim = fract(a.anim as f64 / std::f64::consts::TAU) as f32;
                let mut clip_phase = fract(frame.time / secs + w.offset as f64) as f32;
                let mut clip = clip;
                let mut steer = 0.0f32;
                let mut rot = if out_bank.abs() > 1e-4 {
                    (Quat::from_rotation_y(out_yaw) * Quat::from_rotation_z(out_bank)).normalize()
                } else {
                    Quat::from_rotation_y(out_yaw)
                }
                .to_array();
                let mut active_slot = None;
                let dt_w = (frame.time - w.seen).clamp(0.0, 0.25);
                // (`--no-corridor-life`) Citywide everyday SF street-life enrichment runs ONLY
                // when `--play-look` / `--npc-hero-gait` or `--npc-life` (`handheld_props`) is
                // active alongside `corridor_life`, guaranteeing 0.000 ms default `medium` parity.
                let citywide_play = self.corridor_life && (self.life.handheld_props || lib.meta.motion.npc_hero_gait);
                let city_prop = if citywide_play
                    && interior_y.is_none()
                    && !in_car_access
                    && !lib.meta.handheld_prop_models.is_empty()
                    && rich.is_none_or(|nr| nr.held_prop == HeldPropKind::None)
                    && activity != 3
                    && activity != 6
                {
                    crate::corridor_life::everyday_walker_prop(a.id, x, z)
                } else {
                    None
                };
                let effective_prop = rich
                    .map(|nr| nr.held_prop)
                    .filter(|&p| p != HeldPropKind::None)
                    .or(city_prop);
                let on_phone = activity == 3 || effective_prop == Some(HeldPropKind::Phone) || live_phone_cue.is_some();
                let has_handheld_pool = self.life.handheld_props || (citywide_play && !lib.meta.handheld_prop_models.is_empty());
                let carrying_non_phone_prop = has_handheld_pool
                    && (effective_prop.is_some_and(|p| !matches!(p, HeldPropKind::None | HeldPropKind::Phone))
                        || activity == 6);
                // (`--no-corridor-life`) Sample local terrain grade along walking heading for
                // slope-adapted uphill/downhill posture and natural uphill pace reduction.
                let (slope_grade, slope_pace) = if self.corridor_life && interior_y.is_none() && deck_offset.is_none() && !in_car_access && out_speed > 0.15 {
                    let (sy, cy) = (out_yaw as f64).sin_cos();
                    let y_ahead = self.walker_y(x + 0.55 * sy, z + 0.55 * cy, Some(([x, z], y)));
                    let y_behind = self.walker_y(x - 0.55 * sy, z - 0.55 * cy, Some(([x, z], y)));
                    let grade = (((y_ahead - y_behind) / 1.10) as f32).clamp(-0.65, 0.65);
                    let grade = if crate::alive::on() { street_grade(y_behind, y, y_ahead, grade) } else { grade };
                    (grade, crate::corridor_life::slope_pace_factor(grade))
                } else {
                    (0.0, 1.0)
                };
                let drawn_speed = out_speed * slope_pace;
                // the walk styles and the imported clips.
                let mo = &lib.meta.motion;
                if mo.any() {
                    let corridor_override = if self.corridor_life && mo.corridor_life {
                        match crate::corridor_life::classify_slope_gait(slope_grade) {
                            Some(crate::motion::GaitKind::UphillWalk) => mo.uphill_style,
                            Some(crate::motion::GaitKind::DownhillWalk) => mo.downhill_style,
                            _ if carrying_non_phone_prop && !on_phone => match effective_prop {
                                Some(HeldPropKind::CoffeeCup) => mo.carry_coffee_style,
                                Some(HeldPropKind::GroceryBag | HeldPropKind::Briefcase) => mo.carry_bag_style,
                                _ => None,
                            },
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(ws) = self.walkers.get_mut(&key) {
                        // (`--npc-live-motion`) Dial911/FilmPhone action cues map crowd walkers onto phone loops.
                        let phone_action_loop = live_phone_cue.and_then(|cue| {
                            let fam = match cue {
                                eo_sim::output::NpcActionCue::FilmPhone => crate::motion::Family::Photo,
                                _ => crate::motion::Family::Call,
                            };
                            crate::motion::standing_for_family(mo, &mut ws.motion, fam, a.id)
                                .or_else(|| crate::motion::standing_for_family(mo, &mut ws.motion, crate::motion::Family::Call, a.id))
                        });
                        // (`--npc-life`) a resident's standing loop from its social state and errand;
                        // (`--no-corridor-life`) citywide sidewalk waiters, phone browsers & view admirers.
                        let rich_loop = if phone_action_loop.is_some() {
                            None
                        } else {
                            rich
                                .and_then(crate::motion::MotionMeta::rich_standing_family)
                                .and_then(|fam| crate::motion::standing_for_family(mo, &mut ws.motion, fam, a.id))
                        };
                        let city_stand = if phone_action_loop.is_none() && rich_loop.is_none() && citywide_play && a.speed <= 0.10 {
                            let fam = crate::corridor_life::everyday_standing_family(a.id, activity, a.flags as u32, on_phone);
                            crate::motion::standing_for_family(mo, &mut ws.motion, fam, a.id)
                        } else {
                            None
                        };
                        let eff_activity = if live_phone_cue.is_some() { 3 } else { activity };
                        if let Some((slot, l)) = phone_action_loop
                            .or(rich_loop)
                            .or(city_stand)
                            .or_else(|| crate::motion::standing_with_props(mo, &mut ws.motion, eff_activity, a.flags as u32, a.id, has_handheld_pool))
                        {
                            clip = slot as u32;
                            clip_phase = mo.clip_phase(slot, l, frame.time / mo.loop_seconds(slot, l).max(0.1) + w.offset as f64);
                        }
                        // (`--cafe-life`) a motion played once: sitting down, rising, a sip from the table and back
                        if let Some(nr) = rich.filter(|nr| nr.hint_progress.is_finite())
                            && let Some(fam) = crate::motion::MotionMeta::rich_standing_family(nr)
                            && let Some((slot, phase)) = mo.sample_transition(fam, &crate::motion::walker_key(a.id), f64::from(nr.hint_progress))
                        {
                            (clip, clip_phase) = (slot, phase);
                        }
                        if mo.styled() {
                            // (`--npc-life`) an angry or rushed resident walks so, where the walk is cooked;
                            // residents carrying a non-phone prop avoid hands-in-pockets / arms-folded walks.
                            let mut rich_override = None;
                            if let Some(nr) = rich {
                                rich_override = if nr.social_state == SocialState::StormOff || nr.activity_hint == NpcActivityHint::WalkAngry || nr.anger > 0.65 {
                                    mo.style_index("Angry").or_else(|| mo.style_index("Rushed"))
                                } else if nr.activity_hint == NpcActivityHint::WalkRushed {
                                    mo.brisk_style.or_else(|| mo.style_index("Rushed"))
                                } else {
                                    None
                                };
                                if let Some(i) = rich_override {
                                    ws.motion.style = Some(i);
                                    ws.motion.phone_style = false;
                                }
                            }
                            if carrying_non_phone_prop && !on_phone && ws.motion.style.is_none_or(|i| mo.is_hands_occupied_style(i)) {
                                if let Some(i) = mo.pick_free_hands_style(w.pool, (a.speed as f64).max(1.2), w.scale, &crate::motion::walker_key(a.id)) {
                                    ws.motion.style = Some(i);
                                    ws.motion.phone_style = false;
                                }
                            }
                            if mo.realistic_gait || mo.npc_hero_gait {
                                if a.speed > 0.05 {
                                    ws.motion.pace = a.speed as f64;
                                }
                                let wk = crate::motion::walker_key(a.id);
                                if rich_override.is_none() && (ws.motion.style.is_none() || ws.motion.phone_style != on_phone) {
                                    // Pick a walking base style (clamped <= 2.0 m/s so joggers
                                    // transition Jog <-> Walk <-> Idle smoothly at crossings).
                                    let walk_pace = ws.motion.pace.clamp(0.85, 2.0);
                                    let st = if carrying_non_phone_prop && !on_phone {
                                        mo.pick_free_hands_style(w.pool, walk_pace, w.scale, &wk)
                                            .unwrap_or_else(|| mo.pick_style(w.pool, walk_pace, w.scale, on_phone, &wk))
                                    } else {
                                        mo.pick_style(w.pool, walk_pace, w.scale, on_phone, &wk)
                                    };
                                    ws.motion.phone_style = on_phone;
                                    ws.motion.style = Some(st);
                                }
                                let walk_style = corridor_override.unwrap_or_else(|| ws.motion.style.unwrap_or(0));
                                let (jog_style, run_style, sprint_style) = if on_phone || carrying_non_phone_prop || corridor_override.is_some() {
                                    let [jog, run, sprint] = mo.carry_gaits.get(walk_style)
                                        .copied().flatten().unwrap_or([walk_style; 3]);
                                    (Some(jog), Some(run), Some(sprint))
                                } else {
                                    (
                                        Some(mo.pick_jog_style(&wk)),
                                        Some(mo.pick_run_style(&wk)),
                                        Some(mo.pick_sprint_style(&wk)),
                                    )
                                };
                                let lout = ws.loco.step(
                                    mo,
                                    &crate::locomotion::LocomotionInput {
                                        pos_xz: [x, z],
                                        yaw: out_yaw as f64,
                                        speed: drawn_speed as f64,
                                        dt: dt_w,
                                        scale: w.scale,
                                        pool: w.pool,
                                        walk_style,
                                        jog_style,
                                        run_style,
                                        sprint_style,
                                        stand_clip: clip,
                                        stand_phase: clip_phase,
                                        crouch_idle: None,
                                        crouching: false,
                                        airborne: false,
                                        allow_turn_step: activity != 2,
                                        allow_lean: true,
                                    },
                                );
                                anim = lout.anim;
                                steer = lout.steer;
                                clip = lout.clip;
                                clip_phase = lout.clip_phase;
                                rot = lout.rot;
                                ws.motion.phase = lout.phase;
                                active_slot = Some((lout.active_style, lout.phase as f32, lout.stride_m));
                            } else if let Some(st) = corridor_override {
                                let gait = (a.anim as f64 / std::f64::consts::TAU).rem_euclid(1.0);
                                let sim_pace = (out_speed as f64).max(0.05);
                                if !ws.motion.seen {
                                    ws.motion.phase = gait;
                                    ws.motion.seen = true;
                                } else {
                                    let dc = (gait - ws.motion.last_gait).rem_euclid(1.0);
                                    if dc < 0.9 {
                                        // `eo-sim` generated `dc` at `out_speed`; keep `sim_stride` matched to `out_speed`
                                        // so baked stride odometer matches actual ground displacement without foot sliding.
                                        let sim_stride = crate::gait::stride(sim_pace, crate::gait::REFERENCE_HEIGHT_M);
                                        let s = mo.walk_of(w.pool, st)[0] as f64 * w.scale as f64;
                                        ws.motion.phase = (ws.motion.phase + dc * sim_stride / s.max(0.2)).rem_euclid(1.0);
                                    }
                                }
                                ws.motion.last_gait = gait;
                                anim = mo.walk_anim(st, ws.motion.phase);
                                active_slot = Some((st, ws.motion.phase as f32, mo.walk_of(w.pool, st)[0] * w.scale));
                            } else {
                                let gait = a.anim as f64 / std::f64::consts::TAU;
                                anim = crate::motion::walk_step(mo, &mut ws.motion, w.pool, a.id, gait, drawn_speed as f64, w.scale, on_phone);
                            }
                        }
                    }
                }
                let agent_index = out.len();
                let action = activities.get(&a.id).copied().or_else(|| {
                    (self.walk_map.is_some() && rich.is_some_and(|nr|nr.social_state==SocialState::Greeting && nr.social_partner==ID_NONE))
                        .then_some(eo_sim::activities::Performance{pose:eo_sim::activities::Pose::Wave,..Default::default()})
                });
                if !in_car_access {
                    self.remember_walker(key, ((ri as u64) << 32) | u64::from(a.id), agent_index, [x as f32, y as f32, z as f32], a.speed, anim, active_slot);
                    self.walker_slots.last_mut().unwrap().action = action;
                    if cast.is_some()
                        && a.kind >= KIND_WALKER_BASE && a.id < eo_sim::life::RESIDENT_WALKER_ID_BASE
                        && rich.is_none_or(|p| p.body_kind == NpcBodyKind::Adult
                            && p.avatar_override == AVATAR_DEFAULT && (p.citizen_id == ID_NONE || p.citizen_id == a.id)
                            && p.vehicle_id == ID_NONE && p.car_access == CarAccessPhase::None
                            && p.activity_hint != NpcActivityHint::SeatedDriver)
                        && !r.former_drivers.iter().any(|&(id, _)| id == a.id)
                    {
                        // A snapshot can omit any walkers. Only the named birth
                        // page can bind roles, independent of client camera or
                        // arrival order. Reuse the local slot for motion and
                        // diagnostics, skipping the nearest-person search.
                            let index = self.walker_slots.len() - 1;
                            if remote.is_none() && self.context.local_cast.is_none() {
                                self.portrait_slots.push(index);
                            } else {
                                let ordinal = if let Some(identity) = remote {
                                    identity.cast_page.then_some(usize::from(identity.birth as u16))
                                } else {
                                    let id = self.walker_slots[index].id;
                                    self.context.local_cast.as_deref().and_then(|ids| ids.binary_search(&id).ok())
                                };
                                if let Some(role) = ordinal.and_then(|i| self.portraits.get_mut(i)) {
                                    role.walker_id = Some(self.walker_slots[index].id);
                                    self.portrait_slots.push(index);
                                }
                            }
                    }
                }
                // The transition pose owns both hands. The last carried prop
                // can survive one simulation tick into car entry.
                if has_handheld_pool && action.is_none() && !in_car_access {
                    let prop_kind = effective_prop
                        .or_else(|| on_phone.then_some(HeldPropKind::Phone))
                        .or_else(|| {
                            (activity == 6).then(|| match a.id % 3 {
                                0 => HeldPropKind::CoffeeCup,
                                1 => HeldPropKind::GroceryBag,
                                _ => HeldPropKind::Briefcase,
                            })
                        });
                    if let Some(kind) = prop_kind {
                        held.push((agent_index, kind, self.walker_slots.len() - 1));
                    }
                }
                // (`--no-corridor-life`, `--no-npc-dogs`) Citywide neighborhood dog walkers: a
                // natural ~6.5% share of free-handed solo outdoor walkers on any SF sidewalk stroll
                // with a grounded skinned French bulldog on a catenary leash (strictly gated by
                // `citywide_play` for 0.000 ms default `medium` parity, and respecting `--no-npc-dogs`).
                if citywide_play
                    && !self.life.skinned_dogs
                    && !self.life.no_npc_dogs
                    && dogs.len() < 6
                    && interior_y.is_none()
                    && !in_car_access
                    && effective_prop.is_none()
                    && !on_phone
                    && activity != 6
                    && (a.flags & FLAG_PARTY) == 0
                    && (0.65..=1.55).contains(&drawn_speed)
                    && crate::corridor_life::everyday_dog_walker(a.id)
                    && lib.creature(crate::creatures::BULLDOG.name).is_some()
                    && lib.meta.leash_model.is_some()
                {
                    let (sy, cy) = (out_yaw as f64).sin_cos();
                    let (rx, rz) = (-cy, sy); // right perpendicular
                    let pick_side = |s: f64| -> Option<[f64; 2]> {
                        let px = x + sy * 0.42 + rx * s;
                        let pz = z + cy * 0.42 + rz * s;
                        let on_road = self.carriageways.as_ref().is_some_and(|c| c.footway_beside(px, pz).is_some());
                        (!on_road).then_some([px, pz])
                    };
                    if let Some([dx, dz]) = pick_side(0.46).or_else(|| pick_side(-0.46)) {
                        let dy = self.walker_y(dx, dz, Some(([x, z], y)));
                        let dog_owner_id = 0x8000_0000u32 | (a.id & 0x7fff_ffff);
                        owners.insert((ri, dog_owner_id), (agent_index, ((ri as u64) << 32) | u64::from(a.id)));
                        dogs.push(PendingDog {
                            key: (ri, dog_owner_id),
                            owner: (ri, dog_owner_id),
                            pos: [dx as f32, dy as f32, dz as f32],
                            heading: out_yaw,
                            speed: drawn_speed,
                            state: None,
                            origin: [ox, oz],
                        });
                    }
                }
                if self.life.skinned_dogs {
                    if let Some(nr) = rich.filter(|nr| nr.citizen_id != ID_NONE) {
                        owners.insert((ri, nr.citizen_id), (agent_index, ((ri as u64) << 32) | u64::from(a.id)));
                    }
                }
                let worn = if w.look != 0 { w.look } else { w.outfit };
                let walker_color = if self.life.npc_fade {
                    let t = ((frame.time - walker_first_seen).max(0.0) / NPC_FADE_IN_S).clamp(0.0, 1.0) as f32;
                    // The departing driver was visible throughout the transfer.
                    let exiting = r.former_drivers.iter().any(|(id,_)| *id == a.id);
                    let fade_in = if exiting { 1.0 } else { t * t * (3.0 - 2.0 * t) };
                    let portal = rich.map_or(1.0, |nr| nr.visibility.clamp(0.0, 1.0));
                    worn & pack_npc_fade_color(fade_in * portal)
                } else {
                    worn
                };
                set_down.extend(rich.and_then(|nr| crate::props::set_down_cup(&lib, nr, [ox, oz], out_yaw, walker_color)));
                if live && action.is_none() {
                    // (`--npc-hero`) keyed on its citizen (stable across walking, driving and venues).
                    let walker_id = ((ri as u64) << 32) | u64::from(a.id);
                    let citizen_key = if lib.generator.is_some() {
                        u64::from(w.outfit & 0xffffff)
                    } else {
                        rich.filter(|nr| nr.citizen_id != ID_NONE).map(|nr| u64::from(nr.citizen_id)).unwrap_or(walker_id)
                    };
                    pending.push(PendingPerson {
                        citizen_key, speaker: Some(walker_id), agent_index,
                        rich: rich.map(PendingRich::Borrowed), region_origin: r.origin,
                        seated_wheel_local: None, seated_steer_rad: 0.0, pose_override: None,
                    });
                }
                out.push(GpuAgent {
                    pos: [x as f32, y as f32, z as f32],
                    model: w.model,
                    rot,
                    color: walker_color,
                    // (the social group and elevated-deck level bits are the feed's, not the renderer's.)
                    flags: (a.flags & !(FLAG_PARTY | FLAG_PARTY_SLOT_MASK | FLAG_LEVEL_MASK)) as u32,
                    anim,
                    steer,
                    speed: drawn_speed,
                    scale: w.scale,
                    clip_phase,
                    clip,
                });
                if in_car_access && let Some(nr) = rich
                    && let Some(car) = transferring_cars.get(&nr.vehicle_id)
                    && let Some(cabin) = lib.meta.driver_cabins.get(&car.model) {
                    let a = out.last_mut().unwrap();
                    let entering = nr.car_access == CarAccessPhase::EnterCar;
                    let progress = if entering { nr.car_access_progress / eo_sim::life::ENTER_SEAT_FRAC }
                        else { (1.0 - nr.car_access_progress) / (1.0 - eo_sim::life::EXIT_SEAT_FRAC) };
                    let phase = 0.78 * progress.clamp(0.0, 1.0);
                    let sit = crate::occupants::settling(phase);
                    let rotation = Quat::from_array(car.rot);
                    let cushion = glam::Vec3::from(car.pos) + rotation * (glam::Vec3::from(cabin.seat) * car.scale);
                    a.pos = (glam::Vec3::from(a.pos).lerp(cushion, sit) + rotation * crate::occupants::sill_offset(sit) * a.scale).to_array();
                    let side = lib.models[car.model as usize].driver_door[0].signum();
                    a.rot = (rotation * Quat::from_rotation_y(-side * std::f32::consts::FRAC_PI_2 * (1.0 - sit))).to_array();
                    crate::occupants::Posture::car_entry(phase, cabin.seat[1]).apply(&lib, a);
                }
            }
        }
        if !frame.corridor.is_empty() {
            self.build_corridor(frame, &lib, blink, out, &mut crowd, &mut drivers);
        }
        // (`--pigeons`) the rock pigeons, wings folded on the ground and spread in the air.
        if !frame.fauna.is_empty() {
            self.build_fauna(frame, &lib, out);
        }
        if self.separate && !self.walker_slots.is_empty() {
            self.separate_crowd(out, &mut crowd);
        }
        if let Some(map) = &self.walk_map {
            // Filter after carriageway correction and separation, before
            // attaching hands, props and dogs. Never blend different IDs.
            self.last_feet.retain(|_, (_, t)| (0.0..=0.5).contains(&(frame.time - *t)));
            for (i, slot) in self.walker_slots.iter_mut().enumerate() {
                let a = &mut out[slot.index];
                if let Some(action) = slot.action {
                    // An authored path is height-aware, including stairs and
                    // moving seats. Street projection must never move its feet.
                    if action.pose != eo_sim::activities::Pose::Wave || crowd.interior.binary_search(&i).is_ok() {
                        a.pos = slot.feet;
                    }
                    self.last_feet.insert(slot.id,(a.pos,frame.time));
                    continue;
                }
                let surface = slot.id >> 63 == 0 && crowd.interior.binary_search(&i).is_err();
                let goal = [f64::from(a.pos[0]), f64::from(a.pos[2])];
                let mut target = if surface {map.outside(goal)} else {goal};
                let prev = self.last_feet.get(&slot.id).copied();
                if let Some((last, time)) = prev {
                    let from = [last[0] as f64,last[2] as f64];
                    let dt = (frame.time-time).clamp(0.0,0.12);
                    let distance = (target[0]-from[0]).hypot(target[1]-from[1]);
                    let budget = (f64::from(a.speed).abs()+1.8).clamp(2.5,6.0)*dt;
                    if surface {
                        target = map.constrain(from, target, budget);
                    } else if distance > budget {
                        for j in 0..2 { target[j] = from[j]+(target[j]-from[j])*budget/distance; }
                    }
                }
                if surface && target != goal {
                    a.pos[1] = walker_y_parts(&self.ground, self.plazas.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref(), target[0],target[1],
                        prev.map(|(p,_)|([p[0] as f64,p[2] as f64],p[1] as f64))) as f32;
                }
                a.pos[0] = target[0] as f32;
                a.pos[2] = target[1] as f32;
                slot.feet = a.pos;
                self.last_feet.insert(slot.id,(a.pos,frame.time));
            }
        }
        if self.walk_map.is_some() {
            for slot in &mut self.walker_slots {
                let Some(action)=slot.action else {continue};
                let a=&mut out[slot.index];
                if action.moving.is_some() {a.rot=action.tilt;}
                else {a.rot=(Quat::from_array(action.tilt)*Quat::from_array(a.rot)).to_array();}
                let Some(family)=visit_motion(action.pose) else {continue};
                let key=crate::motion::walker_key(slot.id as u32);
                let phase = (slot.id % 89) as f64 / 89.;
                let once = matches!(action.pose,eo_sim::activities::Pose::SitDown | eo_sim::activities::Pose::StandUp | eo_sim::activities::Pose::Tap);
                let drawn = apply_visit_motion(&lib, a, family, &key, frame.time, phase, once.then_some(f64::from(action.phase)));
                if action.moving.is_none() && let Some(family) = drawn.filter(|f| f.holds_phone()) && let Some(phone)=person_held_phone_instance(&lib,a,family) {
                    slot.held = Some(HeldSlot { index: out.len(), kind: HeldPropKind::Phone, live: false });
                    out.push(phone);
                }
            }
        }
        // (`FeedLifeConfig::skinned_dogs`) the dogs beside their owners as drawn, each on its leash.
        if !dogs.is_empty() || !self.dogs.is_empty() {
            if let Some(dog) = lib.creature(crate::creatures::BULLDOG.name) {
                self.emit_dogs(&lib, dog, &dogs, &owners, frame.time, out);
            }
        }
        // Override just the draw model before skinning and hand attachment.
        // Keep the clip, phase, flags, slot, fade and any unprofiled scale.
        if let Some(cast) = cast {
            let previous = self.portraits.iter().filter(|p| p.walker_id.is_some()).count();
            self.select_portraits(out, cam_ref);
            for (slot, (&model, choice)) in cast.models.iter().zip(&self.portraits).enumerate() {
                let (Some(id), Some(index)) = (choice.walker_id, choice.agent_index) else { continue };
                if slot >= previous {
                    eprintln!("MetaHuman actor bound to walker {id}, model {model} at {:?}", out[index].pos);
                }
                out[index].model = model;
                if let Some(scale) = cast.scale_for(model) {
                    out[index].scale = scale;
                }
                // Zero dye code preserves the source pigment while keeping the portal fade.
                out[index].color |= 0x00ff_ffff;
                // The daily map supplies world elevation to ambient social
                // targets. Convert a fitted actor's copy once, after separation.
                if self.walk_map.as_ref().is_some_and(|m| m.elevation.is_some())
                    && cast.actor_bind(model).is_some()
                    && let Some(person) = pending.iter_mut().find(|p| p.agent_index == index)
                    && let Some(rich) = person.rich()
                    && rich.walker_id == rich.citizen_id && rich.walker_id != ID_NONE
                    && rich.car_access == CarAccessPhase::None && rich.activity_hint != NpcActivityHint::SeatedDriver
                    && !rich.interior_y.is_finite() && rich.look_at[1].is_finite()
                {
                    let mut adjusted = *rich;
                    adjusted.look_at[1] -= out[index].pos[1];
                    person.rich = Some(PendingRich::Owned(Box::new(adjusted)));
                }
            }
        }
        // (`--npc-hero`) the live poses: the player among the people, then the pool.
        let mut posed: HashMap<usize, EvaluatedHero> = HashMap::new();
        let mut placed_start = None;
        if live {
            if let Some(p) = self.context.player.clone().filter(|p| p.visible) {
                self.add_player(&lib, p, out, &mut pending);
            }
            // Pose the authored bodies in the same bounded selection. Their permanent
            // rows follow held items and drivers, so neither owns a simulation slot.
            if let Some(people) = &self.context.placed {
                use std::hash::{Hash, Hasher};
                placed_start = Some(out.len());
                for person in people.iter() {
                    let mut key = std::collections::hash_map::DefaultHasher::new();
                    (&person.id, person.body.model).hash(&mut key);
                    pending.push(PendingPerson {
                        citizen_key: key.finish() | (1 << 63),
                        speaker: None, agent_index: out.len(), rich: None,
                        region_origin: [0.; 2], seated_wheel_local: None,
                        seated_steer_rad: 0., pose_override: None,
                    });
                    out.push(person.body);
                }
            }
            if !pending.is_empty() {
                // The draw-ordered emission list includes ambient errands
                // without a rich-state prop. Resolve only admitted live slots.
                let start = self.measure_live_pose.then(Instant::now);
                posed = self.pose_live(&lib, frame, out, &pending, cam_ref, &held);
                self.last_live_pose_ms = start.map(|t| t.elapsed().as_secs_f64() * 1e3);
            }
        }
        if let Some(first) = placed_start {
            out.truncate(first);
        }
        // (one line a person, once) who sits or stands still below ground, and what it was given.
        if self.walk_map.is_some() {
            say_seats(&self.walker_slots, out, &posed);
        }
        // Even an empty feed can interrupt a live pose without changing
        // the binding. Keep facial and clip state across brief misses.
        if let Some(cast) = cast {
            for (&model, p) in cast.models.iter().zip(&self.portraits) {
                if p.walker_id.is_some() && p.agent_index.is_none_or(|i| !posed.contains_key(&i)) {
                    self.pose_pool.interrupt_portrait(model);
                }
            }
        }
        out.append(&mut set_down);
        // (`--npc-life`) the residents' handheld props, in the baked pose's hands
        // (`--npc-hero`: in the live pose's, after its IK, for a person posed live).
        if !held.is_empty() && !lib.meta.handheld_prop_models.is_empty() {
            for (i, kind, owner) in held {
                let npc = out[i];
                let hero = posed.get(&i);
                let hands = hero.map(EvaluatedHero::live_hands);
                let grip = hero.and_then(|h| h.carry_origin);
                if let Some((prop, emission)) = crate::props::emit_with_grip_receipt(&lib, &npc, kind, hands.as_ref(), npc.pos[1], grip) {
                    let item = HeldSlot { index: out.len(), kind, live: hands.is_some() };
                    self.walker_slots[owner].held = Some(item);
                    if let Some(p) = self.portraits.first_mut()
                        && p.agent_index == Some(i) && p.walker_id == Some(self.walker_slots[owner].id)
                        && let Some(emission) = emission
                    {
                        p.held = Some(PortraitHeld { owner_slot: owner, item, emission });
                    }
                    out.push(prop);
                }
            }
        }
        for driver in drivers {
            if let Some((model, pool)) = resident_model(&lib, driver.person) {
                let scale = driver.person.driver_scale(&lib, pool);
                // Above this distance the hand movement is too small to resolve. Retain
                // the driver's identity and the neutral seated frame.
                let mut car = driver.car;
                if driver.distance > 12.0 * 12.0 { car.steer = 0.0; }
                if let Some(mut body) = crate::occupants::seated(&lib, &car, model, scale) {
                    body.color = driver.person.outfit;
                    body.clip = crate::occupants::CABIN_CLIP;
                    body.flags = driver.car.flags & (crate::AGENT_IN_BORE | (crate::BORE_DEPTH_MAX_Q << crate::BORE_DEPTH_SHIFT));
                    if self.driver_far.is_some() { body.flags |= crate::AGENT_CABIN_WIDE; }
                    self.drivers.insert(driver.id, out.len());
                    out.push(body);
                }
            }
        }
        if crate::people_variety::on() && self.separate && self.lib.meta.people_models.len() > 1 {
            self.respace(frame.time);
            self.dress();
        }
        // Generated walkers can churn even in a pedestrian-only world. Use
        // their own high-water mark and sweep at most once per simulation
        // second. Recent arrivals retain their motion through brief absences.
        let t = frame.time;
        let trim_cars = self.cars.len() > 8 * out.len().max(64);
        if trim_cars {
            self.cars.retain(|_, c| t - c.time < 5.0);
        }
        if lib.generator.is_some() {
            if self.walkers.len() > 8 * self.walker_slots.len().max(64)
                && self.last_build_time.is_some_and(|last| last.floor() != t.floor())
            {
                self.walkers.retain(|_, w| (0.0..5.0).contains(&(t - w.seen)));
            }
        } else if trim_cars {
            if self.separate || lib.meta.motion.realistic_gait || lib.meta.motion.npc_hero_gait {
                self.walkers.retain(|_, w| t - w.seen < 5.0);
            } else {
                self.walkers.clear();
            }
        }
        // Append exactly one ordinary row per placement. The renderer suppresses
        // that row only after accepting its posed mesh. Keep the range at the
        // end so an edit can retire it without renumbering any simulation owner.
        if let (Some(first), Some(people)) = (placed_start, &self.context.placed) {
            let delta = (out.len() - first) as u32;
            for index in self.hero_output.instances.iter_mut().map(|h| &mut h.mesh_slice[3])
                .chain(&mut self.hero_output.crowd_dedup_indices)
            {
                if *index >= first as u32 {
                    *index += delta;
                }
            }
            out.extend(people.iter().map(|p| p.body));
        }
        self.last_build_time = Some(frame.time);
        self.last_origin = cur_origin;
        self.last_ms = t0.elapsed().as_secs_f64() * 1e3;
    }
    /// (`--pigeons`, `--crows`) Each bird as its species (rock pigeon or
    /// American crow), wings folded on the ground or perched and spread taking
    /// off, flying and landing (the sim's `FLAG_WINGS_OPEN`), its clip at the
    /// sim's phase; on the ground it stands on the drawn ground, and near it
    /// its height follows the drawn ground rather than the sim's estimate of it.
    fn build_fauna(&mut self, frame: &Frame, lib: &Library, out: &mut Vec<GpuAgent>) {
        let pigeon = (lib.creature(crate::creatures::PIGEON_CLOSED.name), lib.creature(crate::creatures::PIGEON_OPEN.name));
        let crow = (lib.creature(crate::creatures::CROW_CLOSED.name), lib.creature(crate::creatures::CROW_OPEN.name));
        if pigeon.0.is_none() && crow.0.is_none() {
            return;
        }
        let people = eo_data::groundscale::people() as f32;
        for b in &frame.fauna {
            let Some(clip) = b.clip() else { continue };
            let (closed, open) = if b.is_crow() { crow } else { pigeon };
            let Some(m) = (if b.wings_open() { open } else { closed }) else { continue };
            let Some((l, wrap)) = bird_loop(m, clip) else { continue };
            let (x, z) = (b.pos[0] as f64, b.pos[2] as f64);
            if !x.is_finite() || !z.is_finite() {
                continue;
            }
            let ground = self.walker_y(x, z, None) as f32;
            let y = if b.on_ground() {
                ground
            } else {
                // the drawn ground's offset from the sim's, faded out over the first 3 m up.
                let up = b.pos[1] - b.ground_y;
                b.pos[1] + (ground - b.ground_y) * (1.0 - up / 3.0).clamp(0.0, 1.0)
            };
            let rot = Quat::from_rotation_y(b.heading) * Quat::from_rotation_x(-b.pitch) * Quat::from_rotation_z(b.bank);
            let lp = &m.loops[l];
            // (each bird of a flock its own: the wing beat's phase in flight,
            // size within 5 % either way, and a rock pigeon's plumage)
            let look = bird_look(b.id);
            let flying = clip == eo_sim::fauna::BirdClip::Fly;
            let phase = m.phase(l, if flying { fract(b.phase as f64 + f64::from(look >> 12 & 255) / 256.0) } else { b.phase as f64 }, wrap);
            let (anim, steer, clip_slot, clip_phase) = if lp.slot == 0 { (phase, 1.0, 1, 0.0) } else { (0.0, 0.0, lp.slot, phase) };
            out.push(GpuAgent {
                pos: [x as f32, y, z as f32],
                model: m.model,
                rot: rot.to_array(),
                // (the shader reads `!color`'s low bytes: 0 leaves a crow as made)
                color: if b.is_crow() { u32::MAX } else { !(look & 0x00ff_ffff) },
                flags: 0,
                anim,
                steer,
                speed: b.speed,
                scale: m.game_scale * people * (0.95 + 0.1 * f32::from((look >> 16) as u8) / 255.0),
                clip_phase,
                clip: clip_slot,
            });
        }
    }

    /// (`FeedLifeConfig::skinned_dogs`) Draw each dog whose owner is drawn
    /// (never a dog alone): the bulldog walking or running by its speed (its
    /// loop advanced by the ground it covers over the loop's stride), its idle
    /// standing still, the walk weighed in by speed as the people's is; and
    /// its leash from the owner's right hand to its collar.
    fn emit_dogs(&mut self, lib: &Library, dog: &crate::creatures::CreatureMeta, pending: &[PendingDog], owners: &HashMap<(usize, u32), (usize, u64)>, time: f64, out: &mut Vec<GpuAgent>) {
        let people = eo_data::groundscale::people() as f32;
        let scale = dog.game_scale * people;
        let Some(walk_l) = dog.find("Walk") else { return };
        let run_l = dog.find("Run").unwrap_or(walk_l);
        let idle_l = dog.find("Idle").unwrap_or(walk_l);
        let (run_above, walk_below) = dog_gait_speeds(&dog.loops[walk_l], &dog.loops[run_l], scale);
        for d in pending {
            let Some(&(oi, owner_id)) = owners.get(&d.owner) else { continue };
            let k = format!("dog-{}-{}", d.key.0, d.key.1);
            let offset = eo_sim::rng::keyed_random(&k, "dog-gait");
            let g = self.dogs.entry(d.key).or_insert(DogGait { time, phase: offset, running: false });
            let dt = (time - g.time).clamp(0.0, 0.25);
            g.time = time;
            if g.running && d.speed < walk_below {
                g.running = false;
            } else if !g.running && d.speed > run_above {
                g.running = true;
            }
            let l = if g.running { run_l } else { walk_l };
            let lp = &dog.loops[l];
            let stride = lp.stride_m * scale;
            g.phase += if stride > 0.05 { d.speed as f64 * dt / stride as f64 } else { dt / lp.seconds.max(0.1) as f64 };
            g.phase = g.phase.rem_euclid(1.0);
            let gait_phase = g.phase;
            let gait_running = g.running;
            let mut walk = smoothstep(0.15, 0.60, d.speed);
            let anim = dog.phase(l, gait_phase, true);
            let idle = &dog.loops[idle_l];
            let mut clip = idle.slot;
            let mut clip_phase = dog.phase(idle_l, (time / idle.seconds.max(0.1) as f64) + offset, true);
            let mut heading = d.heading;
            let mut action_in_place = false;
            // its sound clip: walking or running while its walk is weighed in, else its idle.
            let mut sound = if walk > 0.05 {
                (dog_sound_clip(&lp.name), (gait_phase as f32) * lp.seconds, lp.seconds, walk)
            } else {
                let u = ((time / idle.seconds.max(0.1) as f64) + offset).rem_euclid(1.0);
                (dog_sound_clip(&idle.name), u as f32 * idle.seconds, idle.seconds, 0.0)
            };
            // (`--npc-life` dogs) an action: its clip from its start, the walk weighed out.
            if let Some((st, (al, play, aimed))) = d.state.and_then(|st| dog_action_loop(dog, st.action).map(|a| (st, a))) {
                let aimed = aimed && (st.target.is_some() || st.action == DogAction::SlideDown);
                let secs = dog.loops[al].seconds.max(0.1);
                let u = st.elapsed_s as f64 / secs as f64;
                clip = dog.loops[al].slot;
                clip_phase = match play {
                    ClipPlay::Repeat => dog.phase(al, u, true),
                    ClipPlay::Once => dog.phase(al, u, false),
                    ClipPlay::HoldAt(h) => dog.phase(al, u.min(h), false),
                };
                let (t, len) = match play {
                    ClipPlay::Repeat => (st.elapsed_s.rem_euclid(secs), secs),
                    ClipPlay::Once => (st.elapsed_s.min(secs), 0.0),
                    ClipPlay::HoldAt(h) => (st.elapsed_s.min(h as f32 * secs), 0.0),
                };
                sound = (dog_sound_clip(&dog.loops[al].name), t, len, 0.0);
                walk = 0.0;
                action_in_place = true;
                if aimed {
                    heading = st.target_yaw;
                }
            }
            let rot = Quat::from_rotation_y(heading);
            let (sn, cs) = d.heading.sin_cos();
            let dog_id = ((d.key.0 as u64) << 32) | d.key.1 as u64;
            self.dog_sounds.push(DogSound {
                key: dog_id,
                pos: d.pos,
                vel: [sn * d.speed, 0.0, cs * d.speed],
                clip: sound.0,
                t: sound.1,
                len: sound.2,
                weight: sound.3,
            });
            // (`--npc-fade`) the dog fades in and out with its owner (a live spawn, a doorway).
            let color = out.get(oi).map_or(0xffffffff, |o| o.color);
            let agent = GpuAgent { pos: d.pos, model: dog.model, rot: rot.to_array(), color, flags: 0, anim, steer: walk, speed: d.speed, scale, clip_phase, clip };
            // what the dog left on the pavement: the puddle for a while, the droppings until the owner has bagged them.
            if let Some(st) = d.state {
                for (mark, model, keep_s) in [(st.puddle, lib.meta.dog_puddle_model, DOG_PUDDLE_S), (st.droppings, lib.meta.dog_poop_model, DOG_DROPPINGS_S)] {
                    let (Some(m), Some(model)) = (mark, model) else { continue };
                    let age = time - m.time;
                    if !(0.0..keep_s).contains(&age) {
                        continue;
                    }
                    let (x, z) = (d.origin[0] + m.pos[0] as f64, d.origin[1] + m.pos[1] as f64);
                    let y = self.walker_y(x, z, None) as f32 + 0.003;
                    let yaw = (eo_sim::rng::keyed_random(&format!("{k}-{}", m.time), "dog-mark") * std::f64::consts::TAU) as f32;
                    out.push(GpuAgent { pos: [x as f32, y, z as f32], model, rot: Quat::from_rotation_y(yaw).to_array(), color: 0xffffffff, flags: crate::AGENT_PLAYER, scale: people, ..Default::default() });
                }
            }
            let dog_index = out.len();
            out.push(agent);
            let owner = out[oi];
            let owner_fwd = Quat::from_array(owner.rot) * Vec3::Z;
            let owner_vel = [owner_fwd.x * owner.speed, 0.0, owner_fwd.z * owner.speed];
            let mut owner_hand = None;
            let mut collar_offset = [0.0f32; 3];
            let mut leash_start = 0usize;
            let mut leash_count = 0u8;
            let leash_length = LEASH_M * people;
            if let (Some(leash), Some(collar)) = (lib.meta.leash_model, dog.collar_at(anim, agent.clip, clip_phase, walk)) {
                collar_offset = (collar * scale + glam::Vec3::Y * (0.02 * people)).to_array();
                if let Some((wrist, fingers, _, _)) = crate::rig::right_hand(lib, &owner) {
                    let hand = wrist + fingers * (0.07 * people);
                    owner_hand = Some(hand.to_array());
                    let collar_world = glam::Vec3::from(d.pos) + rot * glam::Vec3::from(collar_offset);
                    let points = leash_points(hand, collar_world, leash_length, d.pos[1] + 0.01);
                    leash_start = out.len();
                    leash_instances(leash, &points, LEASH_RADIUS_M * people, owner.flags & crate::AGENT_IN_BORE, out);
                    leash_count = (out.len() - leash_start) as u8;
                }
            }
            self.dog_slots.push(DogSlot {
                id: dog_id,
                owner_id,
                index: dog_index,
                owner_index: oi,
                leash_start,
                leash_count,
                feet: d.pos,
                owner_hand,
                owner_vel,
                collar_offset,
                leash_length,
                stride_m: stride.max(0.25 * scale),
                phase: gait_phase as f32,
                running: gait_running,
                action_in_place,
                heading,
                speed: d.speed,
            });
        }
        self.dogs.retain(|_, g| time - g.time < 5.0);
        // nothing carried or led is drawn without its person (attached.rs).
        crate::attached::hide_strays(|m| crate::attached::piece_of(&lib, m), out);
    }
}

/// The feeder on its own thread: post the newest simulation frame, take the
/// newest instance array (one frame behind).
pub struct FeedThread {
    shared: Arc<(Mutex<FeedMail>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

pub struct FeedOutput {
    /// These exact requests own the final rows in `agents`.
    pub placed: Option<Arc<[PlacedPerson]>>,
    pub portrait: Option<PortraitFeed>,
    pub landed_drivers: Vec<u64>,
    pub drivers: HashMap<u64, usize>,
    pub agents: Arc<Vec<GpuAgent>>,
    pub walkers: Vec<WalkerSlot>,
    pub vehicles: Vec<VehicleSlot>,
    /// Drawn companion dogs paired with their owner and leash slices (for `eo-player::dog_contact`).
    pub dogs: Vec<DogSlot>,
    /// (`FeedLifeConfig::skinned_dogs`) the dogs drawn, for their sounds.
    pub dog_sounds: Vec<DogSound>,
    /// (`--npc-hero`) The live poses, the morph weights and the hero instances (None without them).
    pub hero: Option<Arc<HeroFrameOutput>>,
    /// The simulation time of the frame it was built from, s (eo-app draws between builds by it).
    pub time: f64,
}

#[derive(Default)]
struct FeedMail {
    input: Option<(Frame, TrafficPoses, Option<glam::Vec3>, Option<FeedContext>)>,
    live_speech: Option<HashMap<u64, LiveCitizenSpeechCue>>,
    output: Option<FeedOutput>,
    // Only the single worker consumes this flag, when taking the next
    // input. Coalescing posts cannot lose the world boundary.
    reset_pending: bool,
    build_ms: f64,
    measure_live_pose: bool,
    live_pose_ms: Option<f64>,
    moved: usize,
    shutdown: bool,
    /// frames posted, and the post number of the frame the newest output was built from.
    posted: u64,
    built: u64,
    // A replacement keeps numbering, including for superseded inputs.
    retired_through: u64,
    waiters: usize,
}

impl FeedMail {
    fn post(&mut self, wake: &Condvar) -> u64 {
        self.posted += 1;
        if self.waiters == 0 {
            wake.notify_one();
        } else {
            // A capture waiting for publication must not steal the worker's wake.
            wake.notify_all();
        }
        self.posted
    }
}

impl FeedThread {
    pub fn start(feeder: Feeder) -> Self {
        Self::start_with(feeder, |_| {})
    }

    fn start_with(mut feeder: Feeder, mut on_take: impl FnMut(u64) + Send + 'static) -> Self {
        let shared: Arc<(Mutex<FeedMail>, Condvar)> = Arc::new((Mutex::new(FeedMail::default()), Condvar::new()));
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("eo-agents-feed".into())
            .spawn(move || {
                let mut buf: Vec<GpuAgent> = vec![];
                loop {
                    let ((frame, physical, eye, context), live_speech, seq, reset, measure_live_pose) = {
                        let mut m = s.0.lock().unwrap();
                        while m.input.is_none() && !m.shutdown {
                            m = s.1.wait(m).unwrap();
                        }
                        if m.shutdown {
                            return;
                        }
                        (m.input.take().unwrap(), m.live_speech.take(), m.posted, std::mem::take(&mut m.reset_pending), m.measure_live_pose)
                    };
                    on_take(seq);
                    if reset {
                        feeder.reset_world();
                    }
                    buf.clear();
                    feeder.physical = physical;
                    feeder.driver_eye = eye;
                    if let Some(c) = context {
                        feeder.context = c.grounded(&feeder.ground); // (`--npc-hero`) the camera and the air
                    }
                    if let Some(ls) = live_speech {
                        feeder.live_speech = ls;
                    }
                    feeder.measure_live_pose = measure_live_pose;
                    feeder.build(&frame, &mut buf);
                    let hero = (feeder.hero.live_pose && !feeder.hero_output.instances.is_empty()).then(|| Arc::new(std::mem::take(&mut feeder.hero_output)));
                    let mut m = s.0.lock().unwrap();
                    if m.reset_pending {
                        continue; // the world changed while this frame was building
                    }
                    m.output = Some(FeedOutput {
                        placed: feeder.context.placed.clone().filter(|_| feeder.hero.live_pose),
                        portrait: feeder.portraits.first().copied(),
                        agents: Arc::new(buf.clone()),
                        walkers: feeder.walker_slots.clone(),
                        vehicles: feeder.vehicle_slots.clone(),
                        landed_drivers: frame.regions.iter().flat_map(|r| r.former_drivers.iter().map(|&(_, key)| key)).collect(),
                        drivers: feeder.drivers.clone(),
                        dogs: feeder.dog_slots.clone(),
                        dog_sounds: feeder.dog_sounds.clone(),
                        hero,
                        time: frame.time,
                    });
                    m.build_ms = feeder.last_ms;
                    m.live_pose_ms = feeder.last_live_pose_ms;
                    m.moved = feeder.moved_to_footway;
                    m.built = seq;
                    if m.waiters != 0 {
                        s.1.notify_all();
                    }
                }
            })
            .expect("spawn agent feed thread");
        Self { shared, thread: Some(thread) }
    }

    /// Discard queued work and completed results from the retired simulation.
    /// Preserve post numbering and let the worker reset before its next build.
    pub fn replace_world(&self) {
        let mut m = self.shared.0.lock().unwrap();
        m.input = None;
        m.live_speech = None;
        m.output = None;
        m.reset_pending = true;
        m.retired_through = m.posted;
        if m.waiters != 0 {
            self.shared.1.notify_all();
        }
    }

    /// (`--npc-live-motion` / `--npc-voice`) Update per-citizen audio viseme & conversational cues
    /// for upcoming builds on the feed thread without blocking.
    pub fn set_live_speech(&self, cues: HashMap<u64, LiveCitizenSpeechCue>) {
        let mut m = self.shared.0.lock().unwrap();
        m.live_speech = Some(cues);
    }

    /// `post_visible_with_context` paired atomically with per-citizen live audio viseme & physiological cues.
    pub fn post_visible_with_live_speech(
        &self,
        frame: Frame,
        physical: TrafficPoses,
        eye: Option<glam::Vec3>,
        context: Option<FeedContext>,
        live_speech: HashMap<u64, LiveCitizenSpeechCue>,
    ) -> u64 {
        let mut m = self.shared.0.lock().unwrap();
        m.input = Some((frame, physical, eye, context));
        m.live_speech = Some(live_speech);
        m.post(&self.shared.1)
    }

    /// Hand over a frame; returns its post number (`take_seq`).
    pub fn post(&self, frame: Frame) -> u64 {
        self.post_with_traffic(frame, TrafficPoses::new())
    }

    pub fn post_with_traffic(&self, frame: Frame, physical: TrafficPoses) -> u64 {
        self.post_visible_with_context(frame, physical, None, None)
    }

    pub fn post_visible(&self, frame: Frame, physical: TrafficPoses, eye: Option<glam::Vec3>) -> u64 {
        self.post_visible_with_context(frame, physical, eye, None)
    }

    /// `post_with_traffic` and (`--npc-hero`) the camera and the air the live poses read.
    pub fn post_with_context(&self, frame: Frame, physical: TrafficPoses, context: Option<FeedContext>) -> u64 {
        self.post_visible_with_context(frame, physical, None, context)
    }

    /// `post_with_traffic` with both the occupant visibility eye and (`--npc-hero`) live-pose context.
    pub fn post_visible_with_context(&self, frame: Frame, physical: TrafficPoses, eye: Option<glam::Vec3>, context: Option<FeedContext>) -> u64 {
        let mut m = self.shared.0.lock().unwrap();
        m.input = Some((frame, physical, eye, context));
        m.post(&self.shared.1)
    }

    /// Wait for this exact post to be available to the usual consumer.
    /// A newer publication, a take or a world replacement cannot satisfy it.
    /// This is a readiness check, not a reservation of the returned frame.
    pub fn wait_until_built(&self, post: u64, timeout: std::time::Duration) -> bool {
        let mut m = self.shared.0.lock().unwrap();
        if post <= m.retired_through || post > m.posted || m.shutdown {
            return false;
        }
        if m.built < post && !timeout.is_zero() {
            m.waiters += 1;
            let (mut mail, _) = self.shared.1.wait_timeout_while(m, timeout, |mail| {
                !mail.shutdown && post > mail.retired_through && mail.built < post
            }).unwrap();
            mail.waiters -= 1;
            m = mail;
        }
        !m.shutdown && post > m.retired_through && m.built == post && m.output.is_some()
    }

    /// The newest instances, if any arrived since the last take; and the feed's last build time.
    pub fn take(&self) -> (Option<Arc<Vec<GpuAgent>>>, f64) {
        let (o, ms) = self.take_seq();
        (o.map(|(o, _)| o), ms)
    }

    /// `take`, with the post number of the frame the instances were built from.
    pub fn take_seq(&self) -> (Option<(Arc<Vec<GpuAgent>>, u64)>, f64) {
        let (out, ms) = self.take_with_walkers();
        (out.map(|(frame, seq)| (frame.agents, seq)), ms)
    }

    /// Keep the walker identities paired with the same asynchronous instance buffer.
    pub fn take_with_walkers(&self) -> (Option<(FeedOutput, u64)>, f64) {
        let mut m = self.shared.0.lock().unwrap();
        let built = m.built;
        (m.output.take().map(|o| (o, built)), m.build_ms)
    }

    /// Enable wall timing of the CPU live-pose batch for a capture.
    pub fn measure_live_pose(&self, on: bool) {
        let mut m = self.shared.0.lock().unwrap();
        m.measure_live_pose = on;
        m.live_pose_ms = None;
    }

    /// Publication number, whole feed work and its live-pose subset, in ms.
    pub fn measured_feed_timing(&self) -> Option<(u64, f64, f64)> {
        let m = self.shared.0.lock().unwrap();
        let pose = m.live_pose_ms.filter(|_| m.measure_live_pose)?;
        Some((m.built, m.build_ms, pose))
    }

    /// Walkers the last build moved off a drawn carriageway onto its footway.
    pub fn moved_to_footway(&self) -> usize {
        self.shared.0.lock().unwrap().moved
    }

    /// Build synchronously on the caller (captures, tests).
    pub fn wait_output(&self, timeout_s: f64) -> Option<Arc<Vec<GpuAgent>>> {
        let t = Instant::now();
        loop {
            if let (Some(o), _) = self.take() {
                return Some(o);
            }
            if t.elapsed().as_secs_f64() > timeout_s {
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

impl Drop for FeedThread {
    fn drop(&mut self) {
        {
            let mut m = self.shared.0.lock().unwrap();
            m.shutdown = true;
            self.shared.1.notify_all();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The player's body on its feet, facing `yaw`.
pub fn player_body(lib: &Library, feet: [f64; 3], yaw: f64, speed: f64, walk_phase: f64, time: f64) -> Option<GpuAgent> {
    if lib.meta.people_models.is_empty() {
        return None;
    }
    let model = lib.meta.player_model;
    let secs = lib.meta.clip_seconds[CLIP_IDLE as usize].max(0.1) as f64;
    // the player walks the first walk style and stands in the first idle loop.
    let mo = &lib.meta.motion;
    let (anim, clip_phase) = if mo.any() {
        let idle_s = if mo.looped(CLIP_IDLE as usize) { mo.player_seconds[CLIP_IDLE as usize].max(0.1) as f64 } else { secs };
        (mo.walk_anim(mo.player_walk_style(), walk_phase), mo.clip_phase(CLIP_IDLE as usize, 0, time / idle_s))
    } else {
        (fract(walk_phase) as f32, fract(time / secs) as f32)
    };
    // (`--player-stance`) the crowd's standing repertoire in place of `idle-a`.
    let (clip, clip_phase) = match mo.any().then(|| crate::motion::player_stance_loop(mo)).flatten() {
        Some((slot, l)) => (slot as u32, mo.clip_phase(slot, l, time / mo.loop_seconds(slot, l).max(0.1))),
        None => (CLIP_IDLE, clip_phase),
    };
    Some(GpuAgent {
        pos: [feet[0] as f32, feet[1] as f32, feet[2] as f32],
        model,
        rot: Quat::from_rotation_y(yaw as f32).to_array(),
        color: lib.generator.map_or(u32::MAX, |g| g.player()),
        flags: crate::AGENT_PLAYER,
        anim,
        steer: 0.0,
        speed: speed as f32,
        scale: lib.meta.model_scale(model) as f32,
        clip_phase,
        clip,
    })
}

/// (`--people-gait`) The player's body driven by the unified biomechanical
/// locomotion controller: continuous Idle <-> Walk <-> Jog <-> Run <-> Sprint,
/// Crouch Idle <-> Crouch Walk, airborne split hold, landing absorption,
/// passing-point stop settle, stepping turns, and dynamic turn bank / lean.
#[allow(clippy::too_many_arguments)]
pub fn player_body_loco(
    lib: &Library,
    loco: &mut crate::locomotion::LocomotionState,
    feet: [f64; 3],
    yaw: f64,
    speed: f64,
    crouching: bool,
    airborne: bool,
    time: f64,
    dt: f64,
) -> Option<GpuAgent> {
    if lib.meta.people_models.is_empty() {
        return None;
    }
    let model = lib.meta.player_model;
    let pool = if lib.generator.is_some() { lib.meta.people_models.iter().position(|&m| m == model).unwrap_or(0) } else { 0 };
    let scale = if lib.generator.is_some() {
        lib.meta.model_scale(model) as f32
    } else {
        lib.meta.person_scale(0) as f32
    };
    let mo = &lib.meta.motion;
    if !(mo.realistic_gait || mo.npc_hero_gait) || !mo.styled() {
        let h = lib.meta.family_heights.get(pool).copied().unwrap_or(crate::gait::REFERENCE_HEIGHT_M as f32) as f64;
        loco.phase = crate::gait::advance_phase(loco.phase, speed, dt, h);
        return player_body(lib, feet, yaw, speed, loco.phase, time);
    }
    let secs = lib.meta.clip_seconds[CLIP_IDLE as usize].max(0.1) as f64;
    let idle_s = if mo.looped(CLIP_IDLE as usize) { mo.player_seconds[CLIP_IDLE as usize].max(0.1) as f64 } else { secs };
    let stand_phase = mo.clip_phase(CLIP_IDLE as usize, 0, time / idle_s);
    // (`--player-stance`) the crowd's standing repertoire in place of `idle-a`.
    let (stand_clip, stand_phase) = match crate::motion::player_stance_loop(mo) {
        Some((slot, l)) => (slot as u32, mo.clip_phase(slot, l, time / mo.loop_seconds(slot, l).max(0.1))),
        None => (CLIP_IDLE, stand_phase),
    };
    let crouch_idle = mo.pick_loop(crate::motion::Family::Sit, "player-0").map(|(slot, l)| {
        let s = mo.loop_seconds(slot, l).max(0.1);
        (slot as u32, mo.clip_phase(slot, l, time / s))
    });
    let out = loco.step(
        mo,
        &crate::locomotion::LocomotionInput {
            pos_xz: [feet[0], feet[2]],
            yaw,
            speed,
            dt,
            scale,
            pool,
            walk_style: mo.player_walk_style(),
            jog_style: mo.player_jog_style(),
            run_style: mo.player_run_style(),
            sprint_style: mo.player_sprint_style(),
            stand_clip,
            stand_phase,
            crouch_idle,
            crouching,
            airborne,
            allow_turn_step: true,
            allow_lean: true,
        },
    );
    // (`--player-stance`) a new stance each time the body is fully walking
    // after a stand: it shows at the next stop, behind the walk-to-stand blend.
    if crate::motion::player_stance() {
        let walking = out.steer >= 1.99;
        if walking && !loco.stance_walking {
            crate::motion::set_player_stance_n(crate::motion::player_stance_n() + 1);
        }
        loco.stance_walking = walking;
    }
    Some(GpuAgent {
        pos: [feet[0] as f32, feet[1] as f32, feet[2] as f32],
        model,
        rot: out.rot,
        color: lib.generator.map_or(u32::MAX, |g| g.player()),
        flags: crate::AGENT_PLAYER,
        anim: out.anim,
        steer: out.steer,
        speed: speed as f32,
        scale,
        clip_phase: out.clip_phase,
        clip: out.clip,
    })
}

/// The angle (rad) a wheel of radius `radius_m` has turned after rolling `travel_m`: one turn
/// for each 2 pi r of road, backwards in reverse.
pub fn wheel_angle(travel_m: f64, radius_m: f64) -> f64 {
    travel_m / radius_m.max(0.2)
}

/// The radius (m) the wheels of the body `body` are drawn with.
pub fn drawn_wheel_radius(lib: &Library, body: &str) -> Option<f64> {
    let r = f64::from(lib.models.get(lib.model(body)? as usize)?.wheel_radius);
    (r > 0.0).then_some(r)
}

/// The player's car: its road datum (bottom of the wheels) and orientation.
#[allow(clippy::too_many_arguments)]
pub fn player_car(lib: &Library, body: &str, datum: [f64; 3], rot: [f64; 4], spin: f64, steer: f64, speed: f64, braking: bool, paint_hex: &str) -> Option<GpuAgent> {
    let model = lib.model(body)?;
    let q = Quat::from_xyzw(rot[0] as f32, rot[1] as f32, rot[2] as f32, rot[3] as f32);
    Some(GpuAgent {
        pos: [datum[0] as f32, datum[1] as f32, datum[2] as f32],
        model,
        rot: q.to_array(),
        color: hex_packed(paint_hex),
        flags: crate::AGENT_PLAYER | if braking { eo_sim::output::FLAG_BRAKING as u32 } else { 0 },
        anim: spin.rem_euclid(std::f64::consts::TAU) as f32,
        steer: steer as f32,
        speed: speed as f32,
        scale: eo_data::groundscale::vehicles() as f32, // the trial's visual vehicle scale, 1.0 unless set
        clip_phase: 0.0,
        clip: 0,
    })
}

/// (`--wheel-travel`) Each wheel's height over its resting place, metres (up as
/// the spring is pressed), packed into a player car's `clip`: bit 23 says it is
/// there, then 5 bits a wheel in 8 mm steps in the order front +x, front -x,
/// rear +x, rear -x (agents_common.wgsl reads it back).
pub fn pack_wheel_travel(travel_m: [f32; 4]) -> u32 {
    travel_m.iter().enumerate().fold(1 << 23, |word, (i, t)| word | ((((t / WHEEL_TRAVEL_STEP_M).round().clamp(-16.0, 15.0) as i32) as u32 & 31) << (5 * i)))
}

const WHEEL_TRAVEL_STEP_M: f32 = 0.008;

#[cfg(test)]
mod wheel_travel_tests {
    #[test]
    fn wheel_travel_packs_each_corner_and_clamps() {
        let w = super::pack_wheel_travel([0.04, -0.08, 0.0, 1.0]);
        let corner = |i: u32| ((w >> (5 * i)) as i32) << 27 >> 27;
        assert_eq!((w >> 23, [corner(0), corner(1), corner(2), corner(3)]), (1, [5, -10, 0, 15]));
    }
}

/// Build a 3D smartphone `GpuAgent` socketed directly into `person`'s active hand
/// for phone-holding poses (`Family::PhoneBrowse`, `Family::SitBenchPhone`,
/// `Family::Call`, `Family::Text`, `Family::Photo`).
///
/// Uses `eo_agents::props::prop_slot(HeldPropKind::Phone)` when handheld prop models
/// are installed (detailed Blender `smartphone.glb`), falling back seamlessly to
/// `lib.meta.phone_model` so phones render on every quality tier (including default
/// `medium` without `--npc-life`). Returns `None` for non-phone families or when no
/// hand socket / phone model is available.
pub fn person_held_phone_instance(
    lib: &Library,
    person: &GpuAgent,
    clip_family: crate::motion::Family,
) -> Option<GpuAgent> {
    use crate::motion::Family;
    if !clip_family.holds_phone() {
        return None;
    }
    let model = lib.phone_prop_model()?;
    let prop_color = 0x00ff_ffff | (person.color & 0xff00_0000);
    let bore_mask = crate::AGENT_IN_BORE | (crate::BORE_DEPTH_MAX_Q << crate::BORE_DEPTH_SHIFT);
    let flags = crate::AGENT_PLAYER | (person.flags & bore_mask);

    if clip_family == Family::Photo {
        let mut ph = crate::rig::phone(lib, person)?;
        ph.model = model;
        ph.color = prop_color;
        ph.flags = flags;
        return Some(ph);
    }

    let s = person.scale;
    let ((wrist, fingers, palm_normal, lateral), right) = match clip_family {
        Family::PhoneBrowse | Family::SitBenchPhone | Family::FaregateTap => (crate::rig::right_hand(lib, person)?, true),
        _ => match (crate::rig::left_hand(lib, person), crate::rig::right_hand(lib, person)) {
            (Some(l), Some(r)) if l.0.y > r.0.y + 0.10 * s => (l, false),
            (_, Some(r)) => (r, true),
            (Some(l), None) => (l, false),
            (None, None) => return None,
        },
    };

    let z = palm_normal.normalize_or(Vec3::Z);
    let horizontal_edge_grip =
        z.y.abs() < 0.35 && lateral.y.abs() > 0.75 && fingers.y.abs() < 0.25;
    let along_fingers = !horizontal_edge_grip;
    let raw_y = if along_fingers { fingers } else { lateral };
    let y_up = if raw_y.y < -0.35 { -raw_y } else { raw_y };
    let y = (y_up - z * y_up.dot(z)).normalize_or(Vec3::Y);
    let x = y.cross(z).normalize_or(Vec3::X);
    let rot = Quat::from_mat3(&glam::Mat3::from_cols(x, y, z)).normalize();
    let phone_pos = if along_fingers {
        let depth = if matches!(clip_family, Family::Call | Family::Text) {
            crate::rig::phone_palm_depth(lib, person, right)
        } else {
            0.021
        };
        wrist + fingers * (0.076 * s) + z * (depth * s + crate::rig::PHONE_M[2] * 0.5)
    } else {
        wrist
            + fingers * (0.060 * s)
            + z * (0.021 * s + crate::rig::PHONE_M[2] * 0.5)
            + y * (0.024 * s)
    };

    Some(GpuAgent {
        pos: phone_pos.to_array(),
        model,
        rot: rot.to_array(),
        color: prop_color,
        flags,
        anim: 0.0,
        steer: 0.0,
        speed: 0.0,
        scale: 1.0,
        clip_phase: 0.0,
        clip: 0,
    })
}

#[cfg(test)]
mod crowd_model_tests {
    use super::*;
    use eo_sim::output::{AgentBuffer, AgentInstance};

    /// Residents with prescribed models stand at known distances. The last
    /// arrival is an ambient walker with a free choice of the same pool.
    fn scene(count: usize, residents: &[(u16, f32)], life: bool) -> (Feeder, Frame) {
        let mut lib = Library::default();
        lib.meta.clip_seconds = [1.0; 4];
        for i in 0..count {
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
            lib.meta.people_models.push(i as u32);
            lib.meta.model_names.push(format!("adult-{i}"));
            lib.meta.family_heights.push(1.75);
        }
        let mut feeder = Feeder::new(Arc::new(lib), Ground::Flat, None, 1).unwrap();
        feeder.life.handheld_props = life;
        feeder.separate = true;
        let mut region = AgentBuffer::default();
        for (i, &(avatar_override, x)) in residents.iter().enumerate() {
            let id = 1 + i as u32;
            region.walkers.push(AgentInstance { id, kind: KIND_WALKER_BASE, pos: [x, 0.0, 0.0], ..Default::default() });
            region.npc_rich.push(NpcRichState { walker_id: id, citizen_id: id + 100, avatar_override, ..Default::default() });
        }
        region.walkers.push(AgentInstance { id: 123, kind: KIND_WALKER_BASE, ..Default::default() });
        (feeder, Frame { regions: vec![region], ..Default::default() })
    }

    #[test]
    fn resident_carry_gaits_keep_the_grip_and_match_free_stride() {
        use crate::motion::{GaitKind, StyleMeta};
        use crate::pose_pool::{BipPose, J_L_HAND, J_R_HAND, J_R_UARM};
        use eo_sim::output::HeldPropKind::*;

        let (mut feeder, mut frame) = scene(1, &[(0, -3.), (0, -6.), (0, -9.)], true);
        feeder.corridor_life = true;
        let region = &mut frame.regions[0];
        for (resident, prop) in region.npc_rich.iter_mut().zip([Phone, GroceryBag, CoffeeCup]) {
            resident.held_prop = prop;
        }
        region.walkers[3].id = (100..200).find(|&id| {
            crate::corridor_life::everyday_walker_prop(id, 0., 0.).is_none()
        }).unwrap();

        let lib = Arc::get_mut(&mut feeder.lib).unwrap();
        lib.models.push(crate::GpuModel::default());
        lib.meta.handheld_prop_models = vec![1; crate::props::HANDHELD_PROP_COUNT];
        let sk = crate::humans::bind();
        let bind: Vec<_> = sk.pos.iter().map(|p| p.to_array()).collect();
        lib.meshes.push(crate::GpuMesh { pad: [0, bind.len() as u32, 0], ..Default::default() });
        let mo = &mut lib.meta.motion;
        mo.realistic_gait = true;
        mo.corridor_life = true;
        mo.walk_frames = crate::motion::WALK_FRAMES;
        mo.group_bind = vec![bind.clone()];
        mo.person_group = vec![0];
        mo.group_walk = vec![Vec::new()];
        mo.carry_bag_style = Some(2);
        mo.carry_coffee_style = Some(3);
        mo.jog_style = Some(4);
        mo.run_style = Some(5);
        mo.sprint_style = Some(6);
        // Give the fast gaits a distinct free-hand swing and a raised knee.
        // The carry variants must preserve the other hand and the legs.
        for (name, kind, stride) in [
            ("Neutral", GaitKind::Walk, 1.4),
            ("OnPhoneRight", GaitKind::Walk, 1.3),
            ("CarryBagRight", GaitKind::CarryBag, 1.2),
            ("CarryCoffeeRight", GaitKind::CarryCoffee, 1.2),
            ("Jog", GaitKind::Jog, 2.0),
            ("Run", GaitKind::Run, 2.4),
            ("Sprint", GaitKind::Sprint, 2.9),
        ] {
            let phone = name == "OnPhoneRight";
            mo.styles.push(StyleMeta { name: name.into(), kind, phone, stride, speed: stride, ..Default::default() });
            mo.group_walk[0].push([stride, stride]);
            let mut pose = BipPose::bind(&bind);
            if kind.is_run() {
                pose.rotate_subtree(47, Quat::from_rotation_x(-0.6));
                pose.rotate_subtree(10, Quat::from_rotation_x(0.4));
            } else if phone || kind.is_carry() {
                let q = Quat::from_rotation_z(if phone { -1.2 } else { 0.6 });
                pose.rotate_subtree(J_R_UARM, q);
            }
            for _ in 0..=mo.walk_frames {
                let start = lib.bones.len();
                pose.write_skin_rows(&bind, &mut lib.bones);
                lib.bones.truncate(start + bind.len() * 3);
            }
        }
        crate::skeleton::add_carry_gaits(&sk, mo, &mut lib.bones);
        lib.meta.clip_frames[0] = mo.styles.len() as u32 * (mo.walk_frames + 1);
        let mut output = Vec::new();
        for (speed, kind) in [(2.9, GaitKind::Jog), (4.8, GaitKind::Run), (7.2, GaitKind::Sprint)] {
            for walker in &mut frame.regions[0].walkers {
                walker.speed = speed;
            }
            frame.time += 1.0;
            feeder.build(&frame, &mut output);
            let lib = &feeder.lib;
            let free = feeder.walker_slots[3];
            let free_body = &output[free.index];
            assert!(free.held.is_none());
            assert_eq!(lib.meta.motion.styles[free.style].kind, kind);
            let local = |body: &GpuAgent, j| {
                (crate::rig::joint_at(lib, body, j).unwrap() - Vec3::from(body.pos)) / body.scale
            };
            for (walker, prop) in feeder.walker_slots[..3].iter().zip([Phone, GroceryBag, CoffeeCup]) {
                let body = &output[walker.index];
                assert_eq!(walker.held.unwrap().kind, prop);
                assert_eq!(lib.meta.motion.styles[walker.style].kind, kind);
                assert!((walker.stride_m / body.scale - free.stride_m / free_body.scale).abs() < 1e-5);
                for joint in [J_L_HAND, 48, 49] {
                    assert!(local(body, joint).distance(local(free_body, joint)) < 1e-5);
                }
                assert!(local(body, J_R_HAND).distance(local(free_body, J_R_HAND)) > 0.05);
                assert!(Vec3::from(output[walker.held.unwrap().index].pos)
                    .distance(crate::rig::joint_at(lib, body, J_R_HAND).unwrap()) < 0.15);
            }
            output.clear();
        }
    }

    #[test]
    fn held_slot_records_only_emitted_props_and_retires_on_reuse() {
        let (mut feeder, mut frame) = scene(1, &[(0, -3.)], true);
        feeder.corridor_life = false;
        let lib = Arc::get_mut(&mut feeder.lib).unwrap();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; crate::props::HANDHELD_PROP_COUNT];
        let cart = HeldPropKind::ShoppingCart;
        lib.meta.handheld_prop_models[crate::props::prop_slot(cart).unwrap()] = 1;
        lib.models.push(crate::GpuModel::default());
        frame.regions[0].npc_rich[0].held_prop = cart;
        let mut out = vec![GpuAgent::default()];
        feeder.build(&frame, &mut out);
        let owner = feeder.walker_slots[0];
        let held = owner.held.unwrap();
        assert_eq!((owner.index, held.index, held.kind, out[held.index].model), (1, 3, cart, 1));
        assert!(feeder.walker_slots[1].held.is_none());
        frame.regions[0].walkers.swap(0, 1);
        frame.regions[0].npc_rich[0].held_prop = HeldPropKind::ShoppingBasket;
        out.truncate(1);
        feeder.build(&frame, &mut out);
        assert!(feeder.walker_slots.iter().all(|s| s.held.is_none()));
        assert_eq!(out.len(), 3);
        frame.regions[0].npc_rich[0].held_prop = cart;
        for phase in [CarAccessPhase::EnterCar, CarAccessPhase::ExitCar] {
            frame.regions[0].npc_rich[0].car_access = phase;
            out.truncate(1);
            feeder.build(&frame, &mut out);
            assert!(out.iter().all(|a| a.model != 1), "transfer leaked the previous cart");
        }
    }

    #[test]
    fn daily_walk_follows_identity_through_reordering_and_never_blends_across_a_hole() {
        let (mut feeder, mut frame) = scene(3, &[(0, -12.)], true);
        let mut map = eo_sim::navigation::WalkMap::default();
        map.add_barrier(&[[2.,-1.],[5.,-1.],[5.,1.],[2.,1.]],0.65);
        let map = Arc::new(map);
        feeder.walk_map = Some(map.clone());
        let mut out = Vec::new();
        feeder.build(&frame, &mut out);
        let mut prev = [0.,0.];
        frame.regions[0].walkers.reverse();
        frame.regions[0].walkers[0].pos[0] = 8.;
        for _ in 0..360 {
            frame.time += 1./60.;
            out.clear();
            feeder.build(&frame, &mut out);
            let slot = feeder.walker_slots.iter().find(|s|s.id==123).unwrap();
            let p = out[slot.index].pos;
            let next = [f64::from(p[0]), f64::from(p[2])];
            assert_eq!(p,slot.feet);
            assert!((next[0]-prev[0]).hypot(next[1]-prev[1]) < 0.05);
            assert!(map.clear(prev,next));
            prev = next;
        }
        assert!((prev[0]-8.).abs()<0.01);
        frame.regions[0].walkers[0].pos[0] = f32::NAN;
        frame.regions[0].walkers[0].heading = f32::NAN;
        frame.time += 1./60.;
        out.clear();
        feeder.build(&frame, &mut out);
        let held = feeder.walker_slots.iter().find(|s|s.id==123).unwrap();
        assert!((held.feet[0]-8.).abs()<0.05);
        assert!(out[held.index].rot.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dense_crowd_uses_the_available_model_after_all_keyed_draws_collide() {
        let count = TWIN_DRAWS as usize + 1;
        let draw = |salt: &str| (eo_sim::rng::keyed_random("ambient-123", salt) * count as f64) as u16;
        let first = draw("civilian-family");
        let free = (0..count as u16).find(|&i| i != first
            && (1..TWIN_DRAWS).all(|n| i != draw(&format!("civilian-family-{n}")))).unwrap();
        let occupied = (0..count as u16).filter(|&i| i != free).map(|i| (i, f32::from(i) + 1.0)).collect::<Vec<_>>();
        for life in [false, true] {
            let (mut feeder, frame) = scene(count, &occupied, life);
            let mut out = vec![];
            feeder.build(&frame, &mut out);
            assert_eq!(out.last().unwrap().model, u32::from(if life { free } else { first }));
            for (w, &(assigned, _)) in out.iter().zip(&occupied) {
                assert_eq!(w.model, u32::from(assigned));
            }
        }
    }

    #[test]
    fn alternate_faces_in_the_same_outfit_share_spacing_but_remain_eligible() {
        let (mut feeder, frame) = scene(3, &[(0, 2.0)], true);
        feeder.outfit_slots = vec![0, 0, 2];
        let mut residents = frame;
        residents.regions[0].walkers.pop();
        feeder.build(&residents, &mut Vec::new());
        assert_eq!(feeder.crowd_model(0, [0.0, 0.0], "ambient-123", (1, 1)), (2, 2));
        assert_eq!(feeder.crowd_model(0, [2.0 + TWIN_RADIUS_M, 0.0], "ambient-123", (1, 1)), (1, 1));
    }

    /// (`--people-variety`) Doubles that have walked together part where the
    /// camera cannot see them, and only there.
    #[test]
    fn walkers_who_meet_their_double_change_only_unseen() {
        let (mut feeder, frame) = scene(8, &[(0, 1.0), (0, 2.0), (0, 3.0), (1, 4.0)], true);
        let mut out = vec![];
        feeder.build(&frame, &mut out);
        let bodies = |f: &Feeder| {
            let mut all: Vec<usize> = f.walkers.values().map(|w| w.pool).collect();
            all.sort_unstable();
            all
        };
        let before = bodies(&feeder);
        feeder.context.cam_planes = Some([glam::Vec4::new(0., 0., 0., 100.); 6]);
        feeder.context.cam_pos = [0.0, 1.6, 0.0];
        feeder.respace(frame.time);
        assert_eq!(bodies(&feeder), before, "seen walkers keep their bodies");
        feeder.context.cam_planes = Some([glam::Vec4::new(0., 0., 0., -100.); 6]);
        feeder.respace(frame.time);
        let after = bodies(&feeder);
        assert!(after.windows(2).all(|w| w[0] != w[1]), "{before:?} -> {after:?}");
    }

    #[test]
    fn unavoidable_repeats_maximize_distance_to_the_nearest_match_and_stay_put() {
        // A distant wearer of model 0 must not hide the one standing beside us.
        for reverse in [false, true] {
            let mut occupied = [(0, 24.0), (1, 4.0), (2, 12.0), (0, 1.0)];
            if reverse {
                occupied.reverse();
            }
            let (mut feeder, mut frame) = scene(3, &occupied, true);
            let region = &mut frame.regions[0];
            region.npc_rich.push(NpcRichState { walker_id: 123, citizen_id: 123, ..Default::default() });
            let mut out = vec![];
            feeder.build(&frame, &mut out);
            assert_eq!(out.last().unwrap().model, 2);
            frame.time += 0.1;
            frame.regions[0].walkers.last_mut().unwrap().pos[0] = 11.0;
            out.clear();
            feeder.build(&frame, &mut out);
            assert_eq!(out.last().unwrap().model, 2);
        }
    }
}

#[cfg(test)]
mod resident_people_tests {
    use super::*;
    use crate::wardrobe::Generator;
    use eo_sim::output::{AgentBuffer, AgentInstance, CorridorInstance, KIND_SEDAN};

    fn library() -> Library {
        let mut lib = Library::default();
        lib.generator = Some(Generator::new(42));
        lib.meshes.push(crate::GpuMesh::default());
        lib.models.push(crate::GpuModel { class: crate::CLASS_VEHICLE, wheel_radius: 0.34, radius: 2.5, ..Default::default() });
        lib.meta.vehicle_models.insert("sedan".into(), 0);
        lib.meta.model_names.push("sedan".into());
        lib.meta.driver_cabins.insert(0, crate::library::DriverCabin {
            seat: [0.35, 0.45, 0.0], handle: None, min: [-1.0; 3], max: [1.0; 3],
        });
        lib.meta.clip_frames[3] = crate::occupants::FRAMES;
        lib.meta.vehicle_poses = true;
        lib.meta.clip_seconds = [1.0; 4];
        lib.meta.player_model = 1;
        for i in 0..4 {
            let model = lib.models.len() as u32;
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
            lib.meta.people_models.push(model);
            lib.meta.model_names.push(format!("male-{i}"));
            lib.meta.motion.person_group.push(0);
            lib.meta.family_heights.push(1.87);
        }
        lib
    }

    /// (`--struck-joints`) With one live slot the nearest walker has it, until a car knocks the
    /// other one down; from beyond `STRUCK_RADIUS_M` nobody takes it.
    #[test]
    fn a_struck_walker_is_posed_live_before_anyone_nearer() {
        let mut lib = library();
        lib.meta.motion.group_bind.push(vec![[0.0, 1.0, 0.0]; crate::pose_pool::LIVE_POSE_JOINTS]);
        let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
        feed.hero.live_pose = true;
        feed.hero.max_live_slots = 1;
        feed.hero.live_radius_m = 16.;
        feed.corridor_life = false;
        let walker = |id, z| AgentInstance { id, kind: KIND_WALKER_BASE, pos: [0., 0., z], ..Default::default() };
        let mut region = AgentBuffer::default();
        region.walkers = vec![walker(7, -2.), walker(8, -30.), walker(9, -50.)];
        let mut frame = Frame { regions: vec![region], ..Default::default() };
        let mut posed = |struck: &[u64]| {
            feed.context.struck = struck.to_vec();
            frame.time += 1. / 60.;
            let mut out = Vec::new();
            feed.build(&frame, &mut out);
            assert_eq!(feed.hero_output.instances.len(), 1);
            let agent = feed.hero_output.instances[0].mesh_slice[3] as usize;
            feed.walker_slots.iter().find(|s| s.index == agent).unwrap().id
        };
        assert_eq!([posed(&[]), posed(&[8]), posed(&[9]), posed(&[])], [7, 8, 7, 7]);
    }

    #[test]
    fn placed_live_pose_shares_the_budget_and_has_one_ordinary_owner() {
        let mut lib = library();
        lib.meta.motion.group_bind.push(vec![[0., 1., 0.]; crate::pose_pool::LIVE_POSE_JOINTS]);
        let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
        feed.corridor_life = false;
        feed.hero.live_pose = true;
        feed.context.live_pose_limit = Some(1);
        feed.context.cam_pos = [0., 1.6, 0.];
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let make = |id: &str, z| PlacedPerson {
            id: id.into(), frozen: true,
            body: GpuAgent { model: 1, pos: [0., 0., z], scale: 1., rot: [0., 0., 0., 1.],
                color: u32::MAX, clip: crate::CLIP_WALK, anim: 0.25, clip_phase: 0.25, ..Default::default() },
        };
        let first = make("a", -2.);
        let second = make("b", 3.);
        let mut region = AgentBuffer::default();
        region.walkers = vec![AgentInstance { id: 7, kind: KIND_WALKER_BASE, pos: [0., 0., -6.], ..Default::default() }];
        let mut frame = Frame { regions: vec![region], ..Default::default() };
        for placed in [Some(Arc::<[PlacedPerson]>::from([first.clone(), second.clone()])), None] {
            feed.context.placed = placed;
            frame.time += 1. / 60.;
            let mut out = Vec::new();
            feed.build(&frame, &mut out);
            assert_eq!(feed.walker_slots.len(), 1);
            assert_eq!(feed.hero_output.instances.len(), 1);
            let winner = feed.hero_output.instances[0].mesh_slice[3] as usize;
            if feed.context.placed.is_some() {
                assert_eq!(out[winner], first.body);
                assert_eq!(out[out.len()-1], second.body);
                assert_eq!(out.iter().filter(|p| **p == first.body).count(), 1);
                assert_eq!(feed.hero_output.crowd_dedup_indices, [winner as u32]);
                assert_ne!(feed.walker_slots[0].index, winner);
            } else {
                assert!(!out.contains(&first.body) && !out.contains(&second.body));
                assert_eq!(feed.walker_slots[0].index, winner);
            }
        }
    }

    #[test]
    fn portrait_budget_reassigns_visible_poses_without_removing_walkers() {
        let mut lib = library();
        lib.meta.motion.group_bind.push(vec![[0.0, 1.0, 0.0]; crate::pose_pool::LIVE_POSE_JOINTS]);
        let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
        feed.hero.live_pose = true;
        feed.hero.max_live_slots = 2;
        feed.hero.live_radius_m = 16.;
        feed.corridor_life = false;
        feed.context.cam_pos = [0., 1.6, 0.];
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let walker = |id, z| AgentInstance { id, kind: KIND_WALKER_BASE, pos: [0., 0., z], ..Default::default() };
        let mut region = AgentBuffer::default();
        region.walkers = vec![walker(7, 2.), walker(8, -4.), walker(9, -5.)];
        let mut frame = Frame { regions: vec![region], ..Default::default() };
        let mut selected = |limit| {
            feed.context.live_pose_limit = limit;
            frame.time += 1. / 60.;
            let mut people = Vec::new();
            feed.build(&frame, &mut people);
            assert_eq!(feed.walker_slots.len(), 3);
            let mut ids = feed.hero_output.instances.iter().map(|inst| {
                let index = inst.mesh_slice[3] as usize;
                feed.walker_slots.iter().find(|slot| slot.index == index).unwrap().id
            }).collect::<Vec<_>>();
            ids.sort_unstable();
            ids
        };
        assert_eq!(selected(Some(1)), [8]);
        assert_eq!(selected(Some(64)), [8, 9]);
        assert_eq!(selected(None), [7, 8]);
    }

    #[test]
    fn portrait_receipt_follows_fitted_bag_pickup_release_and_rolling_cart() {
        let Some(fit) = std::env::var_os("EO_METAHUMAN_FIT") else {
            eprintln!("skipping optional fitted actor receipt");
            return;
        };
        let actor = std::env::var_os("EO_METAHUMAN_ACTOR").expect("fitted source actor");
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = Library::default();
        lib.generator = Some(Generator::new(42));
        crate::humans::bake(&mut lib, false);
        lib.install_runtime_models(&repo, crate::library::CookOptions {
            handheld_props: true, carry_grip: true, ..Default::default()
        });
        let lib = lib.with_metahuman_fit(actor.as_ref(), fit.as_ref()).unwrap();
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        let bag = HeldPropKind::GroceryBag;
        let bag_slot = crate::props::prop_slot(bag).unwrap();
        let bag_model = lib.meta.handheld_prop_models[bag_slot];
        assert!(lib.meta.carry_grip[bag_slot]);
        let cart = HeldPropKind::ShoppingCart;
        let cart_model = lib.meta.handheld_prop_models[crate::props::prop_slot(cart).unwrap()];
        let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
        feed.context.local_cast = Some(Arc::from([7u64]));
        feed.hero.live_pose = true;
        feed.hero.max_live_slots = 1;
        feed.hero.live_radius_m = 16.;
        feed.life.handheld_props = true;
        feed.corridor_life = false;
        feed.context.cam_pos = [0., 1.65, 0.];
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let mut region = AgentBuffer::default();
        region.walkers.push(AgentInstance {
            id: 7, kind: KIND_WALKER_BASE, pos: [0., 0., -2.], ..Default::default()
        });
        region.npc_rich.push(NpcRichState { walker_id: 7, citizen_id: 7, ..Default::default() });
        let mut frame = Frame { regions: vec![region], ..Default::default() };
        for (stage, kind) in [HeldPropKind::None, bag, HeldPropKind::None, cart].into_iter().enumerate() {
            frame.regions[0].npc_rich[0].held_prop = kind;
            for step in 0..19 {
                frame.time = (19 * stage + step) as f64 / 60.;
                let mut out = Vec::new();
                feed.build(&frame, &mut out);
                let p = feed.portraits[0];
                let i = p.agent_index.unwrap();
                assert_eq!(p.walker_id, Some(7));
                assert_eq!(out[i].model, model);
                assert!(feed.hero_output.instances.iter().any(|inst| inst.mesh_slice[3] as usize == i));
                match kind {
                    HeldPropKind::GroceryBag => {
                        let held = p.held.unwrap();
                        assert_eq!(held.item.kind, bag);
                        assert_eq!(out[held.item.index].model, bag_model);
                        assert!(held.item.live && held.emission.grip_eligible);
                        assert_eq!(held.emission.hand, "right");
                        assert_eq!(held.emission.origin_weight, Some(1.));
                        if step == 0 {
                            assert_eq!(held.emission.transition_settled, Some(false));
                        } else if step == 18 {
                            assert_eq!(held.emission.transition_settled, Some(true));
                        }
                    }
                    HeldPropKind::ShoppingCart => {
                        let cart_item = feed.walker_slots[0].held.unwrap();
                        assert_eq!(cart_item.kind, cart);
                        assert_eq!(out[cart_item.index].model, cart_model);
                        assert!(p.held.is_none(), "rolling cart has no handheld socket");
                        assert!(out.iter().all(|r| r.model != bag_model));
                    }
                    _ => {
                        assert!(p.held.is_none());
                        assert!(feed.walker_slots[0].held.is_none());
                        assert!(out.iter().all(|r| r.model != bag_model && r.model != cart_model));
                    }
                }
            }
        }
    }

    #[test]
    fn resident_speech_uses_the_speaker_even_when_an_outfit_matches_another_walker() {
        let generator = Generator::new(42);
        let walker = |region: usize, id: u32, citizen_id: u32| PendingPerson {
            citizen_key: u64::from(generator.walker(region, id) & 0xffffff),
            speaker: Some(((region as u64) << 32) | u64::from(id)),
            agent_index: 0,
            rich: Some(PendingRich::Owned(Box::new(NpcRichState { walker_id: id, citizen_id, ..Default::default() }))),
            region_origin: [0.; 2],
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            pose_override: None,
        };
        let a = walker(0, 94, 94);
        let b = walker(0, 2864, 2864);
        assert_eq!(a.citizen_key, 2864);
        let cue = LiveCitizenSpeechCue { speech_viseme: Some(crate::morphs::SpeechVisemeInput {
            jaw_open: 0.6, ..Default::default()
        }), ..Default::default() };
        let mut cues = HashMap::from([(2864, cue)]);
        assert_eq!(a.speech(&cues), None);
        assert_eq!(b.speech(&cues), Some(cue));
        let other = LiveCitizenSpeechCue { listening_nod: 0.4, ..Default::default() };
        cues.insert(94, other);
        assert_eq!(a.speech(&cues), Some(other));
        let mut resident = walker(0, 70, 2864);
        resident.citizen_key = u64::from(generator.citizen(0, 2864) & 0xffffff);
        assert_eq!(resident.speech(&cues), Some(cue));
        assert_eq!(walker(1, 94, 94).speech(&cues), None);
        cues.insert((1u64 << 32) | 94, cue);
        assert_eq!(walker(1, 94, ID_NONE).speech(&cues), Some(cue));
    }

    #[test]
    fn portrait_cast_claims_only_distinct_ambient_adults_until_world_reset() {
        let mut lib = library();
        let models = [5, 6];
        for _ in models {
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        }
        lib.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits(models));
        let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
        feed.separate = false;
        feed.corridor_life = false;
        feed.context.cam_pos = [0., 1.65, 0.];
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let walker = |id, z| AgentInstance { id, kind: KIND_WALKER_BASE, pos: [0., 0., z], ..Default::default() };
        let rich = |id| NpcRichState { walker_id: id, citizen_id: id, ..Default::default() };
        let mut region = AgentBuffer::default();
        region.walkers = vec![
            walker(1, -1.), walker(2, -1.), walker(3, -1.), walker(4, -1.), walker(5, -1.),
            walker(6, 1.), walker(8, -5.), walker(7, -3.), walker(9, -8.),
        ];
        region.npc_rich = vec![
            NpcRichState { body_kind: NpcBodyKind::Child, ..rich(1) },
            NpcRichState { avatar_override: 1, ..rich(2) },
            NpcRichState { vehicle_id: 99, ..rich(3) },
            NpcRichState { car_access: CarAccessPhase::Driving, ..rich(4) },
            NpcRichState { citizen_id: 100, ..rich(5) },
            rich(7),
        ];
        let mut frame = Frame { regions: vec![region], ..Default::default() };
        let draw = |feed: &mut Feeder, frame: &Frame| {
            let mut out = Vec::new();
            feed.build(frame, &mut out);
            feed.walker_slots.iter().filter_map(|s| {
                let a = out[s.index];
                models.contains(&a.model).then_some((s.id, a.model))
            }).collect::<Vec<_>>()
        };
        assert_eq!(draw(&mut feed, &frame), [(8, 6), (7, 5)]);
        assert_eq!(feed.portraits[0].walker_id, Some(7));
        frame.regions[0].walkers.retain(|w| w.id != 7);
        frame.regions[0].walkers.reverse();
        frame.regions[0].walkers[0].pos[2] = -2.;
        frame.time += 1. / 60.;
        assert_eq!(draw(&mut feed, &frame), [(8, 6)]);
        assert_eq!(feed.portraits[0].agent_index, None);
        frame.regions[0].walkers.push(walker(7, -9.));
        feed.context.cam_planes = None;
        frame.time += 1. / 60.;
        assert_eq!(draw(&mut feed, &frame), [(8, 6), (7, 5)]);
        feed.reset_world();
        assert!(draw(&mut feed, &frame).is_empty());
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        assert_eq!(draw(&mut feed, &frame), [(9, 5), (8, 6)]);
    }

    #[test]
    fn portrait_follows_settled_feet_and_never_replaces_an_absent_walker() {
        let mut feed = Feeder::new(Arc::new(library()), Ground::Flat, None, 42).unwrap();
        let eye = Vec3::new(0., 1.65, 0.);
        feed.hero.live_radius_m = 16.;
        // Both route targets are in front. Only one ends up there after separation.
        let slot = |id, index| WalkerSlot {
            id, index, feet: [0., 0., -2.], held: None, action: None, style: 0, phase: 0., stride_m: 1.,
        };
        feed.walker_slots = vec![slot(1, 0), slot(2, 1)];
        feed.portraits = vec![PortraitFeed::default()];
        feed.portrait_slots = vec![0, 1];
        let select = |feed: &mut Feeder, bodies: &[GpuAgent]| {
            feed.select_portraits(bodies, eye);
            feed.portraits[0]
        };
        let walker = |z| GpuAgent { pos: [0., 0., z], scale: 1., ..Default::default() };
        let mut bodies = [walker(2.), walker(-17.)];
        assert!(select(&mut feed, &bodies).walker_id.is_none());
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let outside = select(&mut feed, &bodies);
        assert_eq!((outside.eligible, outside.in_radius, outside.heads_in_view), (2, 1, 1));
        assert_eq!(outside.nearest.unwrap().walker_id, 1);
        assert_eq!(outside.nearest_in_view.unwrap().walker_id, 2);
        assert!(outside.walker_id.is_none());

        bodies[1] = walker(-4.);
        feed.context.cam_planes = None;
        assert!(select(&mut feed, &bodies).walker_id.is_none(), "parked city");
        feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
        let bound = select(&mut feed, &bodies);
        assert_eq!((bound.walker_id, bound.agent_index), (Some(2), Some(1)));
        bodies[0] = walker(-1.);
        feed.portrait_slots.pop();
        let absent = select(&mut feed, &bodies);
        assert_eq!((absent.walker_id, absent.agent_index), (Some(2), None));
        feed.portrait_slots.push(1);
        feed.context.cam_planes = None;
        assert_eq!(select(&mut feed, &bodies).agent_index, Some(1));
    }

    #[test]
    fn wait_until_built_preserves_the_unread_post_and_walker_slots() {
        use std::sync::mpsc;
        use std::time::Duration;
        let timeout = Duration::from_secs(2);
        let (took, taken) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        let worker = Feeder::new(Arc::new(library()), Ground::Flat, None, 42).unwrap();
        let feed = FeedThread::start_with(worker, move |seq| {
            took.send(seq).unwrap();
            proceed.recv_timeout(timeout).unwrap();
        });
        let frame = |id| Frame {
            time: id as f64,
            regions: vec![AgentBuffer {
                walkers: vec![AgentInstance { id, kind: KIND_WALKER_BASE, pos: [0., 0., -4.], ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(!feed.wait_until_built(0, Duration::ZERO));
        let first = feed.post(frame(17));
        assert_eq!(taken.recv_timeout(timeout).unwrap(), first);
        assert!(!feed.wait_until_built(first, Duration::from_millis(1)));
        std::thread::scope(|scope| {
            let (done, result) = mpsc::channel();
            let feed = &feed;
            scope.spawn(move || done.send(feed.wait_until_built(first, timeout)).unwrap());
            assert_eq!(result.recv_timeout(Duration::from_millis(10)), Err(mpsc::RecvTimeoutError::Timeout));
            release.send(()).unwrap();
            assert!(result.recv_timeout(timeout / 2).unwrap());
        });
        assert!(feed.wait_until_built(first, Duration::ZERO));
        let second = feed.post(frame(19));
        assert_eq!(taken.recv_timeout(timeout).unwrap(), second);
        assert!(!feed.wait_until_built(second, Duration::from_millis(1)));
        assert!(feed.wait_until_built(first, Duration::ZERO));
        let (out, seq) = feed.take_with_walkers().0.unwrap();
        assert_eq!((seq, out.time), (first, 17.));
        assert_eq!(out.walkers.len(), 1);
        assert_eq!(out.walkers[0].id, 17);
        assert!(out.walkers[0].index < out.agents.len());
        assert!(!feed.wait_until_built(first, Duration::ZERO));

        // Only the latest queued input survives a busy worker.
        let skipped = feed.post(frame(20));
        let last = feed.post_visible_with_live_speech(frame(21), TrafficPoses::new(), None, None, HashMap::new());
        release.send(()).unwrap();
        assert_eq!(taken.recv_timeout(timeout).unwrap(), last);
        release.send(()).unwrap();
        assert!(feed.wait_until_built(last, timeout));
        assert!(!feed.wait_until_built(skipped, timeout));
        let (out, seq) = feed.take_with_walkers().0.unwrap();
        assert_eq!((seq, out.walkers[0].id), (last, 21));
        assert!(feed.take_seq().0.is_none());
    }

    #[test]
    fn wait_until_built_stops_on_world_retirement_and_shutdown() {
        use std::sync::mpsc;
        use std::time::Duration;
        // Hold a mailbox without a worker. Only the boundary itself can
        // end the wait. Dropping the owner publishes the real shutdown.
        for shutdown in [false, true] {
            let owner = FeedThread { shared: Arc::new((Mutex::new(FeedMail::default()), Condvar::new())), thread: None };
            let observer = FeedThread { shared: owner.shared.clone(), thread: None };
            let post = owner.post(Frame::default());
            std::thread::scope(|scope| {
                let (done, result) = mpsc::channel();
                let observer = &observer;
                scope.spawn(move || done.send(observer.wait_until_built(post, Duration::from_secs(2))).unwrap());
                assert_eq!(result.recv_timeout(Duration::from_millis(10)), Err(mpsc::RecvTimeoutError::Timeout));
                if shutdown {
                    drop(owner);
                } else {
                    owner.replace_world();
                    assert!(owner.post(Frame::default()) > post);
                }
                assert!(!result.recv_timeout(Duration::from_secs(1)).unwrap());
            });
        }
    }

    #[test]
    fn replacement_drops_old_mail_and_starts_reused_ids_like_a_fresh_feed() {
        let lib = Arc::new(library());
        let make = || {
            let mut f = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
            f.life.npc_fade = true;
            f
        };
        let walker = |id, x| AgentInstance { id, kind: KIND_WALKER_BASE, pos: [x, 0., -4.], ..Default::default() };
        let mut old = Frame {
            time: 10.,
            regions: vec![AgentBuffer { walkers: vec![walker(1, 0.)], ..Default::default() }],
            ..Default::default()
        };
        let mut previous = make();
        previous.build(&old, &mut vec![]);
        // Block a real build after it has left the mailbox. The middle
        // world is superseded before the worker can take its first post.
        let (took, taken) = std::sync::mpsc::channel();
        let (release, proceed) = std::sync::mpsc::channel();
        let timeout = std::time::Duration::from_secs(2);
        let feed = FeedThread::start_with(previous, move |seq| {
            took.send(seq).unwrap();
            proceed.recv_timeout(timeout).unwrap();
        });
        let first = feed.post(old.clone());
        assert_eq!(taken.recv_timeout(timeout).unwrap(), first);
        feed.replace_world();
        assert_eq!(feed.post(old.clone()), first + 1);
        feed.replace_world();
        // No jump in time or origin. The fresh world reuses 1, changes
        // its heading and introduces 2, already visible at full alpha.
        old.time += 0.05;
        old.regions[0].walkers[0].heading = 1.;
        old.regions[0].walkers.push(walker(2, 3.));
        let mut fresh = vec![];
        make().build(&old, &mut fresh);
        assert_eq!(fresh.len(), 2);
        assert_eq!(fresh[1].color >> 24, 255);
        assert_eq!(feed.post(old), first + 2);
        release.send(()).unwrap();
        assert_eq!(taken.recv_timeout(timeout).unwrap(), first + 2);
        assert!(feed.take_seq().0.is_none(), "retired build escaped");
        release.send(()).unwrap();
        let drawn = feed.wait_output(2.).expect("replacement frame");
        assert_eq!(drawn.as_slice(), fresh.as_slice());
    }

    #[test]
    fn adult_profiles_use_the_drawn_height_and_preserve_the_player_scale() {
        use crate::humans::Build;
        let mut lib = library();
        let player = lib.meta.person_scale(0);
        lib.meta.builds = vec![None, Some(Build { height_m: 1.53, ..Build::starting(true) }),
            Some(Build { height_m: 1.99, ..Build::starting(false) })];
        assert_eq!(lib.meta.person_scale(0), player);
        if eo_data::stature::real() {
            for (slot, expected) in [(1, 1.53), (2, 1.99)] {
                assert!((lib.meta.drawn_height(slot) - expected * eo_data::groundscale::people()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn resident_models_keep_identity_and_yield_to_named_portraits() {
        let mut base = library();
        let g = base.generator.unwrap();
        base.meta.model_names[1] = "female-0".into();
        base.meta.model_names[2] = "female-1".into();
        let walker = |id| AgentInstance { id, kind: KIND_WALKER_BASE, pos: [0., 0., -(id as f32)], ..Default::default() };
        let rich = |id| NpcRichState { walker_id: id, citizen_id: id, ..Default::default() };
        let mut frame = Frame {
            regions: vec![AgentBuffer {
                walkers: (1..=64).map(walker).collect(),
                npc_rich: vec![
                    NpcRichState { body_kind: NpcBodyKind::Child, ..rich(1) },
                    NpcRichState { avatar_override: 1, ..rich(2) },
                    NpcRichState { vehicle_id: 8, ..rich(3) },
                    NpcRichState { car_access: CarAccessPhase::Driving, ..rich(4) },
                    NpcRichState { citizen_id: 77, ..rich(5) },
                    NpcRichState { visibility: 0.5, ..rich(6) },
                    NpcRichState { visibility: 0.5, ..rich(8) },
                ],
                ..Default::default()
            }],
            corridor: vec![CorridorInstance { id: 7, kind: KIND_WALKER_BASE, ..Default::default() }],
            ..Default::default()
        };
        let new_feed = |lib| {
            let mut feed = Feeder::new(Arc::new(lib), Ground::Flat, None, 42).unwrap();
            feed.life.npc_fade = true;
            feed.context.cam_pos = [0., 1.65, 0.];
            feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
            feed
        };
        let draw = |feed: &mut Feeder, frame: &Frame| {
            let mut out = Vec::new();
            feed.build(frame, &mut out);
            feed.walker_slots.iter().map(|s| (s.id, out[s.index])).collect::<HashMap<_, _>>()
        };
        let mut cast = crate::library::metahuman::Installed::default();
        cast.models = (5..=12).collect();
        for &model in &cast.models {
            base.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
            base.meta.hero_models.push(crate::people::HeroModelMeta { model, is_male: false, ..Default::default() });
        }
        cast.first_pool = base.meta.people_models.len();
        for &model in &cast.models {
            base.meta.people_models.push(model);
            base.meta.family_heights.push(1.87);
            base.meta.model_names.push(format!("metahuman-resident-male-{model}"));
        }
        base.meta.resident_slots = Some((cast.first_pool..base.meta.people_models.len()).collect());
        base.meta.metahuman_crowd = Some(cast);
        let mut feed = new_feed(base.clone());
        let first = draw(&mut feed, &frame);
        assert!(!first.contains_key(&1), "never fabricate a child from an adult mesh");
        let seen: std::collections::HashSet<_> = first.values().map(|person| person.model).collect();
        assert_eq!(seen, (5..=12).collect());
        assert_eq!(first[&2].model, 6, "avatar overrides stay in the resident pack");
        assert!((5..=12).contains(&first[&8].model));
        assert_eq!(first[&8].color, g.walker(0, 8) & 0x80ff_ffff);
        assert_eq!(first[&(1 << 63 | 7)].color, g.corridor(7));
        assert_eq!(player_body(&base, [0.; 3], 0., 0., 0., 0.).unwrap().model, 1);
        frame.regions[0].walkers.reverse();
        assert_eq!(first, draw(&mut new_feed(base.clone()), &frame));
        assert_eq!(first, draw(&mut feed, &frame));
        let owner = 8;
        feed.context.cam_pos = [0., 1.65, -48.];
        frame.regions[0].walkers.retain(|a| u64::from(a.id) != owner);
        let absent = draw(&mut feed, &frame);
        assert!(absent.iter().all(|(id, body)| first[id] == *body));
        frame.regions[0].walkers.push(walker(owner as u32));
        assert_eq!(first, draw(&mut feed, &frame));

        base.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits([13, 14]));
        for _ in 0..2 {
            base.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        }
        let mut both = new_feed(base);
        let combined = draw(&mut both, &frame);
        assert_eq!(combined[&6].model, 13);
        assert_eq!(combined[&7].model, 14);
        assert_eq!(combined[&6].color, 0x80ff_ffff);
        for (&id, a) in &combined {
            if id != 6 && id != 7 {
                assert_eq!(a.model, first[&id].model);
            }
        }
        assert_eq!(both.portraits[0].walker_id, Some(6));
        assert_eq!(both.portraits[1].walker_id, Some(7));
        assert_eq!(combined[&8].color, first[&8].color);

        // A visible on-foot player, a first-person view and a separately
        // drawn driver all own the lead. Spectators release it for casting.
        for visible in [true, false, false, true] {
            both.context.player = Some(PlayerHeroInput { visible, ..Default::default() });
            let reserved = draw(&mut both, &frame);
            assert_eq!(reserved, first, "player visibility changed the resident pool");
            assert!(reserved.values().all(|a| a.flags & crate::AGENT_PLAYER == 0));
        }
        both.context.player = None;
        assert_eq!(draw(&mut both, &frame), combined);
    }

    #[test]
    fn local_recipe_cast_keeps_sparse_births_across_camera_changes_and_restarts() {
        let mut lib = library();
        lib.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits([5, 6]));
        for _ in 0..2 {
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        }
        let lib = Arc::new(lib);
        let draw = |feed: &mut Feeder, ids: &[u32], eye: f32, t: f64| {
            feed.context.cam_pos = [0., 1.65, eye];
            feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
            feed.context.local_cast = Some(Arc::from([3, 8]));
            let region = AgentBuffer {
                walkers: ids.iter().map(|&id| AgentInstance {
                    id, kind: KIND_WALKER_BASE, pos: [0., 0., -(id as f32)], ..Default::default()
                }).collect(),
                ..Default::default()
            };
            let mut out = Vec::new();
            feed.build(&Frame { time: t, regions: vec![region], ..Default::default() }, &mut out);
            feed.walker_slots.iter().map(|slot| {
                let a = out[slot.index];
                (slot.id, (a.model, a.color, a.scale.to_bits()))
            }).collect::<HashMap<_, _>>()
        };
        let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
        let first = draw(&mut feed, &[9, 8, 3], 0., 0.);
        assert_eq!((first[&3].0, first[&8].0), (5, 6));
        assert!(first[&9].0 < 5);
        let absent = draw(&mut feed, &[9, 8], 0., 1.);
        assert_eq!(absent[&9], first[&9]);
        assert!(feed.portraits[0].agent_index.is_none());
        assert_eq!(draw(&mut feed, &[3, 8, 9], -7., 2.), first);
        let mut restart = Feeder::new(lib, Ground::Flat, None, 42).unwrap();
        assert_eq!(draw(&mut restart, &[8, 9], -7., 0.), absent);
        assert_eq!(draw(&mut restart, &[8, 9, 3], -7., 1.), first);
    }

    #[test]
    fn network_portraits_follow_birth_order_across_clients_and_cameras() {
        let mut lib = library();
        lib.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits([5, 6]));
        for _ in 0..2 {
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        }
        let lib = Arc::new(lib);
        let draw = |block: u32, order: &[u32], eye: f32, cast_page: bool| {
            let mut feed = Feeder::new(lib.clone(), Ground::Flat, None, 42).unwrap();
            feed.context.cam_pos = [0., 1.62, eye];
            feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
            let mut region = AgentBuffer::default();
            for &i in order {
                let id = (block << 16) | i;
                region.walker_looks.push(eo_sim::output::WalkerLook { id, birth: (62781 << 16) | i, cast_page });
                region.walkers.push(AgentInstance {
                    id, kind: KIND_WALKER_BASE, pos: [0., 0., -10. + i as f32], ..Default::default()
                });
            }
            let mut out = Vec::new();
            feed.build(&Frame { regions: vec![region], ..Default::default() }, &mut out);
            for (ordinal, role) in feed.portraits.iter().enumerate() {
                let bound = cast_page && order.contains(&(ordinal as u32));
                assert_eq!(role.walker_id.is_some(), bound);
                assert_eq!(role.agent_index.is_some(), bound);
            }
            feed.walker_slots.iter().map(|s| {
                let a = out[s.index];
                (s.id as u16, (a.model, a.color, a.scale.to_bits()))
            }).collect::<HashMap<_,_>>()
        };
        let first = draw(2, &[0, 1, 2, 3], 0., true);
        let other = draw(6132, &[3, 2, 1], -9., true);
        // Same low ordinals and even the same origin are insufficient for a
        // second copy of any named actor.
        let neighbors = draw(3, &[0, 1, 2, 3], -9., false);
        assert!(neighbors.values().all(|p| p.0 < 5));
        assert_eq!((first[&0].0, first[&1].0), (5, 6));
        assert_eq!(first[&1].1, u32::MAX);
        assert!(first[&3].0 < 5 && first[&2].0 < 5);
        for id in 1..=3 {
            assert_eq!(first[&id], other[&id]);
        }
    }

    #[test]
    fn fitted_crowd_appearance_follows_actor_across_clients_and_interest_sets() {
        let mut base = library();
        base.meta.model_names[1] = "female-0".into();
        base.meta.model_names[2] = "female-1".into();
        let mut cast = crate::library::metahuman::Installed::default();
        cast.models = (5..=12).collect();
        for &model in &cast.models {
            base.models.push(crate::GpuModel {
                class: crate::CLASS_PERSON,
                ..Default::default()
            });
            base.meta.hero_models.push(crate::people::HeroModelMeta {
                model,
                is_male: model % 2 == 0,
                ..Default::default()
            });
        }
        cast.first_pool = base.meta.people_models.len();
        for &model in &cast.models {
            base.meta.people_models.push(model);
            base.meta.family_heights.push(1.87);
            base.meta.model_names.push(format!("metahuman-resident-male-{model}"));
        }
        base.meta.resident_slots = Some((cast.first_pool..base.meta.people_models.len()).collect());
        base.meta.metahuman_crowd = Some(cast);
        let client = |eye_z| {
            let mut feed = Feeder::new(Arc::new(base.clone()), Ground::Flat, None, 42).unwrap();
            feed.context.cam_pos = [0., 1.65, eye_z];
            feed.context.cam_planes = Some([glam::Vec4::new(0., 0., -1., 0.); 6]);
            feed
        };
        let draw = |feed: &mut Feeder, ids: Vec<u32>, time: f64| {
            let walkers = ids
                .iter()
                .map(|&id| AgentInstance {
                    id,
                    kind: KIND_WALKER_BASE,
                    pos: [0., 0., -(id as f32)],
                    ..Default::default()
                })
                .collect();
            let frame = Frame {
                regions: vec![AgentBuffer {
                    walkers,
                    ..Default::default()
                }],
                time,
                ..Default::default()
            };
            let mut out = Vec::new();
            feed.build(&frame, &mut out);
            assert_eq!(feed.walker_slots.len(), ids.len());
            feed.walker_slots
                .iter()
                .map(|slot| {
                    let body = out[slot.index];
                    (
                        slot.id as u32,
                        (body.model, body.color & 0x00ff_ffff, body.scale.to_bits()),
                    )
                })
                .collect::<HashMap<_, _>>()
        };

        let mut first = client(0.);
        let mut second = client(-128.);
        let original = draw(&mut first, (1..=96).collect(), 0.);
        let other = draw(&mut second, (33..=128).rev().collect(), 0.);
        assert!(original.values().any(|a| a.0 >= 5));
        for id in 33..=96 {
            assert_eq!(
                original[&id], other[&id],
                "actor {id} changed between clients"
            );
        }

        let visible = draw(&mut first, (1..=96).filter(|id| id % 2 == 0).collect(), 1.);
        for (&id, appearance) in &visible {
            assert_eq!(appearance, &original[&id]);
        }
        first.context.cam_pos = [0., 1.65, -128.];
        let returned = draw(&mut first, (1..=96).rev().collect(), 3.);
        assert_eq!(original, returned);
        let restarted = draw(&mut client(-128.), (1..=96).rev().collect(), 0.);
        assert_eq!(original, restarted);
    }

    #[test]
    fn resident_walkers_return_with_the_same_look_after_leaving_a_car_free_region() {
        let mut feed = Feeder::new(Arc::new(library()), Ground::Flat, None, 7).unwrap();
        let mut out = Vec::new();
        let draw = |feed: &mut Feeder, out: &mut Vec<GpuAgent>, start: u32, time: f64| {
            let frame = Frame {
                time,
                regions: vec![AgentBuffer {
                    walkers: (start..start + 96).map(|id| AgentInstance {
                        id, kind: KIND_WALKER_BASE, pos: [id as f32, 0., 0.], ..Default::default()
                    }).collect(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            out.clear();
            feed.build(&frame, out);
            assert_eq!(feed.walker_slots.len(), 96);
            feed.walker_slots.iter().map(|s| {
                let a = out[s.index];
                (s.id, a.model, a.scale.to_bits(), a.color)
            }).collect::<Vec<_>>()
        };
        let first = draw(&mut feed, &mut out, 1, 0.);
        for i in 1..=24 {
            draw(&mut feed, &mut out, 1 + i * 96, f64::from(i));
        }
        assert!(!feed.walkers.contains_key(&(0, 1)));
        assert!(feed.walkers.contains_key(&(0, 1 + 23 * 96)));
        assert!(feed.walkers.len() < 12 * 96);
        assert_eq!(first, draw(&mut feed, &mut out, 1, 25.));
    }

    #[test]
    fn resident_people_keep_their_outfits_when_reordered_or_faded() {
        let lib = Arc::new(library());
        let g = lib.generator.unwrap();
        let walker = |id| AgentInstance { id, kind: KIND_WALKER_BASE, ..Default::default() };
        let mut frame = Frame {
            regions: vec![AgentBuffer {
                walkers: vec![walker(10), walker(11), walker(12), walker(13)],
                npc_rich: vec![
                    NpcRichState { walker_id: 10, citizen_id: 11, visibility: 0.5, ..Default::default() },
                    NpcRichState { walker_id: 12, citizen_id: 12, ..Default::default() },
                    NpcRichState { walker_id: 13, citizen_id: 4, avatar_override: 2, ..Default::default() },
                ],
                ..Default::default()
            }],
            corridor: vec![CorridorInstance { id: 11, kind: KIND_WALKER_BASE, ..Default::default() }],
            ..Default::default()
        };
        let draw = |frame: &Frame| {
            let mut feeder = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
            feeder.separate = true;
            feeder.life.npc_fade = true;
            let mut out = vec![];
            feeder.build(frame, &mut out);
            out.into_iter().map(|a| (a.model, a.color, a.scale)).collect::<Vec<_>>()
        };
        let first = draw(&frame);
        assert_eq!(first.len(), 5);
        let colors = [g.citizen(0, 11) & 0x80ff_ffff, g.walker(0, 11), g.walker(0, 12), g.citizen(0, 4), g.corridor(11)];
        for (i, color) in colors.into_iter().enumerate() {
            assert_eq!(first[i].1, color);
            let pool = if i == 3 { 2 } else { g.model(color, lib.meta.people_models.len()) };
            assert_eq!(first[i].0, lib.meta.people_models[pool]);
        }
        frame.regions[0].walkers.reverse();
        frame.regions[0].npc_rich.remove(1);
        frame.regions[0].walkers[3].id = 77;
        frame.regions[0].npc_rich[0].walker_id = 77;
        let mut next = draw(&frame);
        next[..4].reverse();
        assert_eq!(first, next);
    }

    #[test]
    fn resident_people_keep_their_appearance_across_player_and_driver_poses() {
        let mut lib = library();
        lib.meta.player_model = lib.meta.people_models[2];
        let lib = Arc::new(lib);
        let g = lib.generator.unwrap();
        let mut feeder = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
        let mut out = vec![];
        let mut pending = vec![];
        feeder.add_player(&lib, PlayerHeroInput::default(), &mut out, &mut pending);
        let appearance = |a: GpuAgent| (a.model, a.color, a.scale);
        assert_eq!(out[0].model, lib.meta.people_models[2]);
        assert_eq!(out[0].color, g.player());
        assert_eq!(appearance(out[0]), appearance(player_body(&lib, [0.0; 3], 0.0, 1.0, 0.5, 0.0).unwrap()));

        let mut frame = Frame {
            regions: vec![AgentBuffer {
                walkers: vec![AgentInstance { id: 123, kind: KIND_WALKER_BASE, ..Default::default() }],
                npc_rich: vec![NpcRichState { walker_id: 123, citizen_id: 4, ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        out.clear();
        feeder.build(&frame, &mut out);
        let resident = appearance(out[0]);
        let car = VehicleRichState { vehicle_id: 10, seated_driver_citizen_id: 4, ..Default::default() };
        frame.regions[0] = AgentBuffer {
            vehicles: vec![AgentInstance { id: 10, kind: KIND_SEDAN, ..Default::default() }],
            vehicle_rich: vec![car],
            ..Default::default()
        };
        feeder.driver_eye = Some(Vec3::ZERO);
        out.clear();
        feeder.build(&frame, &mut out);
        assert_eq!(appearance(out[1]), resident);
        feeder.seat_driver(&lib, 0, &car, None, 0, [0.0; 3], Quat::IDENTITY.to_array(), 0.0, None, [0.0; 2], &mut out, &mut pending);
        assert_eq!(appearance(out[2]), resident);
    }
}

#[cfg(test)]
mod lamp_flag_tests {
    use super::*;

    /// A leash hangs between the hand and the collar about its length long,
    /// pulls straight when taut, stays above the pavement, and its segments
    /// chain end to end as the shader stretches them.
    #[test]
    fn a_leash_hangs_its_length_and_its_segments_chain() {
        use glam::Vec3;
        let (hand, collar) = (Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.6, 0.3, 0.5));
        // (the floor far below: the whole leash hangs; on a real pavement it lies on it.)
        let p = leash_points(hand, collar, LEASH_M, -10.0);
        assert_eq!((p[0], p[LEASH_SEGMENTS]), (hand, collar));
        let arc: f32 = p.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!((arc - LEASH_M).abs() < 1e-3, "drawn {arc} for a {LEASH_M} m leash");
        assert!(p[LEASH_SEGMENTS / 2].y < hand.lerp(collar, 0.5).y - 0.2, "it sags");
        let taut = leash_points(hand, Vec3::new(3.0, 0.3, 0.0), LEASH_M, 0.0);
        assert!(taut.iter().enumerate().all(|(i, q)| q.distance(hand.lerp(Vec3::new(3.0, 0.3, 0.0), i as f32 / LEASH_SEGMENTS as f32)) < 1e-5), "taut: straight");
        let low = leash_points(Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.2, 0.25, 0.0), LEASH_M, 0.2);
        assert!(low.iter().all(|q| q.y >= 0.2), "never under the pavement");
        let mut out = vec![];
        leash_instances(7, &p, 0.006, 0, &mut out);
        assert_eq!(out.len(), LEASH_SEGMENTS);
        for (k, a) in out.iter().enumerate() {
            let end = Vec3::from(a.pos) + Quat::from_array(a.rot) * Vec3::new(0.0, 0.0, a.steer);
            assert!(end.distance(p[k + 1]) < 1e-4, "segment {k} ends at the next point");
            assert!(a.flags & crate::AGENT_PLAYER != 0 && a.model == 7 && a.scale == 0.006);
        }
    }

    /// The bulldog's clips (walk 0.88 m over 2.13 s, run 3.14 m over 2.2 s)
    /// switch about the geometric mean of their speeds, 0.77 m/s.
    #[test]
    fn a_dog_switches_gait_between_its_clips_own_speeds() {
        let l = |stride_m: f32, seconds: f32| crate::creatures::Loop { stride_m, seconds, ..Default::default() };
        let (up, down) = dog_gait_speeds(&l(0.882, 2.133), &l(3.141, 2.2), 1.0);
        assert!((up - 0.845).abs() < 0.01 && (down - 0.691).abs() < 0.01, "{up} {down}");
        assert_eq!(dog_gait_speeds(&l(0.5, 1.0), &l(0.5, 1.0), 1.0), (DOG_RUN_ABOVE, DOG_WALK_BELOW));
    }

    /// A dog is drawn only beside its drawn owner, walks or runs by its speed
    /// with a margin between, and its walk loop advances by the ground it covers.
    #[test]
    fn a_dog_walks_and_runs_by_its_speed_beside_its_owner() -> anyhow::Result<()> {
        use crate::creatures::testing::{TINY, tiny_dir};
        // only the synthetic dog (named as the bulldog; the shipped one is not installed here).
        let mut lib = Library::default();
        let dir = tiny_dir("feed");
        lib.install_creature_from(&dir, &crate::creatures::Spec { name: crate::creatures::BULLDOG.name, ..TINY })?;
        let lib = std::sync::Arc::new(lib);
        let mut f = Feeder::new(lib.clone(), Ground::Flat, None, 1)?;
        let dog = lib.creature("bulldog").unwrap().clone();
        let walk = dog.find("Walk").unwrap();
        let pending = |speed: f32, owner: u32| vec![PendingDog { key: (0, 9), owner: (0, owner), pos: [0.0, 0.0, 0.0], heading: 0.0, speed, state: None, origin: [0.0, 0.0] }];
        let owners: HashMap<(usize, u32), (usize, u64)> = [((0, 1), (0, 1))].into_iter().collect();
        let owner = GpuAgent { model: 0, ..Default::default() };
        let mut out = vec![owner];
        f.emit_dogs(&lib, &dog, &pending(1.0, 2), &owners, 0.0, &mut out);
        assert_eq!(out.len(), 1, "no dog without its drawn owner");
        assert!(f.dog_slots.is_empty(), "no dog slot without its drawn owner");
        f.emit_dogs(&lib, &dog, &pending(1.0, 1), &owners, 0.0, &mut out);
        assert_eq!(out.len(), 2, "the dog beside its owner (no leash: the test owner has no hands)");
        assert_eq!(f.dog_slots.len(), 1, "one dog slot emitted beside its owner");
        assert_eq!((f.dog_slots[0].id, f.dog_slots[0].owner_id, f.dog_slots[0].index, f.dog_slots[0].owner_index), (9, 1, 1, 0));
        let p0 = f.dogs[&(0, 9)].phase;
        // 0.1 s at 1 m/s covers 0.1 m of the walk's stride (0.5 m) at the instance scale.
        let scale = dog.game_scale * eo_data::groundscale::people() as f32;
        let mut out2 = vec![owner];
        f.emit_dogs(&lib, &dog, &pending(1.0, 1), &owners, 0.1, &mut out2);
        let p1 = f.dogs[&(0, 9)].phase;
        let want = 0.1 / (dog.loops[walk].stride_m * scale) as f64;
        assert!(((p1 - p0).rem_euclid(1.0) - want).abs() < 1e-6, "phase moved {} want {want}", p1 - p0);
        assert_eq!(out2[1].anim, dog.phase(walk, p1, true));
        assert!((out2[1].steer - 1.0).abs() < 1e-6, "full walk weight at 1 m/s");
        assert_eq!(out2[1].model, dog.model);
        // its sound: the walk, where the loop is, at full weight.
        let snd = *f.dog_sounds.last().unwrap();
        assert_eq!((DOG_SOUND_CLIPS[snd.clip as usize], snd.len, snd.weight), ("Walk", dog.loops[walk].seconds, 1.0));
        assert!((snd.t - p1 as f32 * dog.loops[walk].seconds).abs() < 1e-5);
        assert_eq!((snd.key, snd.vel), (9, [0.0, 0.0, 1.0]));
        // Hysteresis: running from above 2.1 m/s until under 1.9 m/s.
        for (t, speed, running) in [(0.2, 2.0, false), (0.3, 2.2, true), (0.4, 2.0, true), (0.5, 1.8, false)] {
            f.emit_dogs(&lib, &dog, &pending(speed, 1), &owners, t, &mut vec![owner]);
            assert_eq!(f.dogs[&(0, 9)].running, running, "at {speed} m/s");
        }
        // Standing still: no walk weight.
        let mut out3 = vec![owner];
        f.emit_dogs(&lib, &dog, &pending(0.0, 1), &owners, 0.6, &mut out3);
        assert_eq!(out3[1].steer, 0.0);
        let snd = *f.dog_sounds.last().unwrap();
        assert_eq!((DOG_SOUND_CLIPS[snd.clip as usize], snd.weight), ("Idle", 0.0), "standing: its idle");
        std::fs::remove_dir_all(dir).ok();
        Ok(())
    }
    use eo_sim::output::*;

    #[test]
    fn gpu_agent_flags_pack_live_lamps_and_emergency_strobe_cleanly() {
        let inst = FLAG_BRAKING | FLAG_HAZARDS | FLAG_REVERSE | FLAG_HEADLAMPS | FLAG_SURFACE_Y | level_flags(2);
        let packed = pack_vehicle_gpu_flags(inst, KIND_SEDAN, true, false, None, false, 0);
        assert_ne!(packed & FLAG_BRAKING as u32, 0);
        assert_eq!(packed & FLAG_HAZARDS as u32, FLAG_HAZARDS as u32);
        assert_ne!(packed & FLAG_REVERSE as u32, 0);
        assert_ne!(packed & FLAG_HEADLAMPS as u32, 0);
        assert_ne!(packed & AGENT_BLINK_ON, 0);
        assert_eq!(packed & (FLAG_LEVEL_MASK | FLAG_SURFACE_Y) as u32, 0, "level & surface_y stripped");
        assert_eq!(packed & (crate::AGENT_INCIDENT_SMOKE | crate::AGENT_INCIDENT_DEBRIS), 0);

        let police = pack_vehicle_gpu_flags(FLAG_EMERGENCY_STROBE | FLAG_HEADLAMPS, KIND_POLICE, false, true, Some(40.0), false, 0);
        assert_ne!(police & FLAG_EMERGENCY_STROBE as u32, 0);
        assert_ne!(police & AGENT_STROBE_PHASE, 0);
        assert_eq!((police & crate::AGENT_STROBE_KIND_MASK) >> AGENT_STROBE_KIND_SHIFT, 0);
        assert_eq!(crate::bore_depth_of_flags(police), Some(40.0));

        let ambulance = pack_vehicle_gpu_flags(FLAG_EMERGENCY_STROBE, KIND_AMBULANCE, false, false, None, false, 0);
        assert_eq!(ambulance & AGENT_STROBE_PHASE, 0);
        assert_eq!((ambulance & crate::AGENT_STROBE_KIND_MASK) >> AGENT_STROBE_KIND_SHIFT, 1);

        let tow = pack_vehicle_gpu_flags(FLAG_EMERGENCY_STROBE | FLAG_HAZARDS, KIND_TOW_TRUCK, true, true, None, true, 0);
        assert_eq!((tow & crate::AGENT_STROBE_KIND_MASK) >> AGENT_STROBE_KIND_SHIFT, 2);
        assert_ne!(tow & crate::AGENT_CORRIDOR, 0);
        assert_ne!(tow & AGENT_BLINK_ON, 0);
    }

    #[test]
    fn incident_fx_sideband_forwards_smoke_and_debris_and_respects_no_injury_fx() {
        use eo_sim::geom::LaneRole;
        use eo_sim::incidents::{IncidentConfig, IncidentKind};
        use eo_sim::network::{ControlKind, LaneBuild, Network, NetworkBuild};
        use eo_sim::region::{Focus, People, Region, RegionConfig};

        let paths = eo_data::DataPaths::discover().unwrap();
        let standards = eo_sim::standards::Standards::load(&paths).unwrap();
        let dims = eo_sim::standards::StreetDims::from_standards(&standards).unwrap();
        let timing = eo_sim::standards::SignalTiming::from_standards(&standards).unwrap();

        let mut net = Network::new(timing);
        net.add(NetworkBuild {
            lanes: vec![LaneBuild {
                key: "incident-lane".into(),
                segment: "incident-lane".into(),
                street: "incident-lane".into(),
                highway: "secondary".into(),
                role: LaneRole::Through,
                painted_through_mapped: false,
                width: dims.city_lane_m,
                start_node: [0.0, 0.0],
                end_node: [120.0, 0.0],
                points: vec![[0.0, 0.0], [120.0, 0.0]],
                max_speed: 11.0,
                control: ControlKind::None,
                outgoing: None,
                legal: None,
                tile: None,
                level: 0,
            }],
            ..Default::default()
        });

        let run_case = |injury_fx: bool| -> u32 {
            let mut cfg = RegionConfig::js_pool(1, 0);
            cfg.vehicle_pool = 1;
            cfg.people = People::None;
            cfg.incidents = IncidentConfig {
                incidents: true,
                emergencies: false,
                injury_fx,
                seed: 1,
                max_concurrent: 2,
                spawn_interval_s: f64::INFINITY,
            };
            let mut region = Region::new(&net, 0, cfg, Focus { x: 60.0, z: 0.0, yaw: 0.0 });
            region.fleet.place(&net, 0, 0, 50.0, 8.0);
            let inc_id = region
                .incident_director
                .trigger_incident(IncidentKind::SevereCrash, 0, 50.0, &mut region.fleet, &net, 1.0, false)
                .expect("severe crash triggers");
            assert!(inc_id > 0);
            region.step(&net, 1.0 + eo_sim::consts::FIXED_STEP_S, eo_sim::consts::FIXED_STEP_S);
            let a = region.out.vehicles[0];
            let fx = region.out.incident_fx_for(0);
            pack_vehicle_gpu_flags(a.flags, a.kind, true, false, None, false, fx)
        };

        let with_fx = run_case(true);
        assert_ne!(with_fx & crate::AGENT_INCIDENT_SMOKE, 0, "smoke bit must forward to GpuAgent::flags");
        assert_ne!(with_fx & crate::AGENT_INCIDENT_DEBRIS, 0, "debris bit must forward to GpuAgent::flags");

        let no_injury_fx = run_case(false);
        assert_eq!(no_injury_fx & crate::AGENT_INCIDENT_SMOKE, 0, "--no-injury-fx must suppress smoke bit");
        assert_eq!(no_injury_fx & crate::AGENT_INCIDENT_DEBRIS, 0, "--no-injury-fx must suppress debris bit");
    }

    #[test]
    fn vehicle_slots_track_regional_and_corridor_ids_through_feed_thread() {
        let mut lib = Library::default();
        lib.models.push(crate::GpuModel {
            class: crate::CLASS_VEHICLE,
            wheel_radius: 0.34,
            radius: 2.5,
            ..Default::default()
        });
        lib.meta.vehicle_models.insert("sedan".into(), 0);
        lib.meta.model_names.push("sedan".into());
        let lib = Arc::new(lib);

        let frame = Frame {
            time: 1.0,
            corridor_time: 1.0,
            regions: vec![
                eo_sim::output::AgentBuffer {
                    origin: [10.0, 20.0],
                    vehicles: vec![
                        eo_sim::output::AgentInstance { id: 7, kind: KIND_SEDAN, pos: [1.0, 0.0, 2.0], speed: 5.0, ..Default::default() },
                        eo_sim::output::AgentInstance { id: 42, kind: KIND_SEDAN, pos: [3.0, 0.0, 4.0], speed: 6.0, ..Default::default() },
                    ],
                    ..Default::default()
                },
                eo_sim::output::AgentBuffer {
                    origin: [100.0, 200.0],
                    vehicles: vec![
                        eo_sim::output::AgentInstance { id: 7, kind: KIND_SEDAN, pos: [5.0, 0.0, 6.0], speed: 7.0, ..Default::default() },
                    ],
                    ..Default::default()
                },
            ],
            corridor: vec![eo_sim::output::CorridorInstance {
                id: 99,
                kind: KIND_SEDAN,
                pos: [50.0, 12.0, 60.0],
                heading: 0.0,
                pitch: 0.0,
                speed: 18.0,
                anim: 0.0,
                flags: 0,
            }],
            ..Default::default()
        };

        let mut feeder = Feeder::new(lib.clone(), Ground::Flat, None, 1).expect("feeder");
        let mut out = vec![];
        feeder.build(&frame, &mut out);
        assert_eq!(out.len(), 4);
        let expected_ids = [
            (0u64 << 32) | 7,
            (0u64 << 32) | 42,
            (1u64 << 32) | 7,
            (1u64 << 63) | 99,
        ];
        let got_ids: Vec<u64> = feeder.vehicle_slots.iter().map(|s| s.id).collect();
        assert_eq!(got_ids, expected_ids);
        let expected_pos = [
            [11.0, 0.0, 22.0],
            [13.0, 0.0, 24.0],
            [105.0, 0.0, 206.0],
            [50.0, 12.0, 60.0],
        ];
        for (slot, want_pos) in feeder.vehicle_slots.iter().zip(expected_pos) {
            assert_eq!(out[slot.index].pos, want_pos);
        }

        // Verify stale slots are cleared on the next build.
        let empty = Frame::default();
        out.clear();
        feeder.build(&empty, &mut out);
        assert!(feeder.vehicle_slots.is_empty());

        // Verify FeedThread publishes `FeedOutput.vehicles` paired with `agents`.
        let thread = FeedThread::start(feeder);
        thread.post(frame);
        let t0 = Instant::now();
        let output = loop {
            if let (Some((o, _)), _) = thread.take_with_walkers() {
                break o;
            }
            assert!(t0.elapsed().as_secs_f64() < 5.0, "feed thread timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(output.vehicles.len(), 4);
        assert_eq!(output.vehicles.iter().map(|s| s.id).collect::<Vec<_>>(), expected_ids);
        for (slot, want_pos) in output.vehicles.iter().zip(expected_pos) {
            assert_eq!(output.agents[slot.index].pos, want_pos);
        }
    }

    #[test]
    fn capture_feed_timing_is_scoped_to_a_measured_publication() {
        let feeder = Feeder::new(Arc::new(Library::default()), Ground::Flat, None, 42).unwrap();
        let thread = FeedThread::start(feeder);
        assert!(thread.measured_feed_timing().is_none());
        thread.measure_live_pose(true);
        assert!(thread.measured_feed_timing().is_none());
        let seq = thread.post(Frame::default());
        assert!(thread.wait_output(5.0).is_some());
        let (built, feed_ms, live_pose_ms) = thread.measured_feed_timing().unwrap();
        assert_eq!(built, seq);
        assert_eq!(live_pose_ms, 0.0);
        assert!(feed_ms.is_finite() && feed_ms >= live_pose_ms);
        thread.measure_live_pose(false);
        assert!(thread.measured_feed_timing().is_none());
    }

    #[test]
    fn npc_fade_ramps_live_spawns_and_portal_visibility_while_keeping_initial_frame_opaque() {
        use eo_sim::output::{AgentBuffer, AgentInstance, NpcRichState};
        use eo_sim::world::Frame;

        let mut lib = Library::default();
        lib.meshes.push(crate::GpuMesh::default());
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.clip_seconds = [1.0; 4];

        let mut feeder = Feeder::new(Arc::new(lib), Ground::Flat, None, 1).unwrap();
        feeder.life.npc_fade = true;

        let mk_walker = |id: u32, x: f32| AgentInstance {
            pos: [x, 0.0, 0.0],
            heading: 0.0,
            speed: 1.2,
            anim: 0.0,
            kind: KIND_WALKER_BASE,
            flags: 0,
            id,
        };

        // Frame 0 (initial/cut): walker 1 must start fully opaque (alpha = 255).
        let mut f0 = Frame {
            time: 10.0,
            regions: vec![AgentBuffer { origin: [0.0, 0.0], walkers: vec![mk_walker(1, 5.0)], ..Default::default() }],
            ..Default::default()
        };
        let mut out = vec![];
        feeder.build(&f0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].color >> 24, 255, "initial/cut frame walkers must be fully opaque");

        // Frame 1 (live spawn 0.05 s later): walker 2 appears -> starts at alpha 0, then ramps smoothly over NPC_FADE_IN_S.
        f0.time = 10.05;
        f0.regions[0].walkers.push(mk_walker(2, 12.0));
        out.clear();
        feeder.build(&f0, &mut out);
        assert_eq!(out[0].color >> 24, 255, "existing walker stays opaque");
        assert_eq!(out[1].color >> 24, 0, "brand-new live walker starts fading in from 0");

        // Mid fade (~0.325 s after spawn -> smoothstep(0.5) = 0.5 -> alpha ~128).
        f0.time = 10.375;
        out.clear();
        feeder.build(&f0, &mut out);
        let mid_a = out[1].color >> 24;
        assert!((110..=145).contains(&mid_a), "mid fade-in alpha should be ~128, got {mid_a}");

        // After fade completes (0.8 s after spawn) + Tier-2 building portal fade-out (visibility = 0.35).
        f0.time = 10.85;
        f0.regions[0].npc_rich.push(NpcRichState { walker_id: 2, citizen_id: 2, visibility: 0.35, ..Default::default() });
        out.clear();
        feeder.build(&f0, &mut out);
        let portal_a = out[1].color >> 24;
        assert!((80..=100).contains(&portal_a), "portal fade-out should scale alpha to ~89, got {portal_a}");
    }

    #[test]
    fn smooth_locomotion_slews_heading_banks_into_turns_and_eases_stops() {
        use eo_sim::output::{AgentBuffer, AgentInstance};
        use eo_sim::world::Frame;

        let mut lib = Library::default();
        lib.meshes.push(crate::GpuMesh::default());
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.clip_seconds = [1.0; 4];

        let mut feeder = Feeder::new(Arc::new(lib), Ground::Flat, None, 1).unwrap();
        feeder.life.handheld_props = true;

        let mut f = Frame {
            time: 1.0,
            regions: vec![AgentBuffer {
                origin: [0.0, 0.0],
                walkers: vec![AgentInstance {
                    pos: [0.0, 0.0, 0.0],
                    heading: 0.0,
                    speed: 1.3,
                    anim: 0.0,
                    kind: KIND_WALKER_BASE,
                    flags: 0,
                    id: 7,
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut out = vec![];
        feeder.build(&f, &mut out);
        assert!((out[0].speed - 1.3).abs() < 1e-4, "initial frame matches sim speed");

        // Abrupt 90-degree left turn while walking -> heading slews smoothly instead of snapping,
        // and body tilts gently into the left turn (no excessive roll).
        f.time = 1.05;
        f.regions[0].walkers[0].heading = std::f32::consts::FRAC_PI_2;
        out.clear();
        feeder.build(&f, &mut out);
        let q = Quat::from_array(out[0].rot);
        let fwd = q * glam::Vec3::Z;
        let yaw_mid = fwd.x.atan2(fwd.z);
        assert!(yaw_mid > 0.05 && yaw_mid < 0.70, "heading must slew smoothly rather than snap (yaw={yaw_mid})");
        let up = q * glam::Vec3::Y;
        assert!(up.x > 0.002 && up.y > 0.995, "walking left turn should lean subtly inward (up={up:?})");

        // Abrupt stop in sim -> rendered walk-blend speed eases down smoothly over ~0.2 s, then settles to 0.
        f.time = 1.10;
        f.regions[0].walkers[0].speed = 0.0;
        out.clear();
        feeder.build(&f, &mut out);
        assert!(out[0].speed > 0.5 && out[0].speed < 1.25, "stop should ease smoothly instead of snapping to 0 (speed={})", out[0].speed);

        for k in 1..=30 {
            f.time = 1.10 + k as f64 * 0.05;
            out.clear();
            feeder.build(&f, &mut out);
        }
        assert_eq!(out[0].speed, 0.0, "settled stopped walker must reach exact 0.0 speed");
    }

    #[test]
    fn person_held_phone_instance_attaches_to_phone_poses_and_respects_fallbacks() {
        use crate::motion::Family;
        use crate::pose_edit::{Side, joint};
        use crate::skeleton::JOINTS;

        let mut lib = Library::default();
        let n = JOINTS.len();
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_base = [0, 1, 2, 3];
        // Four identity frames (walk, idle, talk, phone).
        for _ in 0..4 {
            for _ in 0..n {
                lib.bones.push([1.0, 0.0, 0.0, 0.0]);
                lib.bones.push([0.0, 1.0, 0.0, 0.0]);
                lib.bones.push([0.0, 0.0, 1.0, 0.0]);
            }
        }
        lib.meshes.push(crate::GpuMesh { pad: [0, n as u32, 0], ..Default::default() });
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);

        // Bind pose with right hand held palm-up in front of chest (portrait phone cradle).
        let mut bind = vec![[0.0f32; 3]; n];
        bind[Side::Right.j("Hand")] = [-0.05, 1.22, 0.30];
        // Fingers point forward-up (+0.6 Y, +0.8 Z), pinky->index lateral points -X -> palm normal points (+0.8 Y, -0.6 Z) toward eyes!
        bind[Side::Right.j("Finger2")] = [-0.05, 1.22 + 0.06, 0.30 + 0.08];
        bind[Side::Right.j("Finger1")] = [-0.05 - 0.03, 1.22 + 0.05, 0.30 + 0.07];
        bind[Side::Right.j("Finger4")] = [-0.05 + 0.03, 1.22 + 0.05, 0.30 + 0.07];
        bind[joint("Bip01 Head")] = [0.0, 1.58, 0.0];
        lib.meta.motion.group_bind.push(bind);
        lib.meta.phone_model = Some(77);

        let person = GpuAgent {
            pos: [10.0, -5.0, 20.0],
            model: 0,
            rot: Quat::IDENTITY.to_array(),
            color: 0xc0ff_ffff,
            flags: crate::bore_flags(12.5),
            anim: 0.0,
            steer: 0.0,
            speed: 0.0,
            scale: 1.0,
            clip_phase: 0.0,
            clip: CLIP_PHONE,
        };

        // Non-phone families return None.
        assert!(person_held_phone_instance(&lib, &person, Family::SitBench).is_none());
        assert!(person_held_phone_instance(&lib, &person, Family::LeanWall).is_none());
        assert!(person_held_phone_instance(&lib, &person, Family::SitDown).is_none());
        assert!(person_held_phone_instance(&lib, &person, Family::StandUp).is_none());

        // PhoneBrowse falls back cleanly to `meta.phone_model` (77) when handheld_prop_models is empty.
        let ph = person_held_phone_instance(&lib, &person, Family::PhoneBrowse).expect("phone instance");
        assert_eq!(ph.model, 77);
        assert_eq!(ph.color >> 24, 0xc0, "inherits person alpha fade");
        assert_ne!(ph.flags & crate::AGENT_PLAYER, 0);
        assert_eq!(crate::bore_depth_of_flags(ph.flags), Some(12.5), "preserves bore depth flags");
        let hand_world = glam::Vec3::new(10.0 - 0.05, -5.0 + 1.22, 20.0 + 0.30);
        let phone_pos = glam::Vec3::from(ph.pos);
        assert!(phone_pos.distance(hand_world) < 0.14, "phone must sit in palm (dist={:.3} m)", phone_pos.distance(hand_world));
        let screen = Quat::from_array(ph.rot) * glam::Vec3::Z;
        assert!(screen.y > 0.6 && screen.z < -0.4, "phone screen should tilt up-back toward eyes (screen={screen:?})");

        // When handheld_prop_models installs the detailed Blender smartphone GLB (model 99), prefer it!
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; crate::props::HANDHELD_PROP_COUNT];
        lib.meta.handheld_prop_models[crate::props::prop_slot(HeldPropKind::Phone).unwrap()] = 99;
        let ph2 = person_held_phone_instance(&lib, &person, Family::SitBenchPhone).expect("seated phone instance");
        assert_eq!(ph2.model, 99, "must prefer detailed Blender smartphone model when installed");

        // The selfie socket and bore flags differ from an everyday phone.
        let slot = WalkerSlot {
            held: Some(HeldSlot { index: 1, kind: HeldPropKind::Phone, live: false }),
            action: Some(eo_sim::activities::Performance {
                pose: eo_sim::activities::Pose::Photo, ..Default::default()
            }),
            id: 7, index: 0, feet: person.pos, style: 0, phase: 0., stride_m: 1.,
        };
        let moved = GpuAgent {
            pos: [13., -4., 24.], rot: Quat::from_rotation_y(0.7).to_array(), ..person
        };
        let photo = person_held_phone_instance(&lib, &moved, Family::Photo).unwrap();
        assert_eq!(slot.baked_prop(&lib, &moved), Some(photo));
        assert_eq!(crate::bore_depth_of_flags(photo.flags), Some(12.5));
    }

    #[test]
    fn open_arcades_keep_gallery_walkers_inside_and_raised_decks_protect_boarding_islands() {
        use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE};

        let mut lib = Library::default();
        lib.meta.clip_frames = [2, 2, 2, 2];
        lib.meta.clip_base = [0, 2, 4, 6];
        lib.meta.clip_seconds = [1.0; 4];
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, radius: 0.9, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.family_heights.push(1.75);
        let lib = Arc::new(lib);

        // 1. Raised 6-inch (`0.152 m`) concrete boarding island deck sitting directly inside a drawn carriageway:
        //    Feeder must seat the rider flush at y = +0.152 m and NEVER eject them to the street sidewalk.
        let deck_y = 0.152_f32;
        let island_tris = vec![
            [[-1.5, deck_y, -10.0], [1.5, deck_y, -10.0], [1.5, deck_y, 10.0]],
            [[-1.5, deck_y, -10.0], [1.5, deck_y, 10.0], [-1.5, deck_y, 10.0]],
        ];
        let mut feeder = Feeder::new(lib.clone(), Ground::Flat, None, 7).expect("feeder");
        feeder.separate = true;
        feeder.decks = Some(Arc::new(Decks::new(island_tris)));
        feeder.carriageways = Some(Carriageways {
            cells: HashMap::from([((0, 0), vec![0]), ((-1, 0), vec![0]), ((0, -1), vec![0]), ((-1, -1), vec![0])]),
            pieces: vec![([0.0, -30.0], [0.0, 30.0], 8.0, [4.0, 4.0])],
        });
        let frame = eo_sim::world::Frame {
            time: 1.0,
            regions: vec![AgentBuffer {
                origin: [0.0, 0.0],
                walkers: vec![AgentInstance { id: 1, kind: KIND_WALKER_BASE + 1, pos: [0.2, 0.0, 0.5], heading: 1.57, speed: 0.0, ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut out = Vec::new();
        feeder.build(&frame, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(feeder.moved_to_footway, 0, "rider on raised 6-inch boarding island must not be ejected off carriageway");
        assert!((out[0].pos[0] - 0.2).abs() < 0.05 && (out[0].pos[2] - 0.5).abs() < 0.05, "rider stayed on platform: {:?}", out[0].pos);
        assert!((out[0].pos[1] - deck_y).abs() < 1e-3, "rider feet must sit 100% flush on 0.152 m island top, got {}", out[0].pos[1]);

        // 2. Open arcade gallery polygon protects walkers from `keep_out_of_buildings` inside the gallery,
        //    while walkers inside solid non-arcade buildings are still pushed outside.
        let arcade = Plazas::new(vec![vec![[0.0, 0.0], [20.0, 0.0], [20.0, 4.0], [0.0, 4.0]]]);
        assert!(arcade.contains(10.0, 2.0));
        assert!(!arcade.contains(10.0, 8.0));
    }

    #[test]
    fn at_grade_landmark_deck_never_entombs_walker_below_headroom() {
        // An at-grade quay-fill apron at y = +0.65 m above y = 0 ground (e.g. Agriculture Bldg
        // apron over a buried verge) has no human headroom underneath and must lift the walker
        // onto y = 0.65 even when entering with a lower `previous` height.
        let quay = Decks::new(vec![
            [[0.0, 0.65, 0.0], [10.0, 0.65, 0.0], [10.0, 0.65, 10.0]],
            [[0.0, 0.65, 0.0], [10.0, 0.65, 10.0], [0.0, 0.65, 10.0]],
        ]);
        let y_lifted = walker_y_parts(&Ground::Flat, None, Some(&quay), None, 5.0, 5.0, Some(([4.9, 5.0], 0.0)));
        assert!((y_lifted - 0.65).abs() < 1e-4, "at-grade 0.65 m apron must lift walker onto slab, got {y_lifted}");

        // An overhead bridge deck at y = +4.0 m (> DECK_HEADROOM_M = 2.0 m) leaves full headroom
        // and keeps a walker on the lower street level underneath.
        let bridge = Decks::new(vec![
            [[0.0, 4.0, 0.0], [10.0, 4.0, 0.0], [10.0, 4.0, 10.0]],
            [[0.0, 4.0, 0.0], [10.0, 4.0, 10.0], [0.0, 4.0, 10.0]],
        ]);
        let y_under = walker_y_parts(&Ground::Flat, None, Some(&bridge), None, 5.0, 5.0, Some(([4.9, 5.0], 0.0)));
        assert!((y_under - 0.0).abs() < 1e-4, "overhead 4.0 m bridge must keep lower walker underneath, got {y_under}");
    }

    #[test]
    fn same_party_idle_spacing_enforces_elbow_clearance_without_disturbing_abreast_pairs() {
        // Normal 0.75 m abreast pair stays untouched.
        let mut abreast = vec![[0.0, 0.0], [0.75, 0.0]];
        keep_personal_space_with(&mut abreast, &[9, 9]);
        assert_eq!(abreast, vec![[0.0, 0.0], [0.75, 0.0]]);

        // Compressed 0.45 m same-party standing pair expands to >= PARTY_MIN_SPACE_M (0.72 m)
        // so hands-on-hips elbows never clip through a companion's torso.
        let mut pinched = vec![[0.0, 0.0], [0.45, 0.0]];
        keep_personal_space_with(&mut pinched, &[9, 9]);
        let gap = (pinched[1][0] - pinched[0][0]).hypot(pinched[1][1] - pinched[0][1]);
        assert!(gap >= PARTY_MIN_SPACE_M - 1e-6, "pinched party pair must expand to >= {PARTY_MIN_SPACE_M} m, got {gap:.3}");
    }

    #[test]
    fn ambient_street_standing_families_never_pick_benchless_sit_or_crouch() {
        use crate::motion::{Family, standing_family};
        for id in 0..512u32 {
            for activity in 0..=6u16 {
                for flags in [0u32, eo_sim::output::FLAG_KERB_WAIT as u32] {
                    let fam = standing_family(activity, flags, id);
                    assert!(
                        matches!(fam, Family::Idle | Family::Wait | Family::Talk | Family::Listen | Family::Call | Family::Text),
                        "ambient walker id={id} activity={activity} picked non-standing family {fam:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_level_mezzanine_never_snaps_ground_floor_walker_upstairs() {
        // Two stacked walkable slabs (1F Great Nave floor at y = 0.02 m + 2F mezzanine at y = 5.20 m):
        // a freshly spawned walker (`previous = None`) must land flush on 1F (0.02 m), never snapping up to 2F!
        let multi = Decks::new(vec![
            [[0.0, 0.02, 0.0], [10.0, 0.02, 0.0], [10.0, 0.02, 10.0]],
            [[0.0, 0.02, 0.0], [10.0, 0.02, 10.0], [0.0, 0.02, 10.0]],
            [[0.0, 5.20, 0.0], [10.0, 5.20, 0.0], [10.0, 5.20, 10.0]],
            [[0.0, 5.20, 0.0], [10.0, 5.20, 10.0], [0.0, 5.20, 10.0]],
        ]);
        let y_fresh = walker_y_parts(&Ground::Flat, None, Some(&multi), None, 5.0, 5.0, None);
        assert!((y_fresh - 0.02).abs() < 1e-4, "fresh 1F walker snapped onto 2F mezzanine: got {y_fresh}");
        let y_step = walker_y_parts(&Ground::Flat, None, Some(&multi), None, 5.1, 5.0, Some(([5.0, 5.0], 0.02)));
        assert!((y_step - 0.02).abs() < 1e-4, "stepping 1F walker snapped onto 2F mezzanine: got {y_step}");

        // Single elevated deck at y = 4.0 m (no 1F slab underneath) still lands on 4.0 m as before (`crowd_floors`).
        let single_upper = Decks::new(vec![
            [[0.0, 4.0, 0.0], [10.0, 4.0, 0.0], [10.0, 4.0, 10.0]],
            [[0.0, 4.0, 0.0], [10.0, 4.0, 10.0], [0.0, 4.0, 10.0]],
        ]);
        let y_upper = walker_y_parts(&Ground::Flat, None, Some(&single_upper), None, 5.0, 5.0, None);
        assert!((y_upper - 4.0).abs() < 1e-4, "single elevated deck should still resolve at 4.0 m, got {y_upper}");
    }

    #[test]
    fn feeder_corridor_life_adapts_slope_gait_and_pace_on_steep_sf_hill() {
        let paths = eo_data::DataPaths::discover().expect("repo paths");
        let elev = Arc::new(eo_data::ElevationGrid::load(&paths).expect("sf-elevation.bin.gz"));
        let mut lib = Library::default();
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.family_heights.push(1.75);
        lib.meta.clip_seconds = [1.0; crate::CLIPS];
        lib.meta.motion.walk = "100style".into();
        lib.meta.motion.walk_frames = crate::motion::WALK_FRAMES;
        lib.meta.motion.corridor_life = true;
        lib.meta.motion.styles = vec![
            crate::motion::StyleMeta { name: "Neutral".into(), kind: crate::motion::GaitKind::Walk, seconds: 1.0, stride: 1.3, speed: 1.3, ..Default::default() },
            crate::motion::StyleMeta { name: "UphillWalk".into(), kind: crate::motion::GaitKind::UphillWalk, seconds: 1.08, stride: 1.04, speed: 0.96, ..Default::default() },
            crate::motion::StyleMeta { name: "DownhillWalk".into(), kind: crate::motion::GaitKind::DownhillWalk, seconds: 0.98, stride: 1.09, speed: 1.11, ..Default::default() },
        ];
        lib.meta.motion.uphill_style = Some(1);
        lib.meta.motion.downhill_style = Some(2);
        lib.meta.motion.person_group = vec![0];
        lib.meta.motion.group_walk = vec![vec![[1.3, 1.3], [1.04, 0.96], [1.09, 1.11]]];
        let lib = Arc::new(lib);

        // Russian Hill Hyde St (~19% climb heading south toward Lombard).
        let [wx, wz] = eo_data::groundscale::plan([-37.0, -2704.0]);
        let uphill_yaw = 0.16f32;
        let downhill_yaw = uphill_yaw + std::f32::consts::PI;
        let mk_frame = |yaw: f32| {
            let mut frame = eo_sim::world::Frame { time: 1.0, ..Default::default() };
            let mut reg = eo_sim::output::AgentBuffer { origin: [wx, wz], ..Default::default() };
            reg.walkers.push(eo_sim::output::AgentInstance {
                id: 7,
                kind: KIND_WALKER_BASE,
                pos: [0.0, 0.0, 0.0],
                heading: yaw,
                speed: 1.30,
                anim: 0.5,
                flags: 0,
            });
            frame.regions.push(reg);
            frame
        };

        // With corridor_life ON: uphill slows pace and picks UphillWalk (style 1); downhill picks DownhillWalk (style 2).
        let mut feeder_on = Feeder::new(lib.clone(), Ground::Elevation(elev.clone()), None, 42).unwrap();
        feeder_on.corridor_life = true;
        let mut out_up = vec![];
        feeder_on.build(&mk_frame(uphill_yaw), &mut out_up);
        assert_eq!(out_up.len(), 1);
        assert_eq!(feeder_on.walker_slots[0].style, 1, "steep Hyde St climb must select UphillWalk");
        assert!(out_up[0].speed < 1.12, "uphill pace must slow (got {:.3} m/s)", out_up[0].speed);

        let mut feeder_dn = Feeder::new(lib.clone(), Ground::Elevation(elev.clone()), None, 42).unwrap();
        feeder_dn.corridor_life = true;
        let mut out_dn = vec![];
        feeder_dn.build(&mk_frame(downhill_yaw), &mut out_dn);
        assert_eq!(feeder_dn.walker_slots[0].style, 2, "steep Hyde St descent must select DownhillWalk");

        // With corridor_life OFF (`--no-corridor-life`): preserves original style (0) and unscaled speed (1.30 m/s).
        let mut feeder_off = Feeder::new(lib, Ground::Elevation(elev), None, 42).unwrap();
        feeder_off.corridor_life = false;
        let mut out_off = vec![];
        feeder_off.build(&mk_frame(uphill_yaw), &mut out_off);
        assert_eq!(feeder_off.walker_slots[0].style, 0, "off mode must keep Neutral walk");
        assert!((out_off[0].speed - 1.30).abs() < 1e-4, "off mode must preserve speed");
    }

    #[test]
    fn feeder_elevated_mezzanine_walker_lands_on_2f_without_affecting_1f_shopper() {
        let stacked = Arc::new(Decks::new(vec![
            // 1F concrete concourse at y = 0.02 m
            [[0.0, 0.02, 0.0], [20.0, 0.02, 0.0], [20.0, 0.02, 20.0]],
            [[0.0, 0.02, 0.0], [20.0, 0.02, 20.0], [0.0, 0.02, 20.0]],
            // 2F marble mosaic mezzanine at y = 5.20 m directly overhead
            [[0.0, 5.20, 0.0], [20.0, 5.20, 0.0], [20.0, 5.20, 20.0]],
            [[0.0, 5.20, 0.0], [20.0, 5.20, 20.0], [0.0, 5.20, 20.0]],
        ]));

        // Direct elevation checks: 1F stays on 0.02, 2F snaps flush onto 5.20.
        assert!((walker_y_parts(&Ground::Flat, None, Some(&stacked), None, 10.0, 10.0, None) - 0.02).abs() < 1e-4);
        assert!((walker_y_elevated(&Ground::Flat, None, Some(&stacked), 10.0, 10.0, 5.20) - 5.20).abs() < 1e-4);

        // Single upper deck with no 1F slab underneath must NOT double-count deck_offset_m.
        let upper_only = Decks::new(vec![
            [[0.0, 5.20, 0.0], [20.0, 5.20, 0.0], [20.0, 5.20, 20.0]],
            [[0.0, 5.20, 0.0], [20.0, 5.20, 20.0], [0.0, 5.20, 20.0]],
        ]);
        assert!((walker_y_elevated(&Ground::Flat, None, Some(&upper_only), 10.0, 10.0, 5.20) - 5.20).abs() < 1e-4);

        let mut lib = Library::default();
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.family_heights.push(1.75);
        lib.meta.clip_seconds = [1.0; crate::CLIPS];
        let mut feeder = Feeder::new(Arc::new(lib), Ground::Flat, None, 7).unwrap();
        feeder.decks = Some(stacked);
        feeder.separate = true;

        // Place a 1F shopper and a 2F mezzanine visitor at the EXACT same (x, z) = (10, 10)
        // plus a second 2F visitor 0.25 m away on 2F to verify 3D separation works per floor.
        let mut frame = eo_sim::world::Frame { time: 2.0, ..Default::default() };
        let mut reg = eo_sim::output::AgentBuffer { origin: [0.0, 0.0], ..Default::default() };
        reg.walkers.push(eo_sim::output::AgentInstance {
            id: 1,
            kind: KIND_WALKER_BASE,
            pos: [10.0, 0.0, 10.0],
            heading: 0.0,
            speed: 0.0,
            anim: 0.0,
            flags: 0,
        });
        reg.walkers.push(eo_sim::output::AgentInstance {
            id: 2,
            kind: KIND_WALKER_BASE,
            pos: [10.0, 5.20, 10.0],
            heading: 1.5,
            speed: 0.0,
            anim: 0.0,
            flags: eo_sim::output::level_flags(1),
        });
        reg.walkers.push(eo_sim::output::AgentInstance {
            id: 3,
            kind: KIND_WALKER_BASE,
            pos: [10.25, 5.20, 10.0],
            heading: -1.5,
            speed: 0.0,
            anim: 0.0,
            flags: eo_sim::output::level_flags(1),
        });
        frame.regions.push(reg);

        let mut out = vec![];
        feeder.build(&frame, &mut out);
        assert_eq!(out.len(), 3);
        // 1F shopper stays on 0.02 m and is NOT pushed laterally by the 2F visitor overhead!
        assert!((out[0].pos[1] - 0.02).abs() < 1e-3, "1F shopper must stay at 0.02 m, got {}", out[0].pos[1]);
        assert!((out[0].pos[0] - 10.0).abs() < 1e-3 && (out[0].pos[2] - 10.0).abs() < 1e-3, "2F visitor must not push 1F shopper below");
        // Both 2F visitors stay flush on 5.20 m, have FLAG_LEVEL_MASK stripped, and separate from each other on 2F.
        assert!((out[1].pos[1] - 5.20).abs() < 1e-3, "2F visitor 1 must land at 5.20 m, got {}", out[1].pos[1]);
        assert!((out[2].pos[1] - 5.20).abs() < 1e-3, "2F visitor 2 must land at 5.20 m, got {}", out[2].pos[1]);
        assert_eq!(out[1].flags & (FLAG_LEVEL_MASK as u32), 0, "FLAG_LEVEL_MASK must be stripped from GpuAgent::flags");
        let dist_2f = (out[1].pos[0] - out[2].pos[0]).hypot(out[1].pos[2] - out[2].pos[2]);
        assert!(
            dist_2f >= (2.0 * BODY_RADIUS_M) as f32 - 1e-3,
            "two co-located 2F visitors must still separate on 2F (got {dist_2f:.3} m)"
        );
    }

    #[test]
    fn player_body_loco_and_fallback_use_hold_vicon_gaits_when_npc_hero_gait_enabled() {
        let mut lib = Library::default();
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.player_model = 0;
        lib.meta.family_heights.push(1.75);
        lib.meta.clip_seconds = [1.0; crate::CLIPS];
        lib.meta.motion.walk = "100style".into();
        lib.meta.motion.walk_frames = crate::motion::WALK_FRAMES;
        lib.meta.motion.styles = vec![
            crate::motion::StyleMeta { name: "Neutral".into(), kind: crate::motion::GaitKind::Walk, seconds: 1.0, stride: 1.30, speed: 1.30, ..Default::default() },
            crate::motion::StyleMeta { name: "HoldWalkStroll".into(), kind: crate::motion::GaitKind::Walk, seconds: 1.15, stride: 1.18, speed: 1.03, ..Default::default() },
            crate::motion::StyleMeta { name: "HoldWalkEveryday".into(), kind: crate::motion::GaitKind::Walk, seconds: 1.02, stride: 1.34, speed: 1.31, ..Default::default() },
            crate::motion::StyleMeta { name: "HoldRunEasyJog".into(), kind: crate::motion::GaitKind::Jog, seconds: 0.72, stride: 1.85, speed: 2.57, ..Default::default() },
            crate::motion::StyleMeta { name: "HoldRunUrgent".into(), kind: crate::motion::GaitKind::Run, seconds: 0.58, stride: 2.45, speed: 4.22, ..Default::default() },
            crate::motion::StyleMeta { name: "HoldRunSprint".into(), kind: crate::motion::GaitKind::Sprint, seconds: 0.50, stride: 3.10, speed: 6.20, ..Default::default() },
        ];
        lib.meta.motion.person_group = vec![0];
        lib.meta.motion.group_walk = vec![vec![[1.30, 1.30], [1.18, 1.03], [1.34, 1.31], [1.85, 2.57], [2.45, 4.22], [3.10, 6.20]]];
        lib.meta.motion.npc_walk_styles = vec![1, 2];
        lib.meta.motion.jog_styles = vec![3];
        lib.meta.motion.run_styles = vec![4];
        lib.meta.motion.sprint_styles = vec![5];

        // Off: keeps style 0 on player_body.
        lib.meta.motion.npc_hero_gait = false;
        assert_eq!(lib.meta.motion.player_walk_style(), 0);
        let b_off = player_body(&lib, [0.0; 3], 0.0, 1.3, 0.25, 1.0).unwrap();
        assert!((b_off.anim - lib.meta.motion.walk_anim(0, 0.25)).abs() < 1e-6);

        // On: selects HoldWalkEveryday (style 2) on both player_body and player_body_loco,
        // even when realistic_gait is off!
        lib.meta.motion.npc_hero_gait = true;
        lib.meta.motion.realistic_gait = false;
        assert_eq!(lib.meta.motion.player_walk_style(), 2);
        assert_eq!(lib.meta.motion.player_jog_style(), Some(3));
        assert_eq!(lib.meta.motion.player_run_style(), Some(4));
        assert_eq!(lib.meta.motion.player_sprint_style(), Some(5));
        let b_on = player_body(&lib, [0.0; 3], 0.0, 1.3, 0.25, 1.0).unwrap();
        assert!((b_on.anim - lib.meta.motion.walk_anim(2, 0.25)).abs() < 1e-6);

        let mut loco = crate::locomotion::LocomotionState::default();
        let mut last = None;
        for i in 0..30 {
            last = player_body_loco(&lib, &mut loco, [0.0, 0.0, i as f64 * 0.02], 0.0, 1.35, false, false, i as f64 / 60.0, 1.0 / 60.0);
        }
        let b_loco = last.expect("player_body_loco runs with npc_hero_gait alone");
        let style_span = 1.0 / lib.meta.motion.styles.len() as f32;
        let lo = 2.0 * style_span;
        let hi = 3.0 * style_span;
        assert!(
            b_loco.anim >= lo && b_loco.anim <= hi,
            "expected HoldWalkEveryday band [{lo:.3}, {hi:.3}], got anim={:.4}",
            b_loco.anim
        );
    }

    #[test]
    fn corridor_and_street_walkers_respect_reserved_models_and_missing_packs() {
        let mut lib = Library::default();
        let names = ["actor", "resident-1", "resident-2", "same-head-as-actor", "resident-3", "resident-4"];
        lib.meta.resident_slots = Some(vec![1, 2, 4, 5]);
        lib.generator = Some(crate::wardrobe::Generator::new(7));
        for (i, &nm) in names.iter().enumerate() {
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
            lib.meta.model_names.push(nm.into());
            lib.meta.people_models.push(i as u32);
            lib.meta.family_heights.push(1.74);
        }
        lib.meta.clip_seconds = [1.0; crate::CLIPS];
        let lib = Arc::new(lib);

        let mut frame = eo_sim::world::Frame { time: 1.0, ..Default::default() };
        let mut reg = eo_sim::output::AgentBuffer { origin: [0.0, 0.0], ..Default::default() };
        for id in 1..=48u32 {
            reg.walkers.push(eo_sim::output::AgentInstance {
                id,
                kind: KIND_WALKER_BASE,
                pos: [(id % 8) as f32 * 2.5, 0.0, (id / 8) as f32 * 2.5],
                heading: 0.0,
                speed: 1.35,
                anim: 0.2,
                flags: 0,
            });
        }
        frame.regions.push(reg);

        let mut feeder_on = Feeder::new(lib.clone(), Ground::Flat, None, 7).unwrap();
        feeder_on.corridor_life = true;
        let mut out_on = vec![];
        feeder_on.build(&frame, &mut out_on);
        assert_eq!(out_on.len(), 48);
        assert!(out_on.iter().all(|a| matches!(a.model, 1 | 2 | 4 | 5)));
        let mut feeder_off = Feeder::new(lib.clone(), Ground::Flat, None, 7).unwrap();
        feeder_off.corridor_life = false;
        let mut out_off = vec![];
        feeder_off.build(&frame, &mut out_off);
        assert_eq!(out_off.len(), 48);
        assert_eq!(out_off.iter().map(|a|a.model).collect::<Vec<_>>(),
                   out_on.iter().map(|a|a.model).collect::<Vec<_>>());
        let mut solo = (*lib).clone();
        solo.meta.resident_slots = Some(vec![]);
        let mut no_crowd = Feeder::new(Arc::new(solo), Ground::Flat, None, 7).unwrap();
        let mut out = vec![];
        no_crowd.build(&frame, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn feeder_corridor_life_enriches_citywide_walkers_with_props_and_carry_gaits() {
        use crate::creatures::testing::{TINY, tiny_dir};
        let mut lib = Library::default();
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meta.model_names.push("female-adult-08".into());
        lib.meta.people_models.push(0);
        lib.meta.family_heights.push(1.72);
        lib.meta.clip_seconds = [1.0; crate::CLIPS];
        // Register cooked handheld prop models (CoffeeCup, Phone, Briefcase, GroceryBag)
        for p in 1..=4u32 {
            lib.models.push(crate::GpuModel { ..Default::default() });
            lib.meta.model_names.push(format!("prop-{p}"));
        }
        lib.meta.handheld_prop_models = vec![1, 2, 3, 4, 1, 2];
        // Register bulldog + leash models to test citywide ambient dog gating & --no-npc-dogs.
        let dir = tiny_dir("feed-citywide-dogs");
        lib.install_creature_from(&dir, &crate::creatures::Spec { name: crate::creatures::BULLDOG.name, ..TINY }).unwrap();
        lib.models.push(crate::GpuModel { ..Default::default() });
        lib.meta.leash_model = Some((lib.models.len() - 1) as u32);
        let dog_model = lib.creature(crate::creatures::BULLDOG.name).unwrap().model;

        lib.meta.motion.walk = "100style".into();
        lib.meta.motion.walk_frames = crate::motion::WALK_FRAMES;
        lib.meta.motion.corridor_life = true;
        lib.meta.motion.styles = vec![
            crate::motion::StyleMeta { name: "Neutral".into(), kind: crate::motion::GaitKind::Walk, seconds: 1.0, stride: 1.3, speed: 1.3, ..Default::default() },
            crate::motion::StyleMeta { name: "CarryCoffeeRight".into(), kind: crate::motion::GaitKind::CarryCoffee, seconds: 1.0, stride: 1.25, speed: 1.25, ..Default::default() },
            crate::motion::StyleMeta { name: "CarryBagRight".into(), kind: crate::motion::GaitKind::CarryBag, seconds: 1.0, stride: 1.22, speed: 1.22, ..Default::default() },
        ];
        lib.meta.motion.carry_coffee_style = Some(1);
        lib.meta.motion.carry_bag_style = Some(2);
        lib.meta.motion.person_group = vec![0];
        lib.meta.motion.group_walk = vec![vec![[1.3, 1.3], [1.25, 1.25], [1.22, 1.22]]];

        let mut frame = eo_sim::world::Frame { time: 1.0, ..Default::default() };
        let mut reg = eo_sim::output::AgentBuffer { origin: [0.0, 0.0], ..Default::default() };
        for id in 1..=80u32 {
            reg.walkers.push(eo_sim::output::AgentInstance {
                id,
                kind: KIND_WALKER_BASE,
                pos: [(id % 10) as f32 * 3.0, 0.0, (id / 10) as f32 * 3.0],
                heading: 0.0,
                speed: 1.30,
                anim: 0.3,
                flags: 0,
            });
        }
        frame.regions.push(reg);

        // 1. Default `medium` parity (`corridor_life=true, handheld_props=false, npc_hero_gait=false`):
        //    must emit ZERO extra props, ZERO dogs, and keep style 0 on all walkers!
        lib.meta.motion.npc_hero_gait = false;
        let lib_med = Arc::new(lib.clone());
        let mut feeder_med = Feeder::new(lib_med, Ground::Flat, None, 9).unwrap();
        feeder_med.corridor_life = true;
        let mut out_med = vec![];
        feeder_med.build(&frame, &mut out_med);
        assert_eq!(out_med.len(), 80, "default medium must emit zero extra props/dogs");
        assert!(feeder_med.walker_slots.iter().all(|w| w.style == 0), "default medium keeps style 0");

        // 2. Play-look (`corridor_life=true, npc_hero_gait=true`): enriches citywide walkers with
        //    handheld props, CarryCoffee/CarryBag gaits, and ambient leashed dogs.
        lib.meta.motion.npc_hero_gait = true;
        let lib_play = Arc::new(lib);
        let mut feeder_on = Feeder::new(lib_play.clone(), Ground::Flat, None, 9).unwrap();
        feeder_on.corridor_life = true;
        let mut out_on = vec![];
        feeder_on.build(&frame, &mut out_on);
        let coffee_gaits = feeder_on.walker_slots.iter().filter(|w| w.style == 1).count();
        let bag_gaits = feeder_on.walker_slots.iter().filter(|w| w.style == 2).count();
        let dogs_on = out_on.iter().filter(|a| a.model == dog_model).count();
        assert!(coffee_gaits >= 4, "citywide play-look walkers should pick CarryCoffeeRight, got {coffee_gaits}");
        assert!(bag_gaits >= 4, "citywide play-look walkers should pick CarryBagRight, got {bag_gaits}");
        assert!(dogs_on >= 1, "citywide play-look walkers should emit ambient dog walker, got {dogs_on}");

        // 3. Explicit `no_npc_dogs` (`--no-npc-dogs`): suppresses ambient dogs while keeping props/gaits intact.
        let mut feeder_nodog = Feeder::new(lib_play.clone(), Ground::Flat, None, 9).unwrap();
        feeder_nodog.corridor_life = true;
        feeder_nodog.life.no_npc_dogs = true;
        let mut out_nodog = vec![];
        feeder_nodog.build(&frame, &mut out_nodog);
        assert_eq!(out_nodog.iter().filter(|a| a.model == dog_model).count(), 0, "--no-npc-dogs must suppress citywide ambient dogs");

        // 4. Kill switch `--no-corridor-life` (`corridor_life=false`): zero extra props or dogs.
        let mut feeder_off = Feeder::new(lib_play, Ground::Flat, None, 9).unwrap();
        feeder_off.corridor_life = false;
        let mut out_off = vec![];
        feeder_off.build(&frame, &mut out_off);
        assert_eq!(out_off.len(), 80, "corridor_life OFF emits no extra props or dogs");
    }
}

#[cfg(test)]
mod wheel_turn_tests {
    use super::*;

    /// Every drawn wheel turns once per 2 pi r of road, r being the tyre measured on its mesh.
    #[test]
    fn a_wheel_turns_once_per_circumference_of_the_tyre_drawn() {
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let cook = crate::library::CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, ..Default::default() };
        let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &crate::library::PeopleSource::Off, cook).expect("agent library");
        let (mut bodies, mut wrong) = (0, vec![]);
        for (id, &n) in &lib.meta.vehicle_models {
            let m = &lib.models[n as usize];
            let Some(&mesh) = m.meshes.iter().find(|&&i| i != crate::NO_MESH) else { continue };
            let mesh = &lib.meshes[mesh as usize];
            let mut tyre = [0.0f32; 4];
            for &i in &lib.indices[mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize] {
                let v = &lib.vertices[(i as i64 + i64::from(mesh.base_vertex)) as usize];
                let part = ((v.tag >> 16) & 255) as usize;
                if (1..=4).contains(&part) {
                    let hub = m.wheel[part - 1];
                    tyre[part - 1] = tyre[part - 1].max((v.pos[1] - hub[1]).hypot(v.pos[2] - hub[2]));
                }
            }
            if tyre.iter().all(|r| *r < 0.1) { continue; }
            bodies += 1;
            let used = drawn_wheel_radius(&lib, id).unwrap();
            let turns_per_m = wheel_angle(1.0, used) / std::f64::consts::TAU;
            let off = tyre.map(|r| turns_per_m * std::f64::consts::TAU * f64::from(r) - 1.0);
            eprintln!("{id}: used {used:.3} m, tyres {tyre:.3?}, turns/m {turns_per_m:.3}");
            // one angle a car: the exotic coupe's larger rear tyres (0.346 m, fronts 0.328) turn
            // 6 percent fast, and no other tyre more than 1 percent off
            if off.iter().enumerate().any(|(i, o)| o.abs() > if *id == "exoticCoupe" && i >= 2 { 0.06 } else { 0.01 }) { wrong.push(format!("{id}: {off:.3?}")); }
        }
        assert!(bodies >= 8, "{bodies} bodies with wheels");
        assert!((wheel_angle(-3.0, 0.3) + 10.0).abs() < 1e-12, "backwards in reverse");
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
