//! (`--subway`) Underground Embarcadero Station life:
//!
//! 1. **Underground Commuters & Station Agents**: ~36–40 rigged Rocketbox adult
//!    characters (`eo_agents::library::Library`) active only when `--subway` is
//!    enabled and the camera/player is within `ACTIVE_RADIUS_M` (160 m) of
//!    Embarcadero Station (zero overhead elsewhere in San Francisco). Covers:
//!    - Seated Station Agent NPCs inside each hollow Station Agent Booth on the
//!      office swivel chair behind the open-knee service desk.
//!    - Market Street entrance commuters walking down the stairs and riding up
//!      the moving street escalators (`0.50 m/s` standing smoothly on steps).
//!    - Concourse commuters stopping at Clipper TVMs, tapping & walking through
//!      faregate lanes (swinging the twin polycarbonate doors open), leaning on
//!      marble concourse walls, and browsing 3D smartphones.
//!    - Interior escalator & stair commuters riding between Concourse (`-1`),
//!      Muni Metro (`-2`), and BART (`-3`).
//!    - Muni & BART island-platform seated bench commuters (calm waiting,
//!      seated smartphone browsing with real 3D phones, and smooth periodic
//!      `SitDown -> Seated -> StandUp` cycles), wall/shaft-leaning commuters,
//!      standing smartphone browsers, and trackside platform strollers.
//!    Works identically in live `--play` mode and deterministic `--shots` /
//!    `--capture` / `--bench` renders.
//!
//! 2. **Clipper Ticket Kiosk Mini-Game & Automatic Walk-Up Faregates**:
//!    - Every faregate lane registers a solid 72-inch+ (`2.16 m` tall) Rapier
//!      `MovableBox` collider in `CollisionWorld` so an unticketed player
//!      physically cannot walk, jump, or squeeze past a closed gate.
//!    - Pressing `E` at any Clipper TVM or Station Agent Booth opens the
//!      interactive Clipper Kiosk Mini-Game overlay (`eo-ui`), crediting the
//!      player's Clipper balance (`$5 / $10 / $20 / $40`) on completion.
//!    - Walking within `1.65 m` of any faregate with valid Clipper balance
//!      (`>= $2.40`) — or exiting from the paid side — AUTOMATICALLY taps
//!      Clipper, deducts `$2.40` on entry (zero double-charge), unlocks the
//!      Rapier collider, and smoothly swings both 72-inch polycarbonate doors
//!      wide open (`0° -> 85°`) via `Renderer::write_vertices`.
//!    - Walking up to an unpaid faregate without a valid Clipper balance keeps
//!      the collider strictly locked and prompts `("!", "Clipper Ticket Required — Use Ticket Machine [E]")`.
//!
//! 3. **Smooth Contextual Hold-W / Hold-S Bench Sitting**:
//!    - Near any Muni or BART double-sided bench edge (`<= 1.05 m`), holding
//!      `W` (pushing toward the bench) or `S` (backing/leaning toward it) for
//!      `0.35 s` smoothly glides the player to the seat edge (`Approaching`),
//!      plays a smooth `SitDown` transition (`0.70 s`) with monotonic camera
//!      eye drop (`0.0 -> 0.44 m`), settles into `Seated` (`SitBench`), and
//!      smoothly plays `StandUp` (`0.65 s`) stepping clear when `W` is pressed
//!      again (after a `0.25 s` debounce).

pub(crate) mod destinations;
use anyhow::{Context, Result};
use eo_agents::library::Library;
use eo_agents::motion::Family;
use eo_agents::{CLIP_IDLE, CLIP_PHONE, CLIP_TALK, CLIP_WALK, GpuAgent};
use eo_data::ElevationGrid;
use eo_landmarks::subway_deck::{Ramp, StationBuild};
use eo_landmarks::subway_well::Well;
use eo_player::world::{CollisionWorld, MovableBox};
use eo_render::authored::MaterialTable;
use eo_render::scene::{Scene, Vertex};
use glam::{DVec3, Quat, Vec3};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock, RwLock};

/// Horizontal activation radius around Embarcadero Station (m).
/// Outside this radius (or without `--subway`) subway life does zero work.
pub const ACTIVE_RADIUS_M: f64 = 160.0;

/// Faregate door open/close swing durations (fast STraffic servo swing, s) and max swing angle (~85 deg).
const GATE_OPEN_S: f64 = 0.24;
const GATE_CLOSE_S: f64 = 0.36;
const GATE_MAX_ANGLE_RAD: f32 = 1.48;
/// Standard SF transit fare deducted automatically on unpaid faregate entry ($2.40).
pub const SF_FARE_CENTS: u32 = 240;
/// Automatic walk-up faregate tap/open trigger distance (m).
pub const GATE_AUTO_OPEN_M: f64 = 1.65;
/// How long an authorized player tap keeps a faregate unlocked (s).
const GATE_PLAYER_OPEN_S: f64 = 4.0;
/// Minimum remaining open window while player stands inside the lane corridor (s).
const GATE_PLAYER_HOLD_S: f64 = 0.65;
/// Cooldown preventing double-charging on the same faregate passage or paid exit (s).
const GATE_CHARGE_COOLDOWN_S: f64 = 4.5;
/// How long an approaching NPC visually holds a faregate leaf open (s).
const GATE_NPC_OPEN_S: f64 = 1.25;
/// Distance at which an NPC triggers visual faregate door swing (m).
const GATE_NPC_TRIGGER_M: f64 = 1.40;
/// Interaction distances on the concourse (m).
const GATE_INTERACT_M: f64 = 2.10;
const TVM_INTERACT_M: f64 = 2.30;
const BOOTH_INTERACT_M: f64 = 2.60;
/// Duration of the ticket purchase / fare tap confirmation HUD banner (s).
const TICKET_TOAST_S: f64 = 3.0;
/// Vertical height of the closed faregate Rapier barrier (m, impossible to jump over).
const GATE_COLLIDER_HEIGHT_M: f64 = 2.16;
/// Safe retracted Y offset when a faregate collider is opened for a player (m).
const GATE_COLLIDER_OPEN_DROP_M: f64 = 50.0;

/// Contextual Hold-W / Hold-S bench sitting timing and geometry constants.
pub const BENCH_DETECT_M: f64 = 1.05;
pub const BENCH_HOLD_TRIGGER_S: f64 = 0.35;
pub const BENCH_APPROACH_S: f64 = 0.40;
pub const BENCH_SIT_DOWN_S: f64 = 0.70;
pub const BENCH_STAND_DEBOUNCE_S: f64 = 0.25;
pub const BENCH_STAND_UP_S: f64 = 0.65;
pub const BENCH_CAMERA_DROP_M: f64 = 0.44;
pub const BENCH_SEAT_EDGE_OFFSET_M: f64 = 0.48;
pub const BENCH_STAND_STEP_OUT_M: f64 = 0.26;
/// Exact platform bench seat slat height above walking floor (m).
pub const BENCH_SEAT_HEIGHT_M: f64 = 0.455;
/// Standard Embarcadero double-sided platform bench dimensions (m).
const BENCH_LEN_U_M: f64 = 2.46;
const BENCH_LEN_V_M: f64 = 1.12;

/// Cached unscaled Embarcadero center in city metres for fast O(1) `active_near`.
static EMBARCADERO_CENTER_RAW: OnceLock<[f64; 2]> = OnceLock::new();
/// Cached deterministic commuter roster for `--shots` / `--capture` / `--bench`.
static CAPTURE_ROSTER: OnceLock<RwLock<Option<Arc<SubwayRoster>>>> = OnceLock::new();

fn station_center_raw() -> [f64; 2] {
    *EMBARCADERO_CENTER_RAW.get_or_init(|| {
        eo_landmarks::subway::station(crate::station::STATION)
            .map(|st| {
                let pts = st.outline_points();
                if pts.is_empty() {
                    [1986.7, -1649.2]
                } else {
                    let s = pts.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
                    [s[0] / pts.len() as f64, s[1] / pts.len() as f64]
                }
            })
            .unwrap_or([1986.7, -1649.2])
    })
}

/// Fast O(1) check used by `AgentRuntime::pump` to skip all underground commuter
/// work outside Embarcadero Station or when `--subway` is off.
pub fn active_near(focus: [f64; 3]) -> bool {
    if !eo_landmarks::features::subway() {
        return false;
    }
    let raw = station_center_raw();
    let k = eo_data::groundscale::scale();
    (focus[0] - raw[0] * k).hypot(focus[1] - raw[1] * k) <= ACTIVE_RADIUS_M
}

/// Pre-initialize the deterministic capture-mode commuter roster using the
/// world's exact `ElevationGrid` (matching `Station::load` and `eo_net::game`).
pub fn init_capture_layout(elevation: &ElevationGrid) {
    if !eo_landmarks::features::subway() {
        return;
    }
    let lock = CAPTURE_ROSTER.get_or_init(|| RwLock::new(None));
    if lock.read().is_ok_and(|g| g.is_some()) {
        return;
    }
    let lift = eo_landmarks::subway_deck::street_footway_lift_m().unwrap_or(0.0);
    if let Ok(roster) = build_embarcadero_roster(&|x, z| elevation.sample(x, z).unwrap_or(0.0) + lift) {
        if let Ok(mut w) = lock.write() {
            *w = Some(Arc::new(roster));
        }
    }
}

#[derive(Clone, Copy)]
struct GateSample {
    pos: DVec3,
    tap: Option<f32>,
}

fn gate_sample(slot: &eo_agents::feed::WalkerSlot) -> Option<GateSample> {
    let action = slot.action?;
    action.moving.is_none().then_some(GateSample {
        pos: DVec3::from_array(slot.feet.map(f64::from)),
        tap: (action.pose==eo_sim::activities::Pose::Tap).then_some(action.phase),
    })
}

fn gate_traffic<'a>(roster: &'a SubwayRoster, time: f64, live: Option<&'a [GateSample]>)
    -> impl Iterator<Item=GateSample> + 'a {
    live.into_iter().flatten().copied().chain(
        roster.routes.iter().take(if live.is_none() {roster.routes.len()} else {0})
            .filter(|r| r.role == CommuterRole::ConcourseFaregate).map(move |route| {
                let s=route.sample(time);
                GateSample {pos:s.pos, tap:(s.pose==SubwayPose::FaregateTap).then_some(s.transition_progress.unwrap_or(0.))}
            }))
}

/// Upload dynamic hero faregate door-leaf angles & emerald Clipper tap-confirmation beacon pulses
/// matching the commuter roster at a still's `agent_sim_time_s` or a clip's
/// `rail_time_s` plus elapsed time. Passing `None` resets the gates.
pub fn sync_capture_faregates(
    queue: &eo_render::wgpu::Queue,
    renderer: &eo_render::Renderer,
    leaves: &[DoorLeaf],
    beacons: &[GateBeacon],
    sim_time_s: Option<f64>,
    walkers: Option<&[eo_agents::feed::WalkerSlot]>,
    kept: Option<&mut GateUploads>,
) {
    if leaves.is_empty() && beacons.is_empty() {
        return;
    }
    let roster_opt = sim_time_s.and_then(|_| {
        CAPTURE_ROSTER
            .get()
            .and_then(|lock| lock.read().ok())
            .and_then(|g| g.clone())
    });
    let mut gate_open: HashMap<&str, f32> = HashMap::new();
    let mut gate_beacon: HashMap<&str, f32> = HashMap::new();
    if let (Some(t), Some(roster)) = (sim_time_s, &roster_opt) {
        let conc_y = roster.concourse.level_y;
        let live = walkers.map(|slots| slots.iter().filter_map(gate_sample).collect::<Vec<_>>());
        for s in gate_traffic(roster, t, live.as_deref()) {
            if (s.pos.y - conc_y).abs() > 1.2 {
                continue;
            }
            for fl in &roster.concourse.fare_lines {
                for g in &fl.gates {
                    let d = (s.pos.x - g.center[0]).hypot(s.pos.z - g.center[1]);
                    if d <= GATE_NPC_TRIGGER_M {
                        if let Some(prog) = s.tap {
                            if prog >= 0.35 {
                                let open = ((prog - 0.35) / 0.35).clamp(0.0, 1.0);
                                gate_open
                                    .entry(g.id.as_str())
                                    .and_modify(|v| *v = v.max(open))
                                    .or_insert(open);
                                gate_beacon.insert(g.id.as_str(), 1.0);
                            }
                        } else {
                            gate_open.insert(g.id.as_str(), 1.0);
                            gate_beacon
                                .entry(g.id.as_str())
                                .and_modify(|v| *v = v.max(0.85))
                                .or_insert(0.85);
                        }
                    }
                }
            }
        }
    }
    let of = |values: &HashMap<&str, f32>, gate: &str| values.get(gate).copied().unwrap_or(0.0);
    upload_gates(leaves, beacons, |gate| of(&gate_open, gate), |gate| of(&gate_beacon, gate), kept,
        |at, verts| renderer.write_vertices(queue, at, verts));
}

/// What a run of captured frames last wrote of each gate leaf and beacon. It holds
/// only while nothing else writes those vertices: a new run starts an empty one.
#[derive(Default)]
pub struct GateUploads {
    /// The values' bits, by place in the leaves and the beacons.
    leaves: Vec<Option<u32>>,
    beacons: Vec<Option<u32>>,
}

/// Each leaf turned and each beacon sized to its value. With `kept`, only those whose
/// value differs from the last one written: the others' vertices are as they were.
fn upload_gates(
    leaves: &[DoorLeaf],
    beacons: &[GateBeacon],
    open_of: impl Fn(&str) -> f32,
    pulse_of: impl Fn(&str) -> f32,
    kept: Option<&mut GateUploads>,
    mut write: impl FnMut(u32, &[Vertex]),
) {
    let mut none = GateUploads::default();
    let kept = kept.unwrap_or(&mut none);
    kept.leaves.resize(leaves.len(), None);
    kept.beacons.resize(beacons.len(), None);
    for (leaf, last) in leaves.iter().zip(&mut kept.leaves) {
        let open = open_of(&leaf.gate_id);
        if last.replace(open.to_bits()) != Some(open.to_bits()) {
            for (at, verts) in write_door_leaf(leaf, open) {
                write(at, &verts);
            }
        }
    }
    for (beacon, last) in beacons.iter().zip(&mut kept.beacons) {
        let pulse = pulse_of(&beacon.gate_id);
        if last.replace(pulse.to_bits()) != Some(pulse.to_bits()) {
            for (at, verts) in write_gate_beacon(beacon, pulse) {
                write(at, &verts);
            }
        }
    }
}

#[cfg(test)]
mod gate_upload_tests {
    use super::*;

    fn vertex(x: f32, z: f32) -> Vertex {
        Vertex { pos: [x, 1.0, z], normal: eo_assets::glb::pack_normal(Vec3::X), color: 0xffff_ffff }
    }

    /// Two lanes: leaves with vertices apart and side by side, a beacon each.
    fn gates() -> (Vec<DoorLeaf>, Vec<GateBeacon>) {
        let leaf = |gate: &str, side: f32, at: [u32; 3]| DoorLeaf {
            gate_id: gate.into(),
            side,
            hinge: [side, 0.0, 0.0],
            swing_sign: side,
            verts: at.iter().enumerate().map(|(i, &v)| (v, vertex(side * 0.2 * i as f32, i as f32))).collect(),
        };
        let beacon = |gate: &str, first: u32| GateBeacon {
            gate_id: gate.into(),
            pivot: [0.0, 1.0, 0.0],
            verts: vec![(first, vertex(0.1, 0.0)), (first + 1, vertex(-0.1, 0.1))],
        };
        (
            vec![leaf("a", -1.0, [0, 1, 2]), leaf("a", 1.0, [3, 5, 7]), leaf("b", -1.0, [8, 9, 10])],
            vec![beacon("a", 12), beacon("b", 14)],
        )
    }

    fn frame(buffer: &mut [Vertex], kept: Option<&mut GateUploads>, open: [f32; 2], pulse: [f32; 2]) -> usize {
        let (leaves, beacons) = gates();
        let pick = |v: [f32; 2]| move |gate: &str| if gate == "a" { v[0] } else { v[1] };
        let mut writes = 0;
        upload_gates(&leaves, &beacons, pick(open), pick(pulse), kept, |at, verts| {
            buffer[at as usize..at as usize + verts.len()].copy_from_slice(verts);
            writes += 1;
        });
        writes
    }

    #[test]
    fn gate_uploads_of_changes_alone_leave_the_same_vertices() {
        // gate a opens and shuts, then b; beacons pulse; frames where nothing moves
        let shut = [0.0, 0.0];
        let frames = [
            (shut, shut), (shut, shut), ([0.3, 0.0], [1.0, 0.0]), ([0.7, 0.0], [1.0, 0.0]), ([1.0, 0.0], [0.9, 0.0]),
            ([1.0, 0.0], [0.9, 0.0]), ([1.0, 0.5], [0.0, 0.85]), ([0.4, 1.0], [0.0, 0.85]), ([0.0, 1.0], shut), (shut, shut), (shut, shut),
        ];
        let start = vec![vertex(9.0, 9.0); 16];
        for run in 0..2 {
            // (the second run starts over other vertices, as after play moved the gates between jobs)
            let (mut all, mut changes) = (start.clone(), start.clone());
            if run == 1 {
                frame(&mut all, None, [1.0, 1.0], [1.0, 1.0]);
                changes.clone_from(&all);
            }
            let mut kept = GateUploads::default();
            let mut still = 0;
            for (i, &(open, pulse)) in frames.iter().enumerate() {
                let every = frame(&mut all, None, open, pulse);
                let few = frame(&mut changes, Some(&mut kept), open, pulse);
                assert_eq!(bytemuck::cast_slice::<Vertex, u8>(&all), bytemuck::cast_slice::<Vertex, u8>(&changes), "run {run} frame {i}");
                assert!(few <= every);
                if i > 0 && frames[i - 1] == (open, pulse) {
                    still += 1;
                    assert_eq!(few, 0, "nothing changed in frame {i}");
                }
            }
            assert!(still >= 3);
        }
    }
}

/// Emit deterministic Embarcadero commuters for `--shots` / `--capture` / `--bench`
/// (and any non-`--play` mode where `AgentRuntime::pump` drives agents directly).
pub fn append_capture_commuters(
    lib: &Library,
    ground: &eo_agents::feed::Ground,
    focus: [f64; 3],
    sim_time: f64,
    out: &mut Vec<GpuAgent>,
) {
    if !active_near(focus) || lib.meta.people_models.is_empty() {
        return;
    }
    let lock = CAPTURE_ROSTER.get_or_init(|| RwLock::new(None));
    let cached = lock.read().ok().and_then(|g| g.clone());
    let roster = match cached {
        Some(r) => r,
        None => {
            let Ok(r) = build_embarcadero_roster(&|x, z| ground.y(x, z)) else {
                return;
            };
            let arc = Arc::new(r);
            if let Ok(mut w) = lock.write() {
                *w = Some(arc.clone());
            }
            arc
        }
    };
    roster.emit_agents_seen(lib, sim_time, Some([focus[0] as f32, focus[1] as f32]), out);
}

// ---------------------------------------------------------------------------
// Concourse infrastructure schema (mirrors `eo_landmarks::subway_deck::ConcourseInfra`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct ConcourseLayout {
    pub level_y: f64,
    pub ceiling_y: f64,
    pub muni_y: f64,
    pub bart_y: f64,
    pub fare_lines: Vec<FareLineLayout>,
    #[serde(default)]
    pub benches: Vec<PlatformBenchLayout>,
}

/// Authoritative Muni (`-2`) / BART (`-3`) double-sided platform bench descriptor
/// (mirrors `eo_landmarks::subway_deck::PlatformBench`).
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct PlatformBenchLayout {
    pub id: String,
    pub level: i32,
    pub center: [f64; 2],
    pub floor_y: f64,
    pub seat_y: f64,
    pub u_axis: [f64; 2],
    pub v_axis: [f64; 2],
    pub len_u: f64,
    pub len_v: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct LiftCoreMeta {
    ring: Vec<[f64; 2]>,
    y0: f64,
    y1: f64,
    #[serde(default)]
    door_face: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct FareLineLayout {
    pub id: String,
    pub u: f64,
    pub paid_dir: [f64; 2],
    pub booth: BoothLayout,
    pub gates: Vec<GateLayout>,
    #[serde(default)]
    pub barriers: Vec<BarrierLayout>,
    pub tvms: Vec<TvmLayout>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BoothLayout {
    pub center: [f64; 2],
    pub u_axis: [f64; 2],
    pub v_axis: [f64; 2],
    pub len_u: f64,
    pub len_v: f64,
    pub front_dir: [f64; 2],
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct GateLayout {
    pub id: String,
    pub center: [f64; 2],
    pub paid_dir: [f64; 2],
    pub across_dir: [f64; 2],
    pub lane_w: f64,
    #[serde(default)]
    pub ada: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct BarrierLayout {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub height: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct TvmLayout {
    pub id: String,
    pub center: [f64; 2],
    pub front_dir: [f64; 2],
    pub width: f64,
    pub depth: f64,
}

/// Station-frame metadata parsed once from `StationBuild::layout()`.
#[derive(Clone, Debug)]
#[allow(dead_code)]
struct LevelGeo {
    origin: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
    y: f64,
    track_edges: Vec<[f64; 4]>,
    well_edges: Vec<[f64; 4]>,
    room_edges: Vec<[f64; 4]>,
    wall_edges: Vec<[f64; 4]>,
    floor_u: (f64, f64),
    floor_v: (f64, f64),
}

impl LevelGeo {
    fn to_uv(&self, p: [f64; 2]) -> [f64; 2] {
        let dx = p[0] - self.origin[0];
        let dz = p[1] - self.origin[1];
        [dx * self.u[0] + dz * self.u[1], dx * self.v[0] + dz * self.v[1]]
    }

    fn to_xz(&self, uv: [f64; 2]) -> [f64; 2] {
        [
            self.origin[0] + uv[0] * self.u[0] + uv[1] * self.v[0],
            self.origin[1] + uv[0] * self.u[1] + uv[1] * self.v[1],
        ]
    }
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
struct InteriorConveyorMeta {
    osm: u64,
    #[serde(default)]
    p: [f64; 2],
    #[serde(default)]
    u: [f64; 2],
    #[serde(default)]
    x: f64,
    #[serde(default)]
    s0: f64,
    #[serde(default)]
    s1: f64,
    #[serde(default)]
    s_top: f64,
    #[serde(default)]
    s_foot: f64,
    #[serde(default)]
    top_y: f64,
    #[serde(default)]
    floor_y: f64,
    #[serde(default)]
    tan: f64,
    speed: f64,
}

fn parse_levels_from_layout(layout: &serde_json::Value) -> BTreeMap<i32, LevelGeo> {
    let mut map = BTreeMap::new();
    let Some(levels) = layout.get("levels").and_then(|v| v.as_array()) else {
        return map;
    };
    let read_pair = |v: &serde_json::Value| -> Option<[f64; 2]> {
        let a = v.as_array()?;
        Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
    };
    let read_edges = |v: Option<&serde_json::Value>| -> Vec<[f64; 4]> {
        v.and_then(|x| x.as_array())
            .into_iter()
            .flatten()
            .filter_map(|e| {
                let a = e.as_array()?;
                Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?, a.get(3)?.as_f64()?])
            })
            .collect()
    };
    for lv in levels {
        let Some(lvl) = lv.get("level").and_then(|x| x.as_i64()).map(|x| x as i32) else { continue };
        let Some(y) = lv.get("y").and_then(|x| x.as_f64()) else { continue };
        let Some(fr) = lv.get("frame") else { continue };
        let (Some(origin), Some(u), Some(v)) = (
            fr.get("origin").and_then(read_pair),
            fr.get("u").and_then(read_pair),
            fr.get("v").and_then(read_pair),
        ) else {
            continue;
        };
        let mut geo = LevelGeo {
            origin,
            u,
            v,
            y,
            track_edges: read_edges(lv.get("track_edges")),
            well_edges: read_edges(lv.get("well_edges")),
            room_edges: read_edges(lv.get("room_edges")),
            wall_edges: read_edges(lv.get("wall_edges")),
            floor_u: (f64::MAX, f64::MIN),
            floor_v: (f64::MAX, f64::MIN),
        };
        if let Some(quads) = lv.get("floor").and_then(|x| x.as_array()) {
            for q in quads {
                if let Some(arr) = q.as_array() {
                    for chunk in arr.chunks_exact(2) {
                        if let (Some(x), Some(z)) = (chunk[0].as_f64(), chunk[1].as_f64()) {
                            let uv = geo.to_uv([x, z]);
                            geo.floor_u.0 = geo.floor_u.0.min(uv[0]);
                            geo.floor_u.1 = geo.floor_u.1.max(uv[0]);
                            geo.floor_v.0 = geo.floor_v.0.min(uv[1]);
                            geo.floor_v.1 = geo.floor_v.1.max(uv[1]);
                        }
                    }
                }
            }
        }
        map.insert(lvl, geo);
    }
    map
}

fn parse_interior_conveyors(layout: &serde_json::Value) -> HashMap<u64, InteriorConveyorMeta> {
    let mut out = HashMap::new();
    if let Some(arr) = layout.get("interior_conveyors").and_then(|v| v.as_array()) {
        for item in arr {
            if let Ok(m) = serde_json::from_value::<InteriorConveyorMeta>(item.clone()) {
                out.insert(m.osm, m);
            }
        }
    }
    out
}

fn parse_lift_cores(layout: &serde_json::Value) -> Vec<LiftCoreMeta> {
    let mut out = Vec::new();
    if let Some(arr) = layout.get("lift_cores").and_then(|v| v.as_array()) {
        for item in arr {
            if let Ok(c) = serde_json::from_value::<LiftCoreMeta>(item.clone()) {
                if c.ring.len() >= 3 {
                    out.push(c);
                }
            }
        }
    }
    if let Some(arr) = layout.get("street_lifts").and_then(|v| v.as_array()) {
        for item in arr {
            let ring: Vec<[f64; 2]> = item
                .get("ring")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let y0 = item.get("concourse_y").and_then(|v| v.as_f64()).unwrap_or(-3.3);
            let y1 = item.get("top_y").and_then(|v| v.as_f64()).unwrap_or(5.8);
            let door_face = item.get("door_face").and_then(|v| v.as_u64()).map(|v| v as usize);
            if ring.len() >= 3 {
                out.push(LiftCoreMeta { ring, y0, y1, door_face });
            }
        }
    }
    out
}

impl ConcourseLayout {
    /// Read authoritative `concourse_infra` from `StationBuild::layout()` (emitted by
    /// `eo_landmarks::subway_deck`), falling back cleanly to a geometrically validated
    /// concourse & platform-bench layout when running against an older deck build.
    fn from_station_build(
        built: &StationBuild,
        layout: &serde_json::Value,
        levels: &BTreeMap<i32, LevelGeo>,
        bench_spacing: f64,
    ) -> Self {
        if let Some(val) = layout.get("concourse_infra") {
            if let Ok(mut parsed) = serde_json::from_value::<ConcourseLayout>(val.clone()) {
                if !parsed.fare_lines.is_empty() {
                    if parsed.benches.is_empty() {
                        parsed.benches = fallback_platform_benches(built, levels, bench_spacing);
                    }
                    return parsed;
                }
            }
        }
        Self::fallback_from_build(built, levels, bench_spacing)
    }

    fn fallback_from_build(
        built: &StationBuild,
        levels: &BTreeMap<i32, LevelGeo>,
        bench_spacing: f64,
    ) -> Self {
        let level_y = built.level_y.get(&-1).copied().unwrap_or(built.datum_y - 5.8);
        let ceiling_y = built.ceiling_y.get(&-1).copied().unwrap_or(level_y + 4.55);
        let muni_y = built.level_y.get(&-2).copied().unwrap_or(level_y - 5.28);
        let bart_y = built.level_y.get(&-3).copied().unwrap_or(muni_y - 5.26);
        let benches = fallback_platform_benches(built, levels, bench_spacing);
        let Some(conc) = levels.get(&-1) else {
            return Self { level_y, ceiling_y, muni_y, bart_y, fare_lines: Vec::new(), benches };
        };

        // Compute bounds of interior connectors on level -1 so both fare lines sit strictly
        // outside all interior ramps/escalators and inside the end street entrances.
        let mut int_u_min = f64::MAX;
        let mut int_u_max = f64::MIN;
        for r in built.ramps.iter().filter(|r| r.upper == -1) {
            for p in &r.line {
                let uv = conc.to_uv([p[0], p[2]]);
                int_u_min = int_u_min.min(uv[0]);
                int_u_max = int_u_max.max(uv[0]);
            }
        }
        if !int_u_min.is_finite() {
            int_u_min = -75.0;
            int_u_max = 92.0;
        }
        let east_u = (int_u_min - 7.5).max(conc.floor_u.0 + 18.0);
        let west_u = (int_u_max + 7.5).min(conc.floor_u.1 - 18.0);

        let build_line = |id: &str, u_line: f64, paid_sign: f64| -> FareLineLayout {
            let paid_dir = [conc.u[0] * paid_sign, conc.u[1] * paid_sign];
            let across_dir = conc.v;
            let unpaid_dir = [-paid_dir[0], -paid_dir[1]];
            let mut gates = Vec::new();
            let lane_offsets = [-4.2, -3.1, -2.0, -0.9, 0.2, 1.45];
            for (gi, &v_off) in lane_offsets.iter().enumerate() {
                let ada = gi == lane_offsets.len() - 1;
                let lane_w = if ada { 1.07 } else { 0.62 };
                let center = conc.to_xz([u_line, v_off]);
                if built.component(-1, center[0], center[1]).is_some() {
                    gates.push(GateLayout {
                        id: format!("{id}-{gi}"),
                        center,
                        paid_dir,
                        across_dir,
                        lane_w,
                        ada,
                    });
                }
            }
            let booth_center = conc.to_xz([u_line, 4.6]);
            let booth = BoothLayout {
                center: booth_center,
                u_axis: conc.u,
                v_axis: conc.v,
                len_u: 2.6,
                len_v: 3.8,
                front_dir: unpaid_dir,
            };
            let mut tvms = Vec::new();
            for (ti, &v_off) in [-5.8, -4.1, -2.4].iter().enumerate() {
                let center = conc.to_xz([u_line - paid_sign * 4.8, v_off]);
                if built.component(-1, center[0], center[1]).is_some() {
                    tvms.push(TvmLayout {
                        id: format!("{id}-tvm-{ti}"),
                        center,
                        front_dir: unpaid_dir,
                        width: 1.05,
                        depth: 0.72,
                    });
                }
            }
            FareLineLayout {
                id: id.to_string(),
                u: u_line,
                paid_dir,
                booth,
                gates,
                barriers: Vec::new(),
                tvms,
            }
        };

        Self {
            level_y,
            ceiling_y,
            muni_y,
            bart_y,
            fare_lines: vec![
                build_line("east", east_u, 1.0),
                build_line("west", west_u, -1.0),
            ],
            benches,
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic Faregate Door Vertex Handles (compatible with `station::FaregateDoorLeaf`)
// ---------------------------------------------------------------------------

/// One swinging clear polycarbonate faregate leaf's scene vertex handles.
/// Matches `station::FaregateDoorLeaf` layout so integration is drop-in.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct DoorLeaf {
    pub gate_id: String,
    /// `-1.0` = left leaf (`-across_dir`), `+1.0` = right leaf (`+across_dir`).
    pub side: f32,
    /// Hinge pivot in world XZ plus floor Y.
    pub hinge: [f32; 3],
    /// Rotation sign (`+1.0` or `-1.0`) so positive `open_frac` swings toward `paid_dir`.
    pub swing_sign: f32,
    /// `(scene_vertex_idx, rest_vertex)` for every vertex belonging to this leaf.
    pub verts: Vec<(u32, Vertex)>,
}

/// One faregate's animated emerald-green optical Clipper tap-confirmation beacon
/// (`faregate_beacon_hero.glb`) mounted atop the lane's right-hand reader pedestal.
#[derive(Clone, Debug)]
pub struct GateBeacon {
    pub gate_id: String,
    /// World-space base pivot of the beacon collar (vertices collapse here when idle).
    pub pivot: [f32; 3],
    /// `(scene_vertex_idx, rest_vertex)` for every vertex belonging to this beacon.
    pub verts: Vec<(u32, Vertex)>,
}

/// Compute `swing_sign` (`+1.0` or `-1.0`) so rotating a closed leaf extending from
/// `hinge = center + side * across * (lane_w/2)` toward `center` by `+angle * swing_sign`
/// swings the leaf forward into `paid_dir`.
pub fn faregate_swing_sign(paid_dir: [f64; 2], across_dir: [f64; 2], side: f32) -> f32 {
    // Tip vector from hinge toward lane center points along `-side * across_dir`.
    // Under `Quat::from_rotation_y(+theta)`, `(rx, 0, rz)` moves toward `(+rz, 0, -rx)`.
    let rx = -f64::from(side) * across_dir[0];
    let rz = -f64::from(side) * across_dir[1];
    let dot_paid = rz * paid_dir[0] - rx * paid_dir[1];
    if dot_paid >= 0.0 { 1.0 } else { -1.0 }
}

/// Collect faregate polycarbonate door leaves directly from the appended station scene
/// objects (`"subway-station/faregate_glass_door"`, falling back to `"subway-station/gate_glass"`).
pub fn collect_door_leaves_from_scene(
    scene: &Scene,
    materials: &MaterialTable,
    station_objects: Option<(usize, usize)>,
    gates: &[GateLayout],
    level_y: f64,
) -> Vec<DoorLeaf> {
    let Some((obj0, obj1)) = station_objects else {
        return Vec::new();
    };
    if gates.is_empty() || obj0 >= obj1 || obj1 > scene.objects.len() {
        return Vec::new();
    }
    let door_mat = materials
        .names
        .iter()
        .position(|n| n == "subway-station/faregate_glass_door")
        .or_else(|| materials.names.iter().position(|n| n == "subway-station/gate_glass"));
    let Some(door_mat_idx) = door_mat else {
        return Vec::new();
    };

    // Gather unique scene vertex indices belonging to the faregate door material.
    let mut unique_verts: BTreeMap<u32, Vertex> = BTreeMap::new();
    for obj in &scene.objects[obj0..obj1] {
        if obj.material as usize != door_mat_idx {
            continue;
        }
        let first = obj.first_index as usize;
        let end = (first + obj.index_count as usize).min(scene.indices.len());
        for &idx in &scene.indices[first..end] {
            let vi = (idx as i64 + obj.base_vertex as i64) as usize;
            if let Some(&v) = scene.vertices.get(vi) {
                unique_verts.entry(vi as u32).or_insert(v);
            }
        }
    }
    if unique_verts.is_empty() {
        return Vec::new();
    }

    // Assign each vertex to its nearest gate lane & split left (`side = -1`) vs right (`side = +1`).
    let mut buckets: BTreeMap<(usize, i8), Vec<(u32, Vertex)>> = BTreeMap::new();
    for (vi, v) in unique_verts {
        let mut best: Option<(usize, i8, f64)> = None;
        for (gi, g) in gates.iter().enumerate() {
            let dx = f64::from(v.pos[0]) - g.center[0];
            let dz = f64::from(v.pos[2]) - g.center[1];
            let along = dx * g.paid_dir[0] + dz * g.paid_dir[1];
            let across = dx * g.across_dir[0] + dz * g.across_dir[1];
            if along.abs() <= 0.80 && across.abs() <= g.lane_w * 0.65 {
                let d2 = along * along + across * across;
                let side = if across < 0.0 { -1 } else { 1 };
                if best.is_none_or(|b| d2 < b.2) {
                    best = Some((gi, side, d2));
                }
            }
        }
        if let Some((gi, side, _)) = best {
            buckets.entry((gi, side)).or_default().push((vi, v));
        }
    }

    let mut leaves = Vec::with_capacity(buckets.len());
    for ((gi, side_i), verts) in buckets {
        let g = &gates[gi];
        let side = f32::from(side_i);
        let hinge = [
            (g.center[0] + g.across_dir[0] * f64::from(side) * g.lane_w * 0.5) as f32,
            level_y as f32,
            (g.center[1] + g.across_dir[1] * f64::from(side) * g.lane_w * 0.5) as f32,
        ];
        let swing_sign = faregate_swing_sign(g.paid_dir, g.across_dir, side);
        leaves.push(DoorLeaf {
            gate_id: g.id.clone(),
            side,
            hinge,
            swing_sign,
            verts,
        });
    }
    leaves
}

/// Rotate one faregate door leaf around its Y hinge by `smoothstep(open_frac) * 1.48 * swing_sign`,
/// returning coalesced `(first_vertex, vertices)` spans for `Renderer::write_vertices`.
pub fn write_door_leaf(leaf: &DoorLeaf, open_frac: f32) -> Vec<(u32, Vec<Vertex>)> {
    write_door_leaf_with_nudge(leaf, open_frac, 0.0)
}

/// Rotate one faregate door leaf with an optional subtle locked-latch recoil angle (`nudge_rad`,
/// signed around the closed position when an unticketed rider nudges a locked lane).
pub fn write_door_leaf_with_nudge(leaf: &DoorLeaf, open_frac: f32, nudge_rad: f32) -> Vec<(u32, Vec<Vertex>)> {
    if leaf.verts.is_empty() {
        return Vec::new();
    }
    let t = open_frac.clamp(0.0, 1.0);
    // Crisp ease-out servo swing (`t^2 * (3 - 2t)` blended with slight fast-open snap)
    let eased = t * t * (3.0 - 2.0 * t);
    let angle = (eased * GATE_MAX_ANGLE_RAD + nudge_rad) * leaf.swing_sign;
    let rot = Quat::from_rotation_y(angle);
    let pivot = Vec3::from_array(leaf.hinge);

    let transform = |rest: Vertex| -> Vertex {
        if angle.abs() <= 1e-6 {
            return rest;
        }
        let pos = (pivot + rot * (Vec3::from_array(rest.pos) - pivot)).to_array();
        let n = rot * eo_assets::glb::unpack_normal(rest.normal);
        let normal = (rest.normal & 0xff00_0000) | (eo_assets::glb::pack_normal(n) & 0x00ff_ffff);
        Vertex { pos, normal, ..rest }
    };

    // Coalesce contiguous scene vertex indices into minimal GPU write spans.
    let mut sorted = leaf.verts.clone();
    sorted.sort_unstable_by_key(|(idx, _)| *idx);
    let mut out: Vec<(u32, Vec<Vertex>)> = Vec::new();
    for (idx, rest) in sorted {
        let v = transform(rest);
        match out.last_mut() {
            Some((start, buf)) if *start + buf.len() as u32 == idx => buf.push(v),
            _ => out.push((idx, vec![v])),
        }
    }
    out
}

/// Animate one faregate's emerald-green optical Clipper tap-confirmation beacon (`pulse_frac in 0..=1`):
/// collapses invisibly to `beacon.pivot` when idle (`<= 1e-4`), and pops out cleanly with an optical
/// glow pulse when a commuter or player taps Clipper!
pub fn write_gate_beacon(beacon: &GateBeacon, pulse_frac: f32) -> Vec<(u32, Vec<Vertex>)> {
    if beacon.verts.is_empty() {
        return Vec::new();
    }
    let p = pulse_frac.clamp(0.0, 1.0);
    let pivot = Vec3::from_array(beacon.pivot);
    let scale = if p <= 1e-4 { 0.0 } else { 0.78 + 0.28 * p.sqrt() };
    let lift_y = if p <= 1e-4 { 0.0 } else { 0.008 * p };

    let mut sorted = beacon.verts.clone();
    sorted.sort_unstable_by_key(|(idx, _)| *idx);
    let mut out: Vec<(u32, Vec<Vertex>)> = Vec::new();
    for (idx, rest) in sorted {
        let v = if scale <= 0.0 {
            Vertex { pos: beacon.pivot, ..rest }
        } else {
            let rel = Vec3::from_array(rest.pos) - pivot;
            let pos = (pivot + rel * scale + Vec3::new(0.0, lift_y, 0.0)).to_array();
            Vertex { pos, ..rest }
        };
        match out.last_mut() {
            Some((start, buf)) if *start + buf.len() as u32 == idx => buf.push(v),
            _ => out.push((idx, vec![v])),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Underground Commuter & Station Agent Roster
// ---------------------------------------------------------------------------

/// Role tag for diagnostics & unit tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CommuterRole {
    StationAgent,
    StreetStair,
    StreetEscalator,
    ConcourseFaregate,
    InteriorStair,
    InteriorEscalator,
    PlatformStroll,
    PlatformWait,
    PlatformBench,
    WallLean,
    PhoneBrowse,
}

/// Semantic pose for Embarcadero underground NPCs and station agents.
/// Resolves directly onto `anim-poses-r4`'s skeletal families (`SitBench`,
/// `SitBenchPhone`, `SitDown`, `StandUp`, `LeanWall`, `PhoneBrowse`) with
/// clean fallback on older motion tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum SubwayPose {
    Idle,
    Wait,
    Talk,
    Call,
    /// Standing commuter gazing at a 3D smartphone in hand (`PhoneBrowse` + 3D phone prop).
    PhoneBrowse,
    /// Seated upright on a `0.455 m` platform bench or hollow-booth swivel chair (`SitBench`).
    SitBench,
    /// Seated on a `0.455 m` platform bench gazing at a 3D smartphone (`SitBenchPhone` + 3D phone prop).
    SitBenchPhone,
    /// Non-looping smooth stand -> sit transition (`0.0..=1.0`, `SitDown`).
    SitDown,
    /// Non-looping smooth sit -> stand transition (`0.0..=1.0`, `StandUp`).
    StandUp,
    /// Casual commuter leaning back against a station marble wall or shaft face (`LeanWall`).
    LeanWall,
    /// Non-looping reach-out & Clipper card/phone tap onto the angled faregate NFC pad (`0.0..=1.0`).
    FaregateTap,
    /// Standing commuter poking the Clipper TVM touchscreen & lower keypad/NFC pad (`TvmUse`).
    TvmUse,
}

impl SubwayPose {
    /// Map directly onto `eo_agents::motion::Family` (including Round 4 transit poses
    /// `SitBench`, `SitBenchPhone`, `SitDown`, `StandUp`, `LeanWall`, `PhoneBrowse`,
    /// `FaregateTap`, and `TvmUse`).
    #[inline]
    pub const fn to_family(self) -> Family {
        match self {
            SubwayPose::Idle => Family::Idle,
            SubwayPose::Wait => Family::Wait,
            SubwayPose::Talk => Family::Talk,
            SubwayPose::Call => Family::Call,
            SubwayPose::PhoneBrowse => Family::PhoneBrowse,
            SubwayPose::SitBench => Family::SitBench,
            SubwayPose::SitBenchPhone => Family::SitBenchPhone,
            SubwayPose::SitDown => Family::SitDown,
            SubwayPose::StandUp => Family::StandUp,
            SubwayPose::LeanWall => Family::LeanWall,
            SubwayPose::FaregateTap => Family::FaregateTap,
            SubwayPose::TvmUse => Family::TvmUse,
        }
    }

    #[inline]
    pub const fn holds_phone(self) -> bool {
        self.to_family().holds_phone()
    }

    #[inline]
    #[allow(dead_code)]
    pub const fn is_seated(self) -> bool {
        matches!(self, SubwayPose::SitBench | SubwayPose::SitBenchPhone)
    }
}

#[derive(Clone, Debug)]
enum Segment {
    Walk { a: DVec3, b: DVec3, speed: f64 },
    RideEscalator { a: DVec3, b: DVec3, speed: f64, yaw: f32, pose: SubwayPose },
    Dwell {
        pos: DVec3,
        yaw: f32,
        duration_s: f64,
        pose: SubwayPose,
    },
    /// Smooth non-looping skeletal transition (`SitDown` or `StandUp`, `progress` 0.0 -> 1.0).
    Transition {
        pos: DVec3,
        /// from `pos`, the seat, to where the feet stand in front of it (zero: no seat)
        front: DVec3,
        yaw: f32,
        duration_s: f64,
        pose: SubwayPose,
    },
}

impl Segment {
    fn duration(&self) -> f64 {
        match self {
            Segment::Walk { a, b, speed } => ((*b - *a).length() / speed.max(0.25)).max(0.05),
            Segment::RideEscalator { a, b, speed, .. } => ((*b - *a).length() / speed.max(0.15)).max(0.1),
            Segment::Dwell { duration_s, .. } | Segment::Transition { duration_s, .. } => duration_s.max(0.2),
        }
    }

    fn start_yaw(&self) -> f32 {
        match self {
            Segment::Walk { a, b, .. } => yaw_toward(b.x - a.x, b.z - a.z),
            Segment::RideEscalator { yaw, .. }
            | Segment::Dwell { yaw, .. }
            | Segment::Transition { yaw, .. } => *yaw,
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct CommuterSample {
    pub pos: DVec3,
    pub yaw: f32,
    pub speed_mps: f32,
    pub pose: SubwayPose,
    pub transition_progress: Option<f32>,
    pub holds_phone: bool,
    pub walk_dist_m: f64,
    pub role: CommuterRole,
    pub level: i32,
    pub avatar_slot: usize,
    pub anchor_wall: Option<([f64; 2], [f64; 2])>,
    pub bench_id: Option<String>,
}

#[derive(Clone, Debug)]
struct CommuterRoute {
    tag: String,
    role: CommuterRole,
    level: i32,
    avatar_slot: usize,
    is_agent: bool,
    phase_offset_s: f64,
    yielding: bool,
    segments: Vec<Segment>,
    total_s: f64,
    anchor_wall: Option<([f64; 2], [f64; 2])>,
    bench_id: Option<String>,
}

impl CommuterRoute {
    fn new(
        tag: impl Into<String>,
        role: CommuterRole,
        level: i32,
        avatar_slot: usize,
        is_agent: bool,
        phase_frac: f64,
        segments: Vec<Segment>,
    ) -> Self {
        let total_s: f64 = segments.iter().map(Segment::duration).sum::<f64>().max(1.0);
        Self {
            tag: tag.into(),
            role,
            level,
            avatar_slot,
            is_agent,
            phase_offset_s: phase_frac.rem_euclid(1.0) * total_s,
            yielding: false,
            segments,
            total_s,
            anchor_wall: None,
            bench_id: None,
        }
    }

    fn with_anchor_wall(mut self, wall: ([f64; 2], [f64; 2])) -> Self {
        self.anchor_wall = Some(wall);
        self
    }

    fn with_bench_id(mut self, id: impl Into<String>) -> Self {
        self.bench_id = Some(id.into());
        self
    }

    fn sample(&self, time_s: f64) -> CommuterSample {
        let mut t = (time_s + self.phase_offset_s).rem_euclid(self.total_s);
        let mut walk_dist = 0.0;
        let n = self.segments.len();
        for (idx, seg) in self.segments.iter().enumerate() {
            let dur = seg.duration();
            if t <= dur || idx + 1 == n {
                let frac = (t / dur).clamp(0.0, 1.0);
                let prev_yaw = self.segments[(idx + n - 1) % n].start_yaw();
                let next_yaw = self.segments[(idx + 1) % n].start_yaw();
                let smooth_yaw = |base: f32| -> f32 {
                    const BLEND_S: f64 = 0.25;
                    if t < BLEND_S && n > 1 {
                        let w = (t / BLEND_S) as f32;
                        lerp_angle(prev_yaw, base, w * w * (3.0 - 2.0 * w))
                    } else if dur - t < BLEND_S && n > 1 {
                        let w = ((BLEND_S - (dur - t)) / BLEND_S).clamp(0.0, 1.0) as f32 * 0.5;
                        lerp_angle(base, next_yaw, w)
                    } else {
                        base
                    }
                };
                return match seg {
                    Segment::Walk { a, b, speed } => {
                        let pos = a.lerp(*b, frac);
                        let len = (*b - *a).length();
                        let base_yaw = yaw_toward(b.x - a.x, b.z - a.z);
                        CommuterSample {
                            pos,
                            yaw: smooth_yaw(base_yaw),
                            speed_mps: *speed as f32,
                            pose: SubwayPose::Idle,
                            transition_progress: None,
                            holds_phone: false,
                            walk_dist_m: walk_dist + len * frac,
                            role: self.role,
                            level: self.level,
                            avatar_slot: self.avatar_slot,
                            anchor_wall: self.anchor_wall,
                            bench_id: self.bench_id.clone(),
                        }
                    }
                    Segment::RideEscalator { a, b, yaw, pose, .. } => {
                        let pos = a.lerp(*b, frac);
                        CommuterSample {
                            pos,
                            yaw: smooth_yaw(*yaw),
                            speed_mps: 0.0, // stand naturally on moving steps
                            pose: *pose,
                            transition_progress: None,
                            holds_phone: pose.holds_phone(),
                            walk_dist_m: walk_dist,
                            role: self.role,
                            level: self.level,
                            avatar_slot: self.avatar_slot,
                            anchor_wall: self.anchor_wall,
                            bench_id: self.bench_id.clone(),
                        }
                    }
                    Segment::Dwell { pos, yaw, pose, .. } => CommuterSample {
                        pos: *pos,
                        yaw: if n == 1 { *yaw } else { smooth_yaw(*yaw) },
                        speed_mps: 0.0,
                        pose: *pose,
                        transition_progress: None,
                        holds_phone: pose.holds_phone(),
                        walk_dist_m: walk_dist,
                        role: self.role,
                        level: self.level,
                        avatar_slot: self.avatar_slot,
                        anchor_wall: self.anchor_wall,
                        bench_id: self.bench_id.clone(),
                    },
                    Segment::Transition { pos, front, yaw, pose, .. } => CommuterSample {
                        // (as the player: off the slats first, then forward; sitting down the other way round)
                        pos: *pos + *front * match pose {
                            SubwayPose::SitDown => 1.0 - smoothstep((frac / 0.65).clamp(0.0, 1.0)),
                            _ => smoothstep(((frac - 0.35) / 0.65).clamp(0.0, 1.0)),
                        },
                        yaw: *yaw,
                        speed_mps: 0.0,
                        pose: *pose,
                        transition_progress: Some(frac as f32),
                        holds_phone: false,
                        walk_dist_m: walk_dist,
                        role: self.role,
                        level: self.level,
                        avatar_slot: self.avatar_slot,
                        anchor_wall: self.anchor_wall,
                        bench_id: self.bench_id.clone(),
                    },
                };
            }
            if let Segment::Walk { a, b, .. } = seg {
                walk_dist += (*b - *a).length();
            }
            t -= dur;
        }
        CommuterSample {
            pos: DVec3::ZERO,
            yaw: 0.0,
            speed_mps: 0.0,
            pose: SubwayPose::Idle,
            transition_progress: None,
            holds_phone: false,
            walk_dist_m: 0.0,
            role: self.role,
            level: self.level,
            avatar_slot: self.avatar_slot,
            anchor_wall: self.anchor_wall,
            bench_id: self.bench_id.clone(),
        }
    }
}

/// Reuse the actual station deck without cooking the layout a second time.
pub(crate) fn rail_station() -> Option<(eo_landmarks::trains::Datum, Vec<Well>)> {
    let roster = CAPTURE_ROSTER.get()?.read().ok()?;
    let station = roster.as_ref()?;
    Some((station.rail_datum, station.rail_wells.clone()))
}

pub(crate) fn rail_waiters() -> Option<Vec<(Vec3, f32)>> {
    Some(CAPTURE_ROSTER.get()?.read().ok()?.as_ref()?.rail_waiters.clone())
}

/// The exchange path stays in the narrow, level strip immediately behind
/// the tactile paving. Test it against the same circulation routes as the
/// waiting places, including the full extent of each escalator.
pub(crate) fn rail_lane_clear(level: i32, samples: &[Vec3]) -> bool {
    let Some(guard) = CAPTURE_ROSTER.get().and_then(|r| r.read().ok()) else { return false };
    let Some(roster) = guard.as_ref() else { return false };
    roster.lane_clear(level, samples)
}

impl SubwayRoster {
    pub(super) fn lane_clear(&self, level: i32, samples: &[Vec3]) -> bool {
        samples.iter().all(|q| {
            let p = [q.x as f64, q.z as f64];
            !self.rail_ramps.iter().filter(|r| r.upper == level || r.lower == level).any(|r| {
                r.line.windows(2).any(|w|
                    seg_dist_2d(p, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 0.62)
            }) && !self.concourse.benches.iter().any(|b| b.level == level && inside_bench_margin(p, b, 0.78))
                && !self.routes.iter().filter(|r| r.level == level).any(|r| {
                    r.segments.iter().any(|s| match s {
                        Segment::Walk { a, b, .. } | Segment::RideEscalator { a, b, .. } =>
                            seg_dist_2d(p, [a.x, a.z], [b.x, b.z]) < 0.85,
                        Segment::Dwell { pos, .. } | Segment::Transition { pos, .. } =>
                            (p[0] - pos.x).hypot(p[1] - pos.z) < 0.85,
                    })
                })
        })
    }
}

/// Complete deterministic Embarcadero commuter & station-agent roster plus layout.
pub struct SubwayRoster {
    rail_datum: eo_landmarks::trains::Datum,
    rail_wells: Vec<Well>,
    rail_waiters: Vec<(Vec3, f32)>,
    rail_ramps: Vec<eo_landmarks::subway_deck::Ramp>,
    pub center_xz: [f64; 2],
    pub concourse: ConcourseLayout,
    lift_cores: Vec<LiftCoreMeta>,
    routes: Vec<CommuterRoute>,
    // (`--platform-riders`) who stood in the lens where the eye started
    start_clear: eo_agents::platform_riders::StartClear,
}

/// Diverse San Francisco BART / Muni commuter Rocketbox avatars (everyday smart-casual,
/// office commuters, jackets, sweaters, jeans).
const COMMUTER_AVATARS: &[&str] = &[
    "business-female-01",
    "male-adult-07",
    "female-adult-08",
    "business-male-02",
    "female-adult-12",
    "male-adult-09",
    "business-female-02",
    "male-adult-11",
    "female-adult-04",
    "business-male-03",
    "female-adult-15",
    "male-adult-13",
    "business-female-03",
    "male-adult-02",
    "female-adult-07",
    "business-male-04",
    "female-adult-13",
    "male-adult-16",
    "business-female-04",
    "male-adult-05",
    "female-adult-05",
    "business-male-05",
    "female-adult-17",
    "male-adult-20",
    "female-adult-01",
    "business-male-06",
    "male-adult-10",
    "female-adult-02",
    "male-adult-14",
    "business-male-07",
    "female-adult-09",
    "male-adult-08",
    "female-adult-06",
    "male-adult-12",
    "female-adult-11",
    "male-adult-17",
];

/// Preferred avatars for the uniformed/professional Station Agents inside booths.
const AGENT_AVATARS: &[&str] = &[
    "security-female-01",
    "security-male-01",
    "business-female-01",
    "business-male-01",
    "male-adult-02",
    "female-adult-15",
];

pub(crate) fn commuter_pool(lib: &Library) -> Vec<(usize, u32)> {
    resolve_pool(lib, COMMUTER_AVATARS)
}

fn resolve_pool(lib: &Library, preferred: &[&str]) -> Vec<(usize, u32)> {
    let mut out = Vec::with_capacity(preferred.len());
    for &wanted in preferred {
        if let Some((pool_idx, &model_id)) = lib
            .meta
            .people_models
            .iter()
            .enumerate()
            .find(|&(_, &m)| lib.meta.model_names.get(m as usize).map(String::as_str) == Some(wanted))
        {
            out.push((pool_idx, model_id));
        }
    }
    if out.is_empty() {
        out = lib.meta.people_models.iter().copied().enumerate().collect();
    }
    out
}

#[inline]
fn yaw_toward(dx: f64, dz: f64) -> f32 {
    (dx as f32).atan2(dz as f32)
}

#[inline]
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut d = (b - a) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    a + d * t
}

#[inline]
fn lerp_angle_f64(a: f64, b: f64, t: f64) -> f64 {
    let mut d = (b - a) % std::f64::consts::TAU;
    if d > std::f64::consts::PI {
        d -= std::f64::consts::TAU;
    } else if d < -std::f64::consts::PI {
        d += std::f64::consts::TAU;
    }
    a + d * t
}

#[inline]
fn smoothstep(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn fract(x: f64) -> f64 {
    x - x.floor()
}

/// Target realistic adult stature height (metres) for Embarcadero underground NPCs:
/// full SF adult height range `1.70..=1.88 m` (mean `~1.78 m`), eliminating downward
/// `0.96` shrink jitter on shorter avatars so people match 1:1 station architecture.
pub fn npc_target_height_m(avatar_slot: usize, female: Option<bool>) -> f64 {
    let h = ((avatar_slot as u32).wrapping_mul(2654435761) >> 24) as f64 / 255.0;
    match female {
        Some(true) => 1.70 + h * 0.09,   // 1.70..=1.79 m (mean 1.745 m)
        Some(false) => 1.76 + h * 0.12,  // 1.76..=1.88 m (mean 1.82 m)
        None => 1.72 + h * 0.14,         // 1.72..=1.86 m (mean 1.79 m)
    }
}

/// Resolve `GpuAgent::scale` so an underground commuter renders at exact target
/// adult height (`1.70..=1.88 m`).
pub fn npc_adult_scale(lib: &Library, pool_idx: usize, avatar_slot: usize) -> f32 {
    let people = eo_data::groundscale::people();
    let target_h = npc_target_height_m(avatar_slot, lib.meta.person_female(pool_idx));
    if let Some(&authored_h) = lib.meta.family_heights.get(pool_idx) {
        let authored = f64::from(authored_h);
        if authored.is_finite() && (1.3..=2.2).contains(&authored) {
            return ((target_h / authored) * people) as f32;
        }
    }
    let base = lib.meta.person_scale(pool_idx);
    let drawn = lib.meta.drawn_height(pool_idx);
    if drawn.is_finite() && drawn > 0.5 {
        (base * (target_h / drawn).max(1.0)) as f32
    } else {
        base as f32
    }
}

/// Resolve `(clip_slot, clip_phase)` for any `SubwayPose`, using `eo_agents::motion::MotionMeta`'s
/// exact Round 4 transit families (`SitBench`, `SitBenchPhone`, `SitDown`, `StandUp`, `LeanWall`,
/// `PhoneBrowse`) with non-wrapping `sample_transition` for one-shot sit/stand animations and clean
/// fallback when running with `--no-lounge`.
pub fn resolve_pose_clip(
    lib: &Library,
    pose: SubwayPose,
    key: &str,
    time_s: f64,
    phase_off: f64,
    one_shot_progress: Option<f32>,
) -> (u32, f32) {
    let mo = &lib.meta.motion;
    let primary = pose.to_family();
    if let Some(prog) = one_shot_progress {
        if let Some(res) = mo.sample_transition(primary, key, f64::from(prog)) {
            return res;
        }
    } else if let Some(res) = mo.sample_loop(primary, key, time_s, phase_off) {
        return res;
    }

    // Fallback preference chain when `--no-lounge` disables transit poses.
    let fallbacks: &[Family] = match pose {
        SubwayPose::Idle => &[Family::Idle],
        SubwayPose::Wait => &[Family::Wait, Family::Idle],
        SubwayPose::Talk => &[Family::Talk, Family::Idle],
        SubwayPose::Call => &[Family::Call, Family::Text],
        SubwayPose::PhoneBrowse => &[Family::Text, Family::Call],
        SubwayPose::SitBench => &[Family::SitChair, Family::SitLounge, Family::Idle],
        SubwayPose::SitBenchPhone => &[Family::SitBench, Family::SitChair, Family::Text, Family::Idle],
        SubwayPose::SitDown | SubwayPose::StandUp => &[Family::SitBench, Family::SitChair, Family::SitLounge, Family::Idle],
        SubwayPose::LeanWall => &[Family::Wait, Family::Idle],
        SubwayPose::FaregateTap => &[Family::Wait, Family::Idle],
        SubwayPose::TvmUse => &[Family::Wait, Family::Idle],
    };
    for &fam in fallbacks {
        if let Some(prog) = one_shot_progress {
            if let Some(res) = mo.sample_transition(fam, key, f64::from(prog)) {
                return res;
            }
        } else if let Some(res) = mo.sample_loop(fam, key, time_s, phase_off) {
            return res;
        }
    }
    let fallback = match pose {
        SubwayPose::Talk => CLIP_TALK,
        SubwayPose::Call | SubwayPose::PhoneBrowse | SubwayPose::SitBenchPhone => CLIP_PHONE,
        _ => CLIP_IDLE,
    };
    if let Some(prog) = one_shot_progress {
        return (fallback, prog.clamp(0.0, 0.999));
    }
    let secs = lib.meta.clip_seconds[fallback as usize].max(0.5) as f64;
    (fallback, fract(time_s / secs + phase_off) as f32)
}

/// Apply a `SubwayPose` directly to `agent` using `Library::apply_motion_transition` (for
/// one-shot `SitDown` / `StandUp`) or `Library::apply_motion_loop` (for `SitBench`,
/// `SitBenchPhone`, `LeanWall`, `PhoneBrowse`, etc.), falling back cleanly when `--no-lounge`.
pub fn apply_pose_to_agent(
    lib: &Library,
    agent: &mut GpuAgent,
    pose: SubwayPose,
    key: &str,
    time_s: f64,
    phase_off: f64,
    one_shot_progress: Option<f32>,
) {
    let applied = if let Some(prog) = one_shot_progress {
        lib.apply_motion_transition(agent, pose.to_family(), key, f64::from(prog))
    } else {
        lib.apply_motion_loop(agent, pose.to_family(), key, time_s, phase_off)
    };
    if !applied {
        let (slot, ph) = resolve_pose_clip(lib, pose, key, time_s, phase_off, one_shot_progress);
        agent.clip = slot;
        agent.clip_phase = ph;
        agent.speed = 0.0;
    }
}

/// Whether `pose` needs a seat and the library has no seated loop to give it: the fallback would
/// be the standing idle at the seat's place, a person standing inside the bench.
fn cannot_sit(mo: &eo_agents::motion::MotionMeta, pose: SubwayPose) -> bool {
    let needs = matches!(pose, SubwayPose::SitBench | SubwayPose::SitBenchPhone | SubwayPose::SitDown | SubwayPose::StandUp);
    needs && [Family::SitBench, Family::SitBenchPhone, Family::SitChair, Family::SitLounge].iter().all(|&f| mo.pick_loop(f, "").is_none())
}

/// Emit a real 3D smartphone `GpuAgent` anchored cleanly in the commuter's right hand
/// using `eo_agents::feed::person_held_phone_instance`.
fn emit_commuter_phone(lib: &Library, person: &GpuAgent, pose: SubwayPose) -> Option<GpuAgent> {
    eo_agents::feed::person_held_phone_instance(lib, person, pose.to_family())
}

impl SubwayRoster {
    // Pause the actual route clock on approach. Resuming never seeks forward
    // to the position a commuter would have reached behind the player.
    fn yield_to_player(&mut self, feet: DVec3, time: f64, dt: f64) {
        for route in &mut self.routes {
            let s = route.sample(time);
            let d = feet - s.pos;
            route.yielding = false;
            if s.speed_mps <= 0.1 || d.y.abs() > 0.65 || d.x.hypot(d.z) > 1.15 { continue; }
            let step = route.sample(time + dt).pos - s.pos;
            if d.x * step.x + d.z * step.z > 0.0 {
                route.phase_offset_s = (route.phase_offset_s - dt).rem_euclid(route.total_s);
                route.yielding = true;
            }
        }
    }

    pub fn commuter_count(&self) -> usize {
        self.routes.len()
    }

    #[allow(dead_code)]
    pub fn sample_all(&self, time_s: f64) -> Vec<CommuterSample> {
        self.routes.iter().map(|r| r.sample(time_s)).collect()
    }

    /// Emit all Embarcadero Station commuters, seated station agents, and held 3D smartphone
    /// props as GPU instances.
    #[allow(dead_code)]
    pub fn emit_agents(&self, lib: &Library, time_s: f64, out: &mut Vec<GpuAgent>) {
        self.emit_agents_seen(lib, time_s, None, out);
    }

    /// `emit_agents` for an eye at `eye` (x, z): with `--platform-riders` nobody
    /// on a platform who was within its reach where it started is drawn.
    pub fn emit_agents_seen(&self, lib: &Library, time_s: f64, eye: Option<[f32; 2]>, out: &mut Vec<GpuAgent>) {
        let hidden = eye.filter(|_| crate::trains::platform_riders()).map(|eye| {
            self.start_clear.hidden(eye, || {
                self.routes.iter().map(|r| {
                    use CommuterRole::{PhoneBrowse, PlatformBench, PlatformStroll, PlatformWait, WallLean};
                    let p = r.sample(time_s).pos;
                    // the others keep their place: a far point is never near
                    if matches!(r.role, PlatformStroll | PlatformWait | PlatformBench | WallLean | PhoneBrowse) { [p.x as f32, p.z as f32] } else { [f32::MAX; 2] }
                }).collect()
            })
        });
        if lib.meta.people_models.is_empty() {
            return;
        }
        let commuters = commuter_pool(lib);
        let agents = resolve_pool(lib, AGENT_AVATARS);
        let mo = &lib.meta.motion;
        out.reserve(self.routes.len() + 12);

        for (index, route) in self.routes.iter().enumerate() {
            if hidden.as_ref().is_some_and(|h| h.contains(&index)) {
                continue;
            }
            let mut s = route.sample(time_s);
            if route.yielding {
                s.pose = SubwayPose::Wait;
                s.speed_mps = 0.;
            }
            if s.speed_mps <= 0.1 && cannot_sit(mo, s.pose) {
                continue; // no one is better than one standing in a bench
            }
            let pool = if route.is_agent { &agents } else { &commuters };
            let (pool_idx, model_id) = pool[route.avatar_slot % pool.len()];
            let scale = npc_adult_scale(lib, pool_idx, route.avatar_slot);
            let phase_off = fract(route.avatar_slot as f64 * 0.3719);

            let mut agent = GpuAgent {
                pos: [s.pos.x as f32, s.pos.y as f32, s.pos.z as f32],
                model: model_id,
                rot: Quat::from_rotation_y(s.yaw).to_array(),
                color: lib.generator.map_or(u32::MAX, |g| g.subway(index)),
                flags: 0,
                anim: 0.0,
                steer: 0.0,
                speed: s.speed_mps,
                scale,
                clip_phase: 0.0,
                clip: CLIP_IDLE,
            };

            if s.speed_mps > 0.1 {
                let style = mo.pick_style(pool_idx, f64::from(s.speed_mps), scale, false, &route.tag);
                let stride = mo.walk_of(pool_idx, style)[0].max(0.6) as f64 * f64::from(scale);
                let walk_cycles = s.walk_dist_m / stride + phase_off;
                let (_, idle_phase) = resolve_pose_clip(lib, SubwayPose::Idle, &route.tag, time_s, phase_off, None);
                agent.clip = CLIP_WALK;
                agent.clip_phase = idle_phase;
                agent.anim = mo.walk_anim(style, walk_cycles);
            } else {
                apply_pose_to_agent(
                    lib,
                    &mut agent,
                    s.pose,
                    &route.tag,
                    time_s,
                    phase_off,
                    s.transition_progress,
                );
            }
            out.push(agent);

            if s.holds_phone {
                if let Some(phone) = emit_commuter_phone(lib, &agent, s.pose) {
                    out.push(phone);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Walkable geometry helpers & Embarcadero Route Synthesis
// ---------------------------------------------------------------------------

fn seg_dist_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let l2 = dx * dx + dz * dz;
    if l2 <= 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
    (a[0] + t * dx - p[0]).hypot(a[1] + t * dz - p[1])
}

fn point_in_poly_or_near(p: [f64; 2], poly: &[[f64; 2]], margin: f64) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if seg_dist_2d(p, a, b) <= margin {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn is_safe_floor_point(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    level: i32,
    p: [f64; 2],
    track_clear: f64,
    well_clear: f64,
    wall_clear: f64,
) -> bool {
    if built.component(level, p[0], p[1]).is_none() {
        return false;
    }
    // Keep body footprint strictly on solid floor cells.
    const PROBE: f64 = 0.42;
    for [ox, oz] in [[PROBE, 0.0], [-PROBE, 0.0], [0.0, PROBE], [0.0, -PROBE]] {
        if built.component(level, p[0] + ox, p[1] + oz).is_none() {
            return false;
        }
    }
    for (ring, _, _) in &built.lift_cores {
        if point_in_poly_or_near(p, ring, 0.70) {
            return false;
        }
    }
    if let Some(geo) = levels.get(&level) {
        if track_clear > 0.0
            && geo.track_edges.iter().any(|e| seg_dist_2d(p, [e[0], e[1]], [e[2], e[3]]) < track_clear)
        {
            return false;
        }
        if well_clear > 0.0
            && geo.well_edges.iter().any(|e| seg_dist_2d(p, [e[0], e[1]], [e[2], e[3]]) < well_clear)
        {
            return false;
        }
        if wall_clear > 0.0
            && (geo.room_edges.iter().any(|e| seg_dist_2d(p, [e[0], e[1]], [e[2], e[3]]) < wall_clear)
                || geo.wall_edges.iter().any(|e| seg_dist_2d(p, [e[0], e[1]], [e[2], e[3]]) < wall_clear))
        {
            return false;
        }
    }
    true
}

fn inside_booth_margin(p: [f64; 2], booth: &BoothLayout, margin: f64) -> bool {
    let dx = p[0] - booth.center[0];
    let dz = p[1] - booth.center[1];
    let u = (dx * booth.u_axis[0] + dz * booth.u_axis[1]).abs();
    let v = (dx * booth.v_axis[0] + dz * booth.v_axis[1]).abs();
    u <= booth.len_u * 0.5 + margin && v <= booth.len_v * 0.5 + margin
}

/// Merge per-cell grid wall edges along `geo`'s `(u, v)` axes into continuous straight wall
/// runs (mirroring `build_embarcadero.py::merge_edges`), so wall-leaning commuters target
/// genuine flat wall runs rather than 1 m grid segments or corners.
fn merge_wall_runs(edges: &[[f64; 4]], geo: &LevelGeo) -> Vec<([f64; 2], [f64; 2])> {
    let mut groups: BTreeMap<(u8, i64, bool), Vec<(f64, f64)>> = BTreeMap::new();
    for e in edges {
        let a = geo.to_uv([e[0], e[1]]);
        let b = geo.to_uv([e[2], e[3]]);
        if (a[1] - b[1]).abs() < 1e-4 {
            let key = (0u8, (a[1] * 1000.0).round() as i64, b[0] > a[0]);
            groups.entry(key).or_default().push((a[0].min(b[0]), a[0].max(b[0])));
        } else {
            let key = (1u8, (a[0] * 1000.0).round() as i64, b[1] > a[1]);
            groups.entry(key).or_default().push((a[1].min(b[1]), a[1].max(b[1])));
        }
    }
    let mut runs = Vec::new();
    for ((ax, coord_mm, fwd), mut ivs) in groups {
        ivs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let coord = coord_mm as f64 / 1000.0;
        let mut cur = ivs[0];
        for &(s, e) in ivs.iter().skip(1) {
            if s <= cur.1 + 1e-3 {
                cur.1 = cur.1.max(e);
            } else {
                let (p0, p1) = if fwd { (cur.0, cur.1) } else { (cur.1, cur.0) };
                let (ua, ub) = if ax == 0 { ([p0, coord], [p1, coord]) } else { ([coord, p0], [coord, p1]) };
                runs.push((geo.to_xz(ua), geo.to_xz(ub)));
                cur = (s, e);
            }
        }
        let (p0, p1) = if fwd { (cur.0, cur.1) } else { (cur.1, cur.0) };
        let (ua, ub) = if ax == 0 { ([p0, coord], [p1, coord]) } else { ([coord, p0], [coord, p1]) };
        runs.push((geo.to_xz(ua), geo.to_xz(ub)));
    }
    runs
}

fn concourse_segment_clear(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    concourse: &ConcourseLayout,
    a: [f64; 2],
    b: [f64; 2],
    check_barriers: bool,
) -> bool {
    let len = (b[0] - a[0]).hypot(b[1] - a[1]);
    let steps = (len / 0.45).ceil().max(1.0) as usize;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        if !is_safe_floor_point(built, levels, -1, p, 0.0, 0.70, 0.45) {
            return false;
        }
        for fl in &concourse.fare_lines {
            if inside_booth_margin(p, &fl.booth, 0.45) {
                return false;
            }
            if check_barriers {
                // Keep walking commuters >= 0.78 m clear of fare barriers (clears 1.10 m square
                // Carnelian granite piers centered on longitudinal barriers: 0.55 m half-width + shoulder).
                if fl.barriers.iter().any(|br| seg_dist_2d(p, br.a, br.b) < 0.78) {
                    return false;
                }
            }
            if fl.tvms.iter().any(|tvm| (p[0] - tvm.center[0]).hypot(p[1] - tvm.center[1]) < 0.55) {
                return false;
            }
        }
    }
    true
}

fn inside_bench_margin(p: [f64; 2], bench: &PlatformBenchLayout, margin: f64) -> bool {
    let dx = p[0] - bench.center[0];
    let dz = p[1] - bench.center[1];
    let u = (dx * bench.u_axis[0] + dz * bench.u_axis[1]).abs();
    let v = (dx * bench.v_axis[0] + dz * bench.v_axis[1]).abs();
    u <= bench.len_u * 0.5 + margin && v <= bench.len_v * 0.5 + margin
}

fn platform_segment_clear(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    level: i32,
    a: [f64; 2],
    b: [f64; 2],
    benches: &[&PlatformBenchLayout],
) -> bool {
    let len = (b[0] - a[0]).hypot(b[1] - a[1]);
    let steps = (len / 0.45).ceil().max(1.0) as usize;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        if !is_safe_floor_point(built, levels, level, p, 1.45, 0.90, 0.65) {
            return false;
        }
        // Keep strictly clear of bench footprints + seated commuters' legs (`margin = 0.72 m`).
        if benches.iter().any(|bn| inside_bench_margin(p, bn, 0.72)) {
            return false;
        }
        // Keep clear of ramp touchdown mouths on this level.
        for r in built.ramps.iter().filter(|r| r.upper == level || r.lower == level) {
            for w in r.line.windows(2) {
                if seg_dist_2d(p, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 0.75 {
                    return false;
                }
            }
        }
    }
    true
}

fn build_well_routes(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    esc_speed: f64,
    next_slot: &mut usize,
    all_entrances: bool,
) -> Vec<CommuterRoute> {
    if built.wells.is_empty() {
        return Vec::new();
    }
    // Always include the central `--embarcadero` spawn well first, then span East, Central, and West
    // Market Street entrances so descending & ascending commuters are visible from every entrance!
    let (eye, _) = built.deck.deck_camera;
    let mut by_spawn: Vec<usize> = (0..built.wells.len()).collect();
    by_spawn.sort_by(|&a, &b| {
        let d = |w: &Well| (w.p[0] - eye[0]).hypot(w.p[1] - eye[2]);
        d(&built.wells[a]).total_cmp(&d(&built.wells[b]))
    });
    let mut chosen = Vec::new();
    if let Some(&first) = by_spawn.first() {
        chosen.push(first);
    }
    if let Some(conc) = levels.get(&-1) {
        let mut by_u: Vec<(usize, f64)> = built
            .wells
            .iter()
            .enumerate()
            .map(|(i, w)| (i, conc.to_uv(w.p)[0]))
            .collect();
        by_u.sort_by(|a, b| a.1.total_cmp(&b.1));
        for idx_opt in [by_u.first().map(|x| x.0), by_u.last().map(|x| x.0)] {
            if let Some(idx) = idx_opt {
                if !chosen.contains(&idx) && chosen.len() < 3 {
                    chosen.push(idx);
                }
            }
        }
    }
    for &idx in &by_spawn {
        if chosen.len() >= 3 {
            break;
        }
        if !chosen.contains(&idx) {
            chosen.push(idx);
        }
    }

    if all_entrances { chosen = (0..built.wells.len()).collect(); }
    let conc_y = built.level_y.get(&-1).copied().unwrap_or(built.wells[0].floor_y);
    let mut routes = Vec::new();
    for (wi, &well_idx) in chosen.iter().enumerate() {
        let w = &built.wells[well_idx];
        let conv = w.conveyor(-esc_speed);
        let esc_x = conv.x;
        let stair_x = (esc_x + conv.half + 0.30 + w.half) * 0.5;
        let pt = |s: f64, x: f64| -> DVec3 {
            let xz = w.xz(s, x);
            let y = if s >= w.s_end { conc_y } else { w.flight_y(s) };
            DVec3::new(xz[0], y, xz[1])
        };

        // Find how far onto the concourse landing we can safely walk past `s_end`.
        let mut s_land = w.s_end + 0.5;
        for extra in [2.6, 2.0, 1.4, 0.9] {
            let p_st = w.xz(w.s_end + extra, stair_x);
            let p_es = w.xz(w.s_end + extra, esc_x);
            if is_safe_floor_point(built, levels, -1, p_st, 0.0, 0.65, 0.45)
                && is_safe_floor_point(built, levels, -1, p_es, 0.0, 0.65, 0.45)
            {
                s_land = w.s_end + extra;
                break;
            }
        }
        let s_street = -2.2;
        let up_yaw = yaw_toward(-w.u[0], -w.u[1]);
        let down_yaw = yaw_toward(w.u[0], w.u[1]);

        // Commuter A: Walks DOWN the stairs from Market St -> pauses on concourse -> walks back UP stairs.
        let st_down_x = (stair_x + 0.22).min(w.half - 0.35);
        let st_up_x = (stair_x - 0.22).max(esc_x + conv.half + 0.45);
        let spd_a = 1.18 + (wi % 3) as f64 * 0.06;
        let segs_a = vec![
            Segment::Walk { a: pt(s_street, st_down_x), b: pt(0.0, st_down_x), speed: spd_a },
            Segment::Walk { a: pt(0.0, st_down_x), b: pt(w.s_top, st_down_x), speed: spd_a },
            Segment::Walk { a: pt(w.s_top, st_down_x), b: pt(w.s_foot, st_down_x), speed: spd_a * 0.92 },
            Segment::Walk { a: pt(w.s_foot, st_down_x), b: pt(s_land, st_down_x), speed: spd_a },
            Segment::Dwell { pos: pt(s_land, st_down_x), yaw: down_yaw, duration_s: 1.8, pose: SubwayPose::Wait },
            Segment::Walk { a: pt(s_land, st_down_x), b: pt(s_land, st_up_x), speed: spd_a * 0.9 },
            Segment::Walk { a: pt(s_land, st_up_x), b: pt(w.s_foot, st_up_x), speed: spd_a },
            Segment::Walk { a: pt(w.s_foot, st_up_x), b: pt(w.s_top, st_up_x), speed: spd_a * 0.86 },
            Segment::Walk { a: pt(w.s_top, st_up_x), b: pt(0.0, st_up_x), speed: spd_a },
            Segment::Walk { a: pt(0.0, st_up_x), b: pt(s_street, st_up_x), speed: spd_a },
            Segment::Dwell { pos: pt(s_street, st_up_x), yaw: up_yaw, duration_s: 1.8, pose: SubwayPose::Idle },
            Segment::Walk { a: pt(s_street, st_up_x), b: pt(s_street, st_down_x), speed: spd_a * 0.9 },
        ];
        routes.push(CommuterRoute::new(
            format!("sub-well-stair-{wi}"),
            CommuterRole::StreetStair,
            -1,
            *next_slot,
            false,
            0.14 + wi as f64 * 0.21,
            segs_a,
        ));
        *next_slot += 1;

        // Commuter B: Rides UP the moving street escalator standing still (0.50 m/s),
        // steps onto Market St sidewalk, crosses over and walks DOWN the stairs cleanly!
        let spd_b = 1.22 + ((wi + 1) % 3) as f64 * 0.05;
        let ride_pose = if wi % 2 == 0 { SubwayPose::Idle } else { SubwayPose::PhoneBrowse };
        let segs_b = vec![
            Segment::Walk { a: pt(s_land, esc_x), b: pt(w.s_end, esc_x), speed: spd_b },
            Segment::RideEscalator { a: pt(w.s_end, esc_x), b: pt(w.s_foot, esc_x), speed: esc_speed, yaw: up_yaw, pose: ride_pose },
            Segment::RideEscalator { a: pt(w.s_foot, esc_x), b: pt(w.s_top, esc_x), speed: esc_speed, yaw: up_yaw, pose: ride_pose },
            Segment::RideEscalator { a: pt(w.s_top, esc_x), b: pt(0.0, esc_x), speed: esc_speed, yaw: up_yaw, pose: ride_pose },
            Segment::Walk { a: pt(0.0, esc_x), b: pt(s_street, esc_x), speed: spd_b },
            Segment::Walk { a: pt(s_street, esc_x), b: pt(s_street, st_down_x), speed: spd_b * 0.95 },
            Segment::Dwell { pos: pt(s_street, st_down_x), yaw: down_yaw, duration_s: 1.2, pose: SubwayPose::Wait },
            Segment::Walk { a: pt(s_street, st_down_x), b: pt(0.0, st_down_x), speed: spd_b },
            Segment::Walk { a: pt(0.0, st_down_x), b: pt(w.s_top, st_down_x), speed: spd_b },
            Segment::Walk { a: pt(w.s_top, st_down_x), b: pt(w.s_foot, st_down_x), speed: spd_b * 0.92 },
            Segment::Walk { a: pt(w.s_foot, st_down_x), b: pt(s_land, st_down_x), speed: spd_b },
            Segment::Walk { a: pt(s_land, st_down_x), b: pt(s_land, esc_x), speed: spd_b * 0.95 },
        ];
        routes.push(CommuterRoute::new(
            format!("sub-well-esc-{wi}"),
            CommuterRole::StreetEscalator,
            -1,
            *next_slot,
            false,
            0.09 + wi as f64 * 0.19,
            segs_b,
        ));
        *next_slot += 1;
    }
    routes
}

fn build_concourse_and_agent_routes(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    concourse: &ConcourseLayout,
    next_slot: &mut usize,
) -> Vec<CommuterRoute> {
    let mut routes = Vec::new();
    let y = concourse.level_y;
    let p3 = |xz: [f64; 2]| DVec3::new(xz[0], y, xz[1]);

    // 1. Seated Station Agent NPCs (1 inside each hollow Station Agent Booth, sitting
    //    naturally in the office swivel chair at `fwd_offset = half_fwd - 0.72 m`, `side = 0.0`
    //    facing straight out `booth.front_dir` behind the 0.76 m open-knee desk between monitors!).
    for (fi, fl) in concourse.fare_lines.iter().enumerate() {
        let b = &fl.booth;
        let dot_u = (b.front_dir[0] * b.u_axis[0] + b.front_dir[1] * b.u_axis[1]).abs();
        let half_fwd = if dot_u >= 0.5 { b.len_u * 0.5 } else { b.len_v * 0.5 };
        // Hollow booth swivel chair anchor (`fwd_offset = half_fwd - 0.72 m`, `side = 0.0`),
        // with feet cleanly on the interior vinyl floor (`y + 0.01`) and hips at `0.455 m`.
        let fwd_off = (half_fwd - 0.72).clamp(-0.25, half_fwd - 0.55);
        let agent_xz = [
            b.center[0] + b.front_dir[0] * fwd_off,
            b.center[1] + b.front_dir[1] * fwd_off,
        ];
        let yaw = yaw_toward(b.front_dir[0], b.front_dir[1]);
        routes.push(CommuterRoute::new(
            format!("sub-agent-{}", fl.id),
            CommuterRole::StationAgent,
            -1,
            fi,
            true,
            0.0,
            vec![Segment::Dwell {
                pos: DVec3::new(agent_xz[0], y + 0.01, agent_xz[1]),
                yaw,
                duration_s: 60.0,
                pose: SubwayPose::SitBench,
            }],
        ));
    }

    // 2. Unpaid -> TVM -> Faregate -> Paid -> Exit Faregate commuters (3 per fare line = 6 total).
    for (fi, fl) in concourse.fare_lines.iter().enumerate() {
        if fl.gates.is_empty() {
            continue;
        }
        let n_gates = fl.gates.len();
        let count = 3usize.min(n_gates.max(1));
        for k in 0..count {
            let g_in = &fl.gates[(k * n_gates / count) % n_gates];
            let g_out = &fl.gates[((k * n_gates / count) + 1) % n_gates];
            let spd = 1.18 + ((fi + k) % 3) as f64 * 0.06;

            // Compute safe unpaid approach & paid departure distances along `paid_dir`.
            let step_along = |base: [f64; 2], dir: [f64; 2], tries: &[f64]| -> [f64; 2] {
                for &d in tries {
                    let cand = [base[0] + dir[0] * d, base[1] + dir[1] * d];
                    if is_safe_floor_point(built, levels, -1, cand, 0.0, 0.70, 0.45)
                        && !inside_booth_margin(cand, &fl.booth, 0.45)
                    {
                        return cand;
                    }
                }
                [base[0] + dir[0] * 1.4, base[1] + dir[1] * 1.4]
            };

            let unpaid_dir = [-g_in.paid_dir[0], -g_in.paid_dir[1]];
            let in_unpaid_far = step_along(g_in.center, unpaid_dir, &[3.8, 3.0, 2.2, 1.5]);
            let in_tap = [g_in.center[0] - g_in.paid_dir[0] * 0.75, g_in.center[1] - g_in.paid_dir[1] * 0.75];
            let in_paid_exit = [g_in.center[0] + g_in.paid_dir[0] * 1.45, g_in.center[1] + g_in.paid_dir[1] * 1.45];

            let out_paid_tap = [g_out.center[0] + g_out.paid_dir[0] * 0.75, g_out.center[1] + g_out.paid_dir[1] * 0.75];
            let out_unpaid_exit = [g_out.center[0] - g_out.paid_dir[0] * 1.45, g_out.center[1] - g_out.paid_dir[1] * 1.45];
            let out_unpaid_far = step_along(g_out.center, [-g_out.paid_dir[0], -g_out.paid_dir[1]], &[3.8, 3.0, 2.2, 1.5]);

            // Furthest unobstructed paid-concourse stroll point from `in_paid_exit`.
            let mut paid_a = in_paid_exit;
            for &d in &[6.0, 4.5, 3.2, 2.2] {
                let cand = [g_in.center[0] + g_in.paid_dir[0] * d, g_in.center[1] + g_in.paid_dir[1] * d];
                if concourse_segment_clear(built, levels, concourse, in_paid_exit, cand, true) {
                    paid_a = cand;
                    break;
                }
            }
            let paid_b = [
                g_out.center[0] + g_out.paid_dir[0] * ((paid_a[0] - g_in.center[0]) * g_in.paid_dir[0] + (paid_a[1] - g_in.center[1]) * g_in.paid_dir[1]).max(2.0),
                g_out.center[1] + g_out.paid_dir[1] * ((paid_a[0] - g_in.center[0]) * g_in.paid_dir[0] + (paid_a[1] - g_in.center[1]) * g_in.paid_dir[1]).max(2.0),
            ];
            let use_paid_b = concourse_segment_clear(built, levels, concourse, paid_a, paid_b, true)
                && concourse_segment_clear(built, levels, concourse, paid_b, out_paid_tap, true);

            let mut segs = Vec::new();

            // Optional TVM stop on the unpaid side (for half of the concourse commuters!).
            // Route via `tvm_step_out` directly in front of the TVM so walkers never clip adjacent cabinets.
            let mut start_pt = in_unpaid_far;
            if k % 2 == 0 && !fl.tvms.is_empty() {
                let tvm = &fl.tvms[(k / 2) % fl.tvms.len()];
                let tvm_stand = [
                    tvm.center[0] + tvm.front_dir[0] * (tvm.depth * 0.5 + 0.90),
                    tvm.center[1] + tvm.front_dir[1] * (tvm.depth * 0.5 + 0.90),
                ];
                let tvm_step_out = [
                    tvm_stand[0] + tvm.front_dir[0] * 1.15,
                    tvm_stand[1] + tvm.front_dir[1] * 1.15,
                ];
                if concourse_segment_clear(built, levels, concourse, tvm_stand, tvm_step_out, true)
                    && concourse_segment_clear(built, levels, concourse, tvm_step_out, in_unpaid_far, true)
                    && concourse_segment_clear(built, levels, concourse, out_unpaid_far, tvm_step_out, true)
                {
                    start_pt = tvm_step_out;
                    segs.push(Segment::Walk { a: p3(tvm_step_out), b: p3(tvm_stand), speed: spd * 0.9 });
                    segs.push(Segment::Dwell {
                        pos: p3(tvm_stand),
                        yaw: yaw_toward(-tvm.front_dir[0], -tvm.front_dir[1]),
                        duration_s: 3.4,
                        pose: SubwayPose::TvmUse,
                    });
                    segs.push(Segment::Walk { a: p3(tvm_stand), b: p3(tvm_step_out), speed: spd * 0.95 });
                    segs.push(Segment::Walk { a: p3(tvm_step_out), b: p3(in_unpaid_far), speed: spd });
                } else if concourse_segment_clear(built, levels, concourse, tvm_stand, in_unpaid_far, true)
                    && concourse_segment_clear(built, levels, concourse, out_unpaid_far, tvm_stand, true)
                {
                    start_pt = tvm_stand;
                    segs.push(Segment::Dwell {
                        pos: p3(tvm_stand),
                        yaw: yaw_toward(-tvm.front_dir[0], -tvm.front_dir[1]),
                        duration_s: 3.4,
                        pose: SubwayPose::TvmUse,
                    });
                    segs.push(Segment::Walk { a: p3(tvm_stand), b: p3(in_unpaid_far), speed: spd });
                }
            }

            // Approach & tap Clipper (`FaregateTap` 0.85 s one-shot reach-out onto right-hand NFC pad!),
            // then pass smoothly through the open polycarbonate lane into the paid zone!
            segs.push(Segment::Walk { a: p3(in_unpaid_far), b: p3(in_tap), speed: spd });
            segs.push(Segment::Transition {
                pos: p3(in_tap),
                front: DVec3::ZERO,
                yaw: yaw_toward(g_in.paid_dir[0], g_in.paid_dir[1]),
                duration_s: 0.85,
                pose: SubwayPose::FaregateTap,
            });
            segs.push(Segment::Walk { a: p3(in_tap), b: p3(in_paid_exit), speed: spd * 0.95 });

            // Paid concourse circulation.
            if (paid_a[0] - in_paid_exit[0]).hypot(paid_a[1] - in_paid_exit[1]) > 0.3 {
                segs.push(Segment::Walk { a: p3(in_paid_exit), b: p3(paid_a), speed: spd });
            }
            segs.push(Segment::Dwell {
                pos: p3(paid_a),
                yaw: yaw_toward(g_in.paid_dir[0], g_in.paid_dir[1]),
                duration_s: 1.8,
                pose: if k % 2 == 0 { SubwayPose::PhoneBrowse } else { SubwayPose::Wait },
            });

            if use_paid_b {
                segs.push(Segment::Walk { a: p3(paid_a), b: p3(paid_b), speed: spd });
                segs.push(Segment::Walk { a: p3(paid_b), b: p3(out_paid_tap), speed: spd });
            } else {
                // Return back out the same gate cleanly if lateral cross is obstructed.
                let back_tap = [g_in.center[0] + g_in.paid_dir[0] * 0.75, g_in.center[1] + g_in.paid_dir[1] * 0.75];
                segs.push(Segment::Walk { a: p3(paid_a), b: p3(back_tap), speed: spd });
                segs.push(Segment::Transition {
                    pos: p3(back_tap),
                    front: DVec3::ZERO,
                    yaw: yaw_toward(-g_in.paid_dir[0], -g_in.paid_dir[1]),
                    duration_s: 0.85,
                    pose: SubwayPose::FaregateTap,
                });
                segs.push(Segment::Walk { a: p3(back_tap), b: p3(in_unpaid_far), speed: spd * 0.95 });
                if (start_pt[0] - in_unpaid_far[0]).hypot(start_pt[1] - in_unpaid_far[1]) > 0.3 {
                    segs.push(Segment::Walk { a: p3(in_unpaid_far), b: p3(start_pt), speed: spd });
                }
                let base_phase = (k as f64 * 0.23 + fi as f64 * 0.13).rem_euclid(1.0);
                let mut route = CommuterRoute::new(
                    format!("sub-conc-{}-{k}", fl.id),
                    CommuterRole::ConcourseFaregate,
                    -1,
                    *next_slot,
                    false,
                    base_phase,
                    segs,
                );
                pick_capture_clear_gate_phase(&mut route, &fl.gates, base_phase);
                routes.push(route);
                *next_slot += 1;
                continue;
            }

            // Tap & exit cleanly through `g_out` back to unpaid side!
            segs.push(Segment::Transition {
                pos: p3(out_paid_tap),
                front: DVec3::ZERO,
                yaw: yaw_toward(-g_out.paid_dir[0], -g_out.paid_dir[1]),
                duration_s: 0.85,
                pose: SubwayPose::FaregateTap,
            });
            segs.push(Segment::Walk { a: p3(out_paid_tap), b: p3(out_unpaid_exit), speed: spd * 0.95 });
            segs.push(Segment::Walk { a: p3(out_unpaid_exit), b: p3(out_unpaid_far), speed: spd });
            if (out_unpaid_far[0] - start_pt[0]).hypot(out_unpaid_far[1] - start_pt[1]) > 0.3 {
                segs.push(Segment::Walk { a: p3(out_unpaid_far), b: p3(start_pt), speed: spd });
            }

            let base_phase = (k as f64 * 0.24 + fi as f64 * 0.11).rem_euclid(1.0);
            let mut route = CommuterRoute::new(
                format!("sub-conc-{}-{k}", fl.id),
                CommuterRole::ConcourseFaregate,
                -1,
                *next_slot,
                false,
                base_phase,
                segs,
            );
            pick_capture_clear_gate_phase(&mut route, &fl.gates, base_phase);
            routes.push(route);
            *next_slot += 1;
        }
    }

    // 3. Concourse Wall-Leaning Commuters (3–4 along marble perimeter walls, back cleanly
    //    ~0.18–0.24 m off the wall facing out into the concourse, zero wall/TVM/booth clipping!).
    if let Some(conc) = levels.get(&-1) {
        let mut lean_taken: Vec<[f64; 2]> = Vec::new();
        let all_gates: Vec<&GateLayout> = concourse.fare_lines.iter().flat_map(|fl| fl.gates.iter()).collect();
        let all_tvms: Vec<&TvmLayout> = concourse.fare_lines.iter().flat_map(|fl| fl.tvms.iter()).collect();
        let all_barriers: Vec<&BarrierLayout> = concourse.fare_lines.iter().flat_map(|fl| fl.barriers.iter()).collect();

        // Collect long merged perimeter wall runs spanning unpaid & paid concourse zones.
        let merged_walls = merge_wall_runs(
            &conc.wall_edges.iter().chain(&conc.room_edges).copied().collect::<Vec<_>>(),
            conc,
        );
        let mut wall_cands: Vec<([f64; 2], [f64; 2], [f64; 2], [f64; 2], f64)> = Vec::new();
        for &(a, b) in &merged_walls {
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let len = dx.hypot(dz);
            if len < 2.2 {
                continue;
            }
            let tx = dx / len;
            let tz = dz / len;
            // Sample every ~4 m along long straight marble concourse walls, staying >= 1.2 m from corners.
            let n_samples = ((len - 2.0) / 4.0).floor().max(1.0) as usize;
            for si in 0..n_samples {
                let fr = (si as f64 + 0.5) / n_samples as f64;
                let s_along = 1.0 + fr * (len - 2.0).max(0.2);
                let mid = [a[0] + tx * s_along, a[1] + tz * s_along];
                // Pick the normal pointing INTO walkable concourse floor (opposite side outside floor).
                let n1 = [-tz, tx];
                let n2 = [tz, -tx];
                let in1 = built.component(-1, mid[0] + n1[0] * 0.85, mid[1] + n1[1] * 0.85).is_some();
                let in2 = built.component(-1, mid[0] + n2[0] * 0.85, mid[1] + n2[1] * 0.85).is_some();
                let n = match (in1, in2) {
                    (true, false) => n1,
                    (false, true) => n2,
                    _ => continue,
                };
                // Place root 0.26 m off the wall so leaned upper back (~-0.08 m aft) rests ~0.18 m off wall!
                let pos_xz = [mid[0] + n[0] * 0.26, mid[1] + n[1] * 0.26];
                let front_xz = [mid[0] + n[0] * 0.85, mid[1] + n[1] * 0.85];
                if built.component(-1, pos_xz[0], pos_xz[1]).is_none()
                    || !is_safe_floor_point(built, levels, -1, front_xz, 0.0, 1.10, 0.0)
                {
                    continue;
                }
                // Clear of booths, TVMs, faregates, glass barriers, ramps, wells, lift cores.
                if concourse.fare_lines.iter().any(|fl| inside_booth_margin(pos_xz, &fl.booth, 1.40)) {
                    continue;
                }
                if all_tvms.iter().any(|t| (pos_xz[0] - t.center[0]).hypot(pos_xz[1] - t.center[1]) < 1.85) {
                    continue;
                }
                if all_gates.iter().any(|g| (pos_xz[0] - g.center[0]).hypot(pos_xz[1] - g.center[1]) < 2.20) {
                    continue;
                }
                if all_barriers.iter().any(|br| seg_dist_2d(pos_xz, br.a, br.b) < 1.15) {
                    continue;
                }
                if built.ramps.iter().filter(|r| r.upper == -1 || r.lower == -1).any(|r| {
                    r.line.windows(2).any(|w| seg_dist_2d(pos_xz, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 1.40)
                }) {
                    continue;
                }
                if built.wells.iter().any(|w| (pos_xz[0] - w.p[0]).hypot(pos_xz[1] - w.p[1]) < 2.5) {
                    continue;
                }
                // Avoid adjacent perpendicular wall corners within 0.55 m.
                let near_other_wall = merged_walls.iter().any(|&(oa, ob)| {
                    if (oa[0] - a[0]).hypot(oa[1] - a[1]) < 0.05 && (ob[0] - b[0]).hypot(ob[1] - b[1]) < 0.05 {
                        return false;
                    }
                    seg_dist_2d(pos_xz, oa, ob) < 0.55
                });
                if near_other_wall {
                    continue;
                }
                let u_val = conc.to_uv(pos_xz)[0];
                wall_cands.push((pos_xz, n, a, b, u_val));
            }
        }
        wall_cands.sort_by(|a, b| a.4.total_cmp(&b.4));
        // Pick 3 well-distributed wall-leaning spots spanning east unpaid, central paid, and west zones
        // (pairing with 1 per platform on Muni & BART -> 5 total WallLean, keeping total roster <= 42).
        let target_leaners = 3usize;
        if !wall_cands.is_empty() {
            let step = (wall_cands.len() / target_leaners).max(1);
            for idx in (0..wall_cands.len()).step_by(step) {
                if lean_taken.len() >= target_leaners {
                    break;
                }
                let (pos_xz, n, wa, wb, _) = wall_cands[idx];
                if lean_taken.iter().any(|p| (p[0] - pos_xz[0]).hypot(p[1] - pos_xz[1]) < 7.0) {
                    continue;
                }
                lean_taken.push(pos_xz);
                routes.push(
                    CommuterRoute::new(
                        format!("sub-conc-lean-{}", lean_taken.len() - 1),
                        CommuterRole::WallLean,
                        -1,
                        *next_slot,
                        false,
                        0.0,
                        vec![Segment::Dwell {
                            pos: p3(pos_xz),
                            yaw: yaw_toward(n[0], n[1]),
                            duration_s: 60.0,
                            pose: SubwayPose::LeanWall,
                        }],
                    )
                    .with_anchor_wall((wa, wb)),
                );
                *next_slot += 1;
            }
        }

        // 4. Concourse Standing Phone-Browsing Commuters (2–3 across unpaid waiting zones & paid concourse,
        //    holding real 3D smartphones cleanly away from gates, booths, TVMs, and stairwell mouths!).
        let mut phone_taken: Vec<[f64; 2]> = Vec::new();
        for (fi, fl) in concourse.fare_lines.iter().enumerate() {
            if phone_taken.len() >= 3 {
                break;
            }
            let unpaid_dir = [-fl.paid_dir[0], -fl.paid_dir[1]];
            let side_dir = [-fl.paid_dir[1], fl.paid_dir[0]];
            // Probe open unpaid waiting lobby and open paid concourse near each fare line.
            let probes = [
                (fl.booth.center, unpaid_dir, 4.2, side_dir, -2.6),
                (fl.booth.center, unpaid_dir, 5.2, side_dir, 1.8),
                (fl.booth.center, fl.paid_dir, 4.6, side_dir, -2.2),
                (fl.booth.center, fl.paid_dir, 5.8, side_dir, 1.6),
            ];
            let mut added_here = 0usize;
            for (pi, &(base, fwd, df, lat, dl)) in probes.iter().enumerate() {
                if added_here >= 1 && (fi > 0 || phone_taken.len() >= 2) {
                    break;
                }
                let cand = [
                    base[0] + fwd[0] * df + lat[0] * dl,
                    base[1] + fwd[1] * df + lat[1] * dl,
                ];
                if !is_safe_floor_point(built, levels, -1, cand, 0.0, 1.15, 0.75) {
                    continue;
                }
                if concourse.fare_lines.iter().any(|f| inside_booth_margin(cand, &f.booth, 0.90))
                    || all_tvms.iter().any(|t| (cand[0] - t.center[0]).hypot(cand[1] - t.center[1]) < 1.35)
                    || all_gates.iter().any(|g| (cand[0] - g.center[0]).hypot(cand[1] - g.center[1]) < 2.10)
                    || all_barriers.iter().any(|br| seg_dist_2d(cand, br.a, br.b) < 1.15)
                    || lean_taken.iter().any(|p| (p[0] - cand[0]).hypot(p[1] - cand[1]) < 1.8)
                    || phone_taken.iter().any(|p| (p[0] - cand[0]).hypot(p[1] - cand[1]) < 2.2)
                {
                    continue;
                }
                if built.ramps.iter().filter(|r| r.upper == -1 || r.lower == -1).any(|r| {
                    r.line.windows(2).any(|w| seg_dist_2d(cand, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 1.25)
                }) {
                    continue;
                }
                let look_dir = if pi % 2 == 0 { fl.paid_dir } else { unpaid_dir };
                phone_taken.push(cand);
                added_here += 1;
                routes.push(CommuterRoute::new(
                    format!("sub-conc-phone-{}", phone_taken.len() - 1),
                    CommuterRole::PhoneBrowse,
                    -1,
                    *next_slot,
                    false,
                    0.0,
                    vec![Segment::Dwell {
                        pos: p3(cand),
                        yaw: yaw_toward(look_dir[0] + side_dir[0] * 0.35, look_dir[1] + side_dir[1] * 0.35),
                        duration_s: 60.0,
                        pose: SubwayPose::PhoneBrowse,
                    }],
                ));
                *next_slot += 1;
            }
        }
    }

    routes
}

/// Choose a deterministic `phase_offset_s` near `base_phase` so static captures (`t = 0.0 s`
/// for `EO_CAPTURE_POSES` and `t = 2.0 s` for `--shots` after 120 warmup steps) never freeze
/// a concourse commuter inside a closed polycarbonate faregate leaf (`|along| < 1.50 m`).
fn pick_capture_clear_gate_phase(route: &mut CommuterRoute, gates: &[GateLayout], base_phase: f64) {
    let clear_at = |r: &CommuterRoute| -> bool {
        for t in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] {
            let p = r.sample(t).pos;
            for g in gates {
                let dx = p.x - g.center[0];
                let dz = p.z - g.center[1];
                let along = (dx * g.paid_dir[0] + dz * g.paid_dir[1]).abs();
                let across = (dx * g.across_dir[0] + dz * g.across_dir[1]).abs();
                if along < 1.55 && across < g.lane_w * 0.5 + 0.85 {
                    return false;
                }
            }
        }
        true
    };
    for step in 0..50 {
        let ph = (base_phase + step as f64 * 0.02).rem_euclid(1.0);
        route.phase_offset_s = ph * route.total_s;
        if clear_at(route) {
            return;
        }
    }
    // Fallback: guarantee at least `t = 0.0` and `t = 2.0` are strictly clear of closed leaves.
    for step in 0..100 {
        let ph = (base_phase + step as f64 * 0.01).rem_euclid(1.0);
        route.phase_offset_s = ph * route.total_s;
        let ok = [0.0, 2.0].iter().all(|&t| {
            let p = route.sample(t).pos;
            gates.iter().all(|g| {
                let dx = p.x - g.center[0];
                let dz = p.z - g.center[1];
                let along = (dx * g.paid_dir[0] + dz * g.paid_dir[1]).abs();
                let across = (dx * g.across_dir[0] + dz * g.across_dir[1]).abs();
                !(along < 1.50 && across < g.lane_w * 0.5 + 0.80)
            })
        });
        if ok {
            return;
        }
    }
}

fn ramp_ends_and_dir(r: &Ramp) -> Option<(DVec3, DVec3, [f64; 2], [f64; 2])> {
    if r.line.len() < 2 {
        return None;
    }
    let top = DVec3::from_array(r.line[0]);
    let bot = DVec3::from_array(*r.line.last()?);
    let dx = bot.x - top.x;
    let dz = bot.z - top.z;
    let len = dx.hypot(dz);
    if len < 1.0 {
        return None;
    }
    let dir = [dx / len, dz / len];
    let right = [-dir[1], dir[0]];
    Some((top, bot, dir, right))
}

fn build_interior_connector_routes(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    conveyors: &HashMap<u64, InteriorConveyorMeta>,
    esc_speed: f64,
    next_slot: &mut usize,
) -> Vec<CommuterRoute> {
    let mut routes = Vec::new();

    // Helper: extend a ramp end slightly onto its adjacent flat landing while staying on solid floor.
    let landing_pt = |end: DVec3, outward: [f64; 2], level: i32| -> DVec3 {
        for d in [1.6, 1.1, 0.6] {
            let cand = [end.x + outward[0] * d, end.z + outward[1] * d];
            if built.component(level, cand[0], cand[1]).is_some()
                && !built.lift_cores.iter().any(|(ring, _, _)| point_in_poly_or_near(cand, ring, 0.55))
            {
                return DVec3::new(cand[0], end.y, cand[1]);
            }
        }
        end
    };

    // 1. Central Concourse (-1) <-> Muni (-2) stair walker (1 commuter).
    let stairs: Vec<&Ramp> = built
        .ramps
        .iter()
        .filter(|r| r.upper == -1 && r.lower == -2 && r.kind == "steps")
        .take(1)
        .collect();
    for (si, r) in stairs.iter().enumerate() {
        let Some((top, bot, dir, right)) = ramp_ends_and_dir(r) else { continue };
        let lat = (r.width * 0.22).min(0.32);
        let shift = |p: DVec3, s: f64| DVec3::new(p.x + right[0] * s, p.y, p.z + right[1] * s);
        let top_out = landing_pt(top, [-dir[0], -dir[1]], r.upper);
        let bot_out = landing_pt(bot, dir, r.lower);
        let spd = 1.16 + si as f64 * 0.06;
        let segs = vec![
            Segment::Walk { a: shift(top_out, lat), b: shift(top, lat), speed: spd },
            Segment::Walk { a: shift(top, lat), b: shift(bot, lat), speed: spd * 0.90 },
            Segment::Walk { a: shift(bot, lat), b: shift(bot_out, lat), speed: spd },
            Segment::Dwell { pos: shift(bot_out, lat), yaw: yaw_toward(dir[0], dir[1]), duration_s: 1.6, pose: SubwayPose::Wait },
            Segment::Walk { a: shift(bot_out, lat), b: shift(bot_out, -lat), speed: spd * 0.9 },
            Segment::Walk { a: shift(bot_out, -lat), b: shift(bot, -lat), speed: spd },
            Segment::Walk { a: shift(bot, -lat), b: shift(top, -lat), speed: spd * 0.85 },
            Segment::Walk { a: shift(top, -lat), b: shift(top_out, -lat), speed: spd },
            Segment::Dwell { pos: shift(top_out, -lat), yaw: yaw_toward(-dir[0], -dir[1]), duration_s: 1.6, pose: SubwayPose::Idle },
            Segment::Walk { a: shift(top_out, -lat), b: shift(top_out, lat), speed: spd * 0.9 },
        ];
        routes.push(CommuterRoute::new(
            format!("sub-int-stair-{si}"),
            CommuterRole::InteriorStair,
            -2,
            *next_slot,
            false,
            0.22 + si as f64 * 0.43,
            segs,
        ));
        *next_slot += 1;
    }

    // 2. Paired Interior Escalator riders: 2 between Concourse (-1) <-> Muni (-2)
    //    and 2 between Muni (-2) <-> BART (-3)!
    for &(upper, lower, max_pairs) in &[(-1, -2, 2usize), (-2, -3, 2usize)] {
        let escs: Vec<&Ramp> = built
            .ramps
            .iter()
            .filter(|r| r.upper == upper && r.lower == lower && r.kind == "escalator")
            .collect();
        let mut used = vec![false; escs.len()];
        let mut added = 0usize;
        for i in 0..escs.len() {
            if used[i] || added >= max_pairs {
                break;
            }
            let Some((ti, bi, di, _)) = ramp_ends_and_dir(escs[i]) else { continue };
            // Find closest parallel companion escalator (typically ~2.7 m across).
            let mate = (i + 1..escs.len())
                .filter(|&j| !used[j])
                .filter_map(|j| {
                    let (tj, bj, dj, _) = ramp_ends_and_dir(escs[j])?;
                    let align = di[0] * dj[0] + di[1] * dj[1];
                    let sep = (ti - tj).length().max((bi - bj).length());
                    (align > 0.9 && sep < 5.0).then_some((j, sep))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(j, _)| j);
            let Some(j) = mate else { continue };
            used[i] = true;
            used[j] = true;
            // Ensure `down_r` matches positive conveyor speed if available, and `up_r` negative.
            let spd_i = conveyors.get(&escs[i].osm).map(|c| c.speed);
            let spd_j = conveyors.get(&escs[j].osm).map(|c| c.speed);
            let (down_r, up_r) = if spd_i.is_some_and(|s| s < 0.0) || spd_j.is_some_and(|s| s > 0.0) {
                (escs[j], escs[i])
            } else {
                (escs[i], escs[j])
            };
            let (Some((td, bd, dd, _)), Some((tu, bu, du, _))) = (ramp_ends_and_dir(down_r), ramp_ends_and_dir(up_r)) else {
                continue;
            };
            let td_out = landing_pt(td, [-dd[0], -dd[1]], upper);
            let bd_out = landing_pt(bd, dd, lower);
            let bu_out = landing_pt(bu, du, lower);
            let tu_out = landing_pt(tu, [-du[0], -du[1]], upper);

            // Helper: emit exact flat-top -> incline -> flat-bottom escalator segments when
            // `interior_conveyors` metadata is present, else smooth ramp chord.
            let ride_segments = |osm: u64, start: DVec3, end: DVec3, yaw: f32, pose: SubwayPose, speed: f64| -> Vec<Segment> {
                if let Some(c) = conveyors.get(&osm).filter(|c| c.s1 > c.s0 + 1.0 && c.tan > 0.1) {
                    let r = [-c.u[1], c.u[0]];
                    let pt_at = |s: f64| {
                        let y = (c.top_y - (s - c.s_top).max(0.0) * c.tan).max(c.floor_y);
                        DVec3::new(c.p[0] + c.u[0] * s + r[0] * c.x, y, c.p[1] + c.u[1] * s + r[1] * c.x)
                    };
                    let going_down = start.y >= end.y;
                    let ks = if going_down {
                        [c.s0, c.s_top, c.s_foot, c.s1]
                    } else {
                        [c.s1, c.s_foot, c.s_top, c.s0]
                    };
                    let mut out = Vec::new();
                    let p0 = pt_at(ks[0]);
                    if (p0 - start).length() > 0.15 {
                        out.push(Segment::Walk { a: start, b: p0, speed: 1.15 });
                    }
                    for w in ks.windows(2) {
                        let (pa, pb) = (pt_at(w[0]), pt_at(w[1]));
                        if (pb - pa).length() > 0.05 {
                            out.push(Segment::RideEscalator { a: pa, b: pb, speed, yaw, pose });
                        }
                    }
                    let plast = pt_at(ks[3]);
                    if (end - plast).length() > 0.15 {
                        out.push(Segment::Walk { a: plast, b: end, speed: 1.15 });
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
                vec![Segment::RideEscalator { a: start, b: end, speed, yaw, pose }]
            };

            let _ = levels;
            let spd = 1.18 + added as f64 * 0.05;
            let ride_spd = esc_speed.clamp(0.40, 0.65);
            let ride_pose = if added % 2 == 0 { SubwayPose::Idle } else { SubwayPose::PhoneBrowse };
            let mut segs = vec![Segment::Walk { a: td_out, b: td, speed: spd }];
            segs.extend(ride_segments(down_r.osm, td, bd, yaw_toward(dd[0], dd[1]), ride_pose, ride_spd));
            segs.push(Segment::Walk { a: bd, b: bd_out, speed: spd });
            segs.push(Segment::Walk { a: bd_out, b: bu_out, speed: spd * 0.92 });
            segs.push(Segment::Walk { a: bu_out, b: bu, speed: spd });
            segs.extend(ride_segments(up_r.osm, bu, tu, yaw_toward(-du[0], -du[1]), SubwayPose::Wait, ride_spd));
            segs.push(Segment::Walk { a: tu, b: tu_out, speed: spd });
            segs.push(Segment::Walk { a: tu_out, b: td_out, speed: spd * 0.92 });
            routes.push(CommuterRoute::new(
                format!("sub-int-esc-{upper}-{lower}-{added}"),
                CommuterRole::InteriorEscalator,
                lower,
                *next_slot,
                false,
                0.17 + added as f64 * 0.37 + if lower == -3 { 0.25 } else { 0.0 },
                segs,
            ));
            *next_slot += 1;
            added += 1;
        }
    }

    routes
}

/// Fallback double-sided platform bench generator matching `scale-deck-r4`'s exact
/// `PlatformBench` contract (`2.46 m x 1.12 m`, `seat_y = floor_y + 0.455`, strictly
/// clearing ramps, lift cores, and platform tactile edges) used only when running
/// against a legacy layout JSON without `concourse_infra.benches`.
fn fallback_platform_benches(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    spacing: f64,
) -> Vec<PlatformBenchLayout> {
    let mut out = Vec::new();
    let step = spacing.clamp(12.0, 20.0);
    for &level in &[-2, -3] {
        let Some(geo) = levels.get(&level) else { continue };
        let (pu0, pu1) = geo.floor_u;
        let pv = 0.5 * (geo.floor_v.0 + geo.floor_v.1);
        if !pu0.is_finite() || pu1 - pu0 < step {
            continue;
        }
        let count = ((pu1 - pu0) / step) as usize;
        let mut idx = 0usize;
        for k in 0..count {
            let uu = pu0 + step * (k as f64 + 0.75);
            let vv = pv;
            let mut ok = true;
            for &du in &[-1.45, 0.0, 1.45] {
                for &dv in &[-1.15, 0.0, 1.15] {
                    let p = geo.to_xz([uu + du, vv + dv]);
                    if !is_safe_floor_point(built, levels, level, p, 1.65, 0.90, 0.55) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            let c = geo.to_xz([uu, vv]);
            let near_ramp = built
                .ramps
                .iter()
                .filter(|r| r.upper == level || r.lower == level)
                .any(|r| {
                    r.line.windows(2).any(|w| {
                        seg_dist_2d(c, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 3.0
                    })
                });
            if near_ramp {
                continue;
            }
            let near_lift = built
                .lift_cores
                .iter()
                .any(|(ring, _, _)| point_in_poly_or_near(c, ring, 2.8));
            if near_lift {
                continue;
            }
            out.push(PlatformBenchLayout {
                id: format!("bench-L{level}-{idx}"),
                level,
                center: c,
                floor_y: geo.y,
                seat_y: geo.y + BENCH_SEAT_HEIGHT_M,
                u_axis: geo.u,
                v_axis: geo.v,
                len_u: BENCH_LEN_U_M,
                len_v: BENCH_LEN_V_M,
            });
            idx += 1;
        }
    }
    out
}

fn build_platform_routes(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    concourse: &ConcourseLayout,
    lift_cores: &[LiftCoreMeta],
    next_slot: &mut usize,
) -> Vec<CommuterRoute> {
    let mut routes = Vec::new();

    for &lvl in &[-2, -3] {
        let Some(geo) = levels.get(&lvl) else { continue };
        let y = geo.y;
        let p3 = |xz: [f64; 2]| DVec3::new(xz[0], y, xz[1]);
        let level_benches: Vec<&PlatformBenchLayout> = concourse
            .benches
            .iter()
            .filter(|b| b.level == lvl)
            .collect();
        let pv = 0.5 * (geo.floor_v.0 + geo.floor_v.1);
        let u_span = geo.floor_u.1 - geo.floor_u.0;

        // 1. Seated Platform Bench Commuters: 3–4 per platform (7 total across Muni & BART!),
        //    actually SITTING on the 0.455 m slats (`bench.center + side * 0.42 * v_axis`),
        //    mixing calm `SitBench`, `SitBenchPhone` (with real 3D smartphone!), AND smooth
        //    periodic `SitBench -> StandUp -> Walk -> SitDown` cycles!
        let target_sitters: usize = if lvl == -3 { 4 } else { 3 };
        let mut sitters_added = 0usize;
        if !level_benches.is_empty() {
            let n = level_benches.len();
            // Spread sitters evenly across distinct benches (and opposite sides if few benches exist).
            let mut picks: Vec<(usize, f64, f64)> = Vec::new();
            for s in 0..target_sitters {
                let bi = if n >= target_sitters {
                    (s * n + n / 2) / target_sitters
                } else {
                    s % n
                };
                let side = if (s + lvl.unsigned_abs() as usize) % 2 == 0 { 1.0 } else { -1.0 };
                let u_off = match s % 3 {
                    0 => -0.52,
                    1 => 0.52,
                    _ => 0.0,
                };
                picks.push((bi.min(n - 1), side, u_off));
            }
            for (si, (bi, side, u_off)) in picks.into_iter().enumerate() {
                let b = level_benches[bi];
                let clamped_u = u_off.clamp(-(b.len_u * 0.5 - 0.42), b.len_u * 0.5 - 0.42);
                let out_v = [b.v_axis[0] * side, b.v_axis[1] * side];
                let seat_xz = [
                    b.center[0] + b.u_axis[0] * clamped_u + out_v[0] * 0.42,
                    b.center[1] + b.u_axis[1] * clamped_u + out_v[1] * 0.42,
                ];
                let seat_pos = DVec3::new(seat_xz[0], b.floor_y, seat_xz[1]);
                let seat_yaw = yaw_toward(out_v[0], out_v[1]);

                // Make 1 commuter per platform perform a smooth periodic StandUp -> stroll -> SitDown cycle!
                // Phase starts at 0.0 inside a 15 s seated dwell so static captures (t = 0.0 / 2.0 s)
                // always show them seated cleanly on the bench.
                let periodic_cycle = si == 1;
                let segs = if periodic_cycle {
                    let step_out_xz = [
                        b.center[0] + b.u_axis[0] * clamped_u + out_v[0] * 1.48,
                        b.center[1] + b.u_axis[1] * clamped_u + out_v[1] * 1.48,
                    ];
                    let stroll_opt = [2.6, -2.6, 1.8, -1.8].into_iter().find_map(|du| {
                        let cand = [
                            step_out_xz[0] + b.u_axis[0] * du,
                            step_out_xz[1] + b.u_axis[1] * du,
                        ];
                        platform_segment_clear(built, levels, lvl, step_out_xz, cand, &level_benches)
                            .then_some(cand)
                    });
                    if let Some(stroll_xz) = stroll_opt {
                        let step_out = DVec3::new(step_out_xz[0], b.floor_y, step_out_xz[1]);
                        // the feet clear of the slats, where the walk begins and ends
                        let front = DVec3::new(out_v[0], 0.0, out_v[1]) * (b.len_v * 0.5 + 0.18 - 0.42).max(0.0);
                        let stand = seat_pos + front;
                        let stroll_pt = DVec3::new(stroll_xz[0], b.floor_y, stroll_xz[1]);
                        vec![
                            Segment::Dwell {
                                pos: seat_pos,
                                yaw: seat_yaw,
                                duration_s: 15.0,
                                pose: SubwayPose::SitBench,
                            },
                            Segment::Transition {
                                pos: seat_pos,
                                front,
                                yaw: seat_yaw,
                                duration_s: BENCH_STAND_UP_S,
                                pose: SubwayPose::StandUp,
                            },
                            Segment::Walk { a: stand, b: step_out, speed: 1.05 },
                            Segment::Walk { a: step_out, b: stroll_pt, speed: 1.18 },
                            Segment::Dwell {
                                pos: stroll_pt,
                                yaw: seat_yaw,
                                duration_s: 2.4,
                                pose: SubwayPose::Wait,
                            },
                            Segment::Walk { a: stroll_pt, b: step_out, speed: 1.15 },
                            Segment::Walk { a: step_out, b: stand, speed: 0.95 },
                            Segment::Transition {
                                pos: seat_pos,
                                front,
                                yaw: seat_yaw,
                                duration_s: BENCH_SIT_DOWN_S,
                                pose: SubwayPose::SitDown,
                            },
                        ]
                    } else {
                        vec![Segment::Dwell {
                            pos: seat_pos,
                            yaw: seat_yaw,
                            duration_s: 60.0,
                            pose: SubwayPose::SitBench,
                        }]
                    }
                } else {
                    let sit_pose = if si % 2 == 0 { SubwayPose::SitBenchPhone } else { SubwayPose::SitBench };
                    vec![Segment::Dwell {
                        pos: seat_pos,
                        yaw: seat_yaw,
                        duration_s: 60.0,
                        pose: sit_pose,
                    }]
                };

                routes.push(
                    CommuterRoute::new(
                        format!("sub-plat{lvl}-bench-{sitters_added}"),
                        CommuterRole::PlatformBench,
                        lvl,
                        *next_slot,
                        false,
                        0.0,
                        segs,
                    )
                    .with_bench_id(b.id.clone()),
                );
                *next_slot += 1;
                sitters_added += 1;
            }
        }

        // 2. Platform Wall-Leaning Commuters: 1 per platform (2 across Muni & BART -> 5 total
        //    with Concourse!) leaning casually against solid non-door lift-core shaft faces
        //    (or platform end walls), back cleanly ~0.18–0.24 m off the shaft face facing outward!
        let mut plat_lean_added = 0usize;
        'lift_lean: for core in lift_cores {
            if plat_lean_added >= 1 {
                break;
            }
            if y < core.y0 - 0.5 || y > core.y1 - 1.5 || core.ring.len() < 4 {
                continue;
            }
            let cx = core.ring.iter().map(|p| p[0]).sum::<f64>() / core.ring.len() as f64;
            let cz = core.ring.iter().map(|p| p[1]).sum::<f64>() / core.ring.len() as f64;
            for k in 0..core.ring.len() {
                if core.door_face == Some(k) {
                    continue;
                }
                let a = core.ring[k];
                let b = core.ring[(k + 1) % core.ring.len()];
                let dx = b[0] - a[0];
                let dz = b[1] - a[1];
                let len = dx.hypot(dz);
                if len < 1.2 {
                    continue;
                }
                let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                let mut n = [dz / len, -dx / len];
                if (mid[0] - cx) * n[0] + (mid[1] - cz) * n[1] < 0.0 {
                    n = [-n[0], -n[1]];
                }
                let lean_xz = [mid[0] + n[0] * 0.26, mid[1] + n[1] * 0.26];
                let front_xz = [mid[0] + n[0] * 0.85, mid[1] + n[1] * 0.85];
                if built.component(lvl, lean_xz[0], lean_xz[1]).is_none()
                    || built.component(lvl, front_xz[0], front_xz[1]).is_none()
                {
                    continue;
                }
                let near_track = geo
                    .track_edges
                    .iter()
                    .any(|e| seg_dist_2d(lean_xz, [e[0], e[1]], [e[2], e[3]]) < 1.45);
                if near_track || level_benches.iter().any(|bn| inside_bench_margin(lean_xz, bn, 0.70)) {
                    continue;
                }
                routes.push(
                    CommuterRoute::new(
                        format!("sub-plat{lvl}-lean-{plat_lean_added}"),
                        CommuterRole::WallLean,
                        lvl,
                        *next_slot,
                        false,
                        0.0,
                        vec![Segment::Dwell {
                            pos: p3(lean_xz),
                            yaw: yaw_toward(n[0], n[1]),
                            duration_s: 60.0,
                            pose: SubwayPose::LeanWall,
                        }],
                    )
                    .with_anchor_wall((a, b)),
                );
                *next_slot += 1;
                plat_lean_added += 1;
                break 'lift_lean;
            }
        }
        // Fallback to merged platform end walls / shaft walls if no non-door lift face qualified.
        if plat_lean_added == 0 {
            let plat_walls = merge_wall_runs(
                &geo.wall_edges.iter().chain(&geo.room_edges).copied().collect::<Vec<_>>(),
                geo,
            );
            for &(a, b) in &plat_walls {
                let dx = b[0] - a[0];
                let dz = b[1] - a[1];
                let len = dx.hypot(dz);
                if len < 2.0 {
                    continue;
                }
                let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                let n1 = [-dz / len, dx / len];
                let n2 = [dz / len, -dx / len];
                let in1 = built.component(lvl, mid[0] + n1[0] * 0.85, mid[1] + n1[1] * 0.85).is_some();
                let in2 = built.component(lvl, mid[0] + n2[0] * 0.85, mid[1] + n2[1] * 0.85).is_some();
                let n = match (in1, in2) {
                    (true, false) => n1,
                    (false, true) => n2,
                    _ => continue,
                };
                let lean_xz = [mid[0] + n[0] * 0.26, mid[1] + n[1] * 0.26];
                if built.component(lvl, lean_xz[0], lean_xz[1]).is_some()
                    && !geo.track_edges.iter().any(|te| seg_dist_2d(lean_xz, [te[0], te[1]], [te[2], te[3]]) < 1.45)
                {
                    routes.push(
                        CommuterRoute::new(
                            format!("sub-plat{lvl}-lean-0"),
                            CommuterRole::WallLean,
                            lvl,
                            *next_slot,
                            false,
                            0.0,
                            vec![Segment::Dwell {
                                pos: p3(lean_xz),
                                yaw: yaw_toward(n[0], n[1]),
                                duration_s: 60.0,
                                pose: SubwayPose::LeanWall,
                            }],
                        )
                        .with_anchor_wall((a, b)),
                    );
                    *next_slot += 1;
                    break;
                }
            }
        }

        // 3. Standing Phone-Browsing Commuters: 2 per platform (4 across Muni & BART -> 6–7
        //    total with Concourse!), holding real 3D smartphones cleanly >= 1.55 m back from
        //    tactile strips and strictly outside every bench envelope!
        let phone_probes = [
            (geo.floor_u.0 + u_span * 0.28, pv + 1.85, 1.0),
            (geo.floor_u.0 + u_span * 0.54, pv - 1.85, -1.0),
            (geo.floor_u.0 + u_span * 0.72, pv + 1.80, 1.0),
            (geo.floor_u.0 + u_span * 0.40, pv + 1.85, 1.0),
            (geo.floor_u.0 + u_span * 0.64, pv - 1.80, -1.0),
            (geo.floor_u.0 + u_span * 0.18, pv - 1.85, -1.0),
        ];
        let mut phone_added = 0usize;
        let mut phone_spots: Vec<[f64; 2]> = Vec::new();
        for &(uu, vv, side) in &phone_probes {
            if phone_added >= 2 {
                break;
            }
            let pt = geo.to_xz([uu, vv]);
            if is_safe_floor_point(built, levels, lvl, pt, 1.55, 1.0, 0.70)
                && !level_benches.iter().any(|bn| inside_bench_margin(pt, bn, 0.85))
                && !built.ramps.iter().filter(|r| r.upper == lvl || r.lower == lvl).any(|r| {
                    r.line.windows(2).any(|w| seg_dist_2d(pt, [w[0][0], w[0][2]], [w[1][0], w[1][2]]) < r.width * 0.5 + 1.10)
                })
                && phone_spots.iter().all(|p| (p[0] - pt[0]).hypot(p[1] - pt[1]) >= 4.0)
            {
                let look_track = yaw_toward(
                    geo.v[0] * side + geo.u[0] * if phone_added % 2 == 0 { 0.35 } else { -0.35 },
                    geo.v[1] * side + geo.u[1] * if phone_added % 2 == 0 { 0.35 } else { -0.35 },
                );
                phone_spots.push(pt);
                routes.push(CommuterRoute::new(
                    format!("sub-plat{lvl}-phone-{phone_added}"),
                    CommuterRole::PhoneBrowse,
                    lvl,
                    *next_slot,
                    false,
                    0.0,
                    vec![Segment::Dwell {
                        pos: p3(pt),
                        yaw: look_track,
                        duration_s: 60.0,
                        pose: SubwayPose::PhoneBrowse,
                    }],
                ));
                *next_slot += 1;
                phone_added += 1;
            }
        }

        // 4. Platform Strollers: 2 per platform (4 total across Muni & BART), strictly clear of
        //    centerline benches/seated commuters, yellow tactile strips (`>= 1.45 m`), wells, and lifts.
        let candidate_lanes = [
            (geo.floor_u.0 + u_span * 0.16, geo.floor_u.0 + u_span * 0.28, pv + 1.75),
            (geo.floor_u.0 + u_span * 0.42, geo.floor_u.0 + u_span * 0.54, pv - 1.75),
            (geo.floor_u.0 + u_span * 0.66, geo.floor_u.0 + u_span * 0.78, pv + 1.75),
            (geo.floor_u.0 + u_span * 0.30, geo.floor_u.0 + u_span * 0.40, pv + 1.65),
            (geo.floor_u.0 + u_span * 0.56, geo.floor_u.0 + u_span * 0.66, pv - 1.65),
        ];
        let mut strollers_added = 0usize;
        let max_strollers = if lvl == -3 { 2 } else { 2 };
        for (li, &(ua, ub, vv)) in candidate_lanes.iter().enumerate() {
            if strollers_added >= max_strollers {
                break;
            }
            let mut best_span: Option<(f64, f64)> = None;
            let mut cur_start: Option<f64> = None;
            let mut u_cur = ua;
            while u_cur <= ub + 1e-6 {
                let pt = geo.to_xz([u_cur, vv]);
                let ok = platform_segment_clear(built, levels, lvl, pt, pt, &level_benches)
                    && phone_spots.iter().all(|p| (p[0] - pt[0]).hypot(p[1] - pt[1]) >= 1.10);
                if ok {
                    cur_start.get_or_insert(u_cur);
                } else if let Some(s0) = cur_start.take() {
                    if u_cur - s0 >= 5.0 && best_span.is_none_or(|b| (u_cur - s0) > (b.1 - b.0)) {
                        best_span = Some((s0, u_cur - 0.5));
                    }
                }
                u_cur += 0.5;
            }
            if let Some(s0) = cur_start {
                if ub - s0 >= 5.0 && best_span.is_none_or(|b| (ub - s0) > (b.1 - b.0)) {
                    best_span = Some((s0, ub));
                }
            }
            let Some((s0, s1)) = best_span else { continue };
            let a = geo.to_xz([s0, vv]);
            let b = geo.to_xz([s1, vv]);
            if !platform_segment_clear(built, levels, lvl, a, b, &level_benches) {
                continue;
            }
            let track_side = if vv >= pv { 1.0 } else { -1.0 };
            let look_track = yaw_toward(geo.v[0] * track_side, geo.v[1] * track_side);
            let spd = 1.14 + (li % 3) as f64 * 0.06;
            let segs = vec![
                Segment::Walk { a: p3(a), b: p3(b), speed: spd },
                Segment::Dwell { pos: p3(b), yaw: look_track, duration_s: 3.2, pose: SubwayPose::Wait },
                Segment::Walk { a: p3(b), b: p3(a), speed: spd },
                Segment::Dwell { pos: p3(a), yaw: look_track, duration_s: 2.8, pose: SubwayPose::Call },
            ];
            routes.push(CommuterRoute::new(
                format!("sub-plat{lvl}-stroll-{strollers_added}"),
                CommuterRole::PlatformStroll,
                lvl,
                *next_slot,
                false,
                0.15 + strollers_added as f64 * 0.41 + if lvl == -3 { 0.19 } else { 0.0 },
                segs,
            ));
            *next_slot += 1;
            strollers_added += 1;
        }
    }

    routes
}

/// Reserve space behind both boarding strips for people waiting for a
/// train. Keep the station's walking routes free along their entire length.
fn waiting_places(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    concourse: &ConcourseLayout,
    routes: &[CommuterRoute],
) -> Vec<(Vec3, f32)> {
    let mut places = Vec::new();
    for level in [-3, -2] {
        let Some(g) = levels.get(&level) else { continue };
        let benches: Vec<_> = concourse.benches.iter().filter(|b| b.level == level).collect();
        let (lo, hi) = g.floor_u;
        for (edge, sign) in [(g.floor_v.0, -1.), (g.floor_v.1, 1.)] {
            let mut u = lo + if sign > 0. { 8. } else { 13. };
            while u < hi - 4. {
                let drift = (u * 0.81).sin();
                let p = g.to_xz([u, edge - sign * (1.68 + drift * 0.18)]);
                let conflict = routes.iter().filter(|r| r.level == level).any(|route| {
                    route.segments.iter().any(|s| match s {
                        Segment::Walk { a, b, .. } | Segment::RideEscalator { a, b, .. } =>
                            seg_dist_2d(p, [a.x, a.z], [b.x, b.z]) < 0.92,
                        Segment::Dwell { pos, .. } | Segment::Transition { pos, .. } =>
                            (p[0] - pos.x).hypot(p[1] - pos.z) < 0.92,
                    })
                });
                if !conflict && platform_segment_clear(built, levels, level, p, p, &benches) {
                    let yaw = yaw_toward(sign * g.v[0], sign * g.v[1]) + (0.45 * drift) as f32;
                    places.push((Vec3::new(p[0] as f32, g.y as f32, p[1] as f32), yaw));
                    u += 10. + 3. * drift;
                }
                u += 2.6;
            }
        }
    }
    places
}

/// (`--platform-riders`) Every waiting place at the peak hour; the trains'
/// riders leave out what the hour does not fill (trains/riders.rs).
fn peak_waiting_places(
    built: &StationBuild,
    levels: &BTreeMap<i32, LevelGeo>,
    concourse: &ConcourseLayout,
    routes: &[CommuterRoute],
) -> Vec<(Vec3, f32)> {
    let mut places: Vec<(Vec3, f32)> = Vec::new();
    for level in [-3, -2] {
        let Some(g) = levels.get(&level) else { continue };
        let benches: Vec<_> = concourse.benches.iter().filter(|b| b.level == level).collect();
        let (lo, hi) = g.floor_u;
        for (edge, sign) in [(g.floor_v.0, -1.), (g.floor_v.1, 1.)] {
            let seed = (i64::from(level) * 4 + if sign > 0. { 1 } else { 2 }) as u64;
            let mut party = 0;
            for w in eo_agents::platform_riders::edge_riders(lo + 4., hi - 4., eo_agents::platform_riders::WAITING_PER_EDGE_M, seed) {
                // never in the walkway down the middle.
                let half = 0.5 * (g.floor_v.1 - g.floor_v.0);
                let back = w.back.min(half - eo_agents::platform_riders::WALKWAY_HALF_M);
                if back < 1.5 {
                    continue;
                }
                let p = g.to_xz([w.u, edge - sign * back]);
                if !w.with_last {
                    party = places.len();
                }
                let conflict = routes.iter().filter(|r| r.level == level).any(|route| {
                    route.segments.iter().any(|s| match s {
                        Segment::Walk { a, b, .. } | Segment::RideEscalator { a, b, .. } => seg_dist_2d(p, [a.x, a.z], [b.x, b.z]) < 0.6,
                        Segment::Dwell { pos, .. } | Segment::Transition { pos, .. } => (p[0] - pos.x).hypot(p[1] - pos.z) < 0.8,
                    })
                }) || places.iter().enumerate().any(|(i, (q, _))| {
                    // a party stands together; strangers keep 1.6 m.
                    let near = if w.with_last && i >= party { 0.5 } else { 1.6 };
                    (p[0] - f64::from(q.x)).hypot(p[1] - f64::from(q.z)) < near && (f64::from(q.y) - g.y).abs() < 1.0
                });
                if conflict || !platform_segment_clear(built, levels, level, p, p, &benches) {
                    continue;
                }
                // square-on to the track, then turned: `off` in the (u, v) frame.
                let (s, c) = w.off.sin_cos();
                let (dx, dz) = (sign * g.v[0] * c + g.u[0] * s, sign * g.v[1] * c + g.u[1] * s);
                places.push((Vec3::new(p[0] as f32, g.y as f32, p[1] as f32), yaw_toward(dx, dz)));
            }
        }
        // ... and a rider or two waiting by each bench, out of the walkway.
        let mid = 0.5 * (g.floor_v.0 + g.floor_v.1);
        for (i, b) in benches.iter().enumerate() {
            for end in [-1.0, 1.0] {
                if (i + usize::from(end > 0.0) + level.unsigned_abs() as usize) % 2 == 0 {
                    continue;
                }
                let reach = 0.5 * b.len_u + 0.85;
                let p = [b.center[0] + b.u_axis[0] * end * reach, b.center[1] + b.u_axis[1] * end * reach];
                let taken = places.iter().any(|(q, _)| (p[0] - f64::from(q.x)).hypot(p[1] - f64::from(q.z)) < 1.6 && (f64::from(q.y) - g.y).abs() < 1.0);
                if taken || !platform_segment_clear(built, levels, level, p, p, &benches) {
                    continue;
                }
                // toward the track on its own side of the middle.
                let side = if g.to_uv(b.center)[1] + 0.01 * end >= mid { 1.0 } else { -1.0 };
                places.push((Vec3::new(p[0] as f32, g.y as f32, p[1] as f32), yaw_toward(side * g.v[0], side * g.v[1])));
            }
        }
    }
    places
}

/// Build Embarcadero Station's complete deterministic commuter roster + concourse layout.
pub fn build_embarcadero_roster(street_y: &dyn Fn(f64, f64) -> f64) -> Result<SubwayRoster> {
    let dims = eo_landmarks::subway::dimensions()?;
    let station = eo_landmarks::subway::station(crate::station::STATION)?;
    let built = eo_landmarks::subway_deck::build(station, dims, street_y)?;
    Ok(build_roster_from_station(&built, dims))
}

pub fn build_roster_from_station(
    built: &StationBuild,
    dims: &eo_landmarks::subway::Dimensions,
) -> SubwayRoster {
    let layout = built.layout();
    let levels = parse_levels_from_layout(&layout);
    let conveyors = parse_interior_conveyors(&layout);
    let lift_cores = parse_lift_cores(&layout);
    let esc_speed = dims.get("escalatorSpeed").unwrap_or(0.50);
    let spacing = dims.get("platformTrashSpacing").unwrap_or(18.0);
    let concourse = ConcourseLayout::from_station_build(built, &layout, &levels, spacing);

    let center_xz = if built.outline.is_empty() {
        let raw = station_center_raw();
        let k = eo_data::groundscale::scale();
        [raw[0] * k, raw[1] * k]
    } else {
        let s = built.outline.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
        [s[0] / built.outline.len() as f64, s[1] / built.outline.len() as f64]
    };

    let mut next_slot = 0usize;
    let mut routes = Vec::with_capacity(42);
    routes.extend(build_concourse_and_agent_routes(built, &levels, &concourse, &mut next_slot));
    routes.extend(build_well_routes(built, &levels, esc_speed, &mut next_slot, false));
    routes.extend(build_interior_connector_routes(built, &levels, &conveyors, esc_speed, &mut next_slot));
    routes.extend(build_platform_routes(built, &levels, &concourse, &lift_cores, &mut next_slot));

    let rail_waiters = if crate::trains::riders_enabled() && crate::trains::platform_riders() {
        peak_waiting_places(built, &levels, &concourse, &routes)
    } else if crate::trains::riders_enabled() {
        waiting_places(built, &levels, &concourse, &routes)
    } else {
        vec![]
    };
    SubwayRoster { rail_datum: eo_landmarks::trains::Datum::from_deck(built), rail_wells: built.wells.clone(), rail_waiters, rail_ramps: built.ramps.clone(), center_xz, concourse, lift_cores, routes, start_clear: Default::default() }
}

// ---------------------------------------------------------------------------
// Smooth Contextual Hold-W / Hold-S Platform Bench Sitting State Machine
// ---------------------------------------------------------------------------

/// High-level phase of the player's smooth bench-sitting controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchSitPhase {
    Standing,
    Approaching,
    SittingDown,
    Seated,
    StandingUp,
}

/// Skeletal pose snapshot forwarded from `SubwayLife` -> `play.rs` -> `PlayerVisual`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PlayerBenchPose {
    #[default]
    None,
    /// Non-looping `SitDown` transition (`0.0..=1.0`, monotonic).
    SittingDown { progress: f32 },
    /// Calm seated idle on a `0.455 m` platform bench (`SitBench`).
    Seated,
    /// Non-looping `StandUp` transition (`0.0..=1.0`, monotonic).
    StandingUp { progress: f32 },
}

/// Per-frame player pose & movement input for `SubwayLife::step_bench_sit`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BenchSitInput {
    pub feet: DVec3,
    /// Camera look yaw (radians, `forward = (yaw.sin(), 0, yaw.cos())`).
    pub look_yaw: f64,
    /// Character body facing yaw (radians).
    pub facing_yaw: f64,
    /// Forward/back stick/key axis (`+1.0` = W held, `-1.0` = S held).
    pub move_y: f64,
    /// True if W was newly tapped this frame.
    pub w_just_pressed: bool,
    /// True if Jump was newly tapped this frame (also stands up smoothly).
    pub jump_pressed: bool,
    /// True when on foot, not flying, not in photo mode, not in car access, not riding a lift, not in kiosk UI.
    pub eligible: bool,
}

/// Output of one `BenchSitState::step` tick, applied to `Player`, `CameraView`, and `PlayerVisual`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BenchSitStep {
    /// True during `Approaching`, `SittingDown`, `Seated`, `StandingUp` (pauses normal walking physics).
    pub controls_locked: bool,
    /// Smoothly positions player feet during scripted sit/stand transitions.
    pub feet_override: Option<DVec3>,
    /// Smoothly rotates character body yaw to face outward from the bench.
    pub facing_yaw_override: Option<f64>,
    /// Gently turns 1st-person look yaw outward during `Approaching` when sitting via Hold-W.
    pub look_yaw_override: Option<f64>,
    /// Smooth camera eye drop in metres (`0.0..=0.44`).
    pub camera_drop_m: f64,
    /// Gentle 1st-person eye setback over the seat slats while sitting (`DVec3::ZERO` when standing).
    pub eye_seat_offset: DVec3,
    /// Skeletal pose for 3rd-person / photo-mode `PlayerVisual`.
    pub visual_pose: PlayerBenchPose,
}

#[derive(Clone, Debug)]
enum BenchSitInternal {
    Standing {
        hold_timer: f64,
    },
    Approaching {
        t: f64,
        start_feet: DVec3,
        seat_feet: DVec3,
        exit_feet: DVec3,
        outward: [f64; 2],
        start_facing_yaw: f64,
        start_look_yaw: f64,
        outward_yaw: f64,
        turn_look_to_outward: bool,
    },
    SittingDown {
        t: f64,
        seat_feet: DVec3,
        exit_feet: DVec3,
        outward: [f64; 2],
        outward_yaw: f64,
    },
    Seated {
        elapsed_s: f64,
        saw_w_release: bool,
        seat_feet: DVec3,
        exit_feet: DVec3,
        outward: [f64; 2],
        outward_yaw: f64,
    },
    StandingUp {
        t: f64,
        seat_feet: DVec3,
        exit_feet: DVec3,
        outward: [f64; 2],
        outward_yaw: f64,
    },
}

/// Smooth contextual Hold-W / Hold-S bench sitting state machine.
#[derive(Clone, Debug)]
pub struct BenchSitState {
    inner: BenchSitInternal,
    hint: Option<(String, String)>,
    last_camera_drop_m: f64,
}

impl Default for BenchSitState {
    fn default() -> Self {
        Self {
            inner: BenchSitInternal::Standing { hold_timer: 0.0 },
            hint: None,
            last_camera_drop_m: 0.0,
        }
    }
}

impl BenchSitState {
    pub fn phase(&self) -> BenchSitPhase {
        match self.inner {
            BenchSitInternal::Standing { .. } => BenchSitPhase::Standing,
            BenchSitInternal::Approaching { .. } => BenchSitPhase::Approaching,
            BenchSitInternal::SittingDown { .. } => BenchSitPhase::SittingDown,
            BenchSitInternal::Seated { .. } => BenchSitPhase::Seated,
            BenchSitInternal::StandingUp { .. } => BenchSitPhase::StandingUp,
        }
    }

    pub fn is_active(&self) -> bool {
        self.phase() != BenchSitPhase::Standing
    }

    #[allow(dead_code)]
    pub fn camera_drop_m(&self) -> f64 {
        self.last_camera_drop_m
    }

    pub fn prompt(&self) -> Option<(String, String)> {
        self.hint.clone()
    }

    pub fn cancel(&mut self) {
        self.inner = BenchSitInternal::Standing { hold_timer: 0.0 };
        self.hint = None;
        self.last_camera_drop_m = 0.0;
    }

    /// Advance the bench sitting state machine by `dt` seconds.
    pub fn step(&mut self, dt: f64, input: BenchSitInput, benches: &[PlatformBenchLayout]) -> BenchSitStep {
        let dt = dt.max(0.0);
        if !input.eligible {
            self.cancel();
            return BenchSitStep::default();
        }

        match &mut self.inner {
            BenchSitInternal::Standing { hold_timer } => {
                self.last_camera_drop_m = 0.0;
                // Find the nearest Muni/BART bench seating edge within `BENCH_DETECT_M` (1.05 m).
                let mut best: Option<(&PlatformBenchLayout, f64, f64, f64)> = None;
                for b in benches {
                    if (input.feet.y - b.floor_y).abs() > 0.85 {
                        continue;
                    }
                    let dx = input.feet.x - b.center[0];
                    let dz = input.feet.z - b.center[1];
                    let u = dx * b.u_axis[0] + dz * b.u_axis[1];
                    let v = dx * b.v_axis[0] + dz * b.v_axis[1];
                    let half_u = b.len_u * 0.5;
                    let half_v = b.len_v * 0.5;
                    // Stay along the front (+v) or back (-v) seating faces, not narrow endcaps.
                    if u.abs() > half_u + 0.25 || v.abs() < half_v * 0.45 {
                        continue;
                    }
                    let du = (u.abs() - (half_u - 0.12).max(0.1)).max(0.0);
                    let dv = (v.abs() - half_v).max(0.0);
                    let edge_dist = du.hypot(dv);
                    if edge_dist <= BENCH_DETECT_M && best.is_none_or(|cur| edge_dist < cur.3) {
                        let side = if v >= 0.0 { 1.0 } else { -1.0 };
                        best = Some((b, u, side, edge_dist));
                    }
                }

                if let Some((b, u, side, _)) = best {
                    let toward_bench = [-side * b.v_axis[0], -side * b.v_axis[1]];
                    let outward = [side * b.v_axis[0], side * b.v_axis[1]];
                    let look_fwd = [input.look_yaw.sin(), input.look_yaw.cos()];
                    let dot_toward = look_fwd[0] * toward_bench[0] + look_fwd[1] * toward_bench[1];
                    let facing_toward = dot_toward > 0.20;
                    let backing_toward = dot_toward < -0.20;

                    if facing_toward || backing_toward {
                        self.hint = Some(("W/S".into(), "Hold W or S to Sit on Bench".into()));
                        let pushing = (facing_toward && input.move_y > 0.45)
                            || (backing_toward && input.move_y < -0.45);
                        if pushing {
                            *hold_timer += dt;
                            if *hold_timer >= BENCH_HOLD_TRIGGER_S {
                                let clamped_u = u.clamp(-(b.len_u * 0.5 - 0.38), b.len_u * 0.5 - 0.38);
                                let seat_feet = DVec3::new(
                                    b.center[0] + outward[0] * BENCH_SEAT_EDGE_OFFSET_M + b.u_axis[0] * clamped_u,
                                    b.floor_y,
                                    b.center[1] + outward[1] * BENCH_SEAT_EDGE_OFFSET_M + b.u_axis[1] * clamped_u,
                                );
                                // Step clearly forward at least `0.26 m` AND outside bench collider + player capsule!
                                let exit_v = (BENCH_SEAT_EDGE_OFFSET_M + BENCH_STAND_STEP_OUT_M)
                                    .max(b.len_v * 0.5 + 0.38);
                                let exit_feet = DVec3::new(
                                    b.center[0] + outward[0] * exit_v + b.u_axis[0] * clamped_u,
                                    b.floor_y,
                                    b.center[1] + outward[1] * exit_v + b.u_axis[1] * clamped_u,
                                );
                                let outward_yaw = outward[0].atan2(outward[1]);
                                let start_feet = DVec3::new(input.feet.x, b.floor_y, input.feet.z);
                                self.hint = None;
                                self.inner = BenchSitInternal::Approaching {
                                    t: 0.0,
                                    start_feet,
                                    seat_feet,
                                    exit_feet,
                                    outward,
                                    start_facing_yaw: input.facing_yaw,
                                    start_look_yaw: input.look_yaw,
                                    outward_yaw,
                                    turn_look_to_outward: facing_toward,
                                };
                                return BenchSitStep {
                                    controls_locked: true,
                                    feet_override: Some(start_feet),
                                    facing_yaw_override: Some(input.facing_yaw),
                                    look_yaw_override: None,
                                    camera_drop_m: 0.0,
                                    eye_seat_offset: DVec3::ZERO,
                                    visual_pose: PlayerBenchPose::None,
                                };
                            }
                        } else {
                            *hold_timer = (*hold_timer - dt * 2.5).max(0.0);
                        }
                    } else {
                        self.hint = None;
                        *hold_timer = 0.0;
                    }
                } else {
                    self.hint = None;
                    *hold_timer = 0.0;
                }
                BenchSitStep::default()
            }

            BenchSitInternal::Approaching {
                t,
                start_feet,
                seat_feet,
                exit_feet,
                outward,
                start_facing_yaw,
                start_look_yaw,
                outward_yaw,
                turn_look_to_outward,
            } => {
                *t += dt;
                let u = (*t / BENCH_APPROACH_S).clamp(0.0, 1.0);
                let s = smoothstep(u);
                let pos = start_feet.lerp(*seat_feet, s);
                let facing = lerp_angle_f64(*start_facing_yaw, *outward_yaw, s);
                let look = if *turn_look_to_outward {
                    Some(lerp_angle_f64(*start_look_yaw, *outward_yaw, s))
                } else {
                    None
                };
                self.hint = None;
                self.last_camera_drop_m = 0.0;

                let done = *t >= BENCH_APPROACH_S;
                let (sf, ef, ow, oy) = (*seat_feet, *exit_feet, *outward, *outward_yaw);
                if done {
                    self.inner = BenchSitInternal::SittingDown {
                        t: 0.0,
                        seat_feet: sf,
                        exit_feet: ef,
                        outward: ow,
                        outward_yaw: oy,
                    };
                }
                BenchSitStep {
                    controls_locked: true,
                    feet_override: Some(pos),
                    facing_yaw_override: Some(facing),
                    look_yaw_override: look,
                    camera_drop_m: 0.0,
                    eye_seat_offset: DVec3::ZERO,
                    visual_pose: PlayerBenchPose::None,
                }
            }

            BenchSitInternal::SittingDown {
                t,
                seat_feet,
                exit_feet,
                outward,
                outward_yaw,
            } => {
                *t += dt;
                let u = (*t / BENCH_SIT_DOWN_S).clamp(0.0, 1.0);
                let s = smoothstep(u);
                let drop = s * BENCH_CAMERA_DROP_M;
                self.last_camera_drop_m = drop;
                self.hint = None;
                let eye_seat_offset = DVec3::new(-outward[0] * 0.14 * s, 0.0, -outward[1] * 0.14 * s);

                let done = *t >= BENCH_SIT_DOWN_S;
                let (sf, ef, ow, oy) = (*seat_feet, *exit_feet, *outward, *outward_yaw);
                if done {
                    self.inner = BenchSitInternal::Seated {
                        elapsed_s: 0.0,
                        saw_w_release: !(input.move_y > 0.45),
                        seat_feet: sf,
                        exit_feet: ef,
                        outward: ow,
                        outward_yaw: oy,
                    };
                }
                BenchSitStep {
                    controls_locked: true,
                    feet_override: Some(sf),
                    facing_yaw_override: Some(oy),
                    look_yaw_override: None,
                    camera_drop_m: drop,
                    eye_seat_offset,
                    visual_pose: PlayerBenchPose::SittingDown { progress: u as f32 },
                }
            }

            BenchSitInternal::Seated {
                elapsed_s,
                saw_w_release,
                seat_feet,
                exit_feet,
                outward,
                outward_yaw,
            } => {
                *elapsed_s += dt;
                let w_held = input.move_y > 0.45;
                if !w_held {
                    *saw_w_release = true;
                }
                self.last_camera_drop_m = BENCH_CAMERA_DROP_M;
                self.hint = Some(("W".into(), "Press W to Stand Up".into()));
                let eye_seat_offset = DVec3::new(-outward[0] * 0.14, 0.0, -outward[1] * 0.14);

                let (sf, ef, ow, oy) = (*seat_feet, *exit_feet, *outward, *outward_yaw);
                let want_stand = *elapsed_s >= BENCH_STAND_DEBOUNCE_S
                    && (input.w_just_pressed || (*saw_w_release && w_held) || input.jump_pressed);
                if want_stand {
                    self.hint = None;
                    self.inner = BenchSitInternal::StandingUp {
                        t: 0.0,
                        seat_feet: sf,
                        exit_feet: ef,
                        outward: ow,
                        outward_yaw: oy,
                    };
                }
                BenchSitStep {
                    controls_locked: true,
                    feet_override: Some(sf),
                    facing_yaw_override: Some(oy),
                    look_yaw_override: None,
                    camera_drop_m: BENCH_CAMERA_DROP_M,
                    eye_seat_offset,
                    visual_pose: PlayerBenchPose::Seated,
                }
            }

            BenchSitInternal::StandingUp {
                t,
                seat_feet,
                exit_feet,
                outward,
                outward_yaw,
            } => {
                *t += dt;
                let u = (*t / BENCH_STAND_UP_S).clamp(0.0, 1.0);
                let s = smoothstep(u);
                let drop = (1.0 - s) * BENCH_CAMERA_DROP_M;
                self.last_camera_drop_m = drop;
                self.hint = None;

                // Rise smoothly off slats first, then step cleanly forward clear of the bench!
                let step_u = ((u - 0.35) / 0.65).clamp(0.0, 1.0);
                let pos = seat_feet.lerp(*exit_feet, smoothstep(step_u));
                let eye_seat_offset = DVec3::new(
                    -outward[0] * 0.14 * (1.0 - s),
                    0.0,
                    -outward[1] * 0.14 * (1.0 - s),
                );
                let (ef, oy) = (*exit_feet, *outward_yaw);

                if *t >= BENCH_STAND_UP_S {
                    self.last_camera_drop_m = 0.0;
                    self.inner = BenchSitInternal::Standing { hold_timer: 0.0 };
                    BenchSitStep {
                        controls_locked: false,
                        feet_override: Some(ef),
                        facing_yaw_override: Some(oy),
                        look_yaw_override: None,
                        camera_drop_m: 0.0,
                        eye_seat_offset: DVec3::ZERO,
                        visual_pose: PlayerBenchPose::None,
                    }
                } else {
                    BenchSitStep {
                        controls_locked: true,
                        feet_override: Some(pos),
                        facing_yaw_override: Some(oy),
                        look_yaw_override: None,
                        camera_drop_m: drop,
                        eye_seat_offset,
                        visual_pose: PlayerBenchPose::StandingUp { progress: u as f32 },
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Interactive Faregate Physics + Clipper Balance + Live `--play` Controller
// ---------------------------------------------------------------------------

struct GateRuntime {
    layout: GateLayout,
    level_y: f64,
    yaw: f64,
    collider: MovableBox,
    collider_open: bool,
    player_open_timer: f64,
    player_exiting_paid: bool,
    npc_open_timer: f64,
    open_frac: f32,
    last_uploaded_frac: f32,
    locked_nudge_timer: f64,
    last_uploaded_nudge: f32,
    beacon_timer: f64,
    last_beacon_pulse: f32,
    leaves: Vec<DoorLeaf>,
    beacon: Option<GateBeacon>,
}

impl GateRuntime {
    fn closed_center(&self) -> DVec3 {
        DVec3::new(
            self.layout.center[0],
            self.level_y + GATE_COLLIDER_HEIGHT_M * 0.5,
            self.layout.center[1],
        )
    }

    fn open_center(&self) -> DVec3 {
        DVec3::new(
            self.layout.center[0],
            self.level_y - GATE_COLLIDER_OPEN_DROP_M,
            self.layout.center[1],
        )
    }

    fn sync_collider(&mut self, cw: &mut CollisionWorld, want_open: bool) {
        if self.collider_open != want_open {
            self.collider_open = want_open;
            let c = if want_open { self.open_center() } else { self.closed_center() };
            self.collider.move_to(cw, c, self.yaw);
        }
    }

    fn player_in_lane(&self, feet: DVec3) -> bool {
        if (feet.y - self.level_y).abs() > 2.0 {
            return false;
        }
        let dx = feet.x - self.layout.center[0];
        let dz = feet.z - self.layout.center[1];
        let along = (dx * self.layout.paid_dir[0] + dz * self.layout.paid_dir[1]).abs();
        let across = (dx * self.layout.across_dir[0] + dz * self.layout.across_dir[1]).abs();
        along < 1.05 && across < self.layout.lane_w * 0.5 + 0.45
    }
}

/// Compact street stairwell soffit descriptor for third-person ceiling clearance checks.
#[derive(Clone, Copy, Debug)]
struct WellSoffit {
    p: [f64; 2],
    u: [f64; 2],
    r: [f64; 2],
    half: f64,
    open: f64,
    s_end: f64,
    head_y: f64,
}

/// Live `--play` controller owning Embarcadero commuters, Clipper balance & kiosk trigger,
/// automatic walk-up ticketed faregates, smooth Hold-W/S bench sitting, Rapier door
/// colliders, vertex-animated polycarbonate door leaves, and HUD prompts.
pub struct SubwayLife {
    live: Option<Vec<GateSample>>,
    roster: SubwayRoster,
    wells: Vec<WellSoffit>,
    gates: Vec<GateRuntime>,
    sim_clock_s: f64,
    pub has_clipper_card: bool,
    pub clipper_balance_cents: u32,
    /// Mirrors `has_valid_fare()` (`has_clipper_card && clipper_balance_cents >= SF_FARE_CENTS`).
    pub has_clipper_ticket: bool,
    fare_charge_cooldown_s: f64,
    toast: Option<(String, String, f64)>,
    active_prompt: Option<(String, String)>,
    bench_sit: BenchSitState,
}

/// Result of one `SubwayLife::step` tick.
pub struct StepOutput {
    /// True if `SubwayLife` handled the `E` press (TVM / Agent Booth / Faregate).
    pub consumed_interact: bool,
    /// True if pressing `E` at a Clipper TVM or Station Agent Booth should open the
    /// interactive `eo-ui` Clipper Kiosk Mini-Game overlay.
    pub open_clipper_kiosk: bool,
    /// True on the frame a player automatically tapped Clipper at an entry faregate.
    pub faregate_tapped: bool,
    /// Dirty GPU vertex spans to upload via `Renderer::write_vertices`.
    pub door_writes: Vec<(u32, Vec<Vertex>)>,
}

impl SubwayLife {
    /// Construct `SubwayLife` from the loaded `World` (before `world.scene` vertices are freed!)
    /// and register solid Rapier colliders for every Embarcadero faregate lane in `cw`.
    pub fn new(world: &crate::World, cw: &mut CollisionWorld) -> Result<Self> {
        let dims = eo_landmarks::subway::dimensions()?;
        let station = eo_landmarks::subway::station(crate::station::STATION)?;
        let built = eo_landmarks::subway_deck::build_on_terrain(station, dims, &|x, z| {
            world.elevation.sample(x, z).unwrap_or(0.0)
        })
        .context("building Embarcadero layout for SubwayLife")?;
        let roster = build_roster_from_station(&built, dims);
        let all_gates: Vec<GateLayout> = roster
            .concourse
            .fare_lines
            .iter()
            .flat_map(|fl| fl.gates.iter().cloned())
            .collect();
        let (leaves, beacons) = if !world.hero_faregate_leaves.is_empty() {
            (world.hero_faregate_leaves.clone(), world.hero_faregate_beacons.clone())
        } else {
            (
                collect_door_leaves_from_scene(
                    &world.scene,
                    &world.authored.materials,
                    world.station_objects,
                    &all_gates,
                    roster.concourse.level_y,
                ),
                Vec::new(),
            )
        };
        let wells: Vec<WellSoffit> = built
            .wells
            .iter()
            .map(|w| WellSoffit { p: w.p, u: w.u, r: w.r, half: w.half, open: w.open, s_end: w.s_end, head_y: w.head_y })
            .collect();
        let mut life = Self::from_parts_with_beacons(roster, leaves, beacons, cw);
        life.wells = wells;
        Ok(life)
    }

    /// Construct from prebuilt roster & door leaves (used both by `new` and unit/integration tests).
    pub fn from_parts(roster: SubwayRoster, leaves: Vec<DoorLeaf>, cw: &mut CollisionWorld) -> Self {
        Self::from_parts_with_beacons(roster, leaves, Vec::new(), cw)
    }

    /// Construct from prebuilt roster, polycarbonate door leaves, and animated Clipper tap beacons.
    pub fn from_parts_with_beacons(
        roster: SubwayRoster,
        mut leaves: Vec<DoorLeaf>,
        mut beacons: Vec<GateBeacon>,
        cw: &mut CollisionWorld,
    ) -> Self {
        let level_y = roster.concourse.level_y;
        let mut gates = Vec::new();
        for fl in &roster.concourse.fare_lines {
            for g in &fl.gates {
                // Align cuboid local +X along `across_dir`, local +Z along `paid_dir`.
                let yaw = (-g.across_dir[1]).atan2(g.across_dir[0]);
                let half = DVec3::new(g.lane_w * 0.5 + 0.04, GATE_COLLIDER_HEIGHT_M * 0.5, 0.08);
                let center = DVec3::new(g.center[0], level_y + GATE_COLLIDER_HEIGHT_M * 0.5, g.center[1]);
                let collider = MovableBox::new(cw, half, center, yaw);
                let mut gate_leaves = Vec::new();
                let mut i = 0;
                while i < leaves.len() {
                    if leaves[i].gate_id == g.id {
                        gate_leaves.push(leaves.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
                let beacon = beacons
                    .iter()
                    .position(|b| b.gate_id == g.id)
                    .map(|idx| beacons.swap_remove(idx));
                gates.push(GateRuntime {
                    layout: g.clone(),
                    level_y,
                    yaw,
                    collider,
                    collider_open: false,
                    player_open_timer: 0.0,
                    player_exiting_paid: false,
                    npc_open_timer: 0.0,
                    open_frac: 0.0,
                    last_uploaded_frac: 0.0,
                    locked_nudge_timer: 0.0,
                    last_uploaded_nudge: 0.0,
                    beacon_timer: 0.0,
                    last_beacon_pulse: 0.0,
                    leaves: gate_leaves,
                    beacon,
                });
            }
        }
        Self {
            roster,
            wells: Vec::new(),
            gates,
            sim_clock_s: 0.0,
            live: None,
            has_clipper_card: false,
            clipper_balance_cents: 0,
            has_clipper_ticket: false,
            fare_charge_cooldown_s: 0.0,
            toast: None,
            active_prompt: None,
            bench_sit: BenchSitState::default(),
        }
    }

    /// True if the player holds a Clipper card with at least one SF fare (`>= $2.40`).
    pub fn has_valid_fare(&self) -> bool {
        self.has_clipper_card && self.clipper_balance_cents >= SF_FARE_CENTS
    }

    /// Credit balance after completing the interactive Clipper Kiosk Mini-Game.
    pub fn credit_clipper(&mut self, added_cents: u32, new_card: bool) {
        if new_card || added_cents > 0 {
            self.has_clipper_card = true;
        }
        self.clipper_balance_cents = self.clipper_balance_cents.saturating_add(added_cents);
        self.has_clipper_ticket = self.has_valid_fare();
        let added_dollars = added_cents as f64 / 100.0;
        let bal_dollars = self.clipper_balance_cents as f64 / 100.0;
        let msg = format!("Clipper Loaded +${added_dollars:.2} (Bal ${bal_dollars:.2}) — Walk Through Any Faregate");
        self.toast = Some(("OK".into(), msg.clone(), TICKET_TOAST_S));
        self.active_prompt = Some(("OK".into(), msg));
    }

    /// Compact cyan HUD badge (e.g. `"CLIPPER  $20.00"`) shown underground in Embarcadero
    /// once the player holds a Clipper card (returns `None` on exterior SF streets).
    pub fn clipper_badge(&self, player_feet: DVec3) -> Option<String> {
        if !self.has_clipper_card || !self.is_near([player_feet.x, player_feet.z]) {
            return None;
        }
        // Only display while inside / descending into the underground station (`<= ceiling + 1.5 m`).
        if player_feet.y > self.roster.concourse.ceiling_y + 1.5 {
            return None;
        }
        Some(format!("CLIPPER  ${:.2}", self.clipper_balance_cents as f64 / 100.0))
    }

    /// Beam/soffit ceiling elevation (world metres) above `pos` when inside Embarcadero Station,
    /// used by the interior third-person camera so the lens never clips ceilings, beams, elevator
    /// cab roofs, or street stairwell roofs. Returns `None` outdoors or under an open-sky portal.
    pub fn ceiling_y_at(&self, pos: DVec3) -> Option<f64> {
        if !self.is_near([pos.x, pos.z]) {
            return None;
        }
        let c = &self.roster.concourse;
        // Inside any glass elevator shaft (central atrium core OR Market St <-> Concourse street shaft),
        // track the moving cab's roof (`CAR_HEIGHT_M = 2.35 m`) continuously across every floor!
        if let Some(core) = self.roster.lift_cores.iter().find(|core| {
            pos.y >= core.y0 - 0.5
                && pos.y <= core.y1
                && point_in_poly_or_near([pos.x, pos.z], &core.ring, 0.25)
        }) {
            return Some((pos.y + eo_landmarks::access::CAR_HEIGHT_M).min(core.y1));
        }
        // Street stairwell wells: open sky over the outdoor stair run, covered soffit past `open`.
        if pos.y > c.level_y + 0.25 {
            for w in &self.wells {
                let dx = pos.x - w.p[0];
                let dz = pos.z - w.p[1];
                let s = dx * w.u[0] + dz * w.u[1];
                let across = (dx * w.r[0] + dz * w.r[1]).abs();
                if across <= w.half + 0.85 && s >= -1.0 && s <= w.s_end + 0.75 {
                    return (s >= w.open - 0.60).then_some(w.head_y);
                }
            }
        }
        if pos.y > c.level_y + 4.25 {
            return None;
        }
        // Once rising more than 1.20 m above a lower platform (ascending an interior escalator or
        // stair through the floor opening), the rider is already inside the upper level's volume —
        // never return the lower platform's soffit (which sits below the rider near the top!).
        if pos.y > c.muni_y + 1.20 {
            // Dropped coffered concourse ceiling (4.55 m) minus beam depth (0.55 m) = 4.00 m clear under beams.
            Some((c.ceiling_y - 0.55).min(c.level_y + 4.00))
        } else if pos.y > c.bart_y + 1.20 {
            // Muni platform (-2): full structural ceiling (~4.38 m under 0.90 m levelSlab) minus 0.55 m beam depth = ~3.83 m soffit.
            Some(c.muni_y + 3.80)
        } else {
            // BART platform (-3): full structural ceiling (~4.36 m under 0.90 m levelSlab) minus 0.55 m beam depth = ~3.81 m soffit.
            Some(c.bart_y + 3.80)
        }
    }

    /// Advance the smooth contextual Hold-W / Hold-S platform bench sitting state machine.
    pub fn step_bench_sit(&mut self, dt: f64, input: BenchSitInput) -> BenchSitStep {
        if !self.is_near([input.feet.x, input.feet.z]) && !self.bench_sit.is_active() {
            return BenchSitStep::default();
        }
        self.bench_sit.step(dt, input, &self.roster.concourse.benches)
    }

    pub fn bench_sit_phase(&self) -> BenchSitPhase {
        self.bench_sit.phase()
    }

    #[allow(dead_code)]
    pub fn bench_sit_camera_drop_m(&self) -> f64 {
        self.bench_sit.camera_drop_m()
    }

    pub fn cancel_bench_sit(&mut self) {
        self.bench_sit.cancel();
    }

    #[allow(dead_code)]
    pub fn concourse(&self) -> &ConcourseLayout {
        &self.roster.concourse
    }

    #[allow(dead_code)]
    pub fn roster(&self) -> &SubwayRoster {
        &self.roster
    }

    #[allow(dead_code)]
    pub fn gate_count(&self) -> usize {
        self.gates.len()
    }

    #[allow(dead_code)]
    pub fn gate_open_frac(&self, gate_id: &str) -> Option<f32> {
        self.gates.iter().find(|g| g.layout.id == gate_id).map(|g| g.open_frac)
    }

    #[allow(dead_code)]
    pub fn gate_collider_open(&self, gate_id: &str) -> Option<bool> {
        self.gates.iter().find(|g| g.layout.id == gate_id).map(|g| g.collider_open)
    }

    /// Current contextual HUD prompt `(key_badge, message)`, if any.
    /// Priority: Seated bench stand-up > Faregate / TVM / Booth / Toast > Standing bench-sit hint.
    pub fn hud_prompt(&self) -> Option<(String, String)> {
        if self.bench_sit.phase() == BenchSitPhase::Seated {
            return self.bench_sit.prompt();
        }
        self.active_prompt.clone().or_else(|| self.bench_sit.prompt())
    }

    /// Fast O(1) distance check from Embarcadero Station center.
    pub fn is_near(&self, xz: [f64; 2]) -> bool {
        (xz[0] - self.roster.center_xz[0]).hypot(xz[1] - self.roster.center_xz[1]) <= ACTIVE_RADIUS_M
    }

    /// Emit live animated underground commuter & station-agent `GpuAgent` instances.
    /// Returns empty Vec outside `ACTIVE_RADIUS_M` (zero GPU/CPU cost elsewhere in SF).
    pub fn commuter_agents(&self, lib: &Library, focus_xz: [f64; 2]) -> Vec<GpuAgent> {
        if !self.is_near(focus_xz) || lib.meta.people_models.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.roster.commuter_count() + 12);
        self.roster.emit_agents_seen(lib, self.sim_clock_s, Some([focus_xz[0] as f32, focus_xz[1] as f32]), &mut out);
        out
    }

    pub fn set_walkers(&mut self, slots: Option<&[eo_agents::feed::WalkerSlot]>) {
        if let Some(slots) = slots {
            let live = self.live.get_or_insert_with(Vec::new);
            live.clear();
            live.extend(slots.iter().filter_map(gate_sample));
        } else {
            self.live = None;
        }
    }

    pub fn yield_to_player(&mut self, feet: DVec3, dt: f64) {
        if self.is_near([feet.x, feet.z]) {
            self.roster.yield_to_player(feet, self.sim_clock_s, dt);
        } else {
            for route in &mut self.roster.routes { route.yielding = false; }
        }
    }

    /// Step commuters, evaluate automatic walk-up faregates & Clipper TVM / Agent Booth
    /// prompts, update Rapier door colliders, and return changed faregate leaf vertex uploads.
    pub fn step(
        &mut self,
        dt: f64,
        player_feet: DVec3,
        can_interact: bool,
        interact_pressed: bool,
        cw: &mut CollisionWorld,
    ) -> StepOutput {
        let dt = dt.max(0.0);
        self.sim_clock_s += dt;
        self.fare_charge_cooldown_s = (self.fare_charge_cooldown_s - dt).max(0.0);
        if let Some((_, _, rem)) = &mut self.toast {
            *rem -= dt;
            if *rem <= 0.0 {
                self.toast = None;
            }
        }
        self.has_clipper_ticket = self.has_valid_fare();

        // Skip expensive checks if player is far away AND all gates are shut/idle.
        let player_near_station = self.is_near([player_feet.x, player_feet.z]);
        let any_gate_active = self.gates.iter().any(|g| {
            g.open_frac > 0.0
                || g.player_open_timer > 0.0
                || g.npc_open_timer > 0.0
                || g.beacon_timer > 0.0
                || g.locked_nudge_timer > 0.0
                || g.collider_open
        });
        if !player_near_station && !any_gate_active {
            self.active_prompt = None;
            return StepOutput {
                consumed_interact: false,
                open_clipper_kiosk: false,
                faregate_tapped: false,
                door_writes: Vec::new(),
            };
        }

        // 1. Evaluate nearby NPC commuters: trigger door swing + emerald Clipper confirmation beacon
        //    at the exact moment their right hand contacts the blue NFC pad (`FaregateTap` >= 0.35),
        //    and keep the doors cleanly open as they step through the lane!
        let conc_y = self.roster.concourse.level_y;
        if player_near_station {
            for s in gate_traffic(&self.roster, self.sim_clock_s, self.live.as_deref()) {
                if (s.pos.y - conc_y).abs() > 1.2 {
                    continue;
                }
                for g in &mut self.gates {
                    let d = (s.pos.x - g.layout.center[0]).hypot(s.pos.z - g.layout.center[1]);
                    if d <= GATE_NPC_TRIGGER_M {
                        if let Some(prog) = s.tap {
                            if prog >= 0.35 {
                                g.npc_open_timer = g.npc_open_timer.max(GATE_NPC_OPEN_S);
                                g.beacon_timer = g.beacon_timer.max(0.75);
                            }
                        } else {
                            g.npc_open_timer = g.npc_open_timer.max(GATE_NPC_OPEN_S);
                        }
                    }
                }
            }
        }

        // 2. Evaluate player proximity to Faregates (automatic walk-up opening!), TVMs, and Booths.
        let mut consumed_interact = false;
        let mut open_clipper_kiosk = false;
        let mut faregate_tapped = false;
        let mut prompt: Option<(String, String)> = None;
        let on_concourse = (player_feet.y - conc_y).abs() < 2.2;

        if can_interact && on_concourse {
            // Find nearest faregate within `GATE_INTERACT_M`.
            let nearest_gate = self
                .gates
                .iter()
                .enumerate()
                .filter_map(|(idx, g)| {
                    let d = (player_feet.x - g.layout.center[0]).hypot(player_feet.z - g.layout.center[1]);
                    (d < GATE_INTERACT_M).then_some((idx, d))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));

            // Find nearest TVM within `TVM_INTERACT_M` on its front side.
            let nearest_tvm = self
                .roster
                .concourse
                .fare_lines
                .iter()
                .flat_map(|fl| fl.tvms.iter())
                .filter_map(|tvm| {
                    let dx = player_feet.x - tvm.center[0];
                    let dz = player_feet.z - tvm.center[1];
                    let d = dx.hypot(dz);
                    let front_dot = dx * tvm.front_dir[0] + dz * tvm.front_dir[1];
                    (d < TVM_INTERACT_M && front_dot > -0.35).then_some(d)
                })
                .min_by(f64::total_cmp);

            // Find nearest Station Agent Booth front window within `BOOTH_INTERACT_M`.
            let nearest_booth = self
                .roster
                .concourse
                .fare_lines
                .iter()
                .filter_map(|fl| {
                    let b = &fl.booth;
                    let half_front = ((b.front_dir[0] * b.u_axis[0] + b.front_dir[1] * b.u_axis[1]).abs() * b.len_u
                        + (b.front_dir[0] * b.v_axis[0] + b.front_dir[1] * b.v_axis[1]).abs() * b.len_v)
                        * 0.5;
                    let window_xz = [
                        b.center[0] + b.front_dir[0] * half_front,
                        b.center[1] + b.front_dir[1] * half_front,
                    ];
                    let dx = player_feet.x - window_xz[0];
                    let dz = player_feet.z - window_xz[1];
                    let d = dx.hypot(dz);
                    let front_dot = (player_feet.x - b.center[0]) * b.front_dir[0]
                        + (player_feet.z - b.center[1]) * b.front_dir[1];
                    (d < BOOTH_INTERACT_M && front_dot > 0.0).then_some(d)
                })
                .min_by(f64::total_cmp);

            if let Some((gi, gate_dist)) = nearest_gate {
                let g = &mut self.gates[gi];
                let signed_paid = (player_feet.x - g.layout.center[0]) * g.layout.paid_dir[0]
                    + (player_feet.z - g.layout.center[1]) * g.layout.paid_dir[1];
                let in_auto_range = gate_dist <= GATE_AUTO_OPEN_M;

                if signed_paid < 0.0 {
                    // UNPAID side:
                    // If this gate was opened from the paid side for an exit, keep letting the
                    // player step out without charging an entry fare!
                    if g.player_exiting_paid && g.player_open_timer > 0.0 {
                        g.player_open_timer = g.player_open_timer.max(GATE_PLAYER_HOLD_S);
                        self.fare_charge_cooldown_s = self.fare_charge_cooldown_s.max(1.2);
                    } else if g.player_open_timer > 0.0 {
                        // Already unlocked on entry — hold open smoothly while walking through!
                        if in_auto_range {
                            g.player_open_timer = g.player_open_timer.max(GATE_PLAYER_HOLD_S);
                        }
                    } else if self.has_clipper_card && self.clipper_balance_cents >= SF_FARE_CENTS {
                        // AUTOMATIC walk-up Clipper tap & door swing (`<= 1.65 m`) — zero stop-and-press-E!
                        if in_auto_range {
                            g.player_open_timer = GATE_PLAYER_OPEN_S;
                            g.player_exiting_paid = false;
                            g.beacon_timer = g.beacon_timer.max(0.85);
                            g.sync_collider(cw, true);
                            if self.fare_charge_cooldown_s <= 0.0 {
                                self.clipper_balance_cents = self.clipper_balance_cents.saturating_sub(SF_FARE_CENTS);
                                self.has_clipper_ticket = self.has_valid_fare();
                                self.fare_charge_cooldown_s = GATE_CHARGE_COOLDOWN_S;
                                faregate_tapped = true;
                                self.toast = Some((
                                    "OK".into(),
                                    format!(
                                        "Clipper Tapped -$2.40 (Bal ${:.2})",
                                        self.clipper_balance_cents as f64 / 100.0
                                    ),
                                    TICKET_TOAST_S,
                                ));
                            }
                        } else {
                            prompt = Some((
                                "OK".into(),
                                format!(
                                    "Clipper Ready (${:.2}) — Walk Through Faregate",
                                    self.clipper_balance_cents as f64 / 100.0
                                ),
                            ));
                        }
                    } else {
                        // Unticketed or insufficient balance: keep doors strictly LOCKED & SOLID
                        // with a crisp brief latch-check recoil nudge if the rider walks right up!
                        if in_auto_range && g.locked_nudge_timer <= 0.0 && gate_dist <= 1.25 {
                            g.locked_nudge_timer = 0.42;
                        }
                        prompt = Some((
                            "!".into(),
                            "Clipper Ticket Required — Use Ticket Machine [E]".into(),
                        ));
                    }
                } else {
                    // PAID side: ALWAYS automatically open cleanly on walk-up (`<= 1.65 m`) with zero charge!
                    if in_auto_range {
                        if g.player_open_timer <= 0.0 {
                            g.player_open_timer = GATE_PLAYER_OPEN_S;
                            g.player_exiting_paid = true;
                            g.beacon_timer = g.beacon_timer.max(0.75);
                            g.sync_collider(cw, true);
                        } else {
                            g.player_open_timer = g.player_open_timer.max(GATE_PLAYER_HOLD_S);
                            g.player_exiting_paid = true;
                        }
                        self.fare_charge_cooldown_s = self.fare_charge_cooldown_s.max(GATE_CHARGE_COOLDOWN_S);
                        prompt = Some(("OK".into(), "Exit Faregate — Opening".into()));
                    } else {
                        prompt = Some(("OK".into(), "Walk Up to Exit Faregate".into()));
                    }
                }
            } else if nearest_tvm.is_some()
                && nearest_booth.is_none_or(|bd| nearest_tvm.unwrap() <= bd)
            {
                let label = if !self.has_clipper_card {
                    "Buy BART / Clipper Ticket"
                } else {
                    "Reload Clipper Card"
                };
                prompt = Some(("E".into(), label.into()));
                if interact_pressed {
                    open_clipper_kiosk = true;
                    consumed_interact = true;
                }
            } else if nearest_booth.is_some() {
                let label = if !self.has_clipper_card {
                    "Ask Agent — Buy Clipper Ticket"
                } else {
                    "Reload Clipper Card"
                };
                prompt = Some(("E".into(), label.into()));
                if interact_pressed {
                    open_clipper_kiosk = true;
                    consumed_interact = true;
                }
            }
        }

        // Show 3-second confirmation banner (e.g. "Clipper Tapped -$2.40 (Bal $17.60)")
        // unless showing an unticketed "!" faregate warning.
        let is_locked_warning = prompt.as_ref().is_some_and(|(k, _)| k == "!");
        if !is_locked_warning {
            if let Some((badge, msg, _)) = &self.toast {
                prompt = Some((badge.clone(), msg.clone()));
            }
        }
        self.active_prompt = prompt;

        // 3. Advance gate timers, Rapier colliders, and polycarbonate door leaf animations.
        let mut door_writes = Vec::new();
        for g in &mut self.gates {
            if g.player_open_timer > 0.0 {
                g.player_open_timer = (g.player_open_timer - dt).max(0.0);
                // Keep gate unlocked while player is actively walking through the lane!
                if g.player_in_lane(player_feet) {
                    g.player_open_timer = g.player_open_timer.max(GATE_PLAYER_HOLD_S);
                    if g.player_exiting_paid {
                        self.fare_charge_cooldown_s = self.fare_charge_cooldown_s.max(1.2);
                    }
                }
                if g.player_open_timer <= 0.0 {
                    g.player_exiting_paid = false;
                }
            }
            if g.npc_open_timer > 0.0 {
                g.npc_open_timer = (g.npc_open_timer - dt).max(0.0);
            }
            if g.beacon_timer > 0.0 {
                g.beacon_timer = (g.beacon_timer - dt).max(0.0);
            }
            if g.locked_nudge_timer > 0.0 {
                g.locked_nudge_timer = (g.locked_nudge_timer - dt).max(0.0);
            }

            // Rapier collision ONLY unlocks for authorized player openings (never NPC piggybacking!).
            let want_collider_open = g.player_open_timer > 0.0;
            g.sync_collider(cw, want_collider_open);

            // Visual swing opens fast (`0.24 s`) for crisp BART STraffic response, closes smoothly (`0.36 s`).
            let want_visual_open = want_collider_open || g.npc_open_timer > 0.0;
            let swing_dur = if want_visual_open { GATE_OPEN_S } else { GATE_CLOSE_S };
            let delta = (dt / swing_dur) as f32 * if want_visual_open { 1.0 } else { -1.0 };
            g.open_frac = (g.open_frac + delta).clamp(0.0, 1.0);

            // Brief damped mechanical latch recoil when an unticketed rider hits a locked gate.
            let nudge_rad = if !want_visual_open && g.open_frac <= 1e-4 && g.locked_nudge_timer > 0.0 {
                let u = 1.0 - (g.locked_nudge_timer / 0.42).clamp(0.0, 1.0);
                (0.032 * (-5.0 * u).exp() * (u * std::f64::consts::TAU * 2.5).sin()) as f32
            } else {
                0.0
            };

            if (g.open_frac - g.last_uploaded_frac).abs() > 1e-4
                || (nudge_rad - g.last_uploaded_nudge).abs() > 1e-4
            {
                g.last_uploaded_frac = g.open_frac;
                g.last_uploaded_nudge = nudge_rad;
                for leaf in &g.leaves {
                    door_writes.extend(write_door_leaf_with_nudge(leaf, g.open_frac, nudge_rad));
                }
            }

            // Emerald-green optical Clipper tap-confirmation beacon pulse!
            let beacon_pulse = if g.beacon_timer > 0.0 {
                let norm = (g.beacon_timer / 0.80).clamp(0.0, 1.0) as f32;
                let wave = 0.85 + 0.15 * (self.sim_clock_s * 14.0).sin() as f32;
                (norm * wave).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if (beacon_pulse - g.last_beacon_pulse).abs() > 1e-3 {
                g.last_beacon_pulse = beacon_pulse;
                if let Some(beacon) = &g.beacon {
                    door_writes.extend(write_gate_beacon(beacon, beacon_pulse));
                }
            }
        }

        StepOutput {
            consumed_interact,
            open_clipper_kiosk,
            faregate_tapped,
            door_writes,
        }
    }
}

// ---------------------------------------------------------------------------
// Automated tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::world::{BuildingSet, CollisionWorld, GroundProvider};

    struct FlatGround(f64);
    impl GroundProvider for FlatGround {
        fn ground_y(&self, _x: f64, _z: f64) -> f64 {
            self.0
        }
    }

    #[test]
    fn faregate_door_leaf_rotates_cleanly_around_hinge_into_paid_dir() {
        let paid_dir = [1.0, 0.0];
        let across_dir = [0.0, 1.0];
        let lane_w = 0.62;
        let center = [10.0, 20.0];
        let level_y = -4.0_f32;
        let baked_tag = 24u32 << 24;
        let base_n = (eo_assets::glb::pack_normal(Vec3::X) & 0x00ff_ffff) | baked_tag;

        for side in [-1.0_f32, 1.0_f32] {
            let hinge = [
                center[0] as f32,
                level_y,
                (center[1] + across_dir[1] * f64::from(side) * lane_w * 0.5) as f32,
            ];
            let tip = [center[0] as f32, level_y + 1.0, center[1] as f32];
            let leaf = DoorLeaf {
                gate_id: "east-0".into(),
                side,
                hinge,
                swing_sign: faregate_swing_sign(paid_dir, across_dir, side),
                verts: vec![
                    (100, Vertex { pos: hinge, normal: base_n, color: 0xffff_ffff }),
                    (101, Vertex { pos: tip, normal: base_n, color: 0xffff_ffff }),
                ],
            };
            let rest_len = (Vec3::from_array(tip) - Vec3::from_array(hinge)).length();
            let writes = write_door_leaf(&leaf, 1.0);
            assert_eq!(writes.len(), 1, "contiguous vertices coalesce into one write");
            assert_eq!(writes[0].0, 100);
            let moved_hinge = Vec3::from_array(writes[0].1[0].pos);
            let moved_tip = Vec3::from_array(writes[0].1[1].pos);
            assert!((moved_hinge - Vec3::from_array(hinge)).length() < 1e-5, "hinge stays fixed");
            assert!(((moved_tip - moved_hinge).length() - rest_len).abs() < 1e-4, "rigid rotation preserves length");
            // Tip must have swung forward into +paid_dir (+X)!
            assert!(moved_tip.x - center[0] as f32 > 0.25, "side={side} tip must swing into paid_dir: {moved_tip:?}");
            // Top normal byte (BAKED_W) must be preserved!
            assert_eq!(writes[0].1[1].normal >> 24, 24, "BAKED_W tag preserved");
        }
    }

    #[test]
    fn unticketed_player_is_blocked_by_faregate_and_ticketed_tap_opens_collider_and_animates_doors() {
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("build");
        let decks = eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] });
        let mut cw = CollisionWorld::new(
            Arc::new(FlatGround(0.0)),
            Arc::new(BuildingSet::new(Vec::new(), 0.0).with_decks(decks)),
            1,
        );
        let roster = build_roster_from_station(&built, dims);
        let fl = roster.concourse.fare_lines.first().expect("fare line exists").clone();
        let gate = fl.gates.first().expect("gate exists").clone();
        let tvm = fl.tvms.first().expect("tvm exists").clone();
        let y = roster.concourse.level_y;

        // Attach a synthetic polycarbonate door leaf to verify vertex writes on opening.
        let leaf = DoorLeaf {
            gate_id: gate.id.clone(),
            side: -1.0,
            hinge: [
                (gate.center[0] - gate.across_dir[0] * gate.lane_w * 0.5) as f32,
                y as f32,
                (gate.center[1] - gate.across_dir[1] * gate.lane_w * 0.5) as f32,
            ],
            swing_sign: faregate_swing_sign(gate.paid_dir, gate.across_dir, -1.0),
            verts: vec![(
                42,
                Vertex {
                    pos: [gate.center[0] as f32, y as f32 + 1.0, gate.center[1] as f32],
                    normal: (eo_assets::glb::pack_normal(Vec3::X) & 0x00ff_ffff) | (24u32 << 24),
                    color: 0xffff_ffff,
                },
            )],
        };
        let mut life = SubwayLife::from_parts(roster, vec![leaf], &mut cw);
        cw.step_physics(); // sync Rapier broad-phase with newly inserted MovableBox colliders
        assert!(!life.has_clipper_ticket, "starts unticketed in --play");
        assert_eq!(life.gate_collider_open(&gate.id), Some(false));

        let unpaid_pos = DVec3::new(
            gate.center[0] - gate.paid_dir[0] * 1.1,
            y,
            gate.center[1] - gate.paid_dir[1] * 1.1,
        );
        let dir_paid = DVec3::new(gate.paid_dir[0], 0.0, gate.paid_dir[1]);
        let paid_yaw = gate.paid_dir[0].atan2(gate.paid_dir[1]);

        // 1. Closed faregate physically blocks BOTH a capsule sweep AND a walking Player!
        let hit_closed = cw.sphere_cast(
            unpaid_pos + DVec3::Y * 1.0,
            dir_paid,
            2.2,
            0.25,
            eo_player::character::Character::filter(),
            None,
        );
        assert!(hit_closed.is_some(), "closed faregate collider MUST block unticketed player");

        let mut walker = eo_player::Player::new(unpaid_pos + DVec3::Y * 0.05, paid_yaw);
        for _ in 0..90 {
            walker.fixed_step(&mut cw, &eo_player::StepInput { move_y: 1.0, ..Default::default() });
        }
        let blocked_signed = (walker.character.feet().x - gate.center[0]) * gate.paid_dir[0]
            + (walker.character.feet().z - gate.center[1]) * gate.paid_dir[1];
        assert!(
            blocked_signed < 0.0,
            "unticketed walking player MUST NOT cross closed faregate plane (signed_paid={blocked_signed:.3})"
        );

        // 2. Walking up unticketed at the unpaid side keeps the gate locked and shows the warning prompt.
        let out = life.step(1.0 / 60.0, unpaid_pos, true, true, &mut cw);
        assert!(!out.consumed_interact);
        assert!(!out.open_clipper_kiosk);
        assert_eq!(life.gate_collider_open(&gate.id), Some(false));
        let prompt = life.hud_prompt().expect("ticket-required prompt shown");
        assert_eq!(prompt.0, "!");
        assert_eq!(prompt.1, "Clipper Ticket Required — Use Ticket Machine [E]");

        // 3. Walk to the TVM and press E -> requests Clipper Kiosk Mini-Game overlay!
        let tvm_pos = DVec3::new(
            tvm.center[0] + tvm.front_dir[0] * (tvm.depth * 0.5 + 0.8),
            y,
            tvm.center[1] + tvm.front_dir[1] * (tvm.depth * 0.5 + 0.8),
        );
        let _ = life.step(1.0 / 60.0, tvm_pos, true, false, &mut cw);
        assert_eq!(life.hud_prompt(), Some(("E".into(), "Buy BART / Clipper Ticket".into())));
        let buy = life.step(1.0 / 60.0, tvm_pos, true, true, &mut cw);
        assert!(buy.consumed_interact);
        assert!(buy.open_clipper_kiosk, "TVM [E] opens the interactive Clipper Kiosk mini-game");

        // Completing the Clipper Kiosk mini-game credits $20.00 and shows the underground badge.
        life.credit_clipper(2000, true);
        assert!(life.has_clipper_card);
        assert!(life.has_valid_fare());
        assert_eq!(life.clipper_balance_cents, 2000);
        assert_eq!(life.clipper_badge(tvm_pos), Some("CLIPPER  $20.00".into()));
        assert_eq!(life.clipper_badge(DVec3::new(tvm_pos.x, 20.0, tvm_pos.z)), None, "no badge above ground");

        // 4. Walk back up within 1.65 m of the unpaid faregate WITHOUT pressing E ->
        //    AUTOMATICALLY taps Clipper (-$2.40 -> $17.60), unlocks collider & swings doors open!
        let tap = life.step(1.0 / 60.0, unpaid_pos, true, false, &mut cw);
        cw.step_physics();
        assert!(tap.faregate_tapped, "walk-up within 1.65 m automatically taps Clipper");
        assert_eq!(life.clipper_balance_cents, 1760, "$2.40 deducted once ($20.00 -> $17.60)");
        assert_eq!(life.clipper_badge(unpaid_pos), Some("CLIPPER  $17.60".into()));
        assert_eq!(life.gate_collider_open(&gate.id), Some(true));
        assert_eq!(
            life.hud_prompt(),
            Some(("OK".into(), "Clipper Tapped -$2.40 (Bal $17.60)".into()))
        );
        let mut saw_writes = !tap.door_writes.is_empty();
        for _ in 0..30 {
            let step = life.step(0.02, unpaid_pos, true, false, &mut cw);
            saw_writes |= !step.door_writes.is_empty();
            assert!(!step.faregate_tapped, "standing in approach must NOT double-charge");
        }
        assert_eq!(life.clipper_balance_cents, 1760, "balance unchanged during same passage");
        assert!(saw_writes, "opening faregate emits GPU vertex writes for its polycarbonate leaves");
        assert!(
            (life.gate_open_frac(&gate.id).unwrap() - 1.0).abs() < 1e-3,
            "open_frac reaches 1.0 smoothly"
        );
        let hit_open = cw.sphere_cast(
            unpaid_pos + DVec3::Y * 1.0,
            dir_paid,
            2.2,
            0.25,
            eo_player::character::Character::filter(),
            None,
        );
        assert!(hit_open.is_none(), "opened faregate collider clears the lane so player passes freely");

        // Now the ticketed Player walks straight through the opened faregate onto the paid concourse!
        for _ in 0..90 {
            walker.fixed_step(&mut cw, &eo_player::StepInput { move_y: 1.0, ..Default::default() });
        }
        let passed_signed = (walker.character.feet().x - gate.center[0]) * gate.paid_dir[0]
            + (walker.character.feet().z - gate.center[1]) * gate.paid_dir[1];
        assert!(
            passed_signed > 0.6,
            "ticketed walking player MUST pass cleanly through opened faregate into paid zone (signed_paid={passed_signed:.3})"
        );

        // 5. After walking well away for > 4.5 s, gate closes and re-locks.
        let away = DVec3::new(gate.center[0] + gate.paid_dir[0] * 5.0, y, gate.center[1] + gate.paid_dir[1] * 5.0);
        for _ in 0..25 {
            life.step(0.25, away, true, false, &mut cw);
        }
        cw.step_physics();
        assert_eq!(life.gate_collider_open(&gate.id), Some(false), "gate re-locks after timer expires");
        assert!(life.gate_open_frac(&gate.id).unwrap() < 1e-3, "door leaf swings shut cleanly");

        // 6. Paid-side walk-up exit works AUTOMATICALLY even with $0 balance (and never double-charges!).
        life.clipper_balance_cents = 0;
        life.has_clipper_card = false;
        life.has_clipper_ticket = false;
        let paid_pos = DVec3::new(
            gate.center[0] + gate.paid_dir[0] * 1.1,
            y,
            gate.center[1] + gate.paid_dir[1] * 1.1,
        );
        let exit = life.step(1.0 / 60.0, paid_pos, true, false, &mut cw);
        assert!(!exit.faregate_tapped, "paid-side exit never deducts fare");
        assert_eq!(life.gate_collider_open(&gate.id), Some(true), "paid-side walk-up automatically opens gate");
        // Stepping across to the unpaid side while exiting must NOT charge even if balance > $2.40!
        life.has_clipper_card = true;
        life.clipper_balance_cents = 1000;
        let _ = life.step(0.05, unpaid_pos, true, false, &mut cw);
        assert_eq!(life.clipper_balance_cents, 1000, "stepping out to unpaid side after paid exit must NOT charge");
    }

    #[test]
    fn train_waiters_keep_both_embarcadero_platforms_clear_along_the_track() {
        let dims = eo_landmarks::subway::dimensions().unwrap();
        let station = eo_landmarks::subway::station(crate::station::STATION).unwrap();
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.).unwrap();
        let roster = build_roster_from_station(&built, dims);
        let levels = parse_levels_from_layout(&built.layout());
        let waiting = waiting_places(&built, &levels, &roster.concourse, &roster.routes);
        for level in [-2, -3] {
            let g = &levels[&level];
            let mut n = 0;
            for &(pos, yaw) in &waiting {
                if (pos.y as f64 - g.y).abs() > 0.01 { continue }
                let p = [pos.x as f64, pos.z as f64];
                assert!(yaw.is_finite() && built.component(level, p[0], p[1]).is_some());
                assert!(g.track_edges.iter().all(|e| seg_dist_2d(p, [e[0], e[1]], [e[2], e[3]]) > 1.44));
                n += 1;
            }
            assert!(n >= 2, "only {n} usable waiting places at level {level}");
        }
    }

    /// Who is inside a platform bench sits on it (or is sitting down or getting up).
    #[test]
    fn nobody_stands_or_walks_inside_a_platform_bench() {
        let roster = build_embarcadero_roster(&|_, _| 0.).unwrap();
        let benches = &roster.concourse.benches;
        assert!(benches.len() >= 4, "{} benches", benches.len());
        let inside = |p: DVec3| benches.iter().find(|b| (p.y - b.floor_y).abs() < 0.6 && inside_bench_margin([p.x, p.z], b, 0.05));
        let mut wrong = std::collections::BTreeMap::<String, (usize, String)>::new();
        for (i, r) in roster.routes.iter().enumerate() {
            for k in 0..1200 {
                let q = r.sample(k as f64 * 0.5);
                let sits = matches!(q.pose, SubwayPose::SitBench | SubwayPose::SitBenchPhone | SubwayPose::SitDown | SubwayPose::StandUp) && q.speed_mps <= 0.1;
                if let (false, Some(b)) = (sits, inside(q.pos)) {
                    let e = wrong.entry(format!("route {i} {}", r.tag)).or_insert((0, format!("{:?} at {:.2} m/s in {} at {:?}", q.pose, q.speed_mps, b.id, q.pos)));
                    e.0 += 1;
                }
            }
        }
        for (pos, yaw) in &roster.rail_waiters {
            if let Some(b) = inside(pos.as_dvec3()) { wrong.insert(format!("waiter {pos:?}"), (1, format!("{yaw} in {}", b.id))); }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn daily_walk_station_commuter_yields_and_resumes_on_the_same_floor() {
        let mut roster = build_embarcadero_roster(&|_, _| 0.).unwrap();
        let i = roster.routes.iter().position(|r| r.sample(0.).speed_mps > 0.1).unwrap();
        let a = roster.routes[i].sample(0.).pos;
        let b = roster.routes[i].sample(0.04).pos;
        let feet = a + (b - a).normalize() * 0.8;
        for k in 0..50 {
            roster.yield_to_player(feet, k as f64 * 0.04, 0.04);
        }
        assert!(roster.routes[i].sample(2.).pos.distance(a) < 1e-6);
        roster.yield_to_player(feet + DVec3::Y * 4., 2., 0.04);
        assert!(roster.routes[i].sample(2.04).pos.distance(b) < 1e-6);
    }

    #[test]
    fn underground_commuters_spawn_across_all_levels_with_valid_walkable_paths_and_finite_transforms() {
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("build");
        let roster = build_roster_from_station(&built, dims);

        let n = roster.commuter_count();
        assert!((34..=42).contains(&n), "expected 34..=42 Embarcadero commuters, got {n}");

        let s0 = roster.sample_all(0.0);
        let s1 = roster.sample_all(3.5);
        assert_eq!(s0.len(), n);

        // Verify all required roles exist across street, concourse, Muni (-2), and BART (-3)!
        let count_role = |r: CommuterRole| s0.iter().filter(|x| x.role == r).count();
        assert!(count_role(CommuterRole::StationAgent) >= 2, "Seated Station Agent inside each hollow booth");
        assert!(count_role(CommuterRole::StreetStair) >= 2, "Market St descending stair commuters");
        assert!(count_role(CommuterRole::StreetEscalator) >= 2, "Market St street escalator riders");
        assert!(count_role(CommuterRole::ConcourseFaregate) >= 4, "TVM/faregate concourse commuters");
        assert!(count_role(CommuterRole::InteriorStair) >= 1, "Interior stair commuters");
        assert!(count_role(CommuterRole::InteriorEscalator) >= 2, "Interior escalator riders");
        assert!(count_role(CommuterRole::PlatformStroll) >= 3, "Muni & BART platform strollers");
        assert!(count_role(CommuterRole::PlatformBench) >= 6, "6-8 seated Muni & BART bench commuters, got {}", count_role(CommuterRole::PlatformBench));
        assert!(count_role(CommuterRole::WallLean) >= 4, "4-6 wall-leaning commuters, got {}", count_role(CommuterRole::WallLean));
        assert!(count_role(CommuterRole::PhoneBrowse) >= 6, "6-8 standing phone-browsing commuters, got {}", count_role(CommuterRole::PhoneBrowse));
        assert!(s0.iter().any(|x| x.level == -1), "concourse commuters present");
        assert!(s0.iter().any(|x| x.level == -2), "Muni (-2) commuters present");
        assert!(s0.iter().any(|x| x.level == -3), "BART (-3) commuters present");

        // Verify realistic adult SF target heights (1.70..=1.88 m, mean ~1.78 m) with zero shrink!
        let mut h_sum = 0.0;
        let mut h_cnt = 0usize;
        for (i, s) in s0.iter().enumerate() {
            let female = i % 2 == 0;
            let h = npc_target_height_m(s.avatar_slot, Some(female));
            assert!((1.70..=1.88).contains(&h), "NPC height {h:.3} m must lie in 1.70..=1.88 m");
            h_sum += h;
            h_cnt += 1;
        }
        let h_mean = h_sum / h_cnt as f64;
        assert!((1.74..=1.82).contains(&h_mean), "mean NPC stature {h_mean:.3} m should be ~1.78 m");

        // Verify every sampled commuter has finite transforms & moving commuters genuinely advance!
        let mut moved = 0usize;
        for (a, b) in s0.iter().zip(&s1) {
            assert!(a.pos.is_finite() && a.yaw.is_finite() && a.speed_mps.is_finite());
            assert!(b.pos.is_finite() && b.yaw.is_finite() && b.speed_mps.is_finite());
            if (b.pos - a.pos).length() > 0.2 {
                moved += 1;
            }
        }
        assert!(moved >= 14, "expected moving commuters across stairs, escalators, gates and platforms; moved={moved}");

        // Verify seated Station Agents sit inside the hollow booth at `half_fwd - 0.72` with `SitBench`!
        for (fi, fl) in roster.concourse.fare_lines.iter().enumerate() {
            let b = &fl.booth;
            let dot_u = (b.front_dir[0] * b.u_axis[0] + b.front_dir[1] * b.u_axis[1]).abs();
            let half_fwd = if dot_u >= 0.5 { b.len_u * 0.5 } else { b.len_v * 0.5 };
            let side_ax = [b.front_dir[1], -b.front_dir[0]];
            let agent = s0
                .iter()
                .filter(|x| x.role == CommuterRole::StationAgent)
                .nth(fi)
                .expect("agent for fare line");
            assert_eq!(agent.pose, SubwayPose::SitBench, "Station Agent sits in office swivel chair");
            let dx = agent.pos.x - b.center[0];
            let dz = agent.pos.z - b.center[1];
            let fwd = dx * b.front_dir[0] + dz * b.front_dir[1];
            let side = (dx * side_ax[0] + dz * side_ax[1]).abs();
            assert!(
                fwd >= half_fwd - 0.78 && fwd <= half_fwd - 0.55 && side < 0.05,
                "agent {} must sit centered on booth swivel chair (fwd={fwd:.2}, half_fwd={half_fwd:.2}, side={side:.2})",
                fl.id
            );
        }

        // Verify seated platform bench commuters align cleanly to `concourse.benches` with mixed
        // `SitBench` + `SitBenchPhone` (3D phone!), AND verify periodic smooth `StandUp`/`SitDown`!
        let mut saw_sit_plain = false;
        let mut saw_sit_phone = false;
        for s in s0.iter().filter(|x| x.role == CommuterRole::PlatformBench) {
            assert!(s.pose.is_seated(), "bench commuter at t=0 must sit cleanly: {:?}", s.pose);
            saw_sit_plain |= s.pose == SubwayPose::SitBench;
            saw_sit_phone |= s.pose == SubwayPose::SitBenchPhone && s.holds_phone;
            let bid = s.bench_id.as_deref().expect("bench_id recorded");
            let bench = roster
                .concourse
                .benches
                .iter()
                .find(|b| b.id == bid)
                .expect("bench exists in concourse.benches");
            let dx = s.pos.x - bench.center[0];
            let dz = s.pos.z - bench.center[1];
            let u = (dx * bench.u_axis[0] + dz * bench.u_axis[1]).abs();
            let v = (dx * bench.v_axis[0] + dz * bench.v_axis[1]).abs();
            assert!(u <= bench.len_u * 0.5 - 0.30, "seated commuter stays inside armrests (u={u:.2})");
            assert!((v - 0.42).abs() < 0.05, "seated commuter feet aligned to 0.42 m seat edge (v={v:.2})");
        }
        assert!(saw_sit_plain && saw_sit_phone, "mix of calm seated and phone-browsing seated bench commuters");

        // Verify at least one bench commuter smoothly transitions through StandUp -> Walk -> SitDown over time.
        let mut saw_stand_up = false;
        let mut saw_sit_down = false;
        for step in 0..350 {
            let t = step as f64 * 0.1;
            for s in roster.sample_all(t) {
                if s.role == CommuterRole::PlatformBench {
                    if s.pose == SubwayPose::StandUp && s.transition_progress.is_some() {
                        saw_stand_up = true;
                    }
                    if s.pose == SubwayPose::SitDown && s.transition_progress.is_some() {
                        saw_sit_down = true;
                    }
                }
            }
        }
        assert!(saw_stand_up && saw_sit_down, "periodic bench commuters smoothly transition StandUp & SitDown");

        // Verify wall-leaning commuters have `LeanWall`, stand on solid floor, and sit cleanly 0.18..0.32 m off their wall!
        for s in s0.iter().filter(|x| x.role == CommuterRole::WallLean) {
            assert_eq!(s.pose, SubwayPose::LeanWall);
            assert!(
                built.component(s.level, s.pos.x, s.pos.z).is_some(),
                "wall-leaner at {:?} (L{}) must stand on solid floor",
                s.pos,
                s.level
            );
            let (wa, wb) = s.anchor_wall.expect("wall-leaner has anchor wall");
            let d = seg_dist_2d([s.pos.x, s.pos.z], wa, wb);
            assert!((0.18..=0.35).contains(&d), "wall-leaner distance {d:.3} m must clear wall cleanly");
        }

        // Verify standing phone-browsing commuters use `PhoneBrowse` + 3D phone & clear benches/tracks!
        for s in s0.iter().filter(|x| x.role == CommuterRole::PhoneBrowse) {
            assert_eq!(s.pose, SubwayPose::PhoneBrowse);
            assert!(s.holds_phone, "PhoneBrowse commuter holds real 3D smartphone");
            assert!(built.component(s.level, s.pos.x, s.pos.z).is_some());
            for bn in roster.concourse.benches.iter().filter(|b| b.level == s.level) {
                assert!(!inside_bench_margin([s.pos.x, s.pos.z], bn, 0.45), "PhoneBrowse commuter clears benches");
            }
        }

        // Verify standing/strolling platform commuters never fall onto track beds OR clip benches!
        for t in [0.0, 2.0, 4.0, 9.0, 17.0] {
            for s in roster.sample_all(t) {
                if matches!(s.role, CommuterRole::PlatformStroll | CommuterRole::PlatformWait) {
                    assert!(
                        built.component(s.level, s.pos.x, s.pos.z).is_some(),
                        "platform commuter {:?} at {:?} (t={t}) must stand on solid platform floor (level {})",
                        s.role,
                        s.pos,
                        s.level
                    );
                    for bn in roster.concourse.benches.iter().filter(|b| b.level == s.level) {
                        assert!(
                            !inside_bench_margin([s.pos.x, s.pos.z], bn, 0.40),
                            "strolling commuter {:?} must never clip bench {}",
                            s.role,
                            bn.id
                        );
                    }
                }
            }
        }

        // Verify concourse commuters keep clean pier-safe clearance from longitudinal glass barriers
        // (1.10 x 1.10 m square Carnelian granite structural piers protrude 0.55 m from barrier centerline).
        let all_barriers: Vec<&BarrierLayout> = roster.concourse.fare_lines.iter().flat_map(|fl| fl.barriers.iter()).collect();
        for s in s0.iter().filter(|x| x.level == -1 && matches!(x.role, CommuterRole::WallLean | CommuterRole::PhoneBrowse)) {
            for br in &all_barriers {
                let d = seg_dist_2d([s.pos.x, s.pos.z], br.a, br.b);
                assert!(d >= 1.15 - 1e-6, "{:?} concourse commuter too close to barrier/pier: {d:.3} m", s.role);
            }
        }

        // Verify static capture timestamps (`t = 0.0 s` and `t = 2.0 s`) never freeze a concourse
        // commuter inside a closed glass faregate leaf (`|along| < 1.45 m`).
        let all_gates: Vec<&GateLayout> = roster.concourse.fare_lines.iter().flat_map(|fl| fl.gates.iter()).collect();
        for t in [0.0, 2.0] {
            for s in roster.sample_all(t) {
                if s.role == CommuterRole::ConcourseFaregate {
                    for g in &all_gates {
                        let dx = s.pos.x - g.center[0];
                        let dz = s.pos.z - g.center[1];
                        let along = (dx * g.paid_dir[0] + dz * g.paid_dir[1]).abs();
                        let across = (dx * g.across_dir[0] + dz * g.across_dir[1]).abs();
                        assert!(
                            !(along < 1.45 && across < g.lane_w * 0.5 + 0.75),
                            "static capture t={t} commuter at along={along:.2}, across={across:.2} overlaps closed faregate {}",
                            g.id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hold_w_and_hold_s_smooth_bench_sit_state_machine() {
        let bench = PlatformBenchLayout {
            id: "bench-test-0".into(),
            level: -3,
            center: [100.0, -200.0],
            floor_y: -14.39,
            seat_y: -14.39 + BENCH_SEAT_HEIGHT_M,
            u_axis: [1.0, 0.0],
            v_axis: [0.0, 1.0],
            len_u: BENCH_LEN_U_M,
            len_v: BENCH_LEN_V_M,
        };
        let benches = [bench.clone()];

        // --- Scenario A: Facing the bench on the +v side and HOLDING W (0.35 s) ---
        let mut sm = BenchSitState::default();
        let start_feet = DVec3::new(100.2, bench.floor_y, -200.0 + 0.92);
        // Facing -Z (toward bench from +v side): yaw = PI -> sin(PI)=0, cos(PI)=-1.
        let toward_yaw = std::f64::consts::PI;
        let outward_yaw = 0.0; // +Z outward from bench

        // Standing near edge shows W/S hint.
        let s0 = sm.step(
            0.05,
            BenchSitInput {
                feet: start_feet,
                look_yaw: toward_yaw,
                facing_yaw: toward_yaw,
                move_y: 0.0,
                eligible: true,
                ..Default::default()
            },
            &benches,
        );
        assert!(!s0.controls_locked);
        assert_eq!(sm.phase(), BenchSitPhase::Standing);
        assert_eq!(sm.prompt(), Some(("W/S".into(), "Hold W or S to Sit on Bench".into())));

        // Hold W continuously for 0.35 s -> enters Approaching smoothly!
        for _ in 0..8 {
            sm.step(
                0.05,
                BenchSitInput {
                    feet: start_feet,
                    look_yaw: toward_yaw,
                    facing_yaw: toward_yaw,
                    move_y: 1.0,
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
        }
        assert_eq!(sm.phase(), BenchSitPhase::Approaching, "0.35 s Hold-W triggers Approaching");

        // Advance Approaching (0.40 s) -> enters SittingDown with outward facing & seat-edge feet!
        let mut last_step = BenchSitStep::default();
        for _ in 0..9 {
            last_step = sm.step(
                0.05,
                BenchSitInput {
                    feet: start_feet,
                    look_yaw: toward_yaw,
                    facing_yaw: toward_yaw,
                    move_y: 1.0, // even if W stays held lazily!
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
        }
        assert_eq!(sm.phase(), BenchSitPhase::SittingDown);
        let seat_pos = last_step.feet_override.expect("approaching positions feet");
        assert!((seat_pos.z - (-200.0 + BENCH_SEAT_EDGE_OFFSET_M)).abs() < 0.03, "aligned to seat edge: {seat_pos:?}");

        // Advance SittingDown (0.70 s) -> camera drop & pose progress MUST increase monotonically!
        let mut prev_drop = -1.0_f64;
        let mut prev_prog = -1.0_f32;
        for _ in 0..14 {
            let st = sm.step(
                0.05,
                BenchSitInput {
                    feet: seat_pos,
                    look_yaw: outward_yaw,
                    facing_yaw: outward_yaw,
                    move_y: 1.0, // still holding W from sit trigger
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
            assert!(st.controls_locked);
            assert!(st.camera_drop_m >= prev_drop - 1e-9, "camera_drop_m monotonic during SittingDown");
            prev_drop = st.camera_drop_m;
            if let PlayerBenchPose::SittingDown { progress } = st.visual_pose {
                assert!(progress >= prev_prog - 1e-6, "SitDown progress monotonic");
                prev_prog = progress;
            }
        }
        assert_eq!(sm.phase(), BenchSitPhase::Seated);
        assert!((prev_drop - BENCH_CAMERA_DROP_M).abs() < 1e-3, "reaches 0.44 m seated camera drop");

        // Holding W continuously without releasing (even past 0.25 s) must NOT immediately stand up!
        for _ in 0..8 {
            let st = sm.step(
                0.05,
                BenchSitInput {
                    feet: seat_pos,
                    look_yaw: outward_yaw,
                    facing_yaw: outward_yaw,
                    move_y: 1.0,
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
            assert_eq!(st.visual_pose, PlayerBenchPose::Seated);
        }
        assert_eq!(sm.phase(), BenchSitPhase::Seated, "still seated until W released & pressed again");
        assert_eq!(sm.prompt(), Some(("W".into(), "Press W to Stand Up".into())));

        // Release W, then press W again -> transitions smoothly into StandingUp!
        let _ = sm.step(
            0.05,
            BenchSitInput {
                feet: seat_pos,
                look_yaw: outward_yaw,
                facing_yaw: outward_yaw,
                move_y: 0.0,
                eligible: true,
                ..Default::default()
            },
            &benches,
        );
        let _ = sm.step(
            0.05,
            BenchSitInput {
                feet: seat_pos,
                look_yaw: outward_yaw,
                facing_yaw: outward_yaw,
                move_y: 1.0,
                w_just_pressed: true,
                eligible: true,
                ..Default::default()
            },
            &benches,
        );
        assert_eq!(sm.phase(), BenchSitPhase::StandingUp);

        // Advance StandingUp (0.65 s) -> camera drop decreases monotonically to 0 and steps clear!
        let mut prev_up_drop = BENCH_CAMERA_DROP_M + 1.0;
        let mut prev_up_prog = -1.0_f32;
        let mut exit_pos = seat_pos;
        for _ in 0..14 {
            let st = sm.step(
                0.05,
                BenchSitInput {
                    feet: seat_pos,
                    look_yaw: outward_yaw,
                    facing_yaw: outward_yaw,
                    move_y: 0.0,
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
            assert!(st.camera_drop_m <= prev_up_drop + 1e-9, "camera_drop_m monotonically decreases during StandingUp");
            prev_up_drop = st.camera_drop_m;
            if let PlayerBenchPose::StandingUp { progress } = st.visual_pose {
                assert!(progress >= prev_up_prog - 1e-6, "StandUp progress monotonic");
                prev_up_prog = progress;
            }
            if let Some(p) = st.feet_override {
                exit_pos = p;
            }
        }
        assert_eq!(sm.phase(), BenchSitPhase::Standing);
        assert!(prev_up_drop < 1e-6, "camera drop returns smoothly to 0.0");
        assert!(
            exit_pos.z - seat_pos.z >= BENCH_STAND_STEP_OUT_M - 1e-4,
            "standing up steps >= 0.26 m forward clear of bench (delta={:.3})",
            exit_pos.z - seat_pos.z
        );

        // --- Scenario B: Back to the bench (facing outward +Z) and HOLDING S (0.35 s) ---
        let mut sm_s = BenchSitState::default();
        for _ in 0..8 {
            sm_s.step(
                0.05,
                BenchSitInput {
                    feet: start_feet,
                    look_yaw: outward_yaw,
                    facing_yaw: outward_yaw,
                    move_y: -1.0, // holding S backing/leaning toward bench!
                    eligible: true,
                    ..Default::default()
                },
                &benches,
            );
        }
        assert_eq!(sm_s.phase(), BenchSitPhase::Approaching, "0.35 s Hold-S backing toward bench triggers sit");
    }

    #[test]
    fn active_near_gates_overhead_outside_station_radius() {
        let raw = station_center_raw();
        let k = eo_data::groundscale::scale();
        // When `--subway` is off (process default in tests), always false even at station center.
        assert!(!active_near([raw[0] * k, raw[1] * k, 0.0]));
        // Even if queried far away (Golden Gate Bridge), always false.
        assert!(!active_near([0.0, 0.0, 0.0]));
    }

    #[test]
    fn station_agent_booth_sells_tickets_and_npc_gate_swing_never_unlocks_unticketed_collider() {
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("build");
        let mut cw = CollisionWorld::new(
            Arc::new(FlatGround(0.0)),
            Arc::new(BuildingSet::new(Vec::new(), 0.0)),
            1,
        );
        let roster = build_roster_from_station(&built, dims);
        let fl = roster.concourse.fare_lines[0].clone();
        let booth = fl.booth.clone();
        let y = roster.concourse.level_y;

        // Attach synthetic door leaves to EVERY gate in fare_line[0] so NPC swings emit GPU writes.
        let leaves: Vec<DoorLeaf> = fl
            .gates
            .iter()
            .map(|g| DoorLeaf {
                gate_id: g.id.clone(),
                side: -1.0,
                hinge: [
                    (g.center[0] - g.across_dir[0] * g.lane_w * 0.5) as f32,
                    y as f32,
                    (g.center[1] - g.across_dir[1] * g.lane_w * 0.5) as f32,
                ],
                swing_sign: faregate_swing_sign(g.paid_dir, g.across_dir, -1.0),
                verts: vec![(
                    10,
                    Vertex {
                        pos: [g.center[0] as f32, y as f32 + 1.0, g.center[1] as f32],
                        normal: (eo_assets::glb::pack_normal(Vec3::X) & 0x00ff_ffff) | (24u32 << 24),
                        color: 0xffff_ffff,
                    },
                )],
            })
            .collect();
        let mut life = SubwayLife::from_parts(roster, leaves, &mut cw);

        // 1. Standing near the station while unticketed: NPCs swing faregate leaves open visually,
        //    yet EVERY gate's Rapier collider stays strictly locked (`collider_open == false`)!
        let observer = DVec3::new(fl.gates[0].center[0] - fl.paid_dir[0] * 4.5, y, fl.gates[0].center[1] - fl.paid_dir[1] * 4.5);
        let mut npc_opened_visual = false;
        for _ in 0..400 {
            let step = life.step(0.05, observer, true, false, &mut cw);
            if !step.door_writes.is_empty() {
                npc_opened_visual = true;
            }
            for g in &fl.gates {
                assert_eq!(
                    life.gate_collider_open(&g.id),
                    Some(false),
                    "NPC visual swing MUST NOT unlock Rapier collider for unticketed player"
                );
            }
        }
        assert!(npc_opened_visual, "concourse NPC commuters must visibly swing faregate doors open");

        // 2. Walk up to the Station Agent Booth front window -> ask agent to buy Clipper ticket!
        let half_front = ((booth.front_dir[0] * booth.u_axis[0] + booth.front_dir[1] * booth.u_axis[1]).abs() * booth.len_u
            + (booth.front_dir[0] * booth.v_axis[0] + booth.front_dir[1] * booth.v_axis[1]).abs() * booth.len_v)
            * 0.5;
        let booth_front = DVec3::new(
            booth.center[0] + booth.front_dir[0] * (half_front + 0.9),
            y,
            booth.center[1] + booth.front_dir[1] * (half_front + 0.9),
        );
        let _ = life.step(0.05, booth_front, true, false, &mut cw);
        assert_eq!(
            life.hud_prompt(),
            Some(("E".into(), "Ask Agent — Buy Clipper Ticket".into()))
        );
        let buy = life.step(0.05, booth_front, true, true, &mut cw);
        assert!(buy.consumed_interact);
        assert!(buy.open_clipper_kiosk, "booth [E] opens Clipper Kiosk mini-game");
        life.credit_clipper(1000, true);
        assert!(life.has_clipper_card);
        assert!(life.has_clipper_ticket);
        assert_eq!(life.clipper_balance_cents, 1000);
        assert!(
            life.hud_prompt().is_some_and(|(k, t)| k == "OK" && t.contains("+$10.00")),
            "toast confirms Clipper load"
        );
        // After the 3-second confirmation banner expires, booth offers Reload Clipper Card.
        for _ in 0..70 {
            life.step(0.05, booth_front, true, false, &mut cw);
        }
        assert_eq!(life.hud_prompt(), Some(("E".into(), "Reload Clipper Card".into())));
    }

    #[test]
    fn concourse_infra_json_schema_deserializes_cleanly() {
        let json = serde_json::json!({
            "concourse_infra": {
                "level_y": -3.85,
                "ceiling_y": 0.30,
                "muni_y": -9.13,
                "bart_y": -14.39,
                "fare_lines": [
                    {
                        "id": "east",
                        "u": -82.0,
                        "paid_dir": [0.707, -0.707],
                        "booth": {
                            "center": [2040.0, -1705.0],
                            "u_axis": [0.707, -0.707],
                            "v_axis": [0.707, 0.707],
                            "len_u": 2.25,
                            "len_v": 3.40,
                            "front_dir": [-0.707, 0.707]
                        },
                        "gates": [
                            { "id": "east-0", "center": [2038.0, -1703.0], "paid_dir": [0.707, -0.707], "across_dir": [0.707, 0.707], "lane_w": 0.86, "ada": false },
                            { "id": "east-1", "center": [2037.0, -1702.0], "paid_dir": [0.707, -0.707], "across_dir": [0.707, 0.707], "lane_w": 1.07, "ada": true }
                        ],
                        "barriers": [
                            { "a": [2035.0, -1700.0], "b": [2036.0, -1701.0], "height": 1.85 }
                        ],
                        "tvms": [
                            { "id": "east-tvm-0", "center": [2044.0, -1709.0], "front_dir": [-0.707, 0.707], "width": 0.86, "depth": 0.62 }
                        ]
                    }
                ],
                "benches": [
                    {
                        "id": "bench-L-3-0",
                        "level": -3,
                        "center": [2000.0, -1650.0],
                        "floor_y": -14.39,
                        "seat_y": -13.935,
                        "u_axis": [0.707, -0.707],
                        "v_axis": [0.707, 0.707],
                        "len_u": 2.46,
                        "len_v": 1.12
                    }
                ]
            }
        });
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("build");
        let levels = parse_levels_from_layout(&built.layout());
        let parsed = ConcourseLayout::from_station_build(&built, &json, &levels, 18.0);
        assert_eq!(parsed.fare_lines.len(), 1);
        assert_eq!(parsed.fare_lines[0].id, "east");
        assert_eq!(parsed.fare_lines[0].gates.len(), 2);
        assert!(parsed.fare_lines[0].gates[1].ada);
        assert_eq!(parsed.fare_lines[0].barriers.len(), 1);
        assert_eq!(parsed.fare_lines[0].tvms.len(), 1);
        assert_eq!(parsed.benches.len(), 1);
        assert_eq!(parsed.benches[0].id, "bench-L-3-0");
        assert_eq!(parsed.benches[0].level, -3);
    }

    #[test]
    fn subway_poses_and_timings_match_eo_agents_transit_families() {
        assert_eq!(SubwayPose::SitBench.to_family(), Family::SitBench);
        assert_eq!(SubwayPose::SitBenchPhone.to_family(), Family::SitBenchPhone);
        assert_eq!(SubwayPose::SitDown.to_family(), Family::SitDown);
        assert_eq!(SubwayPose::StandUp.to_family(), Family::StandUp);
        assert_eq!(SubwayPose::LeanWall.to_family(), Family::LeanWall);
        assert_eq!(SubwayPose::PhoneBrowse.to_family(), Family::PhoneBrowse);
        assert_eq!(SubwayPose::FaregateTap.to_family(), Family::FaregateTap);
        assert_eq!(SubwayPose::TvmUse.to_family(), Family::TvmUse);
        assert!(SubwayPose::PhoneBrowse.holds_phone());
        assert!(SubwayPose::SitBenchPhone.holds_phone());
        assert!(SubwayPose::FaregateTap.holds_phone());
        assert!(!SubwayPose::TvmUse.holds_phone());
        assert!(!SubwayPose::SitBench.holds_phone());
        assert!(!SubwayPose::LeanWall.holds_phone());
        assert!((BENCH_SIT_DOWN_S as f32 - eo_agents::motion::SIT_DOWN_SECONDS).abs() < 1e-4);
        assert!((BENCH_STAND_UP_S as f32 - eo_agents::motion::STAND_UP_SECONDS).abs() < 1e-4);
        assert!((BENCH_SEAT_HEIGHT_M as f32 - eo_agents::pose_edit::BENCH_SEAT_HEIGHT_M).abs() < 1e-4);

        // Verify Embarcadero concourse commuters actually perform BOTH FaregateTap & TvmUse!
        let roster = build_embarcadero_roster(&|_, _| 2.5).expect("Embarcadero roster");
        let mut saw_faregate_tap = false;
        let mut saw_tvm_use = false;
        for step in 0..400 {
            let t = step as f64 * 0.15;
            for s in roster.sample_all(t) {
                if s.role == CommuterRole::ConcourseFaregate {
                    if s.pose == SubwayPose::FaregateTap && s.transition_progress.is_some() {
                        saw_faregate_tap = true;
                    }
                    if s.pose == SubwayPose::TvmUse {
                        saw_tvm_use = true;
                    }
                }
            }
        }
        assert!(saw_faregate_tap, "concourse commuters must perform animated FaregateTap check-ins");
        assert!(saw_tvm_use, "concourse commuters must perform animated TvmUse interactions at TVMs");
    }

    #[test]
    fn ceiling_y_at_tracks_lift_core_cab_and_interlevel_escalators_smoothly() {
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("build");
        let decks = eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] });
        let mut cw = CollisionWorld::new(
            Arc::new(FlatGround(0.0)),
            Arc::new(BuildingSet::new(Vec::new(), 0.0).with_decks(decks)),
            1,
        );
        let roster = build_roster_from_station(&built, dims);
        assert!(!roster.lift_cores.is_empty(), "Embarcadero must record lift_cores on SubwayRoster");
        let core_ring = roster.lift_cores[0].ring.clone();
        let core_cx = core_ring.iter().map(|p| p[0]).sum::<f64>() / core_ring.len() as f64;
        let core_cz = core_ring.iter().map(|p| p[1]).sum::<f64>() / core_ring.len() as f64;
        let life = SubwayLife::from_parts(roster, Vec::new(), &mut cw);
        let c = life.concourse();

        // 1. Inside the central lift core shaft: ceiling tracks moving cab roof (CAR_HEIGHT_M = 2.35 m)
        //    monotonically across the entire BART (-3) -> Muni (-2) -> Concourse (-1) travel span!
        let mut prev_ceil = f64::NEG_INFINITY;
        for step in 0..=40 {
            let y = c.bart_y + (c.level_y - c.bart_y) * (step as f64 / 40.0);
            let ceil = life
                .ceiling_y_at(DVec3::new(core_cx, y, core_cz))
                .expect("lift core must report moving cab ceiling");
            let expected = (y + eo_landmarks::access::CAR_HEIGHT_M).min(c.ceiling_y);
            assert!(
                (ceil - expected).abs() < 1e-6,
                "lift core at y={y:.2}: expected cab ceiling {expected:.2}, got {ceil:.2}"
            );
            assert!(ceil >= prev_ceil - 1e-6, "lift core ceiling dropped unexpectedly: {ceil:.2} < {prev_ceil:.2}");
            prev_ceil = ceil;
        }

        // 2. Outside the lift core (interior escalators & stairs between BART -> Muni -> Concourse):
        //    ceiling_y_at must ALWAYS remain >= 2.5 m above feet (never dipping below feet near upper landings!).
        let open_xz = [core_cx + 12.0, core_cz];
        for step in 0..=60 {
            let y = c.bart_y + (c.level_y - c.bart_y) * (step as f64 / 60.0);
            let ceil = life
                .ceiling_y_at(DVec3::new(open_xz[0], y, open_xz[1]))
                .expect("underground inter-level point must report soffit ceiling");
            assert!(
                ceil >= y + 2.50,
                "inter-level ceiling_y_at({y:.2})={ceil:.2} dipped too close/below feet (headroom {:.2} m)",
                ceil - y
            );
        }
    }
}

#[cfg(test)]
mod seat_tests {
    use super::*;

    #[test]
    fn a_library_without_seated_loops_puts_no_one_on_a_bench() {
        let none = eo_agents::motion::MotionMeta::default();
        for pose in [SubwayPose::SitBench, SubwayPose::SitBenchPhone, SubwayPose::SitDown, SubwayPose::StandUp] {
            assert!(cannot_sit(&none, pose), "{pose:?}");
        }
        for pose in [SubwayPose::Idle, SubwayPose::Wait, SubwayPose::PhoneBrowse, SubwayPose::LeanWall] {
            assert!(!cannot_sit(&none, pose), "{pose:?}");
        }
    }
}
