//! (`--enterable-houses` + `--house-interior-detail`) Unified interactive controller for the
//! featured Sunset stucco-row house:
//! - Exterior front door (starts closed; bidirectional smooth swing + warm-white interior liner),
//! - All interior room doors (start closed with blocking Rapier colliders; swing smoothly open/closed),
//! - Articulated 4-panel sectional steel garage door (starts closed with blocking barrier; rolls
//!   panel-by-panel along curved L-tracks when the interior wall button is clicked or pressed),
//! - Physical wall-mounted garage opener button (tactile depression, amber/green LED, work light),
//! - Per-room wall light switches & credenza table lamps (live GPU `GpuShopLight` + bulb toggles),
//! - Interactive 1940s Sunset fireplace (flickering hearth flames, glowing embers, pulsing 2100K light),
//! - Interactive seating (bouclé sofa, curved accent chair, dining chairs) with smooth sit/stand poses,
//! - Right-arm 2-bone IK reach poses for handles, buttons, and switches.

use std::collections::BTreeSet;

use eo_agents::player_rig::{PlayerActionPose, ReachKind};
use eo_kit::house_plans::{HousePlan, Motion, Moved, OpenedBy, PartSpec, Placement, l_track_point};
use eo_render::enterable::PlanPose;
use eo_player::world::{BoxPose, CollisionWorld, GIVE_WAY_MPS, MovableBox};
use eo_player::Player;
use eo_render::scene::Vertex;
use eo_render::shop_lights::GpuShopLight;
use glam::{DQuat, DVec3, Quat, Vec3};

use crate::house_furnishings::{DynamicGarageDoor, DynamicVertSpan, StuccoHouseDynamic};
use crate::house_items::{PartMesh, State, Thing, resolve, thing_name};
use crate::house_settings;
use crate::kit_doors::KitDoors;

const INTERIOR_DOOR_SWING_S: f64 = 0.48;
const ENTRY_GATE_SWING_S: f64 = 0.58;
const ENTRY_GATE_APPROACH_M: f64 = 1.85;
const GARAGE_DOOR_TRAVEL_S: f64 = 3.10;
const RAY_REACH_M: f64 = 3.60;
const PROXIMITY_REACH_M: f64 = 1.95;
const APPROACH_LEAVE_M: f64 = 2.40;
const BODY_M: f64 = eo_player::tuning::capsule::RADIUS_M;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteractTarget {
    EntryGate,
    FrontDoor,
    InteriorDoor(usize),
    GarageWallButton,
    GarageDoorHint,
    LightSwitch(usize),
    Lamp(usize),
    Fireplace,
    Seat(usize),
    StandUp,
    /// A part read from a `HousePlan`.
    Part(usize),
    /// The front door of an open house with a plan.
    PlanFrontDoor(u32),
}

/// The front leaf of an open house with a plan, where it now stands.
struct FrontLeaf {
    building: u32,
    lo: DVec3,
    hi: DVec3,
    handle: DVec3,
    open: bool,
}

/// A hinged leaf's box, `angle` radians from closed.
fn leaf_pose(hinge: [f64; 3], closed_centre: [f64; 3], half: [f64; 3], closed_yaw: f64, angle: f64) -> BoxPose {
    let hinge = DVec3::from_array(hinge);
    let centre = hinge + DQuat::from_rotation_y(angle) * (DVec3::from_array(closed_centre) - hinge);
    BoxPose { centre, half: DVec3::from_array(half), yaw: closed_yaw + angle }
}

struct PlanPart {
    /// The leaf of a house's exit: the near pack draws it where it has no item mesh.
    exit: bool,
    building: u32,
    spec: PartSpec,
    /// A loose chair receives its progress from the occupant's pose.
    chair: Option<u64>,
    /// The building's record id, and the item the part belongs to (none: the house's own door).
    source: String,
    item: Option<Placement>,
    pose: PlanPose,
    level: usize,
    /// The part's own frame to plan coordinates.
    placed: Moved,
    open: bool,
    frac: f64,
    /// How far open `open` means: 1, or a live setting's share.
    share: f64,
    /// The open share a live setting last gave, and the plan's lock.
    edit_open: Option<f64>,
    plan_locked: bool,
    /// Its item is hidden by a live setting.
    hidden: bool,
    /// A press's standing state; other parts drive by `open`.
    latched: bool,
    near: bool,
    by_approach: bool,
    dirty: bool,
    /// One list of vertex spans per node (per panel for a track or raise).
    meshes: Vec<Vec<DynamicVertSpan>>,
    /// Each node's closed bounds in the part's frame.
    bounds: Vec<Option<([f64; 3], [f64; 3])>>,
    colliders: Vec<MovableBox>,
}

/// An item's frame as a part's motion reads it.
fn item_frame(state: &State, of: &Placement, mirror: bool) -> Moved {
    let mut frame = state.frame(of);
    // an item's mesh is never mirrored, so under a mirrored house its own x runs the
    // other way in the plan
    if mirror {
        frame.rot.iter_mut().for_each(|row| row[0] = -row[0]);
    }
    frame
}

impl PlanPart {
    fn goal(&self) -> f64 {
        if self.open || self.chair.is_some() { self.share } else { 0.0 }
    }

    fn world(&self, p: [f64; 3]) -> DVec3 {
        DVec3::from_array(self.pose.to_world(self.level, self.placed.apply(p)))
    }

    fn moves(&self, frac: f64) -> Vec<Moved> {
        self.spec.transforms(if self.chair.is_some() { frac } else { smoothstep(frac) })
    }

    fn handle(&self) -> DVec3 {
        let moves = self.moves(self.frac);
        // a blind is pulled by its lowest slat, a sectional door by its lowest panel
        let at = if matches!(self.spec.motion, Motion::Raise { .. }) { moves.last() } else { moves.first() };
        self.world(at.map_or(self.spec.handle, |m| m.apply(self.spec.handle)))
    }

    /// The nodes' boxes as they stand at `frac`.
    fn boxes(&self, frac: f64) -> Vec<BoxPose> {
        let moves = self.moves(frac);
        let mut out = vec![];
        for (i, b) in self.bounds.iter().enumerate() {
            let (Some((lo, hi)), Some(m)) = (b, moves.get(i).or_else(|| moves.last())) else { continue };
            out.push(self.box_pose(*lo, *hi, m));
        }
        out
    }

    fn box_pose(&self, lo: [f64; 3], hi: [f64; 3], m: &Moved) -> BoxPose {
        let corner = |c: usize| {
            let p = std::array::from_fn(|a| if c & (1 << a) == 0 { lo[a] } else { hi[a] });
            self.world(m.apply(p))
        };
        let o = corner(0);
        let (x, y, up) = (corner(1) - o, corner(2) - o, corner(4) - o);
        if up.x.hypot(up.z) < 1e-6 {
            BoxPose {
                centre: o + (x + y + up) * 0.5,
                half: DVec3::new(x.length(), up.length(), y.length()) * 0.5,
                yaw: (-x.z).atan2(x.x),
            }
        } else {
            // tipped out of level: the upright box around it
            let (lo, hi) = (1..8).map(corner).fold((o, o), |(a, b), p| (a.min(p), b.max(p)));
            BoxPose { centre: (lo + hi) * 0.5, half: (hi - lo) * 0.5, yaw: 0.0 }
        }
    }

    fn pick_box(&self) -> (DVec3, DVec3) {
        let h = self.handle();
        let start = (h - DVec3::splat(0.12), h + DVec3::splat(0.12));
        self.boxes(self.frac).iter().map(BoxPose::bounds).fold(start, |(a, b), (c, d)| (a.min(c), b.max(d)))
    }

    fn write_mesh(&mut self, renderer: &eo_render::Renderer, queue: &eo_render::wgpu::Queue) {
        let moves = self.moves(self.frac);
        for (i, spans) in self.meshes.iter().enumerate() {
            let Some(&m) = moves.get(i).or_else(|| moves.last()) else { continue };
            for span in spans {
                renderer.write_vertices(queue, span.vertex_at, &self.moved_vertices(m, span));
            }
        }
        self.dirty = false;
    }

    /// A node's vertices as they stand now, moved as `m` says.
    fn moved_vertices(&self, m: Moved, span: &DynamicVertSpan) -> Vec<Vertex> {
        let turn = Moved { shift: [0.0; 3], ..m };
        let spun = Moved { shift: [0.0; 3], ..self.placed };
        span.rest
            .iter()
            .map(|rest| {
                let q = [f64::from(rest.pos[0]), f64::from(rest.pos[1]), f64::from(rest.pos[2])];
                let p = self.world(m.apply(self.placed.undo(self.pose.to_plan(self.level, q))));
                let n = eo_assets::glb::unpack_normal(rest.normal);
                let n = self.pose.plan_dir([f64::from(n.x), f64::from(n.y), f64::from(n.z)]);
                let n = spun.apply(turn.apply(spun.undo(n)));
                Vertex {
                    pos: p.as_vec3().to_array(),
                    normal: (rest.normal & 0xff00_0000) | eo_assets::glb::pack_normal(DVec3::from_array(self.pose.world_dir(n)).as_vec3()),
                    color: rest.color,
                }
            })
            .collect()
    }
}

/// A plan lamp's state. It gives no light yet: the live lights have no slots for it.
struct PlanLampState {
    building: u32,
    id: String,
    on: bool,
}

struct InteriorDoorState {
    open: bool,
    frac: f64,
    dirty: bool,
    collider: Option<MovableBox>,
}

struct SeatedState {
    seat_idx: usize,
    blend: f32,
    standing_up: bool,
}

struct ActiveReach {
    world_target: Vec3,
    kind: ReachKind,
    elapsed: f32,
    duration: f32,
}

/// Live interactive controller for all doors, garage wall button, lights, fireplace, and seating
/// inside the featured furnished stucco-row house.
pub struct HouseInteraction {
    dyn_data: StuccoHouseDynamic,
    entry_gate_open: bool,
    entry_gate_frac: f64,
    entry_gate_dirty: bool,
    entry_gate_collider: Option<MovableBox>,
    entry_gate_manual_closed: bool,
    front_door_angle: f64,
    front_door_open: bool,
    front_door_dirty: bool,
    interior_doors: Vec<InteriorDoorState>,
    garage_open: bool,
    garage_frac: f64,
    garage_dirty: bool,
    garage_barrier: Option<MovableBox>,
    garage_barrier_active: bool,
    button_press_t: f32,
    button_dirty: bool,
    garage_work_light_timer: f32,
    switches_on: Vec<bool>,
    switches_frac: Vec<f32>,
    switches_dirty: Vec<bool>,
    lamps_on: Vec<bool>,
    fireplace_lit: bool,
    fireplace_time: f32,
    fireplace_dirty: bool,
    seated: Option<SeatedState>,
    active_reach: Option<ActiveReach>,
    live_lights: Vec<GpuShopLight>,
    lights_dirty: bool,
    last_shop_gen: u64,
    toast: Option<(String, f32)>,
    colliders_spawned: bool,
    clock_s: f32,
    parts: Vec<PlanPart>,
    chair_moves: Vec<(u64, f32)>,
    plan_lamps: Vec<PlanLampState>,
    effects: BTreeSet<(u32, String)>,
    /// The open houses whose plan has been read.
    plan_houses: BTreeSet<u32>,
    front_leaves: Vec<FrontLeaf>,
    /// The settings revision the parts were last read at.
    edits_seen: u64,
    no_mesh_logged: bool,
    /// The gate was opened by hand, so the body steps back from it.
    gate_asked: bool,
}

fn smoothstep(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn ray_aabb(origin: DVec3, dir: DVec3, lo: [f64; 3], hi: [f64; 3], max_t: f64) -> Option<f64> {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        if d.abs() < 1e-8 {
            if o < lo[axis] || o > hi[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo[axis] - o) * inv;
            let mut t1 = (hi[axis] - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (tmin <= max_t && tmax >= 0.0).then_some(tmin)
}

/// Evaluate a point `(y, w)` along the curved vertical-to-horizontal L-track at arc distance `d >= 0`
/// measured upward from `g.floor_y`.
pub(crate) fn garage_track_point(g: &DynamicGarageDoor, d: f64) -> (f64, f64) {
    let (up, inward) = l_track_point(g.track_y - g.floor_y, g.curve_r, d);
    (g.floor_y + up, g.w_closed - inward)
}

/// Transform one sectional garage door panel (`panel_idx in 0..4`) from its CLOSED vertical rest
/// vertices onto its live hinged position along the curved L-track via two-roller chord kinematics.
pub(crate) fn transform_garage_panel(g: &DynamicGarageDoor, panel_idx: usize, open_frac: f64, span: &DynamicVertSpan) -> Vec<Vertex> {
    let d_bot = panel_idx as f64 * g.panel_h + open_frac * g.travel;
    let d_top = (panel_idx + 1) as f64 * g.panel_h + open_frac * g.travel;
    let (y_bot, w_bot) = garage_track_point(g, d_bot);
    let (y_top, w_top) = garage_track_point(g, d_top);
    let y_mid = 0.5 * (y_bot + y_top);
    let w_mid = 0.5 * (w_bot + w_top);
    let dy = y_top - y_bot;
    let dw = w_top - w_bot;
    let chord = dy.hypot(dw).max(1e-6);
    // Panel up vector in `(y, w)` plane: `(1, 0)` when vertical closed -> `(0, -1)` when horizontal overhead.
    let (uy, uw) = (dy / chord, dw / chord);
    // Panel outward normal in `(y, w)` plane: `(0, 1)` when vertical closed -> `(1, 0)` when horizontal overhead.
    let (ny, nw) = (-uw, uy);

    let y_rest_mid = g.floor_y + (panel_idx as f64 + 0.5) * g.panel_h;
    let bs = g.basis;
    let u_xz = DVec3::new(bs.u[0], 0.0, bs.u[1]);
    let n_xz = DVec3::new(bs.n[0], 0.0, bs.n[1]);

    // 3D rotation basis mapping closed panel axes `(u_xz, +Y, n_xz)` -> `(u_xz, U3, N3)`:
    let u3 = Vec3::new((uw * n_xz.x) as f32, uy as f32, (uw * n_xz.z) as f32).normalize_or(Vec3::Y);
    let n3 = Vec3::new((nw * n_xz.x) as f32, ny as f32, (nw * n_xz.z) as f32).normalize_or(Vec3::Z);
    let s3 = Vec3::new(u_xz.x as f32, 0.0, u_xz.z as f32).normalize_or(Vec3::X);
    let n_rest = Vec3::new(n_xz.x as f32, 0.0, n_xz.z as f32).normalize_or(Vec3::Z);

    span.rest
        .iter()
        .map(|rest| {
            let px = rest.pos[0] as f64;
            let py = rest.pos[1] as f64;
            let pz = rest.pos[2] as f64;
            let dx = px - bs.origin[0];
            let dz = pz - bs.origin[1];
            let s = dx * bs.u[0] + dz * bs.u[1];
            let w_rel = (dx * bs.n[0] + dz * bs.n[1]) - g.w_closed;
            let y_rel = py - y_rest_mid;

            let y_new = y_mid + y_rel * uy + w_rel * ny;
            let w_new = w_mid + y_rel * uw + w_rel * nw;
            let (wx, wz) = bs.at(s, w_new);

            let nr = eo_assets::glb::unpack_normal(rest.normal);
            let ns = nr.dot(s3);
            let ny_c = nr.y;
            let nw_c = nr.dot(n_rest);
            let n_new = (s3 * ns + u3 * ny_c + n3 * nw_c).normalize_or(Vec3::Y);

            Vertex {
                pos: [wx as f32, y_new as f32, wz as f32],
                normal: (rest.normal & 0xff00_0000) | eo_assets::glb::pack_normal(n_new),
                color: rest.color,
            }
        })
        .collect()
}

fn rotate_span_y(span: &DynamicVertSpan, pivot: Vec3, angle_rad: f32) -> Vec<Vertex> {
    if angle_rad.abs() < 1e-5 {
        return span.rest.clone();
    }
    let rot = Quat::from_rotation_y(angle_rad);
    span.rest
        .iter()
        .map(|rest| {
            let p = pivot + rot * (Vec3::from_array(rest.pos) - pivot);
            let n = rot * eo_assets::glb::unpack_normal(rest.normal);
            Vertex {
                pos: p.to_array(),
                normal: (rest.normal & 0xff00_0000) | eo_assets::glb::pack_normal(n),
                color: rest.color,
            }
        })
        .collect()
}

fn scale_span_about(span: &DynamicVertSpan, pivot: Vec3, scale: f32) -> Vec<Vertex> {
    if scale <= 1e-4 {
        return span.rest.iter().map(|r| Vertex { pos: pivot.to_array(), ..*r }).collect();
    }
    if (scale - 1.0).abs() < 1e-4 {
        return span.rest.clone();
    }
    span.rest
        .iter()
        .map(|rest| {
            let p = pivot + (Vec3::from_array(rest.pos) - pivot) * scale;
            Vertex { pos: p.to_array(), ..*rest }
        })
        .collect()
}

fn scale_light_candela(mut l: GpuShopLight, mul: f32) -> GpuShopLight {
    l.candela *= mul.max(0.0);
    l
}

fn set_light_candela(mut l: GpuShopLight, candela: f32) -> GpuShopLight {
    l.candela = candela.max(0.0);
    l
}

/// The controller play needs: over the furnished house's objects, or empty when only
/// plan parts may turn up in houses as they open.
pub fn for_world(dyn_data: Option<StuccoHouseDynamic>) -> Option<HouseInteraction> {
    use eo_kit::house_plans::{all, asked_plan, fixed_in_play};
    let plan_parts = || (crate::shops::on() && crate::shops::life())
        || fixed_in_play(all(), asked_plan().as_deref()).iter().any(|p| !p.parts.is_empty());
    dyn_data.or_else(|| plan_parts().then(StuccoHouseDynamic::default)).map(HouseInteraction::new)
}

impl HouseInteraction {
    pub fn new(dyn_data: StuccoHouseDynamic) -> Self {
        let n_doors = dyn_data.interior_doors.len();
        let n_switches = dyn_data.light_switches.len();
        let n_lamps = dyn_data.lamps.len();
        let live_lights = dyn_data.base_lights.clone();
        Self {
            dyn_data,
            entry_gate_open: false,
            entry_gate_frac: 0.0,
            entry_gate_dirty: false,
            entry_gate_collider: None,
            entry_gate_manual_closed: false,
            front_door_angle: 0.0,
            front_door_open: false,
            front_door_dirty: false,
            interior_doors: (0..n_doors)
                .map(|_| InteriorDoorState {
                    open: false,
                    frac: 0.0,
                    dirty: false,
                    collider: None,
                })
                .collect(),
            garage_open: false,
            garage_frac: 0.0,
            garage_dirty: false,
            garage_barrier: None,
            garage_barrier_active: false,
            button_press_t: 0.0,
            button_dirty: false,
            garage_work_light_timer: 0.0,
            switches_on: vec![true; n_switches],
            switches_frac: vec![1.0; n_switches],
            switches_dirty: vec![false; n_switches],
            lamps_on: vec![true; n_lamps],
            fireplace_lit: false,
            fireplace_time: 0.0,
            fireplace_dirty: false,
            seated: None,
            active_reach: None,
            live_lights,
            lights_dirty: false,
            last_shop_gen: u64::MAX,
            toast: None,
            colliders_spawned: false,
            clock_s: 0.0,
            parts: vec![],
            chair_moves: vec![],
            plan_lamps: vec![],
            effects: BTreeSet::new(),
            plan_houses: BTreeSet::new(),
            front_leaves: vec![],
            edits_seen: 0,
            no_mesh_logged: false,
            gate_asked: false,
        }
    }

    /// Takes one house's plan parts and lamps, standing as `pose` puts them.
    pub fn add_plan_house(&mut self, building: u32, source_id: &str, plan: &HousePlan, pose: &PlanPose) {
        if !self.plan_houses.insert(building) {
            return;
        }
        // the next step reads any edits for this house
        self.edits_seen = 0;
        if plan.parts.iter().any(|p| p.placement.is_none()) {
            house_settings::drawn(house_settings::DOOR);
        }
        for spec in &plan.parts {
            let placement = spec.placement.as_ref().and_then(|id| plan.placements.iter().find(|p| p.id == *id));
            self.add_part(building, source_id, pose, spec, placement, None, None);
        }
        for lamp in &plan.lamps {
            let driven = plan.parts.iter().any(|p| p.drives.contains(&lamp.id));
            // the plan's state: a lamp edit holds in the items' light list, not here
            let on = !driven;
            self.plan_lamps.push(PlanLampState { building, id: lamp.id.clone(), on });
        }
    }

    fn add_part(
        &mut self, building: u32, source_id: &str, pose: &PlanPose,
        spec: &PartSpec, placement: Option<&Placement>, chair: Option<u64>,
        bounds: Option<([f64; 3], [f64; 3])>,
    ) {
        let nodes = spec.transforms(0.0).len().max(spec.nodes.len()).max(1);
        let open = chair.is_none() && resolve(&thing_name(source_id, &spec.id), Thing::Part).open;
        self.parts.push(PlanPart {
            exit: false,
            building,
            spec: spec.clone(),
            chair,
            source: source_id.to_string(),
            item: placement.cloned(),
            pose: pose.clone(),
            level: placement.map_or(spec.level, |p| p.level),
            placed: placement.map_or(Moved::REST, |p| item_frame(&resolve(&thing_name(source_id, &p.id), Thing::Item(p)), p, pose.mirror)),
            open,
            frac: if open { 1.0 } else { 0.0 },
            share: if chair.is_some() { 0.0 } else { 1.0 },
            edit_open: None,
            plan_locked: spec.locked,
            hidden: false,
            latched: false,
            near: false,
            by_approach: false,
            dirty: false,
            meshes: vec![Vec::new(); nodes],
            bounds: vec![bounds; nodes],
            colliders: vec![],
        });
    }

    fn add_chair(
        &mut self, building: u32, source_id: &str, pose: &PlanPose,
        placement: &Placement, bounds: ([f64; 3], [f64; 3]),
    ) {
        use eo_sim::interaction::CHAIR_TRAVEL_M;
        let Some(ordinal) = crate::house_items::seat_ordinal(placement) else { return };
        let key = crate::house_items::chair_key(source_id, ordinal);
        // The mesh's front is -Y in its own Z-up frame. The same local
        // translation feeds the mesh, including mirrored plans, and the box.
        let spec = PartSpec {
            id: placement.id.clone(),
            placement: Some(placement.id.clone()),
            motion: Motion::Slide { offset: [0., f64::from(CHAIR_TRAVEL_M), 0.] },
            level: placement.level,
            nodes: vec![],
            handle: [0.; 3],
            prompt: String::new(),
            seconds: 1.,
            collider: true,
            drives: vec![],
            opened_by: OpenedBy::Approach,
            locked: true,
        };
        self.add_part(building, source_id, pose, &spec, Some(placement), Some(key), Some(bounds));
    }

    /// Freeze the whole slide if either end would enter the player. The pose
    /// worker receives the last accepted travel, in metres, before solving.
    pub(crate) fn chair_stops(&self, feet: DVec3) -> eo_agents::pose_pool::ChairStops {
        let mut stops = eo_agents::pose_pool::ChairStops::default();
        for part in &self.parts {
            let Some(key) = part.chair else { continue };
            let Motion::Slide { offset } = part.spec.motion else { continue };
            let Some(Some((lo, hi))) = part.bounds.first() else { continue };
            let rest = part.box_pose(*lo, *hi, &Moved::REST);
            let delta = part.world(offset) - part.world([0.; 3]);
            let at = |fraction: f64| BoxPose { centre: rest.centre + delta * fraction, ..rest };
            let now = at(part.frac);
            if part.hidden || at(0.).enters(&now, feet) || at(1.).enters(&now, feet) {
                stops.record(key, part.frac as f32 * eo_sim::interaction::CHAIR_TRAVEL_M);
            }
        }
        stops
    }

    /// The feed can publish a new pose between physics and rendering.
    /// Update that placement alone, against the same swept player check.
    pub(crate) fn sync_chairs(
        &mut self, moves: &[(u64, f32)], feet: DVec3, cw: &mut CollisionWorld,
        renderer: &eo_render::Renderer, queue: &eo_render::wgpu::Queue,
    ) {
        if self.chair_moves == moves {
            return;
        }
        self.chair_moves.clear();
        self.chair_moves.extend_from_slice(moves);
        for part in self.parts.iter_mut().filter(|p| p.chair.is_some()) {
            if Self::move_chair(part, moves, feet, cw) {
                part.write_mesh(renderer, queue);
            }
        }
    }

    fn move_chair(part: &mut PlanPart, moves: &[(u64, f32)], feet: DVec3, cw: &mut CollisionWorld) -> bool {
        let Some(key) = part.chair else { return false };
        let offset = moves.iter().find(|m| m.0 == key).map_or(0., |m| m.1);
        let target = f64::from((offset / eo_sim::interaction::CHAIR_TRAVEL_M).clamp(0., 1.));
        part.share = target;
        if part.frac == target || part.hidden {
            return false;
        }
        let now = part.boxes(part.frac);
        let moved = part.boxes(target);
        if moved.iter().zip(&now).any(|(n, o)| n.enters(o, feet)) {
            return false;
        }
        for (collider, b) in part.colliders.iter().zip(&moved) {
            collider.move_to(cw, b.centre, b.yaw);
        }
        part.frac = target;
        part.dirty = true;
        true
    }

    /// Drops the houses that closed and reads the fixed plans of those that opened.
    fn sync_plan_houses(
        &mut self, open: &[std::sync::Arc<eo_render::enterable::KitEntry>],
        cw: &mut CollisionWorld, items: Option<&crate::house_items::HouseItems>,
    ) {
        let here: BTreeSet<u32> = open.iter().map(|e| e.building).collect();
        if self.plan_houses.iter().any(|b| !here.contains(b)) {
            for part in self.parts.iter_mut().filter(|p| !here.contains(&p.building)) {
                for c in part.colliders.drain(..) {
                    c.remove(cw);
                }
            }
            self.parts.retain(|p| here.contains(&p.building));
            self.plan_lamps.retain(|l| here.contains(&l.building));
            self.effects.retain(|e| here.contains(&e.0));
            self.plan_houses.retain(|b| here.contains(b));
        }
        for e in open {
            // the furnished house keeps its own things
            if self.plan_houses.contains(&e.building) || eo_render::enterable::furnished_building() == Some(e.building) {
                continue;
            }
            let (Some(id), Some(pose)) = (e.interior.template, &e.interior.plan_pose) else { continue };
            if let Some(plan) = eo_kit::house_plans::all().iter().find(|p| p.id == id) {
                self.add_plan_house(e.building, &e.id, plan, pose);
                if let Some(items) = items {
                    for p in &plan.placements {
                        if let Some(bounds) = items.chair_bounds(p) {
                            self.add_chair(e.building, &e.id, pose, p, bounds);
                        }
                    }
                }
                for x in &e.interior.exits {
                    self.set_exit_leaf(e.building, x);
                }
            }
        }
    }

    /// The part that is an exit's leaf takes the plain leaf's box, to block and be picked.
    fn set_exit_leaf(&mut self, building: u32, x: &eo_render::enterable::ExitWay) {
        let Some(part) = self.parts.iter_mut().find(|p| p.building == building && p.spec.id == x.part) else { return };
        let b = &x.leaf;
        let points = (0..8).map(|c| {
            let (s, y, w) = (if c & 1 == 0 { b.s0 } else { b.s1 }, if c & 2 == 0 { b.y0 } else { b.y1 }, if c & 4 == 0 { b.w0 } else { b.w1 });
            let (px, pz) = b.basis.at(s, w);
            part.placed.undo(part.pose.to_plan(part.level, [px, y, pz]))
        });
        let bounds = points.fold(None, |b: Option<([f64; 3], [f64; 3])>, p| {
            let (lo, hi) = b.unwrap_or((p, p));
            Some((std::array::from_fn(|i| lo[i].min(p[i])), std::array::from_fn(|i| hi[i].max(p[i]))))
        });
        part.bounds[0] = bounds;
        part.spec.collider = true;
        part.exit = true;
    }

    /// The exit doors that stand open (building, the part that moves the leaf).
    pub fn open_exits(&self) -> Vec<(u32, String)> {
        self.parts.iter().filter(|p| p.exit && p.frac > 0.0).map(|p| (p.building, p.spec.id.clone())).collect()
    }

    /// Where the exit leaves stand now, for the pack that draws them (`KitDoors::set_exit_moves`).
    pub fn exit_moves(&self) -> Vec<(u32, String, Moved, Moved)> {
        let moved = |p: &PlanPart| p.moves(p.frac).first().map(|m| (p.building, p.spec.id.clone(), p.placed, *m));
        self.parts.iter().filter(|p| p.exit).filter_map(moved).collect()
    }

    /// Gives the parts that belong to items the meshes of the houses whose items are
    /// drawn (`houses`), and takes them back from the others.
    pub fn sync_item_meshes(&mut self, houses: &[(u32, &[PartMesh])]) {
        for i in 0..self.parts.len() {
            if self.parts[i].spec.placement.is_none() {
                continue;
            }
            let building = self.parts[i].building;
            let meshes = houses.iter().find(|h| h.0 == building).map_or(&[][..], |h| h.1);
            for node in 0..self.parts[i].meshes.len() {
                let part = &mut self.parts[i];
                // a house posed again may give the same place in the arena other vertices
                let stamp = |s: &DynamicVertSpan| (s.vertex_at, s.rest.first().map(|v| v.pos), s.rest.last().map(|v| v.pos));
                match meshes.iter().find(|m| m.part == part.spec.id && m.node == node) {
                    Some(m) if part.meshes[node].first().map(stamp) != Some(stamp(&m.span)) => {
                        let id = part.spec.id.clone();
                        self.set_part_mesh(building, &id, node, vec![m.span.clone()]);
                    }
                    None if !part.meshes[node].is_empty() => {
                        part.meshes[node].clear();
                        if part.chair.is_none() {
                            part.bounds[node] = None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Whether a part drawn from building `building`'s items is in motion, or about to be written.
    pub fn items_moving(&self, building: u32) -> bool {
        let moving = |p: &PlanPart| p.dirty || p.frac != p.goal() || p.chair.is_some() && p.frac != 0.;
        self.parts.iter().any(|p| p.building == building && p.spec.placement.is_some() && p.meshes.iter().any(|m| !m.is_empty()) && moving(p))
    }

    /// The item loader's hand-over: node `node` of part `id` is drawn by `spans`, built
    /// closed in world coordinates.
    pub fn set_part_mesh(&mut self, building: u32, id: &str, node: usize, spans: Vec<DynamicVertSpan>) {
        let Some(part) = self.parts.iter_mut().find(|p| p.building == building && p.spec.id == id) else { return };
        if node >= part.meshes.len() {
            return;
        }
        if part.chair.is_none() {
            let points = spans.iter().flat_map(|s| &s.rest).map(|v| {
                let q = [f64::from(v.pos[0]), f64::from(v.pos[1]), f64::from(v.pos[2])];
                part.placed.undo(part.pose.to_plan(part.level, q))
            });
            part.bounds[node] = points.fold(None, |b: Option<([f64; 3], [f64; 3])>, p| {
                let (lo, hi) = b.unwrap_or((p, p));
                Some((std::array::from_fn(|i| lo[i].min(p[i])), std::array::from_fn(|i| hi[i].max(p[i]))))
            });
        }
        part.meshes[node] = spans;
        part.dirty = true;
    }

    pub fn plan_lamp_on(&self, building: u32, id: &str) -> Option<bool> {
        self.plan_lamps.iter().find(|l| l.building == building && l.id == id).map(|l| l.on)
    }

    #[allow(dead_code)]
    pub fn effect_on(&self, building: u32, name: &str) -> bool {
        self.effects.contains(&(building, name.to_string()))
    }

    /// Opens or closes a part (a lock only refuses opening) and passes it on.
    fn set_part_open(&mut self, i: usize, open: bool, depth: u8) {
        let Some(part) = self.parts.get_mut(i) else { return };
        if open && part.spec.locked {
            return;
        }
        let state = if matches!(part.spec.motion, Motion::Press { .. }) {
            if !open {
                return;
            }
            part.latched = !part.latched;
            part.latched
        } else {
            open
        };
        part.open = open;
        part.share = 1.0;
        let (building, drives) = (part.building, part.spec.drives.clone());
        for target in &drives {
            if let Some(name) = target.strip_prefix("effect:") {
                if state {
                    self.effects.insert((building, name.to_string()));
                } else {
                    self.effects.remove(&(building, name.to_string()));
                }
            }
            for lamp in self.plan_lamps.iter_mut().filter(|l| l.building == building && l.id == *target) {
                lamp.on = state;
            }
            // parts that drive each other stop here
            if depth < 4
                && let Some(j) = self.parts.iter().position(|p| p.building == building && p.spec.id == *target)
                && self.parts[j].open != state
            {
                self.set_part_open(j, state, depth + 1);
            }
        }
    }

    /// Takes the live settings to the parts, after one of them changed. An open share moves a
    /// part when it is set or changed, so a hand may move it after; clearing it closes the part,
    /// as the plan has it.
    fn apply_edits(&mut self, cw: &mut CollisionWorld) {
        for i in 0..self.parts.len() {
            let part = &self.parts[i];
            let (want, locked, hidden, placed) = match &part.item {
                None => {
                    let e = house_settings::door(&part.source, &part.spec.id);
                    (e.open, e.locked.unwrap_or(part.plan_locked), false, part.placed)
                }
                Some(p) => {
                    let state = resolve(&thing_name(&part.source, &p.id), Thing::Item(p));
                    let e = house_settings::item(&part.source, &[&part.spec.id, &p.id], Some(&p.asset));
                    (e.open, part.plan_locked, !state.visible, item_frame(&state, p, part.pose.mirror))
                }
            };
            if placed != part.placed || hidden != part.hidden {
                let (building, id, meshes) = (part.building, part.spec.id.clone(), part.meshes.clone());
                let part = &mut self.parts[i];
                part.placed = placed;
                part.hidden = hidden;
                part.colliders.drain(..).for_each(|c| c.remove(cw));
                for (node, spans) in meshes.into_iter().enumerate().filter(|(_, s)| !s.is_empty()) {
                    self.set_part_mesh(building, &id, node, spans);
                }
            }
            let part = &mut self.parts[i];
            part.spec.locked = locked;
            if part.chair.is_some() || want == part.edit_open || matches!(part.spec.motion, Motion::Press { .. }) {
                continue;
            }
            part.edit_open = want;
            let share = want.unwrap_or(0.0);
            let open = share > 0.0;
            if open != part.open {
                // a setting moves a locked door too
                part.spec.locked = false;
                self.set_part_open(i, open, 0);
            }
            let part = &mut self.parts[i];
            part.spec.locked = locked;
            part.share = if open { share } else { 1.0 };
            part.by_approach = false;
        }
    }

    /// Approach, motion and colliders of the plan parts. A part waits, where it is, while
    /// its next step would bring it into the body at `feet`; returns the way out of one the
    /// player asked to open.
    fn step_parts(&mut self, dt: f64, feet: DVec3, cw: &mut CollisionWorld) -> Option<DVec3> {
        let mut back = None;
        for i in 0..self.parts.len() {
            let part = &mut self.parts[i];
            if part.spec.opened_by != OpenedBy::Hand && !part.spec.locked {
                let h = part.world(part.spec.handle);
                let reach = if part.near { APPROACH_LEAVE_M } else { ENTRY_GATE_APPROACH_M };
                let near = (h.x - feet.x).hypot(h.z - feet.z) < reach && (h.y - feet.y - 1.0).abs() < 1.35;
                if near != part.near {
                    part.near = near;
                    if near && !part.open {
                        part.by_approach = true;
                        self.set_part_open(i, true, 0);
                    } else if !near && part.by_approach {
                        part.by_approach = false;
                        self.set_part_open(i, false, 0);
                    }
                }
            }
            let part = &mut self.parts[i];
            let by = dt / part.spec.seconds;
            let goal = part.goal();
            let next = if part.frac < goal { (part.frac + by).min(goal) } else { (part.frac - by).max(goal) };
            if part.chair.is_some() {
                Self::move_chair(part, &self.chair_moves, feet, cw);
            } else if next != part.frac {
                let now = part.boxes(part.frac);
                let moved = part.boxes(next);
                let blocked = part
                    .spec
                    .collider
                    .then(|| moved.iter().zip(&now).find(|(n, o)| n.enters(o, feet)).map(|(_, o)| *o))
                    .flatten();
                if let Some(o) = blocked {
                    if part.open && !part.by_approach {
                        back = Some(o.away(feet));
                    }
                } else {
                    crate::house_sound::part(part.building, &part.spec, part.frac, next, part.handle());
                    part.frac = next;
                    part.dirty = true;
                    // a box may change size as it tips, so it is made again
                    for c in part.colliders.drain(..) {
                        c.remove(cw);
                    }
                }
            }
            if part.spec.collider && !part.hidden && part.colliders.is_empty() {
                part.colliders = part.boxes(part.frac).iter().map(|b| MovableBox::new(cw, b.half, b.centre, b.yaw)).collect();
            }
            if part.open && part.frac >= 1.0 && matches!(part.spec.motion, Motion::Press { .. }) {
                part.open = false;
            }
        }
        back
    }

    pub fn building(&self) -> u32 {
        self.dyn_data.building
    }

    pub fn is_seated(&self) -> bool {
        self.seated.is_some()
    }

    pub fn garage_open_fraction(&self) -> f64 {
        self.garage_frac
    }

    pub fn garage_is_open(&self) -> bool {
        self.garage_open
    }

    #[allow(dead_code)]
    pub fn entry_gate_is_open(&self) -> bool {
        self.entry_gate_open
    }

    #[allow(dead_code)]
    pub fn entry_gate_open_fraction(&self) -> f64 {
        self.entry_gate_frac
    }

    #[allow(dead_code)]
    pub fn set_entry_gate_open(&mut self, open: bool) {
        if self.entry_gate_open != open {
            self.entry_gate_open = open;
            self.entry_gate_dirty = true;
            self.entry_gate_manual_closed = !open;
        }
    }

    pub fn wall_button_stand_pose(&self) -> Option<(DVec3, f64)> {
        self.dyn_data
            .wall_button
            .as_ref()
            .map(|b| (DVec3::from_array(b.stand_pos), b.face_yaw))
    }

    pub fn fireplace_world_pos(&self) -> Option<DVec3> {
        self.dyn_data.fireplace.as_ref().map(|f| DVec3::from_array(f.world_pos))
    }

    /// Spawn or remove dynamic Rapier `MovableBox` colliders for the entry gate, all closed
    /// interior doors, and the closed sectional garage door as the enterable house shell opens/closes.
    pub fn ensure_colliders(&mut self, cw: &mut CollisionWorld, house_open: bool) {
        if house_open && !self.colliders_spawned {
            if let Some(eg) = &self.dyn_data.entry_gate {
                let a = smoothstep(self.entry_gate_frac) * eg.swing_rad;
                let hinge = DVec3::from_array(eg.hinge);
                let centre = hinge + DQuat::from_rotation_y(a) * (DVec3::from_array(eg.closed_centre) - hinge);
                self.entry_gate_collider = Some(MovableBox::new(cw, DVec3::from_array(eg.half), centre, eg.closed_yaw + a));
            }
            for (def, st) in self.dyn_data.interior_doors.iter().zip(self.interior_doors.iter_mut()) {
                let a = smoothstep(st.frac) * def.swing_rad;
                let hinge = DVec3::from_array(def.hinge);
                let centre = hinge + DQuat::from_rotation_y(a) * (DVec3::from_array(def.closed_centre) - hinge);
                st.collider = Some(MovableBox::new(cw, DVec3::from_array(def.half), centre, def.closed_yaw + a));
            }
            if let Some(gd) = &self.dyn_data.garage_door {
                let active = self.garage_frac < 0.72;
                let mut centre = DVec3::from_array(gd.barrier_centre);
                if !active {
                    centre.y = gd.header_y + 4.5;
                }
                self.garage_barrier = Some(MovableBox::new(cw, DVec3::from_array(gd.barrier_half), centre, gd.barrier_yaw));
                self.garage_barrier_active = active;
            }
            self.colliders_spawned = true;
        } else if !house_open && self.colliders_spawned {
            if let Some(c) = self.entry_gate_collider.take() {
                c.remove(cw);
            }
            for st in &mut self.interior_doors {
                if let Some(c) = st.collider.take() {
                    c.remove(cw);
                }
            }
            if let Some(b) = self.garage_barrier.take() {
                b.remove(cw);
            }
            self.garage_barrier_active = false;
            self.colliders_spawned = false;
        }
    }

    fn entry_gate_aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let eg = self.dyn_data.entry_gate.as_ref()?;
        let a = smoothstep(self.entry_gate_frac) * eg.swing_rad;
        let hinge = DVec3::from_array(eg.hinge);
        let rot = DQuat::from_rotation_y(a);
        let centre = hinge + rot * (DVec3::from_array(eg.closed_centre) - hinge);
        let leaf_rot = DQuat::from_rotation_y(eg.closed_yaw + a);
        let h = DVec3::from_array(eg.half) + DVec3::new(0.08, 0.04, 0.08);
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let p = centre + leaf_rot * DVec3::new(h.x * sx, h.y * sy, h.z * sz);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        Some((lo.to_array(), hi.to_array()))
    }

    fn entry_gate_handle_world(&self) -> Option<Vec3> {
        let eg = self.dyn_data.entry_gate.as_ref()?;
        let a = (smoothstep(self.entry_gate_frac) * eg.swing_rad) as f32;
        let pivot = DVec3::from_array(eg.hinge).as_vec3();
        Some(pivot + Quat::from_rotation_y(a) * (DVec3::from_array(eg.handle_world).as_vec3() - pivot))
    }

    /// Current live AABB of interior door `idx` (handles both closed and open orientations for picking).
    fn interior_door_aabb(&self, idx: usize) -> ([f64; 3], [f64; 3]) {
        let def = &self.dyn_data.interior_doors[idx];
        let a = smoothstep(self.interior_doors[idx].frac) * def.swing_rad;
        let hinge = DVec3::from_array(def.hinge);
        let rot = DQuat::from_rotation_y(a);
        let centre = hinge + rot * (DVec3::from_array(def.closed_centre) - hinge);
        let leaf_rot = DQuat::from_rotation_y(def.closed_yaw + a);
        let h = DVec3::from_array(def.half) + DVec3::new(0.06, 0.04, 0.06);
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let p = centre + leaf_rot * DVec3::new(h.x * sx, h.y * sy, h.z * sz);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        (lo.to_array(), hi.to_array())
    }

    fn interior_door_handle_world(&self, idx: usize) -> Vec3 {
        let def = &self.dyn_data.interior_doors[idx];
        let a = (smoothstep(self.interior_doors[idx].frac) * def.swing_rad) as f32;
        let pivot = DVec3::from_array(def.hinge).as_vec3();
        pivot + Quat::from_rotation_y(a) * (DVec3::from_array(def.handle_world).as_vec3() - pivot)
    }

    fn front_door_aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let fd = self.dyn_data.front_door.as_ref()?;
        let pivot = DVec3::from_array(fd.hinge);
        let rot = DQuat::from_rotation_y(self.front_door_angle);
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for &x in &[fd.pick_min[0], fd.pick_max[0]] {
            for &y in &[fd.pick_min[1], fd.pick_max[1]] {
                for &z in &[fd.pick_min[2], fd.pick_max[2]] {
                    let p = pivot + rot * (DVec3::new(x, y, z) - pivot);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        Some((lo.to_array(), hi.to_array()))
    }

    fn label_for(&self, target: InteractTarget) -> String {
        match target {
            InteractTarget::EntryGate => {
                if self.entry_gate_open {
                    "Close Entry Gate".into()
                } else {
                    "Open Entry Gate".into()
                }
            }
            InteractTarget::FrontDoor => {
                if self.front_door_open {
                    "Close Front Door".into()
                } else {
                    "Open Front Door".into()
                }
            }
            InteractTarget::InteriorDoor(i) => {
                let d = &self.dyn_data.interior_doors[i];
                if self.interior_doors[i].open {
                    format!("Close {}", d.label)
                } else {
                    format!("Open {}", d.label)
                }
            }
            InteractTarget::GarageWallButton => {
                if self.garage_open {
                    "Press Garage Button (Close Door)".into()
                } else {
                    "Press Garage Button (Open Door)".into()
                }
            }
            InteractTarget::GarageDoorHint => "Press Wall Button to Open Garage".into(),
            InteractTarget::LightSwitch(i) => {
                let sw = &self.dyn_data.light_switches[i];
                if self.switches_on[i] {
                    format!("Turn Off {}", sw.label)
                } else {
                    format!("Turn On {}", sw.label)
                }
            }
            InteractTarget::Lamp(i) => {
                let l = &self.dyn_data.lamps[i];
                if self.lamps_on[i] {
                    format!("Turn Off {}", l.label)
                } else {
                    format!("Turn On {}", l.label)
                }
            }
            InteractTarget::Fireplace => {
                if self.fireplace_lit {
                    "Extinguish Fireplace".into()
                } else {
                    "Light Fireplace".into()
                }
            }
            InteractTarget::Seat(i) => format!("Sit on {}", self.dyn_data.seats[i].label),
            InteractTarget::StandUp => "Stand Up".into(),
            InteractTarget::PlanFrontDoor(b) => {
                let open = self.front_leaves.iter().any(|l| l.building == b && l.open);
                if open { "Close Front Door".into() } else { "Open Front Door".into() }
            }
            InteractTarget::Part(i) => {
                let part = &self.parts[i];
                let verb = match part.spec.motion {
                    Motion::Press { .. } => "Press",
                    Motion::Turn { .. } => "Turn",
                    _ if part.open => "Close",
                    _ => "Open",
                };
                let locked = if part.spec.locked && !part.open { " (locked)" } else { "" };
                format!("{verb} {}{locked}", part.spec.prompt)
            }
        }
    }

    /// Pick the hovered interactive element via 3D raycast from `(cam_eye, cam_fwd)` (used for
    /// direct left-click interaction AND crosshair HUD prompts), with an optional proximity fallback
    /// for pressing `E` while standing next to a door, wall button, switch, or seat.
    pub fn hovered_target(
        &self,
        cam_eye: DVec3,
        cam_fwd: DVec3,
        player_feet: DVec3,
        ray_only: bool,
    ) -> Option<(InteractTarget, String)> {
        let dir = cam_fwd.normalize_or(DVec3::Z);
        let mut best: Option<(f64, InteractTarget)> = None;
        let mut consider_ray = |target: InteractTarget, lo: [f64; 3], hi: [f64; 3], priority_bias: f64| {
            let center = DVec3::new((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5);
            if center.distance(player_feet + DVec3::Y * 1.1) > RAY_REACH_M + 0.85 {
                return;
            }
            if let Some(t) = ray_aabb(cam_eye, dir, lo, hi, RAY_REACH_M) {
                let score = t - priority_bias;
                if best.is_none_or(|b| score < b.0) {
                    best = Some((score, target));
                }
            }
        };

        // Wall button gets a slight priority bias so clicking it on the wall is effortless!
        if let Some(wb) = &self.dyn_data.wall_button {
            consider_ray(InteractTarget::GarageWallButton, wb.pick_min, wb.pick_max, 0.35);
        }
        if let Some((lo, hi)) = self.entry_gate_aabb() {
            consider_ray(InteractTarget::EntryGate, lo, hi, 0.12);
        }
        if let Some((lo, hi)) = self.front_door_aabb() {
            consider_ray(InteractTarget::FrontDoor, lo, hi, 0.08);
        }
        for i in 0..self.dyn_data.interior_doors.len() {
            let (lo, hi) = self.interior_door_aabb(i);
            consider_ray(InteractTarget::InteriorDoor(i), lo, hi, 0.08);
        }
        for (i, sw) in self.dyn_data.light_switches.iter().enumerate() {
            consider_ray(InteractTarget::LightSwitch(i), sw.pick_min, sw.pick_max, 0.25);
        }
        for (i, lamp) in self.dyn_data.lamps.iter().enumerate() {
            consider_ray(InteractTarget::Lamp(i), lamp.pick_min, lamp.pick_max, 0.15);
        }
        if let Some(fp) = &self.dyn_data.fireplace {
            consider_ray(InteractTarget::Fireplace, fp.pick_min, fp.pick_max, 0.10);
        }
        if self.seated.is_none() {
            for (i, seat) in self.dyn_data.seats.iter().enumerate() {
                consider_ray(InteractTarget::Seat(i), seat.pick_min, seat.pick_max, 0.0);
            }
        }
        for l in &self.front_leaves {
            consider_ray(InteractTarget::PlanFrontDoor(l.building), l.lo.to_array(), l.hi.to_array(), 0.08);
        }
        for (i, part) in self.parts.iter().enumerate() {
            if part.spec.opened_by != OpenedBy::Approach && !part.hidden {
                let (lo, hi) = part.pick_box();
                consider_ray(InteractTarget::Part(i), lo.to_array(), hi.to_array(), 0.08);
            }
        }
        if let Some(gd) = &self.dyn_data.garage_door
            && self.garage_frac < 0.25
        {
            consider_ray(InteractTarget::GarageDoorHint, gd.pick_min, gd.pick_max, -0.20);
        }

        if let Some((_, tgt)) = best {
            return Some((tgt, self.label_for(tgt)));
        }

        if self.seated.is_some() {
            return Some((InteractTarget::StandUp, self.label_for(InteractTarget::StandUp)));
        }

        if ray_only {
            return None;
        }

        // Proximity fallback for pressing `E` while standing next to an interactive object
        let body_mid = player_feet + DVec3::Y * 1.10;
        let fwd_xz = DVec3::new(dir.x, 0.0, dir.z).normalize_or(DVec3::Z);
        let mut best_prox: Option<(f64, InteractTarget)> = None;
        let mut consider_prox = |target: InteractTarget, pos: [f64; 3], max_d: f64, bonus: f64| {
            let p = DVec3::from_array(pos);
            let d = p.distance(body_mid);
            if d > max_d || (p.y - body_mid.y).abs() > 1.35 {
                return;
            }
            let to_xz = DVec3::new(p.x - body_mid.x, 0.0, p.z - body_mid.z).normalize_or(fwd_xz);
            let facing = to_xz.dot(fwd_xz);
            if d > 0.70 && facing < 0.05 {
                return;
            }
            let score = d - bonus - facing * 0.25;
            if best_prox.is_none_or(|b| score < b.0) {
                best_prox = Some((score, target));
            }
        };
        if let Some(wb) = &self.dyn_data.wall_button {
            consider_prox(InteractTarget::GarageWallButton, wb.world_pos, 1.95, 0.45);
        }
        if let Some(hp) = self.entry_gate_handle_world() {
            consider_prox(InteractTarget::EntryGate, [hp.x as f64, hp.y as f64, hp.z as f64], PROXIMITY_REACH_M + 0.30, 0.28);
        }
        if let Some(fd) = &self.dyn_data.front_door {
            consider_prox(InteractTarget::FrontDoor, fd.handle_world, PROXIMITY_REACH_M, 0.25);
        }
        for i in 0..self.dyn_data.interior_doors.len() {
            let hp = self.interior_door_handle_world(i);
            consider_prox(InteractTarget::InteriorDoor(i), [hp.x as f64, hp.y as f64, hp.z as f64], PROXIMITY_REACH_M, 0.25);
        }
        for (i, sw) in self.dyn_data.light_switches.iter().enumerate() {
            consider_prox(InteractTarget::LightSwitch(i), sw.world_pos, 1.55, 0.18);
        }
        for (i, lamp) in self.dyn_data.lamps.iter().enumerate() {
            consider_prox(InteractTarget::Lamp(i), lamp.world_pos, 1.65, 0.15);
        }
        if let Some(fp) = &self.dyn_data.fireplace {
            consider_prox(InteractTarget::Fireplace, fp.world_pos, 1.95, 0.15);
        }
        for (i, seat) in self.dyn_data.seats.iter().enumerate() {
            consider_prox(InteractTarget::Seat(i), seat.seat_feet, 1.45, 0.0);
        }
        for l in &self.front_leaves {
            consider_prox(InteractTarget::PlanFrontDoor(l.building), l.handle.to_array(), PROXIMITY_REACH_M, 0.25);
        }
        for (i, part) in self.parts.iter().enumerate() {
            if part.spec.opened_by != OpenedBy::Approach && !part.hidden {
                consider_prox(InteractTarget::Part(i), part.handle().to_array(), PROXIMITY_REACH_M, 0.25);
            }
        }
        best_prox.map(|(_, t)| (t, self.label_for(t)))
    }

    /// On-screen HUD prompt `(badge, label)` for live `--play`.
    pub fn hud_prompt(&self, cam_eye: DVec3, cam_fwd: DVec3, player_feet: DVec3) -> Option<(String, String)> {
        if let Some((target, label)) = self.hovered_target(cam_eye, cam_fwd, player_feet, false) {
            let badge = match target {
                InteractTarget::GarageDoorHint => "!".to_string(),
                InteractTarget::StandUp => "E / WASD".to_string(),
                _ => "Click / E".to_string(),
            };
            return Some((badge, label));
        }
        if let Some((msg, _)) = &self.toast {
            return Some(("!".to_string(), msg.clone()));
        }
        None
    }

    /// Execute an interaction triggered by Left-Click or `E`.
    pub fn trigger(
        &mut self,
        target: InteractTarget,
        player: &mut Player,
        kit_doors: Option<&mut KitDoors>,
        _cw: &mut CollisionWorld,
    ) -> bool {
        match target {
            InteractTarget::EntryGate => {
                if self.dyn_data.entry_gate.is_none() {
                    return false;
                }
                self.entry_gate_open = !self.entry_gate_open;
                self.gate_asked = self.entry_gate_open;
                self.entry_gate_dirty = true;
                self.entry_gate_manual_closed = !self.entry_gate_open;
                if let Some(h) = self.entry_gate_handle_world() {
                    self.start_reach(h, ReachKind::DoorHandle, 0.56);
                }
                true
            }
            InteractTarget::FrontDoor => {
                if let Some(kd) = kit_doors
                    && let Some(opened) = kd.toggle_front_door(self.dyn_data.building)
                {
                    self.front_door_open = opened;
                    if let Some(fd) = &self.dyn_data.front_door {
                        let pivot = DVec3::from_array(fd.hinge).as_vec3();
                        let h = pivot + Quat::from_rotation_y(self.front_door_angle as f32) * (DVec3::from_array(fd.handle_world).as_vec3() - pivot);
                        self.start_reach(h, ReachKind::DoorHandle, 0.56);
                    }
                    return true;
                }
                false
            }
            InteractTarget::PlanFrontDoor(b) => {
                let Some(at) = self.front_leaves.iter().find(|l| l.building == b).map(|l| l.handle.as_vec3()) else { return false };
                if kit_doors.and_then(|kd| kd.toggle_front_door(b)).is_none() {
                    return false;
                }
                self.start_reach(at, ReachKind::DoorHandle, 0.56);
                true
            }
            InteractTarget::InteriorDoor(i) => {
                let Some(st) = self.interior_doors.get_mut(i) else { return false };
                st.open = !st.open;
                st.dirty = true;
                let h = self.interior_door_handle_world(i);
                self.start_reach(h, ReachKind::DoorHandle, 0.52);
                true
            }
            InteractTarget::GarageWallButton => {
                self.press_garage_wall_button();
                true
            }
            InteractTarget::GarageDoorHint => {
                self.toast = Some(("Click the wall button on the garage wall to open".into(), 2.4));
                true
            }
            InteractTarget::LightSwitch(i) => {
                let Some(on) = self.switches_on.get_mut(i) else { return false };
                *on = !*on;
                self.switches_dirty[i] = true;
                self.lights_dirty = true;
                let wp = DVec3::from_array(self.dyn_data.light_switches[i].world_pos).as_vec3();
                self.start_reach(wp, ReachKind::LightSwitch, 0.45);
                true
            }
            InteractTarget::Lamp(i) => {
                let Some(on) = self.lamps_on.get_mut(i) else { return false };
                *on = !*on;
                self.lights_dirty = true;
                let wp = DVec3::from_array(self.dyn_data.lamps[i].world_pos).as_vec3();
                self.start_reach(wp, ReachKind::LightSwitch, 0.45);
                true
            }
            InteractTarget::Fireplace => {
                self.fireplace_lit = !self.fireplace_lit;
                self.fireplace_dirty = true;
                self.lights_dirty = true;
                if let Some(fp) = &self.dyn_data.fireplace {
                    self.start_reach(DVec3::from_array(fp.world_pos).as_vec3(), ReachKind::LightSwitch, 0.52);
                }
                true
            }
            InteractTarget::Seat(i) => {
                let Some(seat) = self.dyn_data.seats.get(i) else { return false };
                player.character.teleport_feet(DVec3::from_array(seat.seat_feet));
                player.facing_yaw = seat.yaw;
                player.yaw = seat.yaw;
                player.ground_speed = 0.0;
                self.seated = Some(SeatedState {
                    seat_idx: i,
                    blend: 0.0,
                    standing_up: false,
                });
                true
            }
            InteractTarget::Part(i) => {
                let Some(part) = self.parts.get_mut(i) else { return false };
                if part.spec.opened_by == OpenedBy::Approach {
                    return false;
                }
                if part.spec.locked && !part.open {
                    self.toast = Some(("Locked".into(), 2.0));
                    return true;
                }
                let press = matches!(part.spec.motion, Motion::Press { .. });
                let (open, handle) = (press || !part.open, part.handle().as_vec3());
                part.by_approach = false;
                self.set_part_open(i, open, 0);
                self.start_reach(handle, if press { ReachKind::LightSwitch } else { ReachKind::DoorHandle }, 0.52);
                true
            }
            InteractTarget::StandUp => {
                if let Some(s) = &mut self.seated {
                    s.standing_up = true;
                    return true;
                }
                false
            }
        }
    }

    /// Whether any plan part is still on its way.
    pub fn parts_moving(&self) -> bool {
        self.parts.iter().any(|p| p.dirty || p.frac != p.goal())
    }

    /// Opens or shuts the part `id` nearest `near` (a scripted walk's hand). False: no such part.
    pub fn ask(&mut self, near: DVec3, id: &str, open: bool) -> bool {
        let far = |i: &usize| self.parts[*i].handle().distance(near);
        let Some(i) = (0..self.parts.len()).filter(|&i| self.parts[i].chair.is_none() && self.parts[i].spec.id == id).min_by(|a, b| far(a).total_cmp(&far(b))) else { return false };
        self.parts[i].by_approach = false;
        self.set_part_open(i, open, 0);
        true
    }

    fn start_reach(&mut self, world_target: Vec3, kind: ReachKind, duration: f32) {
        self.active_reach = Some(ActiveReach {
            world_target,
            kind,
            elapsed: 0.0,
            duration,
        });
    }

    /// Press the physical garage wall button (triggers right-arm button-press IK, tactile pad
    /// depression, green/lime LED pulse, garage work light, and smooth 4-panel garage door travel).
    pub fn press_garage_wall_button(&mut self) {
        self.garage_open = !self.garage_open;
        self.garage_dirty = true;
        self.button_press_t = 1.0;
        self.button_dirty = true;
        self.garage_work_light_timer = 180.0;
        self.lights_dirty = true;
        let msg = if self.garage_open {
            "Garage door opening..."
        } else {
            "Garage door closing..."
        };
        self.toast = Some((msg.into(), 2.2));
        if let Some(wb) = &self.dyn_data.wall_button {
            self.start_reach(DVec3::from_array(wb.world_pos).as_vec3(), ReachKind::WallButton, 0.58);
        }
    }

    /// Scripted helper: light the living-room fireplace with a reach gesture.
    pub fn script_light_fireplace(&mut self) {
        if !self.fireplace_lit {
            self.fireplace_lit = true;
            self.fireplace_dirty = true;
            self.lights_dirty = true;
            if let Some(fp) = &self.dyn_data.fireplace {
                self.start_reach(DVec3::from_array(fp.world_pos).as_vec3(), ReachKind::LightSwitch, 0.55);
            }
        }
    }

    /// Scripted helper for `house_walk_in`: when the walker reaches a closed front or interior door
    /// along her path, trigger her right-arm handle-reach animation and swing the door smoothly open.
    /// Returns `true` while she should pause for the swinging door right in front of her.
    pub fn script_open_nearby_doors(&mut self, feet: DVec3, kit_doors: &mut KitDoors) -> bool {
        let mut wait_for_swing = false;
        // Street-facing wrought-iron tunnel security gate
        if let Some(eg) = &self.dyn_data.entry_gate {
            let d = (eg.closed_centre[0] - feet.x).hypot(eg.closed_centre[2] - feet.z);
            let dy = (eg.hinge[1] - feet.y).abs();
            if d < 1.55 && dy < 1.05 {
                if !self.entry_gate_open {
                    self.entry_gate_open = true;
                    self.entry_gate_dirty = true;
                    self.entry_gate_manual_closed = false;
                    if let Some(h) = self.entry_gate_handle_world() {
                        self.start_reach(h, ReachKind::DoorHandle, 0.56);
                    }
                }
                if self.entry_gate_frac < 0.78 {
                    wait_for_swing = true;
                }
            }
        }
        // Front house door
        if let Some(fd) = &self.dyn_data.front_door {
            let d = (fd.handle_world[0] - feet.x).hypot(fd.handle_world[2] - feet.z);
            let dy = (fd.hinge[1] - feet.y).abs();
            if d < 1.15 && dy < 0.85 {
                if !self.front_door_open {
                    if kit_doors.set_front_door_open(self.dyn_data.building, true) {
                        self.front_door_open = true;
                        self.start_reach(DVec3::from_array(fd.handle_world).as_vec3(), ReachKind::DoorHandle, 0.58);
                    }
                }
                if let Some((_, _, moving)) = kit_doors.front_door_state(self.dyn_data.building)
                    && moving
                {
                    wait_for_swing = true;
                }
            }
        }
        // Closed interior room doors
        for i in 0..self.dyn_data.interior_doors.len() {
            let def = &self.dyn_data.interior_doors[i];
            let d = (def.closed_centre[0] - feet.x).hypot(def.closed_centre[2] - feet.z);
            let dy = (def.hinge[1] - feet.y).abs();
            if d < 1.25 && dy < 0.90 {
                let st = &mut self.interior_doors[i];
                if !st.open {
                    st.open = true;
                    st.dirty = true;
                    let h = self.interior_door_handle_world(i);
                    self.start_reach(h, ReachKind::DoorHandle, 0.52);
                }
                if self.interior_doors[i].frac < 0.82 {
                    wait_for_swing = true;
                }
            }
        }
        wait_for_swing
    }

    /// Advance all animations, dynamic colliders, fireplace flicker, and player pose state.
    pub fn step(
        &mut self,
        dt: f64,
        player: &mut Player,
        move_requested: bool,
        kit_doors: Option<&KitDoors>,
        cw: &mut CollisionWorld,
    ) {
        let dt_f = dt as f32;
        self.clock_s += dt_f;

        if let Some((_, rem)) = &mut self.toast {
            *rem -= dt_f;
            if *rem <= 0.0 {
                self.toast = None;
            }
        }

        // Sync front door warm-white interior liner with `KitDoors`
        if let Some(kd) = kit_doors {
            crate::house_sound::doors(kd);
            let open = kd.open_entries();
            self.front_leaves = open
                .iter()
                .filter(|e| e.interior.plan_pose.is_some() && (self.dyn_data.front_door.is_none() || e.building != self.dyn_data.building))
                .filter_map(|e| {
                    let (p, handle, open) = kd.front_leaf(e.building)?;
                    let (sin, cos) = (p.yaw.sin().abs(), p.yaw.cos().abs());
                    let r = DVec3::new(p.half.x * cos + p.half.z * sin, p.half.y, p.half.x * sin + p.half.z * cos);
                    Some(FrontLeaf { building: e.building, lo: p.centre - r, hi: p.centre + r, handle, open })
                })
                .collect();
            self.sync_plan_houses(&open, cw, kd.items.as_deref());
            self.ensure_colliders(cw, kd.is_house_open(self.dyn_data.building));
            if let Some((angle_rad, target_open, _)) = kd.front_door_state(self.dyn_data.building) {
                self.front_door_open = target_open;
                if (angle_rad - self.front_door_angle).abs() > 1e-5 {
                    self.front_door_angle = angle_rad;
                    self.front_door_dirty = true;
                }
            }
        }

        let revision = house_settings::revision();
        if revision != self.edits_seen {
            self.edits_seen = revision;
            self.apply_edits(cw);
        }

        // no leaf, gate or panel moves into the body standing here; one it asked to open, it steps back from
        let body = player.position(cw);
        let mut back = self.step_parts(dt, body, cw).or_else(|| kit_doors.and_then(|kd| kd.give_way));

        // Advance street-facing wrought-iron tunnel entry gate (automatic gentle swing-open on
        // player approach when unlocked + smooth click/E toggle) and update its Rapier collider
        if let Some(eg) = self.dyn_data.entry_gate.clone() {
            let feet = player.position(cw);
            let dist = (eg.closed_centre[0] - feet.x).hypot(eg.closed_centre[2] - feet.z);
            let dy = (eg.hinge[1] - feet.y).abs();
            if dist > 2.40 {
                self.entry_gate_manual_closed = false;
            }
            if !self.entry_gate_open && !self.entry_gate_manual_closed && dist < ENTRY_GATE_APPROACH_M && dy < 1.05 {
                self.entry_gate_open = true;
                self.gate_asked = false;
                self.entry_gate_dirty = true;
                if self.active_reach.is_none()
                    && let Some(h) = self.entry_gate_handle_world()
                {
                    self.start_reach(h, ReachKind::DoorHandle, 0.54);
                }
            }
            let prev = self.entry_gate_frac;
            let by = if self.entry_gate_open { dt } else { -dt } / ENTRY_GATE_SWING_S;
            let next = (prev + by).clamp(0.0, 1.0);
            let pose = |f: f64| leaf_pose(eg.hinge, eg.closed_centre, eg.half, eg.closed_yaw, smoothstep(f) * eg.swing_rad);
            if next != prev && !pose(next).enters(&pose(prev), body) {
                self.entry_gate_frac = next;
            } else if next != prev && self.entry_gate_open && self.gate_asked {
                back = Some(pose(prev).away(body));
            }
            if (self.entry_gate_frac - prev).abs() > 1e-6 {
                self.entry_gate_dirty = true;
                let a = smoothstep(self.entry_gate_frac) * eg.swing_rad;
                let hinge = DVec3::from_array(eg.hinge);
                let centre = hinge + DQuat::from_rotation_y(a) * (DVec3::from_array(eg.closed_centre) - hinge);
                if let Some(c) = &self.entry_gate_collider {
                    c.move_to(cw, centre, eg.closed_yaw + a);
                }
            }
        }

        // Advance interior room doors & update their Rapier colliders
        for (def, st) in self.dyn_data.interior_doors.iter().zip(self.interior_doors.iter_mut()) {
            let prev = st.frac;
            let by = if st.open { dt } else { -dt } / INTERIOR_DOOR_SWING_S;
            let next = (prev + by).clamp(0.0, 1.0);
            let pose = |f: f64| leaf_pose(def.hinge, def.closed_centre, def.half, def.closed_yaw, smoothstep(f) * def.swing_rad);
            if next != prev && !pose(next).enters(&pose(prev), body) {
                st.frac = next;
            } else if next != prev && st.open {
                back = Some(pose(prev).away(body));
            }
            if (st.frac - prev).abs() > 1e-6 {
                st.dirty = true;
                let a = smoothstep(st.frac) * def.swing_rad;
                let hinge = DVec3::from_array(def.hinge);
                let centre = hinge + DQuat::from_rotation_y(a) * (DVec3::from_array(def.closed_centre) - hinge);
                if let Some(c) = &st.collider {
                    c.move_to(cw, centre, def.closed_yaw + a);
                }
            }
        }

        player.give_way = back.map_or(DVec3::ZERO, |d| d * GIVE_WAY_MPS);
        if back.is_some() && player.give_way_stuck {
            self.toast = Some(("No room to step back".into(), 0.5));
        }

        // Advance articulated 4-panel sectional garage door & barrier collider
        let prev_g = self.garage_frac;
        let by = if self.garage_open { dt } else { -dt } / GARAGE_DOOR_TRAVEL_S;
        let next = (prev_g + by).clamp(0.0, 1.0);
        // the barrier comes back under 0.72: the door waits there while someone stands in it
        let under = next < 0.72
            && prev_g >= 0.72
            && self.dyn_data.garage_door.as_ref().is_some_and(|g| {
                let barrier = BoxPose { centre: DVec3::from_array(g.barrier_centre), half: DVec3::from_array(g.barrier_half), yaw: g.barrier_yaw };
                barrier.distance(body).is_some_and(|d| d < BODY_M)
            });
        if !under {
            self.garage_frac = next;
        }
        let garage_moving = (self.garage_frac - prev_g).abs() > 1e-6;
        if garage_moving {
            self.garage_dirty = true;
            self.button_dirty = true; // pulse green LED while moving!
            if let (Some(gd), Some(bar)) = (&self.dyn_data.garage_door, &self.garage_barrier) {
                let want_active = self.garage_frac < 0.72;
                if want_active != self.garage_barrier_active {
                    let mut centre = DVec3::from_array(gd.barrier_centre);
                    if !want_active {
                        centre.y = gd.header_y + 4.5;
                    }
                    bar.move_to(cw, centre, gd.barrier_yaw);
                    self.garage_barrier_active = want_active;
                }
            }
        }

        // Wall button tactile spring return
        if self.button_press_t > 0.0 {
            self.button_press_t = (self.button_press_t - dt_f / 0.34).max(0.0);
            self.button_dirty = true;
        }
        if self.garage_work_light_timer > 0.0 {
            let was_on = self.garage_work_light_timer > 0.0;
            self.garage_work_light_timer = (self.garage_work_light_timer - dt_f).max(0.0);
            if was_on && self.garage_work_light_timer <= 0.0 {
                self.lights_dirty = true;
            }
        }

        // Light switch rocker paddles
        for i in 0..self.switches_on.len() {
            let target = if self.switches_on[i] { 1.0 } else { 0.0 };
            let cur = self.switches_frac[i];
            if (cur - target).abs() > 1e-4 {
                let step = dt_f * 9.0;
                self.switches_frac[i] = if cur < target { (cur + step).min(target) } else { (cur - step).max(target) };
                self.switches_dirty[i] = true;
            }
        }

        // Fireplace flickering flames + warm pulsing hearth light
        if self.fireplace_lit {
            self.fireplace_time += dt_f;
            self.fireplace_dirty = true;
            self.lights_dirty = true;
        }

        // Right-arm reach IK timer
        if let Some(reach) = &mut self.active_reach {
            reach.elapsed += dt_f;
            if reach.elapsed >= reach.duration {
                self.active_reach = None;
            }
        }

        // Smooth seated pose (moving with WASD/Space stands right back up!)
        if let Some(s) = &mut self.seated {
            if move_requested && s.blend > 0.25 {
                s.standing_up = true;
            }
            if s.standing_up {
                s.blend = (s.blend - dt_f * 3.2).max(0.0);
                if s.blend <= 0.001 {
                    if let Some(seat) = self.dyn_data.seats.get(s.seat_idx) {
                        player.character.teleport_feet(DVec3::from_array(seat.stand_feet));
                        player.ground_speed = 0.0;
                    }
                    self.seated = None;
                }
            } else {
                s.blend = (s.blend + dt_f * 3.0).min(1.0);
                if let Some(seat) = self.dyn_data.seats.get(s.seat_idx) {
                    player.character.teleport_feet(DVec3::from_array(seat.seat_feet));
                    player.facing_yaw = seat.yaw;
                    player.ground_speed = 0.0;
                }
            }
        }

        if self.lights_dirty {
            self.rebuild_live_lights();
        }
    }

    fn rebuild_live_lights(&mut self) {
        self.live_lights.clone_from(&self.dyn_data.base_lights);
        for (i, sw) in self.dyn_data.light_switches.iter().enumerate() {
            if !self.switches_on[i] {
                for &li in &sw.light_indices {
                    if let Some(l) = self.live_lights.get_mut(li) {
                        *l = scale_light_candela(*l, 0.0);
                    }
                }
            }
        }
        for (i, lamp) in self.dyn_data.lamps.iter().enumerate() {
            if !self.lamps_on[i]
                && let Some(l) = self.live_lights.get_mut(lamp.light_index)
            {
                *l = scale_light_candela(*l, 0.0);
            }
        }
        if let Some(fp) = &self.dyn_data.fireplace
            && let Some(l) = self.live_lights.get_mut(fp.light_index)
        {
            if self.fireplace_lit {
                let t = self.fireplace_time;
                let flick = 1.0 + 0.14 * (t * 7.3).sin() + 0.09 * (t * 13.7 + 1.1).sin() + 0.05 * (t * 21.1).cos();
                *l = set_light_candela(*l, 420.0 * flick);
            } else {
                *l = set_light_candela(*l, 0.0);
            }
        }
        if let Some(wl) = self.dyn_data.garage_work_light_index
            && let Some(l) = self.live_lights.get_mut(wl)
        {
            let cd = if self.garage_work_light_timer > 0.0 || self.garage_open { 420.0 } else { 0.0 };
            *l = set_light_candela(*l, cd);
        }
    }

    /// Current procedural player pose override for `PlayerVisual::house_action`.
    pub fn player_action_pose(&self) -> PlayerActionPose {
        if let Some(s) = &self.seated {
            return PlayerActionPose::Sit {
                seat_height_m: 0.44,
                blend: s.blend,
            };
        }
        if let Some(r) = &self.active_reach {
            let progress = (r.elapsed / r.duration.max(1e-3)).clamp(0.0, 1.0);
            return PlayerActionPose::Reach {
                world_target: r.world_target,
                progress,
                kind: r.kind,
            };
        }
        PlayerActionPose::None
    }

    /// Smooth camera eye drop (m) while seated on a sofa or chair.
    pub fn camera_drop_m(&self) -> f64 {
        self.seated.as_ref().map_or(0.0, |s| 0.44 * s.blend as f64)
    }

    /// Upload all dirty dynamic vertices and toggled/flickering interior lights to the GPU.
    pub fn upload(
        &mut self,
        renderer: &eo_render::Renderer,
        queue: &eo_render::wgpu::Queue,
        light_base: Option<u32>,
        shop_gen: u64,
    ) {
        // 1. Exterior front door warm-white interior liner + brass handles
        if self.front_door_dirty {
            if let Some(fd) = &self.dyn_data.front_door {
                let pivot = DVec3::from_array(fd.hinge).as_vec3();
                let a = self.front_door_angle as f32;
                for span in &fd.spans {
                    let moved = rotate_span_y(span, pivot, a);
                    renderer.write_vertices(queue, span.vertex_at, &moved);
                }
            }
            self.front_door_dirty = false;
        }

        // 1b. Swinging wrought-iron tunnel entry gate
        if self.entry_gate_dirty {
            if let Some(eg) = &self.dyn_data.entry_gate {
                let pivot = DVec3::from_array(eg.hinge).as_vec3();
                let a = (smoothstep(self.entry_gate_frac) * eg.swing_rad) as f32;
                for span in &eg.spans {
                    let moved = rotate_span_y(span, pivot, a);
                    renderer.write_vertices(queue, span.vertex_at, &moved);
                }
            }
            self.entry_gate_dirty = false;
        }

        // 2. Interior room doors
        for (def, st) in self.dyn_data.interior_doors.iter().zip(self.interior_doors.iter_mut()) {
            if !st.dirty {
                continue;
            }
            let pivot = DVec3::from_array(def.hinge).as_vec3();
            let a = (smoothstep(st.frac) * def.swing_rad) as f32;
            for span in &def.spans {
                let moved = rotate_span_y(span, pivot, a);
                renderer.write_vertices(queue, span.vertex_at, &moved);
            }
            st.dirty = false;
        }

        // 3. Articulated 4-panel sectional garage door + overhead LiftMaster trolley
        if self.garage_dirty {
            if let Some(gd) = &self.dyn_data.garage_door {
                let eased = smoothstep(self.garage_frac);
                for p in 0..4usize {
                    for span in &gd.panels[p] {
                        let moved = transform_garage_panel(gd, p, eased, span);
                        renderer.write_vertices(queue, span.vertex_at, &moved);
                    }
                }
                // Slide ceiling opener trolley cleanly back in lockstep with top panel 3
                let (_, w_top3) = garage_track_point(gd, 4.0 * gd.panel_h + eased * gd.travel);
                let dw = (w_top3 - 0.14 - gd.trolley_w0).min(0.0);
                let shift = Vec3::new((gd.basis.n[0] * dw) as f32, 0.0, (gd.basis.n[1] * dw) as f32);
                for span in &gd.trolley_spans {
                    let moved: Vec<Vertex> = span
                        .rest
                        .iter()
                        .map(|r| Vertex {
                            pos: (Vec3::from_array(r.pos) + shift).to_array(),
                            ..*r
                        })
                        .collect();
                    renderer.write_vertices(queue, span.vertex_at, &moved);
                }
            }
            self.garage_dirty = false;
        }

        // 4. Physical garage wall button pad depression + amber/green emissive status LEDs
        if self.button_dirty {
            if let Some(wb) = &self.dyn_data.wall_button {
                let dep = (self.button_press_t * std::f32::consts::PI).sin().max(0.0) * 0.009;
                let shift = Vec3::new(-wb.out_normal[0] as f32 * dep, 0.0, -wb.out_normal[2] as f32 * dep);
                for span in &wb.pad_spans {
                    let moved: Vec<Vertex> = span
                        .rest
                        .iter()
                        .map(|r| Vertex {
                            pos: (Vec3::from_array(r.pos) + shift).to_array(),
                            ..*r
                        })
                        .collect();
                    renderer.write_vertices(queue, span.vertex_at, &moved);
                }
                let moving = (self.garage_open && self.garage_frac < 0.999) || (!self.garage_open && self.garage_frac > 0.001);
                let piv = Vec3::from_array(wb.led_pivot);
                let (amber_s, green_s) = if moving {
                    let pulse = 0.65 + 0.35 * (self.clock_s * 12.0).sin().abs();
                    (0.0, pulse)
                } else if self.garage_open {
                    (0.0, 1.0)
                } else {
                    (1.0, 0.0)
                };
                if let Some(sp) = &wb.led_amber_span {
                    let v = scale_span_about(sp, piv, amber_s);
                    renderer.write_vertices(queue, sp.vertex_at, &v);
                }
                if let Some(sp) = &wb.led_green_span {
                    let v = scale_span_about(sp, piv, green_s);
                    renderer.write_vertices(queue, sp.vertex_at, &v);
                }
            }
            self.button_dirty = false;
        }

        // 5. Wall rocker light switches + ceiling fixture bulb glow
        for i in 0..self.dyn_data.light_switches.len() {
            if !self.switches_dirty[i] {
                continue;
            }
            let sw = &self.dyn_data.light_switches[i];
            let piv = DVec3::from_array(sw.pivot).as_vec3();
            let axis = DVec3::from_array(sw.tilt_axis).as_vec3().normalize_or(Vec3::Z);
            let tilt = (self.switches_frac[i] - 0.5) * 0.55;
            let q = Quat::from_axis_angle(axis, tilt);
            for span in &sw.paddle_spans {
                let moved: Vec<Vertex> = span
                    .rest
                    .iter()
                    .map(|r| {
                        let p = piv + q * (Vec3::from_array(r.pos) - piv);
                        let n = q * eo_assets::glb::unpack_normal(r.normal);
                        Vertex {
                            pos: p.to_array(),
                            normal: (r.normal & 0xff00_0000) | eo_assets::glb::pack_normal(n),
                            color: r.color,
                        }
                    })
                    .collect();
                renderer.write_vertices(queue, span.vertex_at, &moved);
            }
            let bulb_s = if self.switches_on[i] { 1.0 } else { 0.0 };
            for (span, &bpiv) in sw.bulb_spans.iter().zip(sw.bulb_pivots.iter()) {
                let v = scale_span_about(span, Vec3::from_array(bpiv), bulb_s);
                renderer.write_vertices(queue, span.vertex_at, &v);
            }
            self.switches_dirty[i] = false;
        }

        // 6. Animated fireplace embers & flickering flame tongues
        if self.fireplace_dirty {
            if let Some(fp) = &self.dyn_data.fireplace {
                let orig = Vec3::from_array(fp.fire_origin);
                if !self.fireplace_lit {
                    for span in fp.ember_spans.iter().chain(fp.flame_spans.iter()) {
                        let v = scale_span_about(span, orig, 0.0);
                        renderer.write_vertices(queue, span.vertex_at, &v);
                    }
                } else {
                    let t = self.fireplace_time;
                    let ember_s = 0.96 + 0.06 * (t * 4.5).sin();
                    for span in &fp.ember_spans {
                        let v = scale_span_about(span, orig, ember_s);
                        renderer.write_vertices(queue, span.vertex_at, &v);
                    }
                    for (si, span) in fp.flame_spans.iter().enumerate() {
                        let phase = si as f32 * 1.7;
                        let moved: Vec<Vertex> = span
                            .rest
                            .iter()
                            .enumerate()
                            .map(|(vi, rest)| {
                                let d = Vec3::from_array(rest.pos) - orig;
                                let h_norm = (d.y / 0.34).clamp(0.0, 1.4);
                                let sy = 0.88 + 0.24 * (t * 9.5 + phase + (vi as f32) * 0.23).sin();
                                let sway_x = 0.024 * h_norm * (t * 11.2 + phase + d.z * 7.0).sin();
                                let sway_z = 0.024 * h_norm * (t * 8.7 + phase + d.x * 7.0).cos();
                                let sxz = 0.92 + 0.12 * (t * 13.0 + phase).cos();
                                let p = orig + Vec3::new(d.x * sxz + sway_x, d.y * sy, d.z * sxz + sway_z);
                                Vertex { pos: p.to_array(), ..*rest }
                            })
                            .collect();
                        renderer.write_vertices(queue, span.vertex_at, &moved);
                    }
                }
            }
            self.fireplace_dirty = false;
        }

        // Plan parts: the same vertex writes, for the nodes that have a mesh
        for part in self.parts.iter_mut().filter(|p| p.dirty) {
            if !part.exit && part.meshes.iter().all(Vec::is_empty) && !self.no_mesh_logged {
                self.no_mesh_logged = true;
                eprintln!("plan parts: '{}' has no item mesh yet; parts without one are not drawn", part.spec.id);
            }
            part.write_mesh(renderer, queue);
        }

        // 7. Live GPU shop lights patch (re-applies cleanly whenever shop_lights rebuilds too!)
        if let Some(base) = light_base
            && (self.lights_dirty || self.last_shop_gen != shop_gen)
            && !self.live_lights.is_empty()
        {
            renderer.look.sky.write_shop_lights_at(queue, base, &self.live_lights);
            self.lights_dirty = false;
            self.last_shop_gen = shop_gen;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::house_furnishings::{DynamicWallButton, StuccoHouseDynamic};

    fn dummy_garage() -> DynamicGarageDoor {
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let floor_y = 0.0;
        let header_y = 2.16;
        let track_y = 2.46;
        let panel_h = (header_y - floor_y) / 4.0;
        let curve_r = 0.28;
        let travel = (track_y - curve_r - floor_y) + std::f64::consts::FRAC_PI_2 * curve_r + 0.14;
        let mut panels: [Vec<DynamicVertSpan>; 4] = Default::default();
        for p in 0..4 {
            let y0 = floor_y + p as f64 * panel_h;
            let y1 = y0 + panel_h;
            panels[p].push(DynamicVertSpan {
                vertex_at: p as u32 * 2,
                rest: vec![
                    Vertex { pos: [0.0, y0 as f32, 0.0], normal: eo_assets::glb::pack_normal(Vec3::Z), color: 0xffff_ffff },
                    Vertex { pos: [0.0, y1 as f32, 0.0], normal: eo_assets::glb::pack_normal(Vec3::Z), color: 0xffff_ffff },
                ],
            });
        }
        DynamicGarageDoor {
            basis: bs,
            s0: -1.3,
            s1: 1.3,
            floor_y,
            header_y,
            track_y,
            curve_r: 0.28,
            w_closed: 0.0,
            panel_h,
            travel,
            panels,
            trolley_spans: vec![],
            trolley_w0: -0.14,
            barrier_centre: [0.0, 1.08, 0.0],
            barrier_half: [1.3, 1.08, 0.06],
            barrier_yaw: 0.0,
            pick_min: [-1.3, 0.0, -0.1],
            pick_max: [1.3, 2.16, 0.1],
        }
    }

    #[test]
    fn garage_door_starts_closed_and_rolls_up_along_curved_l_track() {
        let g = dummy_garage();
        // At open_frac = 0.0: panel 0 spans floor..panel_h vertically at w_closed = 0.0.
        let p0_closed = transform_garage_panel(&g, 0, 0.0, &g.panels[0][0]);
        assert!((p0_closed[0].pos[1] - 0.0).abs() < 1e-4);
        assert!((p0_closed[1].pos[1] - g.panel_h as f32).abs() < 1e-4);
        assert!(p0_closed[0].pos[2].abs() < 1e-4);

        // At open_frac = 1.0: all 4 panels lie horizontally overhead at y ≈ track_y and w < -curve_r.
        for p in 0..4 {
            let moved = transform_garage_panel(&g, p, 1.0, &g.panels[p][0]);
            for v in &moved {
                assert!(v.pos[0].is_finite() && v.pos[1].is_finite() && v.pos[2].is_finite());
                assert!((v.pos[1] - g.track_y as f32).abs() < 0.05, "panel {p} y={} expected near track_y={}", v.pos[1], g.track_y);
                assert!(v.pos[2] < -0.10, "panel {p} z={} should retract backward inside garage", v.pos[2]);
            }
        }
        // Adjacent hinged panel edges meet cleanly at intermediate open_frac = 0.45!
        for p in 0..3 {
            let a = transform_garage_panel(&g, p, 0.45, &g.panels[p][0]);
            let b = transform_garage_panel(&g, p + 1, 0.45, &g.panels[p + 1][0]);
            let gap = Vec3::from_array(a[1].pos).distance(Vec3::from_array(b[0].pos));
            assert!(gap < 0.03, "hinge gap between panel {p} and {} was {gap:.4} m", p + 1);
        }
    }

    #[test]
    fn clicking_wall_button_opens_garage_and_triggers_reach_pose() {
        let dyn_data = StuccoHouseDynamic {
            building: 42,
            garage_door: Some(dummy_garage()),
            wall_button: Some(DynamicWallButton {
                world_pos: [1.5, 1.32, -2.0],
                out_normal: [-1.0, 0.0, 0.0],
                stand_pos: [0.85, 0.0, -2.0],
                face_yaw: std::f64::consts::FRAC_PI_2,
                pick_min: [1.34, 1.14, -2.16],
                pick_max: [1.66, 1.50, -1.84],
                pad_spans: vec![],
                led_amber_span: None,
                led_green_span: None,
                led_pivot: [1.46, 1.36, -2.0],
            }),
            ..Default::default()
        };
        let mut hi = HouseInteraction::new(dyn_data);
        assert!(!hi.garage_is_open());
        assert_eq!(hi.garage_open_fraction(), 0.0);

        let eye = DVec3::new(0.4, 1.35, -2.0);
        let fwd = DVec3::new(1.0, -0.02, 0.0).normalize();
        let feet = DVec3::new(0.4, 0.0, -2.0);
        let hit = hi.hovered_target(eye, fwd, feet, true);
        assert_eq!(hit.as_ref().map(|h| h.0), Some(InteractTarget::GarageWallButton));

        hi.press_garage_wall_button();
        assert!(hi.garage_is_open());
        assert!(matches!(hi.player_action_pose(), PlayerActionPose::Reach { kind: ReachKind::WallButton, .. }));
    }

    #[test]
    fn entry_gate_starts_closed_and_swings_open_on_click_and_approach() {
        let eg = crate::house_furnishings::DynamicEntryGate {
            hinge: [6.04, 0.0, -0.12],
            closed_centre: [6.82, 1.20, -0.12],
            half: [0.78, 1.18, 0.04],
            closed_yaw: 0.0,
            swing_rad: std::f64::consts::FRAC_PI_2,
            handle_world: [7.48, 1.05, -0.12],
            spans: vec![],
        };
        let dyn_data = StuccoHouseDynamic {
            building: 7,
            entry_gate: Some(eg),
            ..Default::default()
        };
        let mut hi = HouseInteraction::new(dyn_data);
        assert!(!hi.entry_gate_is_open(), "entry gate must start closed by default");
        assert_eq!(hi.entry_gate_open_fraction(), 0.0);

        let eye = DVec3::new(6.82, 1.35, 1.30);
        let fwd = DVec3::new(0.0, -0.05, -1.0).normalize();
        let feet = DVec3::new(6.82, 0.0, 1.30);
        let hit = hi.hovered_target(eye, fwd, feet, true);
        assert_eq!(hit.as_ref().map(|h| h.0), Some(InteractTarget::EntryGate));
        assert_eq!(hit.as_ref().map(|h| h.1.as_str()), Some("Open Entry Gate"));

        hi.set_entry_gate_open(true);
        assert!(hi.entry_gate_is_open());
        assert_eq!(hi.label_for(InteractTarget::EntryGate), "Close Entry Gate");
    }

    #[test]
    fn furnished_stucco_row_full_interactive_tour_reaches_garage_and_opens_door() {
        use eo_player::world::{BuildingSet, CollisionWorld};
        use eo_player::StepInput;
        use std::sync::Arc;

        let _flags = crate::house_furnishings::house_plan_guard();
        eo_render::enterable::set_house_plans(true);
        eo_render::enterable::set_house_interior_detail(true);
        eo_kit::archetypes::stucco_row::set_open_bay_windows(true);

        let paths = eo_data::DataPaths::discover().unwrap();
        let city = Arc::new(eo_data::City::load(&paths).unwrap());
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
        let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        let o = eo_street::StreetOptions::load().unwrap();
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let sw = Arc::new(eo_street::StreetWorld::build(
            o,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        let e = crate::kit_doors::walk_in_house(&kc, &city, &sw).expect("featured stucco row");
        let kit_lib = eo_assets::KitLibrary::load().unwrap();
        let mut materials = eo_render::authored::MaterialTable::new();
        let (sh, _hero) = crate::house_furnishings::StuccoHouseInterior::build_for_entry(&paths.repo_root, &e, &kit_lib, &mut materials).unwrap();
        let mut scene = eo_render::scene::Scene {
            vertices: vec![],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let (_, dyn_handles) = sh.append(&mut scene, &materials, None);

        let tour = crate::kit_doors::tour_route(&e, &sh.colliders).expect("tour route");
        let (start_xz, start_yaw) = crate::kit_doors::walk_in_start(&e);
        let construction = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let buildings = Arc::new(BuildingSet::from_city(&city, construction).with_separate_prisms(true));
        let ground: Arc<dyn eo_player::world::GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(sw.clone(), None));
        let mut cw = CollisionWorld::new(ground, buildings, 2);
        cw.load_blocking(DVec3::new(start_xz[0], 0.0, start_xz[1]), 160.0);

        let mut extra = e.barrier.clone();
        for bx in &sh.colliders {
            let rot = DQuat::from_rotation_y(bx.yaw);
            let c = DVec3::from_array(bx.center);
            let h = DVec3::from_array(bx.half);
            let corner = |sx: f64, sy: f64, sz: f64| (c + rot * DVec3::new(h.x * sx, h.y * sy, h.z * sz)).to_array();
            let v = [
                corner(-1.0, -1.0, -1.0), corner(1.0, -1.0, -1.0), corner(1.0, -1.0, 1.0), corner(-1.0, -1.0, 1.0),
                corner(-1.0, 1.0, -1.0), corner(1.0, 1.0, -1.0), corner(1.0, 1.0, 1.0), corner(-1.0, 1.0, 1.0),
            ];
            for [a, b, c, d] in [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]] {
                extra.push([v[a], v[b], v[c]]);
                extra.push([v[a], v[c], v[d]]);
            }
        }
        cw.open_building(e.building, &e.ring, &e.walk, &extra);

        let mut hi = HouseInteraction::new(dyn_handles);
        hi.ensure_colliders(&mut cw, true);
        assert!(!hi.garage_is_open());

        let y0 = cw.arrival_y(start_xz[0], start_xz[1]);
        let mut player = Player::new(DVec3::new(start_xz[0], y0 + 0.05, start_xz[1]), start_yaw);
        let dt = 1.0 / 60.0;
        let mut inside_at = None;
        let mut stair_next = 0usize;
        let mut stand_pause = 0usize;
        let mut stand_paused_once = false;
        let mut stair_done = None;
        let mut garage_stage = 0u8;
        let mut garage_btn_pause = 0usize;
        let mut front_open = false;

        eprintln!("tour has {} waypoints, dest_y={:.2}, {} interior doors", tour.waypoints.len(), tour.dest_y, hi.dyn_data.interior_doors.len());
        for (wi, wp) in tour.waypoints.iter().enumerate() {
            let bs = e.door.basis;
            let s = (wp[0] - bs.origin[0]) * bs.u[0] + (wp[1] - bs.origin[1]) * bs.u[1];
            let w = (wp[0] - bs.origin[0]) * bs.n[0] + (wp[1] - bs.origin[1]) * bs.n[1];
            eprintln!("  wp[{wi:02}]: s={s:.2} w={w:.2}");
        }

        for frame in 0..2900usize {
            let p = player.position(&cw);
            // Simulate front door + interior doors opening on approach
            let mut door_wait = false;
            if let Some(fd) = &hi.dyn_data.front_door {
                if (fd.handle_world[0] - p.x).hypot(fd.handle_world[2] - p.z) < 1.15 && (fd.hinge[1] - p.y).abs() < 0.85 {
                    front_open = true;
                }
            }
            for di in 0..hi.dyn_data.interior_doors.len() {
                let def = &hi.dyn_data.interior_doors[di];
                let d = (def.closed_centre[0] - p.x).hypot(def.closed_centre[2] - p.z);
                if d < 1.25 && (def.hinge[1] - p.y).abs() < 0.90 {
                    if !hi.interior_doors[di].open {
                        hi.interior_doors[di].open = true;
                        eprintln!("frame {frame}: opening interior door {} ({} <-> {})", def.id, def.from, def.to);
                    }
                    if hi.interior_doors[di].frac < 0.82 {
                        door_wait = true;
                    }
                }
            }
            let input = if let Some(_) = inside_at {
                if door_wait {
                    StepInput::default()
                } else if stand_pause > 0 {
                    stand_pause -= 1;
                    if stand_pause == 55 {
                        hi.script_light_fireplace();
                    }
                    StepInput::default()
                } else {
                    while stair_next < tour.waypoints.len() && (tour.waypoints[stair_next][0] - p.x).hypot(tour.waypoints[stair_next][1] - p.z) < 0.35 {
                        eprintln!("frame {frame}: reached wp[{stair_next}] at y={:.2}", p.y);
                        if !stand_paused_once && tour.stand_index == Some(stair_next) {
                            stand_paused_once = true;
                            stand_pause = 75;
                            stair_next += 1;
                            break;
                        }
                        stair_next += 1;
                    }
                    if stand_pause > 0 {
                        StepInput::default()
                    } else if stair_next < tour.waypoints.len() {
                        player.yaw = (tour.waypoints[stair_next][0] - p.x).atan2(tour.waypoints[stair_next][1] - p.z);
                        StepInput { move_y: 1.0, ..Default::default() }
                    } else {
                        stair_done.get_or_insert(frame);
                        if let Some((wb_stand, wb_yaw)) = hi.wall_button_stand_pose() {
                            match garage_stage {
                                0 => {
                                    if (wb_stand.x - p.x).hypot(wb_stand.z - p.z) > 0.24 {
                                        player.yaw = (wb_stand.x - p.x).atan2(wb_stand.z - p.z);
                                        StepInput { move_y: 1.0, ..Default::default() }
                                    } else {
                                        garage_stage = 1;
                                        garage_btn_pause = 44;
                                        eprintln!("frame {frame}: arrived at garage wall button");
                                        StepInput::default()
                                    }
                                }
                                1 => {
                                    player.yaw = wb_yaw;
                                    if garage_btn_pause == 34 {
                                        hi.press_garage_wall_button();
                                        eprintln!("frame {frame}: pressed garage wall button!");
                                    }
                                    if garage_btn_pause > 0 { garage_btn_pause -= 1; } else { garage_stage = 2; }
                                    StepInput::default()
                                }
                                _ => StepInput::default(),
                            }
                        } else {
                            StepInput::default()
                        }
                    }
                }
            } else {
                let wait = frame < 30 || door_wait;
                StepInput { move_y: if wait { 0.0 } else { 1.0 }, ..Default::default() }
            };
            player.fixed_step(&mut cw, &input);
            hi.step(dt, &mut player, false, None, &mut cw);
            let p_now = player.position(&cw);
            if inside_at.is_none() && front_open && crate::kit_doors::depth_inside(&e, p_now) > 0.45 && (p_now.y - e.sill).abs() < 0.3 {
                inside_at = Some(frame);
                eprintln!("frame {frame}: inside living room at y={:.2}", p_now.y);
            }
            if frame % 120 == 0 {
                let bs = e.door.basis;
                let s = (p_now.x - bs.origin[0]) * bs.u[0] + (p_now.z - bs.origin[1]) * bs.u[1];
                let w = (p_now.x - bs.origin[0]) * bs.n[0] + (p_now.z - bs.origin[1]) * bs.n[1];
                eprintln!("frame {frame:04}: s={s:.2} w={w:.2} y={:.2} wp={stair_next}/{} garage_frac={:.2}", p_now.y, tour.waypoints.len(), hi.garage_open_fraction());
            }
            if hi.garage_open_fraction() >= 0.99 {
                eprintln!("frame {frame}: garage door FULLY OPEN!");
                break;
            }
        }
        let p_end = player.position(&cw);
        assert!(inside_at.is_some(), "never entered house");
        assert!(stair_done.is_some(), "never completed stair tour to garage (stopped at wp {stair_next}/{}, y={:.2})", tour.waypoints.len(), p_end.y);
        assert!((p_end.y - tour.dest_y).abs() < 0.3, "ended at y={:.2} expected {:.2}", p_end.y, tour.dest_y);
        assert!(hi.garage_open_fraction() >= 0.99, "garage door did not fully open (frac={:.2})", hi.garage_open_fraction());
    }

    fn plan() -> HousePlan {
        serde_json::from_str(
            r#"{"id":"t","archetype":"x","storeys":1,"front_width_m":6,"depth_m":9,"fixed":true,"levels":[{"height_m":2.7,"rooms":[]}],
                "lamps":[{"id":"glow","at":[1,1,2],"color":[1,1,1],"candela":5,"belongs_to":"knob"}],
                "parts":[
                  {"id":"door","handle":[2,4,1],"prompt":"door","seconds":1,"collider":true,
                   "motion":{"type":"hinge","pivot":[1,4,0],"open_deg":90}},
                  {"id":"knob","handle":[1,1,1],"prompt":"lamp","seconds":1,"drives":["glow","effect:hum"],
                   "motion":{"type":"turn","pivot":[1,1,1]}},
                  {"id":"drawer","handle":[3,3,1],"prompt":"drawer","seconds":1,"motion":{"type":"slide","offset":[0,-0.4,0]}},
                  {"id":"button","handle":[4,4,1],"prompt":"button","seconds":1,"motion":{"type":"press","offset":[0,0.01,0]}},
                  {"id":"shutter","handle":[3,0,0],"prompt":"shutter","seconds":1,
                   "motion":{"type":"track","bottom":[3,0,0],"inward":[0,1],"track_up_m":2.3,"radius_m":0.3,"travel_m":2.5,"panels":2,"panel_m":1}},
                  {"id":"blind","handle":[5,2,0.2],"prompt":"blind","seconds":1,"motion":{"type":"raise","folds":4,"height_m":2,"stack_m":0.05}}
                ]}"#,
        )
        .expect("plan")
    }

    fn plan_world() -> CollisionWorld {
        struct Flat;
        impl eo_player::world::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.0
            }
        }
        CollisionWorld::new(std::sync::Arc::new(Flat), std::sync::Arc::new(eo_player::world::BuildingSet::empty()), 1)
    }

    fn plan_house(mirror: bool) -> HouseInteraction {
        let basis = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let mut hi = HouseInteraction::new(StuccoHouseDynamic::default());
        hi.add_plan_house(3, "sf-building-3", &plan(), &PlanPose { basis, shift: 0.2, mirror, width: 6.0, floors: vec![0.0] });
        hi
    }

    const FAR: DVec3 = DVec3::new(50.0, 0.0, 50.0);

    fn close_to(a: DVec3, b: [f64; 3]) {
        assert!(a.distance(DVec3::from_array(b)) < 1e-6, "{a:?} != {b:?}");
    }

    #[test]
    fn plan_parts_move_closed_half_and_open_and_drive_what_they_name() {
        let (mut hi, mut cw) = (plan_house(false), plan_world());
        let mut player = Player::new(FAR, 0.0);
        // closed handles: plan (x, y) stands at world (x + 0.2, up, -y)
        close_to(hi.parts[0].handle(), [2.2, 1.0, -4.0]);
        for i in 0..6 {
            assert!(hi.trigger(InteractTarget::Part(i), &mut player, None, &mut cw));
        }
        assert_eq!(hi.plan_lamp_on(3, "glow"), Some(true));
        assert!(hi.effect_on(3, "hum"));
        hi.step(0.5, &mut player, false, None, &mut cw);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        close_to(hi.parts[0].handle(), [1.2 + c, 1.0, -4.0 - c]);
        close_to(hi.parts[2].handle(), [3.2, 1.0, -2.8]);
        assert!(hi.parts[4].handle().y > 0.5 && hi.parts[5].handle().y > 0.2);
        hi.step(0.5, &mut player, false, None, &mut cw);
        close_to(hi.parts[0].handle(), [1.2, 1.0, -5.0]);
        close_to(hi.parts[2].handle(), [3.2, 1.0, -2.6]);
        close_to(hi.parts[3].handle(), [4.2, 1.0, -4.01]);
        assert!(!hi.parts[3].open, "a pressed button springs back");
        assert!(hi.trigger(InteractTarget::Part(1), &mut player, None, &mut cw));
        assert_eq!(hi.plan_lamp_on(3, "glow"), Some(false));
        assert!(!hi.effect_on(3, "hum"));
    }

    #[test]
    fn a_mirrored_hinge_swings_to_the_same_side_of_the_room() {
        let (mut hi, mut cw) = (plan_house(true), plan_world());
        close_to(hi.parts[0].handle(), [4.2, 1.0, -4.0]);
        hi.set_part_open(0, true, 0);
        hi.step_parts(1.0, FAR, &mut cw);
        // the pivot is at x 5.2; the leaf still swings into the deeper side
        close_to(hi.parts[0].handle(), [5.2, 1.0, -5.0]);
    }

    #[test]
    fn blocked_chair_reports_its_accepted_travel_before_pose_solving() {
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let chair = plan.placements.iter().find(|p| p.id == "seat-0").unwrap();
        let bounds = ([-0.205, -0.214, 0.], [0.205, 0.254, 0.925]);
        let key = crate::house_items::chair_key("shop-a", 0);
        for mirror in [false, true] {
            let mut hi = HouseInteraction::new(StuccoHouseDynamic::default());
            let mut cw = plan_world();
            let basis = eo_kit::frame::Basis { origin: [0., 0.], u: [0.6, 0.8], n: [-0.8, 0.6] };
            let pose = PlanPose { basis, shift: 0.2, mirror, width: plan.front_width_m, floors: vec![0.] };
            hi.add_chair(3, "shop-a", &pose, chair, bounds);
            hi.chair_moves = vec![(key, 0.03)];
            hi.step_parts(1. / 60., FAR, &mut cw);
            let now = hi.parts[0].boxes(hi.parts[0].frac)[0];
            let end = hi.parts[0].boxes(1.)[0];
            let direction = (end.centre - now.centre).normalize();
            let feet = now.centre + direction * (now.half.z + BODY_M + 0.01);
            assert!(end.enters(&now, feet));
            let stops = hi.chair_stops(feet);
            let held = stops.offset(key).unwrap();
            assert!((held - 0.03).abs() < 1e-6);
            assert_eq!(stops.offset(key ^ 1), None);
            hi.chair_moves = vec![(key, eo_sim::interaction::CHAIR_TRAVEL_M)];
            hi.step_parts(1. / 60., feet, &mut cw);
            assert_eq!(hi.parts[0].boxes(hi.parts[0].frac)[0].centre, now.centre);
            assert_eq!(hi.chair_stops(FAR).offset(key), None);
            hi.step_parts(1. / 60., FAR, &mut cw);
            assert_eq!(hi.parts[0].boxes(hi.parts[0].frac)[0].centre, end.centre);
        }
    }

    #[test]
    fn occupied_chair_moves_its_own_mesh_and_collision_box_together() {
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let chair = plan.placements.iter().find(|p| p.id == "seat-0").unwrap();
        let other = plan.placements.iter().find(|p| p.id == "seat-1").unwrap();
        let bounds = ([-0.205, -0.214, 0.], [0.205, 0.254, 0.925]);
        for mirror in [false, true] {
            let mut hi = HouseInteraction::new(StuccoHouseDynamic::default());
            let mut cw = plan_world();
            let basis = eo_kit::frame::Basis { origin: [0., 0.], u: [0.6, 0.8], n: [-0.8, 0.6] };
            let pose = PlanPose { basis, shift: 0.2, mirror, width: plan.front_width_m, floors: vec![0.] };
            hi.add_chair(3, "shop-a", &pose, chair, bounds);
            hi.add_chair(3, "shop-a", &pose, other, bounds);
            let state = resolve(&thing_name("shop-a", &chair.id), Thing::Item(chair));
            let (turn, at) = crate::house_items::item_transform(&state, chair, &pose);
            let vertex = Vertex { pos: at.to_array(), normal: eo_assets::glb::pack_normal(Vec3::Y), color: 0 };
            let span = DynamicVertSpan { vertex_at: 0, rest: vec![vertex] };
            hi.set_part_mesh(3, &chair.id, 0, vec![span.clone()]);
            hi.step_parts(1. / 60., FAR, &mut cw);
            let stationary = hi.parts[1].boxes(0.)[0].centre;
            let origin = hi.parts[0].boxes(0.)[0].centre;
            let key = crate::house_items::chair_key("shop-a", 0);
            for offset in [0.045, 0.08, 0.04, 0.] {
                hi.chair_moves = vec![(key, offset)];
                hi.step_parts(1. / 60., FAR, &mut cw);
                let part = &hi.parts[0];
                let shift = -(turn * Vec3::Z) * offset;
                let mesh = part.moved_vertices(part.moves(part.frac)[0], &span);
                assert!(Vec3::from_array(mesh[0].pos).distance(at + shift) < 0.00001);
                let expected = origin + shift.as_dvec3();
                close_to(part.boxes(part.frac)[0].centre, expected.to_array());
                assert!(cw.physics.colliders.iter().any(|(_, c)| {
                    let at = c.position().translation;
                    c.shape().as_cuboid().is_some()
                        && DVec3::new(at.x as f64, at.y as f64, at.z as f64).distance(expected) < 0.00001
                }));
                assert_eq!(hi.parts[1].boxes(hi.parts[1].frac)[0].centre, stationary);
            }
            // Stream the render vertices out. Player collision stays in place.
            hi.sync_item_meshes(&[]);
            assert_eq!(hi.parts[0].boxes(0.)[0].centre, origin);
            assert!(!hi.ask(FAR, &chair.id, true));
        }
    }

    #[test]
    fn item_meshes_reach_their_own_part_and_are_taken_back() {
        let mut plan = plan();
        // the drawer is an item's part; the door is the house's
        plan.parts[2].placement = Some("unit".into());
        let basis = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let mut hi = HouseInteraction::new(StuccoHouseDynamic::default());
        hi.add_plan_house(3, "sf-building-3", &plan, &PlanPose { basis, shift: 0.0, mirror: false, width: 6.0, floors: vec![0.0] });
        let rest = vec![Vertex { pos: [1.0, 0.0, -1.0], normal: eo_assets::glb::pack_normal(Vec3::Z), color: 0 }];
        let meshes = ["drawer", "door"].map(|part| PartMesh { part: part.into(), node: 0, span: DynamicVertSpan { vertex_at: 7, rest: rest.clone() } });
        hi.sync_item_meshes(&[(3, &meshes)]);
        assert_eq!(hi.parts[2].meshes[0].first().map(|s| s.vertex_at), Some(7));
        assert!(hi.parts[0].meshes[0].is_empty() && hi.parts[1].meshes[0].is_empty());
        hi.sync_item_meshes(&[]);
        assert!(hi.parts[2].meshes[0].is_empty() && hi.parts[2].bounds[0].is_none());
    }

    #[test]
    fn a_part_waits_for_a_body_in_its_way() {
        let (mut hi, mut cw) = (plan_house(false), plan_world());
        // a leaf 1 m wide from the pivot, 5 cm thick, 2 m tall
        let rest = [[1.2_f32, 0.0, -4.025], [2.2, 2.0, -3.975]]
            .map(|p| Vertex { pos: p, normal: eo_assets::glb::pack_normal(Vec3::Z), color: 0 });
        hi.set_part_mesh(3, "door", 0, vec![DynamicVertSpan { vertex_at: 0, rest: rest.to_vec() }]);
        let feet = DVec3::new(1.9, 0.0, -4.7);
        hi.set_part_open(0, true, 0);
        for _ in 0..40 {
            hi.step_parts(0.05, feet, &mut cw);
        }
        let held = hi.parts[0].frac;
        assert!(held > 0.0 && held < 1.0, "{held}");
        assert!(hi.parts[0].boxes(held)[0].distance(feet).is_some_and(|d| d >= BODY_M - 1e-6));
        for _ in 0..40 {
            hi.step_parts(0.05, FAR, &mut cw);
        }
        assert_eq!(hi.parts[0].frac, 1.0);
    }

    #[test]
    fn a_body_steps_back_from_a_leaf_it_opens_and_stays_put_against_a_wall() {
        for walled in [false, true] {
            let (mut hi, mut cw) = (plan_house(false), plan_world());
            cw.load_blocking(DVec3::ZERO, 78.0);
            let rest = [[1.2_f32, 0.0, -4.025], [2.2, 2.0, -3.975]]
                .map(|p| Vertex { pos: p, normal: eo_assets::glb::pack_normal(Vec3::Z), color: 0 });
            hi.set_part_mesh(3, "door", 0, vec![DynamicVertSpan { vertex_at: 0, rest: rest.to_vec() }]);
            let _walls = walled.then(|| {
                [
                    MovableBox::new(&mut cw, DVec3::new(2.0, 1.0, 0.05), DVec3::new(2.0, 1.0, -4.95), 0.0),
                    MovableBox::new(&mut cw, DVec3::new(0.05, 1.0, 0.5), DVec3::new(1.45, 1.0, -4.6), 0.0),
                ]
            });
            cw.step_physics();
            let start = DVec3::new(1.9, 0.0, -4.5);
            let mut player = Player::new(start, 0.0);
            let still = eo_player::StepInput::default();
            player.fixed_step(&mut cw, &still);
            assert!(hi.trigger(InteractTarget::Part(0), &mut player, None, &mut cw));
            for _ in 0..600 {
                hi.step(1.0 / 120.0, &mut player, false, None, &mut cw);
                player.fixed_step(&mut cw, &still);
            }
            let feet = player.position(&cw);
            if walled {
                assert!(hi.parts[0].frac < 1.0, "opened through a body against a wall");
                assert!(feet.z > -4.95 && feet.x > 1.45, "pushed through: {feet:?}");
            } else {
                assert_eq!(hi.parts[0].frac, 1.0, "still waiting with the body at {feet:?}");
                assert!(hi.parts[0].boxes(1.0)[0].distance(feet).is_none_or(|d| d >= BODY_M - 0.02), "{feet:?}");
            }
        }
    }

    #[test]
    fn a_door_setting_moves_that_door_only_and_a_hand_still_works_after_it_is_cleared() {
        let (mut hi, mut cw) = (plan_house(false), plan_world());
        let mut player = Player::new(FAR, 0.0);
        let mut other = plan_house(false);
        other.parts[0].source = "sf-building-4".into();
        let run = |hi: &mut HouseInteraction, player: &mut Player, cw: &mut CollisionWorld| {
            for _ in 0..4 {
                hi.step(0.5, player, false, None, cw);
            }
        };
        house_settings::test_edit(r#"{"object/sf-building-3/door": {"interior/door.open": 0.5, "interior/door.locked": true}}"#);
        run(&mut hi, &mut player, &mut cw);
        run(&mut other, &mut player, &mut cw);
        assert_eq!((hi.parts[0].frac, hi.parts[0].spec.locked, other.parts[0].frac), (0.5, true, 0.0));
        assert!(hi.parts[1..].iter().all(|p| p.frac == 0.0));
        house_settings::test_edit("{}");
        run(&mut hi, &mut player, &mut cw);
        assert_eq!((hi.parts[0].frac, hi.parts[0].spec.locked), (0.0, false));
        assert!(hi.trigger(InteractTarget::Part(0), &mut player, None, &mut cw));
        run(&mut hi, &mut player, &mut cw);
        assert_eq!(hi.parts[0].frac, 1.0);
    }
}
