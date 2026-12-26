//! (`--enterable-houses`) A kit house opened to walk in. Its front door is
//! read from its plan (eo-kit `doors::front_door`) at the floor the cook plans
//! it at (`kit::kit_floor`), and the collision shell that stands for its
//! footprint prism while it is open (eo-player `CollisionWorld::open_building`)
//! is built from the same plan:
//!
//! * walls on the outline, from below the floor to above the roof, open
//!   across the entry recess's mouth;
//! * the recess: its two cheeks, its floor at the house's floor, the steps
//!   up to the leaf (the plan's `stoop-step` boxes: a stucco row's stair porch
//!   runs ~4 m back and ~2.7 m up), and the wall the leaf hangs in, open
//!   across the doorway;
//! * the floor inside at the leaf's sill (the storey the door opens onto),
//!   the outline behind the leaf's plane;
//! * the leaf itself, a box the game turns about the hinge as it swings.
//!
//! * inside (`interior`), a floor at every storey (the house's outline less
//!   the entry recess below its head and less the stairwell over the flight
//!   below) and a straight flight of steps between each pair of storeys along
//!   a side wall, the flights on alternate sides; the same layout the near
//!   pack draws (eo-render `kit.rs`).
//!
//! Interiors are otherwise empty: no partitions, no furniture.

use crate::kit::kit_floor;
use crate::shopfront_door::{street_door, swings_with};
use eo_kit::city::KitCity;
use eo_kit::doors::FrontDoor;
use eo_street::StreetWorld;

/// How far the walls reach below the floor (m): under the paving and the
/// foundation slab, so no gap opens at a wall's foot.
const WALL_FOOT_M: f64 = 0.3;
/// How far above the roof's height the walls reach (m).
const WALL_HEAD_M: f64 = 1.0;
/// The recess's cheeks stand this far outside the door frame's span (m):
/// `stucco_row.rs` `add_stair_porch`'s 0.12 m cheeks.
pub(crate) const CHEEK_M: f64 = 0.12;
/// An outline edge this close to the recess's mouth line (m) and running along
/// it is the wall the mouth opens in (a stepped front stands up to ~1.3 m
/// proud of the archetype front edge).
const MOUTH_EDGE_M: f64 = 1.5;
/// The recess floor runs this far out past the mouth's wall (m), over the
/// paving's edge.
const MOUTH_APRON_M: f64 = 0.3;
/// An outline edge within this of the recess's cheeks or leaf wall (m) is not
/// cut from the shell as standing inside the recess.
const RECESS_CLIP_INSET_M: f64 = 0.01;
/// The leaf's half thickness for its collider (m).
pub(crate) const LEAF_HALF_THICKNESS_M: f64 = 0.03;

pub type Tri = [[f64; 3]; 3];

/// An interior stair's step or similar box on an edge basis (s along, w out, y world).
#[derive(Clone, Copy, Debug)]
pub struct BasisBox {
    pub basis: eo_kit::frame::Basis,
    pub s0: f64,
    pub s1: f64,
    pub y0: f64,
    pub y1: f64,
    pub w0: f64,
    pub w1: f64,
}

/// Floor finish class read from `house-plans.json`'s room finish table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FloorMaterial {
    #[default]
    OakHardwood,
    FirHardwood,
    CeramicTile,
    KitchenTile,
    QuarryTile,
    SealedConcrete,
}

/// An interior box (trim, casing, tread, riser, hardware) paired with its sRGB paint/tint.
#[derive(Clone, Copy, Debug)]
pub struct ColoredBox {
    pub bx: BasisBox,
    pub rgb: u32,
}

/// A ceiling-mounted architectural luminaire inside an enterable room (or porch soffit).
#[derive(Clone, Copy, Debug)]
pub struct CeilingFixture {
    /// World position of the ceiling mount point `(x, ceiling_y, z)`.
    pub pos: [f64; 3],
    /// Fixture outer bezel radius (m).
    pub radius: f64,
    /// Warmth/room class: 0 = residential warm (living/dining/bed/hall/entry),
    /// 1 = kitchen/bath crisp warm, 2 = garage/utility practical, 3 = porch lantern.
    pub kind: u8,
}

pub use crate::enterable_plans::{Miss, add_plan_exits, with_back_windows};

/// A second doorway through the shell. Its basis starts on the outline: s along the wall,
/// w out of it.
#[derive(Clone, Debug)]
pub struct ExitWay {
    /// The plan part that moves its leaf.
    pub part: String,
    pub level: usize,
    pub basis: eo_kit::frame::Basis,
    pub half_w: f64,
    /// The threshold and the head.
    pub y0: f64,
    pub y1: f64,
    pub wall_m: f64,
    pub leaf: BasisBox,
    /// The knob's middle (s, y), on both faces of the leaf: where the plan's part has its handle.
    pub knob: [f64; 2],
    /// The landing and steps outside (yard lower), each solid down below the ground.
    pub steps: Vec<BasisBox>,
    /// The sides of a stair more than a guard's drop above the ground.
    pub guards: Vec<BasisBox>,
}

impl ExitWay {
    /// Whether a point of the door's vertex range is this exit's leaf, or a knob on it.
    pub fn holds_leaf(&self, p: [f64; 3]) -> bool {
        let (dx, dz) = (p[0] - self.basis.origin[0], p[2] - self.basis.origin[1]);
        let (s, w) = (dx * self.basis.u[0] + dz * self.basis.u[1], dx * self.basis.n[0] + dz * self.basis.n[1]);
        let b = &self.leaf;
        let within = |v: f64, lo: f64, hi: f64| v >= lo - 0.005 && v <= hi + 0.005;
        let out = crate::enterable_plans::KNOB_OUT_M;
        within(s, b.s0, b.s1) && within(w, b.w0 - out, b.w1 + out) && within(p[1], b.y0, b.y1)
    }
}

/// The outline wall p..q from `foot` to `top`, less the exits' doorways in it.
pub fn exit_wall(barrier: &mut Vec<[[f64; 3]; 3]>, p: [f64; 2], q: [f64; 2], foot: f64, top: f64, exits: &[ExitWay]) {
    let Some((x, rest)) = exits.split_first() else {
        quad(barrier, p, q, foot, top);
        return;
    };
    let local = |a: [f64; 2]| {
        let (dx, dz) = (a[0] - x.basis.origin[0], a[1] - x.basis.origin[1]);
        (dx * x.basis.u[0] + dz * x.basis.u[1], dx * x.basis.n[0] + dz * x.basis.n[1])
    };
    let ((sp, wp), (sq, wq)) = (local(p), local(q));
    let half = x.half_w;
    if wp.abs() > 0.3 || wq.abs() > 0.3 || sp.max(sq) <= -half || sp.min(sq) >= half || (sq - sp).abs() < 1e-6 {
        exit_wall(barrier, p, q, foot, top, rest);
        return;
    }
    let cut = |s: f64| ((s - sp) / (sq - sp)).clamp(0.0, 1.0);
    let (t0, t1) = (cut(-half).min(cut(half)), cut(-half).max(cut(half)));
    let point = |t: f64| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    if t0 > 1e-6 {
        exit_wall(barrier, p, point(t0), foot, top, rest);
    }
    if t1 < 1.0 - 1e-6 {
        exit_wall(barrier, point(t1), q, foot, top, rest);
    }
    if x.y0 - 0.02 > foot {
        quad(barrier, point(t0), point(t1), foot, x.y0 - 0.02);
    }
    if top > x.y1 {
        quad(barrier, point(t0), point(t1), x.y1, top);
    }
}

/// The exits' landings, steps and guards as collision, box for box as they are drawn.
pub fn exit_stairs(walk: &mut Vec<[[f64; 3]; 3]>, barrier: &mut Vec<[[f64; 3]; 3]>, exits: &[ExitWay]) {
    for x in exits {
        for (b, tread) in x.steps.iter().map(|b| (b, true)).chain(x.guards.iter().map(|b| (b, false))) {
            let c = |s: f64, w: f64| -> [f64; 2] {
                let (px, pz) = b.basis.at(s, w);
                [px, pz]
            };
            let corners = [c(b.s0, b.w0), c(b.s1, b.w0), c(b.s1, b.w1), c(b.s0, b.w1)];
            if tread {
                flat(walk, &corners, b.y1);
            }
            for i in 0..4 {
                quad(barrier, corners[i], corners[(i + 1) % 4], b.y0, b.y1);
            }
        }
    }
}

/// A `fixed` plan's rigid place on a house: plan `[x, y, up above the level's floor]`
/// to world, `s = x + shift` (x from the far side when mirrored) and `w = -y`.
#[derive(Clone, Debug)]
pub struct PlanPose {
    pub basis: eo_kit::frame::Basis,
    pub shift: f64,
    pub mirror: bool,
    pub width: f64,
    pub floors: Vec<f64>,
}

impl PlanPose {
    fn floor(&self, level: usize) -> f64 {
        self.floors.get(level).or_else(|| self.floors.last()).copied().unwrap_or(0.0)
    }

    pub fn to_world(&self, level: usize, p: [f64; 3]) -> [f64; 3] {
        let x = if self.mirror { self.width - p[0] } else { p[0] };
        let (wx, wz) = self.basis.at(x + self.shift, -p[1]);
        [wx, self.floor(level) + p[2], wz]
    }

    pub fn to_plan(&self, level: usize, q: [f64; 3]) -> [f64; 3] {
        let (b, dx, dz) = (self.basis, q[0] - self.basis.origin[0], q[2] - self.basis.origin[1]);
        let x = dx * b.u[0] + dz * b.u[1] - self.shift;
        let w = dx * b.n[0] + dz * b.n[1];
        [if self.mirror { self.width - x } else { x }, -w, q[1] - self.floor(level)]
    }

    pub fn world_dir(&self, d: [f64; 3]) -> [f64; 3] {
        let (b, ds, dw) = (self.basis, if self.mirror { -d[0] } else { d[0] }, -d[1]);
        [b.u[0] * ds + b.n[0] * dw, d[2], b.u[1] * ds + b.n[1] * dw]
    }

    pub fn plan_dir(&self, d: [f64; 3]) -> [f64; 3] {
        let b = self.basis;
        let ds = d[0] * b.u[0] + d[2] * b.u[1];
        let dw = d[0] * b.n[0] + d[2] * b.n[1];
        [if self.mirror { -ds } else { ds }, -dw, d[1]]
    }
}

/// A house's interior: its floors (world y and the polygons each covers) and its stairs' steps;
/// with a floor-plan template (`--house-plans`), its partitions and open door leaves too.
#[derive(Clone, Debug, Default)]
pub struct Interior {
    pub floors: Vec<(f64, Vec<Vec<[f64; 2]>>)>,
    pub steps: Vec<BasisBox>,
    /// Partitions between the rooms, each from its storey's floor to the next.
    pub walls: Vec<BasisBox>,
    /// The rooms' door leaves, standing open flat beside their doorways.
    pub leaves: Vec<BasisBox>,
    /// The template the house took (eo-kit `house_plans`), and its walls' paint (0xRRGGBB, sRGB).
    pub template: Option<&'static str>,
    pub wall_rgb: u32,
    /// The template's rooms, doorways and flights as fitted (door basis metres): a map of the
    /// house for walking it (tests, a route through every room).
    pub rooms: Vec<PlanRoom>,
    pub doors: Vec<PlanDoor>,
    pub flights: Vec<PlanFlight>,
    /// (`--house-interior-detail`) Per-storey painted plaster ceilings (including top storey).
    pub ceilings: Vec<(f64, u32, Vec<Vec<[f64; 2]>>)>,
    /// (`--house-interior-detail`) Painted architectural trim: baseboards, crown moulding, door casings, door panels.
    pub trim_boxes: Vec<ColoredBox>,
    /// (`--house-interior-detail`) Warm hardwood trim: stair handrails, top cap rails, sills.
    pub wood_trim: Vec<ColoredBox>,
    /// (`--house-interior-detail`) Brushed brass / dark metal hardware: door knobs, handrail brackets, fixture bezels.
    pub brass_boxes: Vec<ColoredBox>,
    /// (`--house-interior-detail`) Crafted hardwood overhanging stair treads (visual; `steps` carries collision).
    pub stair_treads: Vec<ColoredBox>,
    /// (`--house-interior-detail`) Crisp painted stair risers and side stringers.
    pub stair_risers: Vec<ColoredBox>,
    /// (`--house-interior-detail`) Ceiling light fixtures in habitable rooms, garage, and front porch.
    pub fixtures: Vec<CeilingFixture>,
    /// (`--house-interior-detail`) Exterior window apertures (in the door basis) for transparent glass,
    /// interior wood casings/sills, and flax Roman blinds.
    pub windows: Vec<BasisBox>,
    /// (`--house-interior-detail`) Ground-floor front garage roller opening (in the door basis),
    /// kept open for driving/parking a car cleanly inside the garage bay.
    pub garage_opening: Option<BasisBox>,
    /// (`--house-interior-detail`) Hinged interior room doors built closed in their frames for
    /// smooth interactive open/close animation and dynamic blocking collision.
    pub interactive_doors: Vec<InteractiveDoor>,
    /// The ways out a `fixed` plan cut through the shell besides the front door.
    pub exits: Vec<ExitWay>,
    /// Where a `fixed` plan stands: set only for one, so its parts can be placed.
    pub plan_pose: Option<PlanPose>,
    /// The house's window panes that stand before a wall of a `fixed` plan, each with its lined hole.
    pub panes: Vec<BasisBox>,
    /// (`--doelger-blueprint`) Open-sky roof cutouts (center patio, entry lightwell, skylights).
    pub sky_cutouts: Vec<SkyCutout>,
    /// (`--doelger-blueprint`) Vertical glass facets harvested from curved/canted projecting bays.
    pub bay_glass_facets: Vec<BayGlassFacet>,
    /// (`--doelger-blueprint`) Arched interior openings (living-dining scalloped arch, foyer arch).
    pub arched_passages: Vec<ArchedPassage>,
    /// (`--doelger-blueprint`) Coved plaster ceilings and crown lines.
    pub coved_rooms: Vec<CovedRoom>,
    /// (`--doelger-blueprint`) Split-bath barrel-vaulted tub alcove & tiled walk-in shower envelopes.
    pub bath_vaults: Vec<BathVault>,
}

/// (`--doelger-blueprint`) An open-sky roof cutout (center patio, entry stair lightwell, or skylight)
/// in the front door's basis `(s0, s1, w0, w1)`.
#[derive(Clone, Copy, Debug)]
pub struct SkyCutout {
    pub rect: [f64; 4],
    pub is_skylight: bool,
    pub frosted: bool,
    pub roof_y: f64,
}

/// (`--doelger-blueprint`) One vertical glazing facet harvested from a curved/canted projecting bay
/// (`Shape::Prism` or `Shape::Box` glass part), stored in world XZ endpoints plus vertical span.
#[derive(Clone, Copy, Debug)]
pub struct BayGlassFacet {
    pub p0: [f64; 2],
    pub p1: [f64; 2],
    pub y0: f64,
    pub y1: f64,
    pub outward_xz: [f64; 2],
}

/// (`--doelger-blueprint`) An arched interior doorway/passage (e.g., 2.70 m scalloped dining arch).
#[derive(Clone, Copy, Debug)]
pub struct ArchedPassage {
    pub basis: eo_kit::frame::Basis,
    pub center_sw: [f64; 2],
    pub along_s: bool,
    pub width: f64,
    pub y0: f64,
    pub y1: f64,
    pub wall_thick: f64,
    pub scalloped: bool,
}

/// (`--doelger-blueprint`) A room with a coved plaster ceiling and picture-rail/crown line.
#[derive(Clone, Copy, Debug)]
pub struct CovedRoom {
    pub rect: [f64; 4],
    pub ceiling_y: f64,
    pub cove_drop_m: f64,
    pub crown_y: f64,
}

/// (`--doelger-blueprint`) San Francisco split-bath barrel-vaulted tub alcove & tiled shower envelope.
#[derive(Clone, Copy, Debug)]
pub struct BathVault {
    pub tub_rect: [f64; 4],
    pub shower_rect: [f64; 4],
    pub floor_y: f64,
    pub ceiling_y: f64,
}

/// (`--house-interior-detail`) One interior room door's exact closed geometry, hinge pivot,
/// clear open swing angle (`±93°`), and brass handle position for interactive swinging & arm IK.
#[derive(Clone, Debug)]
pub struct InteractiveDoor {
    pub id: String,
    pub storey: usize,
    pub from: String,
    pub to: String,
    /// Closed door leaf box inside the doorway opening.
    pub closed_box: BasisBox,
    /// Vertical hinge pivot in world coordinates `[x, floor_y, z]`.
    pub hinge: [f64; 3],
    /// Closed door leaf center in world coordinates `[x, mid_y, z]`.
    pub closed_centre: [f64; 3],
    /// Leaf half-extents `[half_x, half_y, half_z]` aligned to `closed_yaw`.
    pub half: [f64; 3],
    /// World yaw (radians around +Y) of the closed leaf.
    pub closed_yaw: f64,
    /// Signed open swing angle in radians (rotates `closed_box` onto the clear open-leaf position).
    pub swing_rad: f64,
    /// World coordinates of the closed door handle (for right-arm reach IK & click picking).
    pub handle_world: [f64; 3],
    /// Whether traffic passes along basis `s` (true) or `w` (false).
    pub along_s: bool,
    pub width: f64,
    pub height: f64,
}

/// A fitted room: its storey, the template's id and kind, its clear rectangle (s0, s1, w0, w1),
/// and its measured finishes from `house-plans.json`.
#[derive(Clone, Debug)]
pub struct PlanRoom {
    pub storey: usize,
    pub id: String,
    pub kind: String,
    pub rect: [f64; 4],
    pub floor_y: f64,
    pub ceiling_y: f64,
    pub floor_mat: FloorMaterial,
    pub wall_rgb: u32,
    pub ceiling_rgb: u32,
    pub trim_rgb: u32,
    pub trim_height_m: f64,
}

/// A fitted doorway: the rooms either side, its middle (s, w), whether it is passed along s
/// (else along w), and its clear width (m).
#[derive(Clone, Debug)]
pub struct PlanDoor {
    pub storey: usize,
    pub from: String,
    pub to: String,
    pub at: [f64; 2],
    pub along_s: bool,
    pub width: f64,
}

/// Exact physical visual tread surface underneath a world point on a house's
/// exterior porch stairs or interior staircase (used by `PlayerRigState` for
/// millimeter-accurate 1-step-per-tread foot locking with zero clipping).
#[derive(Clone, Copy, Debug)]
pub struct StairTreadSample {
    pub tread_y: f64,
    pub tread_depth: f64,
    pub riser_h: f64,
    pub tread_center_xz: [f64; 2],
}

/// A fitted flight: from the room at its foot on storey `lo` to the room at its head on `hi`;
/// a point before its first riser and one past its top edge (s, w).
#[derive(Clone, Debug)]
pub struct PlanFlight {
    pub lo: usize,
    pub hi: usize,
    pub bottom: String,
    pub top: String,
    pub foot: [f64; 2],
    pub head: [f64; 2],
}

/// (`--house-plans`, with `--enterable-houses`; on) a walk-in house takes a floor-plan
/// template's rooms, doors and stairs; off (`--no-house-plans`), the open plan: floors and flights.
static HOUSE_PLANS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_house_plans(on: bool) {
    HOUSE_PLANS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn house_plans() -> bool {
    HOUSE_PLANS.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--house-interior-detail`, with `--enterable-houses`; on) realistic room finishes, plaster
/// ceilings, baseboards, crown moulding, doorway casings, brass hardware, crafted stairs with
/// handrails, ceiling luminaires, residential lighting, and fitted furnishings; `--no-house-interior-detail`
/// restores the bare enterable shell for matched A/B comparison.
static HOUSE_INTERIOR_DETAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_house_interior_detail(on: bool) {
    HOUSE_INTERIOR_DETAIL.store(on, std::sync::atomic::Ordering::Relaxed);
    eo_kit::archetypes::stucco_row::set_open_bay_windows(crate::kit::enterable_houses() && on);
}

pub fn house_interior_detail() -> bool {
    HOUSE_INTERIOR_DETAIL.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--house-cycles-pbr` / `--no-house-cycles-pbr`; on by default, active in shaders only when
/// `eo-app` enables `LookOptions::house_cycles_pbr` for a loaded Sunset stucco house so default
/// `medium` frames stay bit-identical): Cycles-grade residential interior shading (dielectric
/// clearcoat glaze, upholstery microfiber sheen, crisp `uv4k` roughness/AO preservation, and
/// full-strength indoor mirror & glazed RT reflections).
static HOUSE_CYCLES_PBR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_house_cycles_pbr(on: bool) {
    HOUSE_CYCLES_PBR.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn house_cycles_pbr() -> bool {
    HOUSE_CYCLES_PBR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Optional building index whose interior finish shell is drawn directly as high-detail
/// `ObjectKind::Model` meshes (`house_furnishings.rs`), so `kit.rs` omits duplicate interior
/// geometry for that building while keeping its exterior walls, transparent windows, and swinging door.
static FURNISHED_BUILDING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

pub fn set_furnished_building(building: Option<u32>) {
    FURNISHED_BUILDING.store(building.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
}

pub fn furnished_building() -> Option<u32> {
    let v = FURNISHED_BUILDING.load(std::sync::atomic::Ordering::Relaxed);
    (v != u32::MAX).then_some(v)
}

/// Triangulate a simple 2D polygon ring into triangle vertex indices.
pub fn triangulate_ring(poly: &[[f64; 2]]) -> Vec<u32> {
    let mut tri = Vec::new();
    earcut::Earcut::<f64>::new().earcut(poly.iter().copied(), &[] as &[u32], &mut tri);
    tri
}

/// A house's interior: its template's when one fits (`--house-plans`), else the open plan.
pub fn interior_of(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Interior {
    if house_plans() {
        if let Some(inner) = crate::enterable_plans::plan_interior(planned, door, floor, ring, building) {
            return inner;
        }
    }
    let mut inner = interior(&planned.plan, door, floor, ring);
    let bs = door.basis;
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    if let Some(limit) = drawn_front(ring, &planned.frame.polygon, &w_of) {
        for (_, polys) in &mut inner.floors {
            *polys = polys.iter().map(|p| clip(p, &|q| limit - w_of(q))).filter(|p| p.len() >= 3).collect();
        }
    }
    inner
}

/// The depth (`w_of`, streetward) a house's floors and ceilings stop at, when the surveyed
/// footprint `ring` stands out past every wall of the `drawn` outline (the frame the kit builds
/// on: a row front is rebuilt flat, without the footprint's bay jogs). Laid to the raw footprint,
/// they hang outside the wall as loose slabs. `None`: the footprint stays inside the walls.
pub(crate) fn drawn_front(ring: &[[f64; 2]], drawn: &[eo_kit::frame::P2], w_of: &dyn Fn([f64; 2]) -> f64) -> Option<f64> {
    if drawn.len() < 3 {
        return None;
    }
    let wall = drawn.iter().map(|p| w_of([p.x, p.z])).fold(f64::MIN, f64::max);
    let out = ring.iter().map(|p| w_of(*p)).fold(f64::MIN, f64::max);
    (out > wall + 0.05).then_some(wall - 0.02)
}

/// The storeys' floors (world y): the entry storey's (the one nearest the sill) and those
/// above level with the sill; and the entry storey's index.
pub(crate) fn storey_floors(plan: &eo_kit::elevation::Plan, door: &FrontDoor, floor: f64) -> (Vec<f64>, usize) {
    let sill = door.y0 - 0.02;
    let ys: Vec<f64> = plan.storeys.iter().map(|st| floor + st.y0).collect();
    let ys = if ys.is_empty() { vec![floor] } else { ys };
    let entry = ys.iter().enumerate().min_by(|a, b| (a.1 - sill).abs().total_cmp(&(b.1 - sill).abs())).map_or(0, |e| e.0);
    let lift = if (ys[entry] - sill).abs() < 0.3 { sill - ys[entry] } else { 0.0 };
    let ys = ys.iter().enumerate().map(|(k, y)| if k >= entry && k > 0 { y + lift } else { *y }).collect();
    (ys, entry)
}

/// A flight's width, tread and greatest riser (m); the headroom kept over it (m);
/// how far inside the door a flight starts and the wall clearance beside it (m).
const FLIGHT_WIDTH_M: f64 = 1.0;
const FLIGHT_TREAD_M: f64 = 0.27;
const FLIGHT_MAX_RISER_M: f64 = 0.19;
const HEADROOM_M: f64 = 2.05;
const FLIGHT_FROM_DOOR_M: f64 = 1.5;
const FLIGHT_WALL_GAP_M: f64 = 0.15;

/// One house's door and walk-in shell, world metres.
#[derive(Clone, Debug)]
pub struct KitEntry {
    pub building: u32,
    /// The building's own record id: it lasts where `building` (its place in this run's list) may not.
    pub id: String,
    pub door: FrontDoor,
    /// The house's floor (the street-front floor the cook plans it at).
    pub floor: f64,
    /// The floor inside: the leaf's sill.
    pub sill: f64,
    /// Floors and step tops.
    pub walk: Vec<Tri>,
    /// Walls, cheeks, the leaf's wall and the steps' faces.
    pub barrier: Vec<Tri>,
    /// The closed leaf's box: centre, half extents (along the wall, up, through) and
    /// yaw (eo-player `MovableBox`: local x along the wall).
    pub leaf_centre: [f64; 3],
    pub leaf_half: [f64; 3],
    pub leaf_yaw: f64,
    /// The hinge (x, sill, z) and the way the leaf turns to swing in (+1 or -1 about +y).
    pub hinge: [f64; 3],
    pub swing: f64,
    /// The middle of the recess's mouth (where a body walks in) and of the leaf.
    pub mouth: [f64; 2],
    pub leaf_mid: [f64; 2],
    /// The outward normal of the wall the leaf hangs in.
    pub normal: [f64; 2],
    /// The outline (the prism the shell stands for).
    pub ring: Vec<[f64; 2]>,
    /// Its floors and stairs.
    pub interior: Interior,
    /// (`--doelger-blueprint`) Optional street-facing wrought-iron entry gate (Sunset tunnel arch).
    pub entry_gate: Option<eo_kit::doors::EntryGate>,
}

fn sloped_walk_quad(out: &mut Vec<Tri>, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        out.push([p0, p1, p2]);
        out.push([p0, p2, p3]);
    } else {
        out.push([p0, p2, p1]);
        out.push([p0, p3, p2]);
    }
}

/// Emit smooth continuous walkable stair ramps (matching `subway_deck.rs` subway stairs &
/// escalators) for a slice of stepped `BasisBox` risers so the Rapier capsule glides up and
/// down without single-tick autostep teleports, kerb-lift hovers, or descent airborne drops.
/// Visual steps remain crisp and stepped; `KitEntry::stair_tread_at` exposes exact tread tops.
fn emit_stair_ramps(walk: &mut Vec<Tri>, barrier: &mut Vec<Tri>, steps: &[BasisBox], floor_fallback: Option<f64>) {
    if steps.is_empty() {
        return;
    }
    let emit_box = |walk: &mut Vec<Tri>, barrier: &mut Vec<Tri>, p: &BasisBox| {
        let c = |s: f64, w: f64| -> [f64; 2] {
            let (x, z) = p.basis.at(s, w);
            [x, z]
        };
        let (a, b2, c2, d) = (c(p.s0, p.w0), c(p.s1, p.w0), c(p.s1, p.w1), c(p.s0, p.w1));
        flat(walk, &[a, b2, c2, d], p.y1);
        for (e0, e1) in [(a, b2), (b2, c2), (c2, d), (d, a)] {
            quad(barrier, e0, e1, p.y0, p.y1);
        }
    };
    // Partition into contiguous ascending flights.
    let mut flights: Vec<Vec<&BasisBox>> = Vec::new();
    for st in steps {
        let new_flight = match flights.last().and_then(|f| f.last()) {
            None => true,
            Some(prev) => {
                let dy = st.y1 - prev.y1;
                let same_basis = (st.basis.origin[0] - prev.basis.origin[0]).abs() < 1e-4
                    && (st.basis.origin[1] - prev.basis.origin[1]).abs() < 1e-4
                    && (st.basis.u[0] - prev.basis.u[0]).abs() < 1e-4;
                // Interior treads share the base of their storey. Successive
                // flights can rise by one riser yet sit across the house.
                let next_storey = floor_fallback.is_none() && st.y0 != prev.y0;
                !same_basis || next_storey || dy <= 0.02 || dy > 0.35
            }
        };
        if new_flight {
            flights.push(vec![st]);
        } else {
            flights.last_mut().unwrap().push(st);
        }
    }
    for fl in flights {
        if fl.len() < 2 {
            emit_box(walk, barrier, fl[0]);
            continue;
        }
        let first = fl[0];
        let last = fl[fl.len() - 1];
        let bs = first.basis;
        let pt = |s: f64, w: f64, y: f64| -> [f64; 3] {
            let (x, z) = bs.at(s, w);
            [x, y, z]
        };
        let xz = |s: f64, w: f64| -> [f64; 2] {
            let (x, z) = bs.at(s, w);
            [x, z]
        };
        let y_bot = floor_fallback.map_or(first.y0, |f| first.y0.max(f));
        let y_top = last.y1;

        // Exterior stoop-steps all share `w0 = -depth` while `w1` recedes monotonically inward.
        let nested_w = (first.w0 - last.w0).abs() < 0.02 && (first.w1 - last.w1).abs() > 0.15;
        if nested_w {
            let sign = (last.w1 - first.w1).signum();
            let w_bot = first.w1 - sign * 0.08;
            let w_top_raw = last.w1 + sign * 0.12;
            let w_top = if sign < 0.0 { w_top_raw.max(last.w0) } else { w_top_raw.min(last.w0) };
            let (s0, s1) = (first.s0.min(last.s0), first.s1.max(last.s1));
            sloped_walk_quad(walk, pt(s0, w_bot, y_bot), pt(s1, w_bot, y_bot), pt(s1, w_top, y_top), pt(s0, w_top, y_top));
            if (w_top - last.w0).abs() > 0.02 {
                let (la, lb) = (last.w0.min(w_top), last.w0.max(w_top));
                flat(walk, &[xz(s0, la), xz(s1, la), xz(s1, lb), xz(s0, lb)], y_top);
            }
            continue;
        }

        // Non-overlapping interior treads: climb either along `s` or along `w`.
        let ds = (last.s0 + last.s1) * 0.5 - (first.s0 + first.s1) * 0.5;
        let dw = (last.w0 + last.w1) * 0.5 - (first.w0 + first.w1) * 0.5;
        if ds.abs() >= dw.abs() && ds.abs() > 0.15 {
            let sign = ds.signum();
            let first_front = if sign > 0.0 { first.s0 } else { first.s1 };
            let last_front = if sign > 0.0 { last.s0 } else { last.s1 };
            let last_back = if sign > 0.0 { last.s1 } else { last.s0 };
            let s_bot = first_front - sign * 0.10;
            let s_top_raw = last_front + sign * 0.12;
            let s_top = if sign > 0.0 { s_top_raw.min(last_back) } else { s_top_raw.max(last_back) };
            let (w0, w1) = (first.w0.min(last.w0), first.w1.max(last.w1));
            sloped_walk_quad(walk, pt(s_bot, w0, y_bot), pt(s_bot, w1, y_bot), pt(s_top, w1, y_top), pt(s_top, w0, y_top));
            if (last_back - s_top).abs() > 0.01 {
                let (la, lb) = (s_top.min(last_back), s_top.max(last_back));
                flat(walk, &[xz(la, w0), xz(lb, w0), xz(lb, w1), xz(la, w1)], y_top);
            }
            quad(barrier, xz(s_bot, w0), xz(last_back, w0), y_bot, y_bot + (y_top - y_bot) * 0.35);
            quad(barrier, xz(s_bot, w1), xz(last_back, w1), y_bot, y_bot + (y_top - y_bot) * 0.35);
        } else if dw.abs() > 0.15 {
            let sign = dw.signum();
            let first_front = if sign > 0.0 { first.w0 } else { first.w1 };
            let last_front = if sign > 0.0 { last.w0 } else { last.w1 };
            let last_back = if sign > 0.0 { last.w1 } else { last.w0 };
            let w_bot = first_front - sign * 0.10;
            let w_top_raw = last_front + sign * 0.12;
            let w_top = if sign > 0.0 { w_top_raw.min(last_back) } else { w_top_raw.max(last_back) };
            let (s0, s1) = (first.s0.min(last.s0), first.s1.max(last.s1));
            sloped_walk_quad(walk, pt(s0, w_bot, y_bot), pt(s1, w_bot, y_bot), pt(s1, w_top, y_top), pt(s0, w_top, y_top));
            if (last_back - w_top).abs() > 0.01 {
                let (la, lb) = (w_top.min(last_back), w_top.max(last_back));
                flat(walk, &[xz(s0, la), xz(s1, la), xz(s1, lb), xz(s0, lb)], y_top);
            }
            quad(barrier, xz(s0, w_bot), xz(s0, last_back), y_bot, y_bot + (y_top - y_bot) * 0.35);
            quad(barrier, xz(s1, w_bot), xz(s1, last_back), y_bot, y_bot + (y_top - y_bot) * 0.35);
        } else {
            for p in fl {
                emit_box(walk, barrier, p);
            }
        }
    }
}

impl KitEntry {
    /// Query the exact physical visual tread surface underneath `(wx, wz)` near `ref_y` across
    /// both exterior porch stairs (`door.steps`) and interior flights (`interior.steps`).
    pub fn stair_tread_at(&self, wx: f64, wz: f64, ref_y: f64) -> Option<StairTreadSample> {
        let mut best: Option<StairTreadSample> = None;
        let pad = 0.04;
        // 1. Exterior porch steps (nested `w0 = -depth`, take highest `y1` containing `(s, w)`).
        if !self.door.steps.is_empty() {
            let tread_depth = if self.door.steps.len() >= 2 {
                (self.door.steps[0].w1 - self.door.steps[1].w1).abs().clamp(0.22, 0.34)
            } else {
                0.26
            };
            let riser_h = if self.door.steps.len() >= 2 {
                (self.door.steps[1].y1 - self.door.steps[0].y1).abs().clamp(0.14, 0.22)
            } else {
                0.19
            };
            for st in &self.door.steps {
                if (st.y1 - ref_y).abs() > 0.75 {
                    continue;
                }
                let bs = st.basis;
                let s = (wx - bs.origin[0]) * bs.u[0] + (wz - bs.origin[1]) * bs.u[1];
                let w = (wx - bs.origin[0]) * bs.n[0] + (wz - bs.origin[1]) * bs.n[1];
                if s >= st.s0 - pad && s <= st.s1 + pad && w >= st.w0 - pad && w <= st.w1 + pad {
                    if best.is_none_or(|b| st.y1 > b.tread_y) {
                        let cw = (st.w1 - tread_depth * 0.5).max(st.w0 + 0.12);
                        let (cx, cz) = bs.at(s.clamp(st.s0 + 0.08, st.s1 - 0.08), cw);
                        best = Some(StairTreadSample {
                            tread_y: st.y1,
                            tread_depth,
                            riser_h,
                            tread_center_xz: [cx, cz],
                        });
                    }
                }
            }
        }
        // 2. Interior staircase steps (non-overlapping per-tread boxes).
        if !self.interior.steps.is_empty() {
            let riser_h = self
                .interior
                .steps
                .windows(2)
                .map(|w| (w[1].y1 - w[0].y1).abs())
                .find(|&d| d > 0.05 && d < 0.30)
                .unwrap_or(0.185);
            for st in &self.interior.steps {
                if (st.y1 - ref_y).abs() > 0.75 {
                    continue;
                }
                let bs = st.basis;
                let s = (wx - bs.origin[0]) * bs.u[0] + (wz - bs.origin[1]) * bs.u[1];
                let w = (wx - bs.origin[0]) * bs.n[0] + (wz - bs.origin[1]) * bs.n[1];
                if s >= st.s0 - pad && s <= st.s1 + pad && w >= st.w0 - pad && w <= st.w1 + pad {
                    let tread_depth = (st.s1 - st.s0).min(st.w1 - st.w0).clamp(0.22, 0.34);
                    if best.is_none_or(|b| (st.y1 - ref_y).abs() < (b.tread_y - ref_y).abs()) {
                        let (cx, cz) = bs.at((st.s0 + st.s1) * 0.5, (st.w0 + st.w1) * 0.5);
                        best = Some(StairTreadSample {
                            tread_y: st.y1,
                            tread_depth,
                            riser_h,
                            tread_center_xz: [cx, cz],
                        });
                    }
                }
            }
        }
        best
    }
}

pub(crate) fn quad(out: &mut Vec<Tri>, a: [f64; 2], b: [f64; 2], y0: f64, y1: f64) {
    let (p0, p1, p2, p3) = ([a[0], y0, a[1]], [b[0], y0, b[1]], [b[0], y1, b[1]], [a[0], y1, a[1]]);
    out.push([p0, p1, p2]);
    out.push([p0, p2, p3]);
}

pub(crate) fn flat(out: &mut Vec<Tri>, poly: &[[f64; 2]], y: f64) {
    let mut tri: Vec<u32> = vec![];
    earcut::Earcut::<f64>::new().earcut(poly.iter().copied(), &[] as &[u32], &mut tri);
    for t in tri.chunks_exact(3) {
        let p = |k: u32| [poly[k as usize][0], y, poly[k as usize][1]];
        out.push([p(t[0]), p(t[1]), p(t[2])]);
    }
}

/// The polygon clipped to the side of the line where `f(p) >= 0`.
pub(crate) fn clip(poly: &[[f64; 2]], f: &dyn Fn([f64; 2]) -> f64) -> Vec<[f64; 2]> {
    let mut out = vec![];
    for k in 0..poly.len() {
        let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
        let (da, db) = (f(a), f(b));
        if da >= 0.0 {
            out.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

/// The polygon less a rectangle on the basis (s0..s1, w0..w1): up to four pieces.
pub(crate) fn subtract_rect(poly: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64, r: [f64; 4]) -> Vec<Vec<[f64; 2]>> {
    let [s0, s1, w0, w1] = r;
    let mid = clip(&clip(poly, &|p| s_of(p) - s0), &|p| s1 - s_of(p));
    let pieces = [clip(poly, &|p| s0 - s_of(p)), clip(poly, &|p| s_of(p) - s1), clip(&mid, &|p| w0 - w_of(p)), clip(&mid, &|p| w_of(p) - w1)];
    pieces.into_iter().filter(|p| p.len() >= 3 && area(p) > 0.05).collect()
}

pub(crate) fn area(p: &[[f64; 2]]) -> f64 {
    (0..p.len()).map(|k| p[k][0] * p[(k + 1) % p.len()][1] - p[(k + 1) % p.len()][0] * p[k][1]).sum::<f64>().abs() / 2.0
}

/// The house's floors and stairs: a floor at every storey of the plan (the entry
/// storey and those above it level with the door's sill), the outline less the
/// entry recess where the recess stands, less the stairwell over the flight
/// coming up; a straight flight between each pair of storeys, behind the door
/// along a side wall (the side away from the door first), the flights on
/// alternate sides; a flight that does not fit inside the outline is left out.
pub fn interior(plan: &eo_kit::elevation::Plan, door: &FrontDoor, floor: f64, ring: &[[f64; 2]]) -> Interior {
    let bs = door.basis;
    let s_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    let at = |s: f64, w: f64| -> [f64; 2] {
        let (x, z) = bs.at(s, w);
        [x, z]
    };
    let w_leaf = (door.w0 + door.w1) / 2.0;
    let (ys, _) = storey_floors(plan, door, floor);
    // the outline's extent along the wall and back from it
    let (smin, smax) = ring.iter().map(|p| s_of(*p)).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v)));
    let wrear = ring.iter().map(|p| w_of(*p)).fold(f64::MAX, f64::min);
    let inside = |s: f64, w: f64| eo_player_free_point_in_ring(at(s, w), ring);
    let fits = |r: [f64; 4]| {
        let m = 0.05;
        [[r[0] + m, r[2] + m], [r[1] - m, r[2] + m], [r[1] - m, r[3] - m], [r[0] + m, r[3] - m], [(r[0] + r[1]) / 2.0, (r[2] + r[3]) / 2.0]].iter().all(|q| inside(q[0], q[1]))
    };
    // the side away from the door first
    let door_s = (door.s0 + door.s1) / 2.0;
    let far_first = (door_s - smin) < (smax - door_s);
    let mut out = Interior::default();
    let mut wells: Vec<Option<[f64; 4]>> = vec![None; ys.len()];
    for k in 0..ys.len().saturating_sub(1) {
        let rise = ys[k + 1] - ys[k];
        if rise < 1.0 {
            continue;
        }
        let n = (rise / FLIGHT_MAX_RISER_M).ceil();
        let riser = rise / n;
        let run = n * FLIGHT_TREAD_M;
        let side_a = ((k % 2 == 0) == far_first) as u8; // 1: the high-s side
        // the side walls' innermost run along a band of w (the outline need not be square to the door's wall)
        let walls_in = |w0: f64, w1: f64| -> Option<(f64, f64)> {
            let (mut lo, mut hi) = (f64::MIN, f64::MAX);
            let mut w = w0;
            while w <= w1 + 1e-9 {
                let mut xs: Vec<f64> = vec![];
                for i in 0..ring.len() {
                    let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                    let (wa, wb) = (w_of(a), w_of(b));
                    if (wa > w) != (wb > w) {
                        let t = (w - wa) / (wb - wa);
                        xs.push(s_of(a) + (s_of(b) - s_of(a)) * t);
                    }
                }
                let (l, h) = xs.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
                if xs.len() < 2 {
                    return None;
                }
                lo = lo.max(l);
                hi = hi.min(h);
                w += 0.5;
            }
            (hi - lo > FLIGHT_WIDTH_M + 2.0 * FLIGHT_WALL_GAP_M).then_some((lo, hi))
        };
        // from just inside the door back toward the rear, in half metres, the preferred side
        // first: the first place the flight and a floor beyond its top fit inside the outline
        let mut found = None;
        let mut w_start = w_leaf - FLIGHT_FROM_DOOR_M;
        while found.is_none() && w_start - run - 1.0 > wrear {
            if let Some((lo, hi)) = walls_in(w_start - run - 0.8, w_start) {
                let rect_on = |high: bool| if high { [hi - FLIGHT_WALL_GAP_M - FLIGHT_WIDTH_M, hi - FLIGHT_WALL_GAP_M] } else { [lo + FLIGHT_WALL_GAP_M, lo + FLIGHT_WALL_GAP_M + FLIGHT_WIDTH_M] };
                found = [side_a == 1, side_a != 1].into_iter().map(rect_on).find(|r| fits([r[0], r[1], w_start - run - 0.8, w_start])).map(|r| (r, w_start));
            }
            w_start -= 0.5;
        }
        let clear = ((rise - HEADROOM_M) / riser).floor().max(0.0);
        if let Some(([fs0, fs1], w_start)) = found {
            // back from the door along a side wall, rising toward the rear
            let w_end = w_start - run;
            let mut i = 1.0;
            while i <= n {
                out.steps.push(BasisBox { basis: bs, s0: fs0, s1: fs1, y0: ys[k], y1: ys[k] + i * riser, w0: w_start - i * FLIGHT_TREAD_M, w1: w_start - (i - 1.0) * FLIGHT_TREAD_M });
                i += 1.0;
            }
            // the stairwell: over the flight where a body on it would meet the floor above
            wells[k + 1] = Some([fs0 - 0.05, fs1 + 0.05, w_end - 0.02, w_start - clear * FLIGHT_TREAD_M]);
            continue;
        }
        // a shallow house: along the rear wall instead, rising toward the far side, a floor beyond its
        // top; on a slanted rear wall (a skewed lot) the band moves toward the door in half metres
        // until the flight fits, but stays behind the door's clear way in
        let rising_high = side_a == 1;
        let dir = if rising_high { 1.0 } else { -1.0 };
        let mut rear = None;
        let mut b0 = wrear + FLIGHT_WALL_GAP_M + 0.05;
        while rear.is_none() && b0 + FLIGHT_WIDTH_M < w_leaf - FLIGHT_FROM_DOOR_M {
            let band = [b0, b0 + FLIGHT_WIDTH_M];
            if let Some((lo, hi)) = walls_in(band[0], band[1]).map(|(l, h)| (l + FLIGHT_WALL_GAP_M, h - FLIGHT_WALL_GAP_M)) {
                let s_start = if rising_high { lo } else { hi };
                let s_end = s_start + dir * run;
                if (s_end - if rising_high { hi } else { lo }) * dir <= -0.8 && fits([s_start.min(s_end), s_start.max(s_end), band[0], band[1]]) {
                    rear = Some((band, s_start, s_end));
                }
            }
            b0 += 0.5;
        }
        let Some((band, s_start, s_end)) = rear else { continue };
        let mut i = 1.0;
        while i <= n {
            let (a, b) = (s_start + dir * (i - 1.0) * FLIGHT_TREAD_M, s_start + dir * i * FLIGHT_TREAD_M);
            out.steps.push(BasisBox { basis: bs, s0: a.min(b), s1: a.max(b), y0: ys[k], y1: ys[k] + i * riser, w0: band[0], w1: band[1] });
            i += 1.0;
        }
        let (c0, c1) = (s_start + dir * clear * FLIGHT_TREAD_M, s_end + dir * 0.02);
        wells[k + 1] = Some([c0.min(c1), c0.max(c1), band[0] - 0.05, band[1] + 0.05]);
    }
    // the recess's box where it stands below its head
    let mouth_w = ring.iter().map(|p| w_of(*p)).fold(f64::MIN, f64::max) + 1.0;
    let recess = [door.recess_s0 - CHEEK_M, door.recess_s1 + CHEEK_M, w_leaf, mouth_w];
    let head = door.y1 + 0.2;
    for (k, y) in ys.iter().enumerate() {
        let mut polys = vec![ring.to_vec()];
        if *y < head {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of, &w_of, recess)).collect();
        }
        if let Some(r) = wells[k] {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of, &w_of, r)).collect();
        }
        out.floors.push((*y, polys));
    }
    out
}

/// eo-player's even-odd ring test, here so eo-render needs no eo-player.
pub(crate) fn eo_player_free_point_in_ring(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let mut c = false;
    let n = ring.len();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + n - 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    c
}

/// Building `b`'s door and walk-in shell, or None (no hinged front door).
pub fn kit_entry(kc: &KitCity, sw: &StreetWorld, b: u32) -> Option<KitEntry> {
    let rec = kc.records.get(b as usize)?;
    if kc.excluded.contains(&(b as usize)) || rec.polygon.len() < 3 {
        return None;
    }
    let (floor, _, _) = kit_floor(kc, sw, b);
    let planned = eo_kit::pipeline::plan_building(rec, &kc.world, b, floor.y)?;
    let mut planned = crate::enterable_plans::with_back_windows(kc, b, floor.y, planned);
    let mut door = street_door(&planned)?;
    let ring = eo_street::grounding::open_ring(&rec.polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
    let floor = floor.y;
    let top = floor + rec.height.max(3.0) + WALL_HEAD_M;
    let foot = floor - WALL_FOOT_M;
    let bs = door.basis;
    let s_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    let at = |s: f64, w: f64| -> [f64; 2] {
        let (x, z) = bs.at(s, w);
        [x, z]
    };
    let w_leaf = (door.w0 + door.w1) / 2.0;
    let sill = door.y0 - 0.02;
    let (rs0, rs1) = (door.recess_s0 - CHEEK_M, door.recess_s1 + CHEEK_M);
    // an outline edge's pieces outside the recess (between its cheeks, in front of the leaf's
    // wall): the cheeks and the leaf's wall close the shell there. A footprint's own notch for
    // a stair porch need not line up with the plan's (sf-building-ds74413's sits 0.3-0.5 m
    // along from it and stops 0.25 m short of the leaf), and its walls would stand across the
    // steps and the doorway.
    let outside_recess = |a: [f64; 2], c: [f64; 2]| -> Vec<([f64; 2], [f64; 2])> {
        let (sa, wa, sc, wc) = (s_of(a), w_of(a), s_of(c), w_of(c));
        // the span of a..c inside the box (Liang-Barsky); an edge on its border stays
        let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
        let e = RECESS_CLIP_INSET_M;
        for (p, q) in [(sa - sc, sa - (rs0 + e)), (sc - sa, (rs1 - e) - sa), (wa - wc, wa - (w_leaf + e)), (wc - wa, MOUTH_EDGE_M - wa)] {
            if p.abs() < 1e-12 {
                if q < 0.0 {
                    return vec![(a, c)];
                }
            } else if p < 0.0 {
                t0 = t0.max(q / p);
            } else {
                t1 = t1.min(q / p);
            }
        }
        if t1 - t0 < 1e-9 {
            return vec![(a, c)];
        }
        let lerp = |t: f64| [a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t];
        let mut out = vec![];
        if t0 > 1e-9 {
            out.push((a, lerp(t0)));
        }
        if t1 < 1.0 - 1e-9 {
            out.push((lerp(t1), c));
        }
        out
    };
    // the recess stands open up to the floor over the entry storey (a storey above it spans the
    // porch); a house whose entry storey is its top storey, to the roof
    let (storeys, _) = storey_floors(&planned.plan, &door, floor);
    let recess_top = storeys.iter().copied().find(|y| *y > sill + 1.0).unwrap_or(top).min(top);
    let mut inner = interior_of(&planned, &door, floor, &ring, b);
    if furnished_building() != Some(b) && inner.plan_pose.as_ref().is_some_and(|p| p.mirror) {
        eo_kit::doors::hang_from_other_side(&mut planned.plan, &door, |p| swings_with(&door, p));
        door = street_door(&planned)?;
    }
    if crate::enterable_plans::exit_plans() {
        for m in crate::enterable_plans::add_exits(&mut inner, &planned.plan, &ring, &|x, z| sw.ground(x, z)) {
            eprintln!("house {b}: no exit: {m}");
        }
    }
    // (`--doelger-blueprint`) Detect a Tunnel Entry house where the upper living room spans over
    // the front tunnel vestibule (`y >= sill`, `w > tunnel_void_front_w`) ahead of the open-sky
    // stair lightwell. In that case the front mouth & cheek walls over the vestibule stop at
    // `sill`, while the upper front wall above `sill` closes the living room to the street.
    let tunnel_void_front_w: Option<f64> = inner
        .rooms
        .iter()
        .filter(|r| r.storey >= 1 && r.floor_y >= sill - 0.15 && r.kind != "stair" && r.kind != "landing")
        .filter(|r| r.rect[1] > rs0 + 0.25 && r.rect[0] < rs1 - 0.25 && r.rect[3] > w_leaf + 0.5)
        .map(|r| r.rect[2])
        .reduce(f64::min);
    let mouth_recess_top = if tunnel_void_front_w.is_some() { sill.min(recess_top) } else { recess_top };
    // Detect a front projecting walk-in bay window on the entry storey (`y >= sill`) so the front
    // exterior collision wall opens across the bay mouth and closes along the bay glass facets.
    let front_bay_cut: Option<(f64, f64, f64)> = if house_interior_detail() && !inner.bay_glass_facets.is_empty() {
        let mut bs0 = f64::INFINITY;
        let mut bs1 = f64::NEG_INFINITY;
        for f in &inner.bay_glass_facets {
            let (s_a, w_a) = (s_of(f.p0), w_of(f.p0));
            let (s_b, w_b) = (s_of(f.p1), w_of(f.p1));
            if w_a.max(w_b) > 0.10 && f.y1 > sill + 0.5 {
                bs0 = bs0.min(s_a.min(s_b));
                bs1 = bs1.max(s_a.max(s_b));
            }
        }
        if bs1.is_finite() && bs1 - bs0 > 1.0 {
            Some((bs0 + 0.06, bs1 - 0.06, sill))
        } else {
            None
        }
    } else {
        None
    };
    let (mut walk, mut barrier) = (vec![], vec![]);
    // the outline's walls, open across the recess's mouth; the mouth's wall line
    let mut mouth_w: Option<f64> = None;
    // (and where the kit draws them: no wall to meet out on a footprint's bay jog)
    let shell = drawn_front(&ring, &planned.frame.polygon, &w_of)
        .map(|limit| clip(&ring, &|p| limit + 0.02 - w_of(p)))
        .filter(|p| p.len() >= 3)
        .unwrap_or_else(|| ring.clone());
    for k in 0..shell.len() {
        let (a, c) = (shell[k], shell[(k + 1) % shell.len()]);
        let (dx, dz) = (c[0] - a[0], c[1] - a[1]);
        let len = (dx * dx + dz * dz).sqrt();
        if len < 1e-6 {
            continue;
        }
        let along = ((dx * bs.u[0] + dz * bs.u[1]) / len).abs();
        let (wa, wc) = (w_of(a), w_of(c));
        let (sa, sc) = (s_of(a), s_of(c));
        let mouth = along > 0.95 && (wa + wc) / 2.0 > w_leaf + 0.05 && ((wa + wc) / 2.0).abs() < MOUTH_EDGE_M && sa.min(sc) < rs1 && sa.max(sc) > rs0;
        if !mouth {
            for (p, q) in outside_recess(a, c) {
                exit_wall(&mut barrier, p, q, foot, top, &inner.exits);
            }
            continue;
        }
        mouth_w = Some(mouth_w.map_or((wa + wc) / 2.0, |m: f64| m.max((wa + wc) / 2.0)));
        // the pieces of the edge outside [rs0, rs1] and (when open) the ground-floor garage opening
        // and (when walk-in bay projects ahead of the wall) the upper-storey bay window portal
        let point = |s: f64| {
            let t = ((s - sa) / (sc - sa)).clamp(0.0, 1.0);
            [a[0] + dx * t, a[1] + dz * t]
        };
        let (lo, hi) = (sa.min(sc), sa.max(sc));
        let garage_cut = inner
            .garage_opening
            .as_ref()
            .filter(|_| house_interior_detail())
            .map(|g| (g.s0.max(lo), g.s1.min(hi), g.y1.min(top)))
            .filter(|(g0, g1, _)| g1 - g0 > 1.5);
        let bay_cut = front_bay_cut
            .map(|(b0, b1, by0)| (b0.max(lo), b1.min(hi), by0))
            .filter(|(b0, b1, _)| b1 - b0 > 1.0);
        let mut emit_upper = |u0: f64, u1: f64, y_lo: f64| {
            if u1 <= u0 + 0.01 || y_lo >= top {
                return;
            }
            if let Some((b0, b1, by0)) = bay_cut {
                if b0 < u1 && b1 > u0 && by0 < top {
                    if u0 < b0 {
                        quad(&mut barrier, point(u0), point(b0), y_lo, top);
                    }
                    if b1 < u1 {
                        quad(&mut barrier, point(b1), point(u1), y_lo, top);
                    }
                    if by0 > y_lo + 0.01 {
                        quad(&mut barrier, point(u0.max(b0)), point(u1.min(b1)), y_lo, by0);
                    }
                    return;
                }
            }
            quad(&mut barrier, point(u0), point(u1), y_lo, top);
        };
        let mut wall_span = |a_s: f64, b_s: f64| {
            if b_s <= a_s + 0.01 {
                return;
            }
            if let Some((g0, g1, gy1)) = garage_cut {
                if g0 < b_s && g1 > a_s {
                    if a_s < g0 {
                        emit_upper(a_s, g0, foot);
                    }
                    if g1 < b_s {
                        emit_upper(g1, b_s, foot);
                    }
                    if gy1 < top {
                        emit_upper(a_s.max(g0), b_s.min(g1), gy1);
                    }
                    return;
                }
            }
            emit_upper(a_s, b_s, foot);
        };
        wall_span(lo, rs0.min(hi));
        wall_span(rs1.max(lo), hi);
        // the front wall over the recess's mouth, from its top up (for tunnel entries, from `sill` up!)
        if mouth_recess_top < top {
            quad(&mut barrier, point(lo.max(rs0)), point(hi.min(rs1)), mouth_recess_top, top);
        }
    }
    let mouth_w = mouth_w.unwrap_or(0.0);
    // Close the perimeter of any projecting front walk-in bay window along its glass facets so
    // players can step inside the curved/canted bay without walking out into thin air.
    if front_bay_cut.is_some() {
        for f in &inner.bay_glass_facets {
            if w_of(f.p0).max(w_of(f.p1)) > 0.05 && f.y1 > sill + 0.5 {
                quad(&mut barrier, f.p0, f.p1, sill, top);
            }
        }
    }
    // Flat walkable/driveable apron across the open garage door mouth so cars & walkers enter smoothly.
    if house_interior_detail()
        && let Some(g) = &inner.garage_opening
    {
        flat(
            &mut walk,
            &[at(g.s0, mouth_w - 0.6), at(g.s1, mouth_w - 0.6), at(g.s1, mouth_w + 1.2), at(g.s0, mouth_w + 1.2)],
            floor,
        );
    }
    // the recess: cheeks, the leaf's wall open across the doorway, its floor
    if mouth_w - w_leaf > 0.05 {
        let emit_cheek = |barrier: &mut Vec<Tri>, s_cheek: f64, w_hi: f64, w_lo: f64, y_top: f64, allow_l0_doors: bool| {
            if w_hi <= w_lo + 0.02 || y_top <= foot + 0.02 {
                return;
            }
            if !allow_l0_doors {
                quad(barrier, at(s_cheek, w_hi), at(s_cheek, w_lo), foot, y_top);
                return;
            }
            // Cut ground-floor interior doors (e.g., tunnel vestibule -> tandem garage side door)
            // cleanly through the lower cheek wall while keeping the header above the doorway closed.
            let mut cuts: Vec<(f64, f64)> = inner
                .doors
                .iter()
                .filter(|d| d.storey == 0 && d.along_s && (d.at[0] - s_cheek).abs() < 0.32 && d.at[1] > w_lo && d.at[1] < w_hi)
                .map(|d| ((d.at[1] - d.width * 0.5).max(w_lo), (d.at[1] + d.width * 0.5).min(w_hi)))
                .filter(|(a, b)| b - a > 0.25)
                .collect();
            if cuts.is_empty() {
                quad(barrier, at(s_cheek, w_hi), at(s_cheek, w_lo), foot, y_top);
                return;
            }
            cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let door_head = (floor + 2.05).min(y_top);
            let mut cur = w_lo;
            for (c0, c1) in cuts {
                if c0 > cur + 0.02 {
                    quad(barrier, at(s_cheek, c0), at(s_cheek, cur), foot, y_top);
                }
                if door_head < y_top - 0.02 {
                    quad(barrier, at(s_cheek, c1), at(s_cheek, c0), door_head, y_top);
                }
                cur = cur.max(c1);
            }
            if w_hi > cur + 0.02 {
                quad(barrier, at(s_cheek, w_hi), at(s_cheek, cur), foot, y_top);
            }
        };
        if let Some(wf) = tunnel_void_front_w {
            let wf_clamped = wf.clamp(w_leaf + 0.05, mouth_w - 0.05);
            // Front covered tunnel vestibule: cheek stops at `sill` so L1 living room spans freely over it!
            emit_cheek(&mut barrier, rs0, mouth_w, wf_clamped, sill.min(recess_top), true);
            emit_cheek(&mut barrier, rs1, mouth_w, wf_clamped, sill.min(recess_top), true);
            // Open-sky stair lightwell behind the tunnel overhang: cheek rises to `recess_top`.
            emit_cheek(&mut barrier, rs0, wf_clamped, w_leaf, recess_top, false);
            emit_cheek(&mut barrier, rs1, wf_clamped, w_leaf, recess_top, false);
        } else {
            emit_cheek(&mut barrier, rs0, mouth_w, w_leaf, recess_top, true);
            emit_cheek(&mut barrier, rs1, mouth_w, w_leaf, recess_top, true);
        }
        flat(&mut walk, &[at(rs0, w_leaf), at(rs1, w_leaf), at(rs1, mouth_w + MOUTH_APRON_M), at(rs0, mouth_w + MOUTH_APRON_M)], floor);
    }
    quad(&mut barrier, at(rs0, w_leaf), at(door.s0, w_leaf), foot, recess_top);
    quad(&mut barrier, at(door.s1, w_leaf), at(rs1, w_leaf), foot, recess_top);
    quad(&mut barrier, at(door.s0, w_leaf), at(door.s1, w_leaf), door.y1, recess_top);
    quad(&mut barrier, at(door.s0, w_leaf), at(door.s1, w_leaf), foot, sill);
    // Exterior steps: smooth walkable stair ramp (matching subway escalators/stairs) so the
    // character glides seamlessly without single-tick autostep teleports or descent drops.
    let door_step_boxes: Vec<BasisBox> = door
        .steps
        .iter()
        .map(|p| BasisBox { basis: p.basis, s0: p.s0, s1: p.s1, y0: p.y0, y1: p.y1, w0: p.w0, w1: p.w1 })
        .collect();
    emit_stair_ramps(&mut walk, &mut barrier, &door_step_boxes, Some(floor));
    // inside: a floor at every storey and smooth walkable stair ramps between them
    for (y, polys) in &inner.floors {
        for p in polys {
            flat(&mut walk, p, *y);
        }
    }
    emit_stair_ramps(&mut walk, &mut barrier, &inner.steps, None);
    exit_stairs(&mut walk, &mut barrier, &inner.exits);
    // (`--house-plans`) the partitions and the open leaves: their sides to meet
    for bx in inner.walls.iter().chain(&inner.leaves) {
        let c = |s: f64, w: f64| -> [f64; 2] {
            let (x, z) = bx.basis.at(s, w);
            [x, z]
        };
        let (a, b2, c2, d) = (c(bx.s0, bx.w0), c(bx.s1, bx.w0), c(bx.s1, bx.w1), c(bx.s0, bx.w1));
        for (e0, e1) in [(a, b2), (b2, c2), (c2, d), (d, a)] {
            quad(&mut barrier, e0, e1, bx.y0, bx.y1);
        }
    }
    // the leaf: its box, its hinge, the way it swings in
    let leaf_mid = at((door.s0 + door.s1) / 2.0, w_leaf);
    let leaf_centre = [leaf_mid[0], (door.y0 + door.y1) / 2.0, leaf_mid[1]];
    let leaf_half = [(door.s1 - door.s0) / 2.0, (door.y1 - door.y0) / 2.0, LEAF_HALF_THICKNESS_M];
    let leaf_yaw = (-bs.u[1]).atan2(bs.u[0]);
    let (hx, hz) = door.hinge_xz();
    // the tip's direction from the hinge, turned a quarter about +y, should point in (-n)
    let tip = [leaf_mid[0] - hx, leaf_mid[1] - hz];
    let turned = [tip[1], -tip[0]]; // a positive quarter turn about +y: (x, z) -> (z, -x)
    let swing = if turned[0] * -bs.n[0] + turned[1] * -bs.n[1] >= 0.0 { 1.0 } else { -1.0 };
    let entry_gate = eo_kit::doors::entry_gate(&planned.plan);
    Some(KitEntry {
        id: rec.id.clone(),
        building: b,
        floor,
        sill,
        walk,
        barrier,
        leaf_centre,
        leaf_half,
        leaf_yaw,
        hinge: [hx, sill, hz],
        swing,
        mouth: at((rs0 + rs1) / 2.0, mouth_w),
        leaf_mid,
        normal: bs.n,
        ring,
        door,
        interior: inner,
        entry_gate,
    })
}

#[test]
fn floors_stop_behind_the_drawn_front_where_the_footprint_juts_out() {
    let w_of = |p: [f64; 2]| p[1];
    // a 7.5 m row lot with a bay jog 0.77 m out over part of its front
    let ring = [[0.0, 0.0], [0.0, -14.4], [7.5, -14.4], [7.4, 0.77], [3.45, 0.77], [3.4, 0.06]];
    let drawn: Vec<eo_kit::frame::P2> = [[0.0, 0.03], [0.0, -14.4], [7.5, -14.4], [7.4, 0.03]].map(|p| eo_kit::frame::P2::new(p[0], p[1])).to_vec();
    let limit = drawn_front(&ring, &drawn, &w_of).expect("the jog stands out");
    let floor = clip(&ring, &|p| limit - w_of(p));
    assert!(floor.len() >= 3 && area(&floor) > 100.0);
    assert!(floor.iter().all(|p| w_of(*p) <= 0.03), "no floor past the front wall");
    // walls on the footprint itself: nothing is cut
    let own: Vec<eo_kit::frame::P2> = ring.map(|p| eo_kit::frame::P2::new(p[0], p[1])).to_vec();
    assert!(drawn_front(&ring, &own, &w_of).is_none());
}

#[test]
fn consecutive_storeys_keep_separate_walkable_stair_ramps() {
    let tread = |s0: f64, w0: f64, y0: f64, rise: f64| BasisBox {
        basis: eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] },
        s0,
        s1: s0 + 1.0,
        w0,
        w1: w0 + 0.30,
        y0,
        y1: y0 + rise,
    };
    let steps = [
        tread(0.0, 0.0, 0.0, 0.18),
        tread(0.0, 0.3, 0.0, 0.36),
        tread(5.0, 0.3, 0.36, 0.18),
        tread(5.0, 0.0, 0.36, 0.36),
    ];
    let (mut walk, mut barrier) = (vec![], vec![]);
    emit_stair_ramps(&mut walk, &mut barrier, &steps, None);
    // Each flight has a walking surface from its own lower landing to its upper one.
    for (x, base) in [(0.0, 0.0), (5.0, 0.36)] {
        assert!(walk.iter().any(|tri| {
            tri.iter().all(|p| (x..=x + 1.0).contains(&p[0]))
                && tri.iter().any(|p| p[1] == base)
                && tri.iter().any(|p| p[1] == base + 0.36)
        }));
    }
    // No side wall or ramp crosses the intervening room.
    for tri in walk.iter().chain(&barrier) {
        assert!(tri.iter().all(|p| p[0] <= 1.0) || tri.iter().all(|p| p[0] >= 5.0));
    }
}
