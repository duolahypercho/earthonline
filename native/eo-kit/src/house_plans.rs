//! (`--enterable-houses`) Floor-plan templates for walk-in houses
//! (`public/data/sf/house-plans.json`, see its NOTICE): per archetype, the
//! rooms, doors and stairs of each storey of a typical house, 1:1, in a plan
//! frame of x along the front from the left party wall (seen from the street)
//! and y back from the front face. A house picks one by its archetype, its
//! storey count and its frame's size, weighted by the template's share of
//! that archetype, from a hash of its record; eo-render `enterable.rs` fits
//! it to the house's outline and front door.

use serde::Deserialize;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

/// (`--doelger-blueprint` / `--no-doelger-blueprint`, default `true`) 1940s Outer Sunset
/// Henry Doelger master floor-plan & architectural blueprint (gated with `open_bay_windows()`
/// so non-enterable and default benchmark modes remain unaffected; `--no-doelger-blueprint`
/// restores the legacy `sunset-classic` plan and `stucco_row` layout 1:1).
static DOELGER_BLUEPRINT: AtomicBool = AtomicBool::new(true);

pub fn set_doelger_blueprint(on: bool) {
    DOELGER_BLUEPRINT.store(on, Ordering::Relaxed);
}

pub fn doelger_blueprint() -> bool {
    DOELGER_BLUEPRINT.load(Ordering::Relaxed)
}

pub fn doelger_active() -> bool {
    doelger_blueprint() && crate::archetypes::stucco_row::open_bay_windows()
}

#[derive(Clone, Debug, Deserialize)]
pub struct HousePlan {
    pub id: String,
    pub archetype: String,
    pub storeys: usize,
    pub front_width_m: f64,
    pub depth_m: f64,
    #[serde(default = "default_exterior_wall")]
    pub exterior_wall_m: f64,
    #[serde(default)]
    pub selection_weight: f64,
    #[serde(default)]
    pub fits: Fits,
    pub levels: Vec<Level>,
    #[serde(default)]
    pub finishes: Vec<Finish>,
    /// Never picked unless asked for by id (`set_asked_plan`).
    #[serde(default)]
    pub opt_in: bool,
    /// Never stretched: it fits at its drafted size or is refused.
    #[serde(default)]
    pub fixed: bool,
    /// Its lamps' candela are on the daylight's own lux scale by day, not raised to be seen
    /// beside the daylight as a drawn room's are.
    #[serde(default)]
    pub true_lux: bool,
    /// Plans that are offered together when any one of them is asked for.
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub needs: Option<Needs>,
    #[serde(default)]
    pub placements: Vec<Placement>,
    #[serde(default)]
    pub lamps: Vec<PlanLamp>,
    #[serde(default)]
    pub parts: Vec<PartSpec>,
    #[serde(default)]
    pub anchors: Vec<Anchor>,
    /// Ground outside the house that a `fixed` plan places items on.
    #[serde(default)]
    pub areas: Vec<Area>,
}

/// The face of the house an outdoor area is measured from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Face {
    Front,
    Back,
}

/// Open ground with no walls, ceiling or volume. `rect` is x0, near, x1, far: plan x, and how
/// far out from the face. A placement in it keeps plan coordinates (behind is y over `depth_m`,
/// in front is y below 0) and stands `at[2]` above the real ground there.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Area {
    pub id: String,
    pub from: Face,
    pub rect: [f64; 4],
    /// The fences on its edges (eo-app draws them as it draws measured yard fences).
    #[serde(default)]
    pub fences: Vec<PlanFence>,
    /// Its planted and bare ground: eo-props `ground_plants::areas::Planting` with
    /// the points in plan metres, (x, y) as a placement's.
    #[serde(default)]
    pub plantings: Vec<serde_json::Value>,
    /// What its ground is made of, a later shape over an earlier one (`--plan-yard-ground`
    /// draws it as a surveyed yard's); where no shape lies, the terrain as it is.
    #[serde(default)]
    pub ground: Vec<PlanGround>,
}

/// A yard ground (eo-props `yards.rs`' classes; soil is planting with nothing on it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GroundKind {
    Lawn,
    Soil,
    Paving,
    Deck,
}

/// One shape of an area's ground, its outline in plan (x, y) as a placement's.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanGround {
    pub id: String,
    pub kind: GroundKind,
    pub outline: Vec<[f64; 2]>,
    /// A factor on the kind's own colour, per linear channel, `GROUND_TONE`.
    #[serde(default = "own_tone")]
    pub tone: [f32; 3],
}

/// The least and most a ground's tone may be.
pub const GROUND_TONE: [f32; 2] = [0.4, 2.0];

fn own_tone() -> [f32; 3] {
    [1.0; 3]
}

/// One straight span of board fence, in plan (x, y) as a placement's.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanFence {
    pub id: String,
    pub a: [f64; 2],
    pub b: [f64; 2],
    /// Over the ground.
    pub height_m: f64,
    /// The posts and rails face this yard (else the neighbour's, and the boards this one).
    #[serde(default)]
    pub rails_in: bool,
    /// 0 sound .. 1 falling apart (`--wall-condition`); absent: drawn from the span's place.
    #[serde(default)]
    pub age: Option<f64>,
}

/// How far past its area's rect a fence or planting may reach (m): a lot line lies
/// just outside the walls' own width.
pub const AREA_REACH_M: f64 = 0.35;

impl Area {
    fn check_ground(&self, depth: f64) -> Result<(), (&str, &'static str)> {
        let r = self.rect;
        let on = |p: &[f64; 2]| {
            let out = self.out(depth, p[1]);
            p[0].is_finite()
                && out.is_finite()
                && p[0] >= r[0] - AREA_REACH_M
                && p[0] <= r[2] + AREA_REACH_M
                && out >= r[1] - AREA_REACH_M
                && out <= r[3] + AREA_REACH_M
        };
        let mut ids = BTreeSet::new();
        for f in &self.fences {
            if f.id.is_empty() || !ids.insert(f.id.as_str()) {
                return Err((&f.id, "ids must be non-empty and unique"));
            }
            if !(on(&f.a) && on(&f.b) && f.a != f.b) {
                return Err((&f.id, "a fence runs between two places on its area"));
            }
            if !((0.3..=4.0).contains(&f.height_m) && f.age.is_none_or(|a| (0.0..=1.0).contains(&a))) {
                return Err((&f.id, "a fence is 0.3-4 m high, its age 0-1"));
            }
        }
        for p in &self.plantings {
            let id = p.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id.is_empty() || !ids.insert(id) {
                return Err((&self.id, "plantings need their own ids"));
            }
            let points: Vec<&serde_json::Value> = ["outline", "line"].iter().filter_map(|k| p.get(*k)?.as_array()).flatten().collect();
            let placed = |v: &&serde_json::Value| serde_json::from_value::<[f64; 2]>((*v).clone()).is_ok_and(|q| on(&q));
            if points.is_empty() || !points.iter().all(placed) {
                return Err((id, "a planting's points lie on its area"));
            }
        }
        let mut ids = BTreeSet::new();
        for g in &self.ground {
            if g.id.is_empty() || !ids.insert(g.id.as_str()) {
                return Err((&g.id, "ids must be non-empty and unique"));
            }
            if g.outline.len() < 3 || !g.outline.iter().all(on) {
                return Err((&g.id, "a ground's outline has three points or more, all on its area"));
            }
            if !g.tone.iter().all(|t| (GROUND_TONE[0]..=GROUND_TONE[1]).contains(t)) {
                return Err((&g.id, "a ground's tone is 0.4-2"));
            }
        }
        Ok(())
    }
}

impl Area {
    /// How far out from the face plan `y` is, on a plan `depth` deep.
    pub fn out(&self, depth: f64, y: f64) -> f64 {
        match self.from {
            Face::Front => -y,
            Face::Back => y - depth,
        }
    }
}

/// A building's street doors: its front door, or the door of the shop on its ground floor
/// (a building with flats over a shop has both).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryDoor {
    #[default]
    Front,
    Shop,
}

/// What a `fixed` plan asks of a house. Plan metres; an absent value takes its default.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Needs {
    /// Narrowest and shallowest outline taken (default: the plan's own size).
    pub clear_width_m: Option<f64>,
    pub clear_depth_m: Option<f64>,
    /// The entry sill above the house's street floor, lowest and highest (default: any).
    pub sill_m: Option<[f64; 2]>,
    /// How far the house's door may sit along +x of the plan's (default +-0.05).
    pub door_offset_m: Option<[f64; 2]>,
    /// How much deeper than the plan's the house's door may sit (default +-0.3).
    pub door_depth_m: Option<[f64; 2]>,
    /// Whether the plan may be mirrored (default yes).
    pub mirror: Option<bool>,
    /// The building may have more storeys over the plan's own (default no).
    pub storeys_above: bool,
    /// The kinds of building it goes into (`classify`'s archetypes), and the single buildings
    /// by source record id. Empty: any.
    pub archetypes: Vec<String>,
    pub records: Vec<String>,
    /// Which street door it is entered by.
    pub entry: EntryDoor,
    pub openings: Vec<NeedOpening>,
    pub exits: Vec<NeedExit>,
}

fn default_position_tolerance() -> f64 {
    0.25
}

fn default_size_tolerance() -> f64 {
    0.2
}

/// A plain door's opening: 1.0 m with its frame, 2.03 m (6 ft 8 in) high.
fn default_exit_width() -> f64 {
    1.0
}

fn default_exit_head() -> f64 {
    2.03
}

/// A window the house must have.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeedOpening {
    pub id: String,
    #[serde(default)]
    pub level: usize,
    pub at: [f64; 2],
    pub width_m: f64,
    /// Sill and head above the level's floor.
    pub sill_m: f64,
    pub head_m: f64,
    #[serde(default = "default_position_tolerance")]
    pub position_tolerance_m: f64,
    #[serde(default = "default_size_tolerance")]
    pub size_tolerance_m: f64,
}

/// A place a second door may be cut: it must lie on the house's outline.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeedExit {
    pub id: String,
    #[serde(default)]
    pub level: usize,
    pub at: [f64; 2],
    #[serde(default = "default_position_tolerance")]
    pub position_tolerance_m: f64,
    /// The opening's width with its frame, and its head over the threshold.
    #[serde(default = "default_exit_width")]
    pub width_m: f64,
    #[serde(default = "default_exit_head")]
    pub head_m: f64,
    /// The plan part that is its leaf (hinge or slide); without one the wall stays whole.
    #[serde(default)]
    pub part: Option<String>,
    /// A stair down from it turns at the door and runs along the wall. A preference: whichever
    /// kind is asked for, the other is built where only that one fits.
    #[serde(default)]
    pub along_wall: bool,
}

/// An item from the shared library. `at` is plan x, plan y and height above its level's floor.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub id: String,
    pub asset: String,
    #[serde(default)]
    pub level: usize,
    pub at: [f64; 3],
    #[serde(default)]
    pub yaw_deg: f64,
    #[serde(default)]
    pub pitch_deg: f64,
    #[serde(default)]
    pub roll_deg: f64,
    pub room: String,
    #[serde(default)]
    pub state: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanLamp {
    pub id: String,
    #[serde(default)]
    pub level: usize,
    pub at: [f64; 3],
    /// Linear RGB.
    pub color: [f64; 3],
    pub candela: f64,
    #[serde(default)]
    pub radius_m: f64,
    /// Which way it shines, in (plan x, plan y, up) (default down).
    #[serde(default = "down_axis")]
    pub aim: [f64; 3],
    /// The placement or part the light comes out of.
    #[serde(default)]
    pub belongs_to: String,
    /// Someone left it on: it is lit, and the parts that drive it stand switched, when the house
    /// opens. A lamp no part drives is always lit.
    #[serde(default)]
    pub lit: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Anchor {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub level: usize,
    pub at: [f64; 3],
    #[serde(default)]
    pub yaw_deg: f64,
}

fn up_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

fn down_axis() -> [f64; 3] {
    [0.0, 0.0, -1.0]
}

fn full_turn() -> f64 {
    360.0
}

/// How a part moves, in (plan x, plan y, up), or in its placement's own frame of the
/// same kind when it names one: right-handed, so positive angles
/// turn counter-clockwise seen from above. A mirrored fit is applied by mapping
/// the moved points, not by changing these.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum Motion {
    Hinge {
        pivot: [f64; 3],
        #[serde(default = "up_axis")]
        axis: [f64; 3],
        open_deg: f64,
    },
    Turn {
        pivot: [f64; 3],
        #[serde(default = "up_axis")]
        axis: [f64; 3],
        #[serde(default = "full_turn")]
        open_deg: f64,
    },
    Slide { offset: [f64; 3] },
    Press { offset: [f64; 3] },
    /// Sectional panels standing from `bottom`, running up and then `inward`.
    Track {
        bottom: [f64; 3],
        inward: [f64; 2],
        track_up_m: f64,
        radius_m: f64,
        travel_m: f64,
        panels: u32,
        panel_m: f64,
    },
    /// Slats hanging `height_m` down, gathered at the top into `stack_m` each.
    Raise { folds: u32, height_m: f64, stack_m: f64 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenedBy {
    #[default]
    Hand,
    Approach,
    Both,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartSpec {
    pub id: String,
    pub motion: Motion,
    #[serde(default)]
    pub level: usize,
    /// The placement whose asset holds `nodes`.
    #[serde(default)]
    pub placement: Option<String>,
    #[serde(default)]
    pub nodes: Vec<String>,
    /// Where the hand goes, closed.
    pub handle: [f64; 3],
    /// What a hand does with it when it is shut, as the player reads it: "Open drawer". The game
    /// turns "Open", "Raise", "Lift" and "... on" round for the open one.
    pub prompt: String,
    pub seconds: f64,
    #[serde(default)]
    pub collider: bool,
    /// Lamp ids, part ids, or "effect:<name>".
    #[serde(default)]
    pub drives: Vec<String>,
    #[serde(default)]
    pub opened_by: OpenedBy,
    #[serde(default)]
    pub locked: bool,
    /// How far it stands open when the house is first seen, 0 (shut) to 1: a door left ajar. A
    /// hand opens one that stands less than half open and shuts one that stands further.
    #[serde(default)]
    pub open_at_first: f64,
}

/// A rigid move from the closed position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    pub rot: [[f64; 3]; 3],
    pub shift: [f64; 3],
}

impl Moved {
    pub const REST: Moved = Moved { rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], shift: [0.0; 3] };

    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| self.rot[i][0] * p[0] + self.rot[i][1] * p[1] + self.rot[i][2] * p[2] + self.shift[i])
    }

    /// The point this move carried to `p`.
    pub fn undo(&self, p: [f64; 3]) -> [f64; 3] {
        let q: [f64; 3] = std::array::from_fn(|i| p[i] - self.shift[i]);
        std::array::from_fn(|i| self.rot[0][i] * q[0] + self.rot[1][i] * q[1] + self.rot[2][i] * q[2])
    }

    fn by(shift: [f64; 3]) -> Moved {
        Moved { shift, ..Moved::REST }
    }

    /// Turned about the line through `pivot` along `axis`, the pivot then carried to `to`.
    fn about(pivot: [f64; 3], axis: [f64; 3], angle: f64, to: [f64; 3]) -> Moved {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if len < 1e-9 {
            return Moved::by(std::array::from_fn(|i| to[i] - pivot[i]));
        }
        let [x, y, z] = axis.map(|v| v / len);
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let rot = [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ];
        let turned = Moved { rot, shift: [0.0; 3] }.apply(pivot);
        Moved { rot, shift: std::array::from_fn(|i| to[i] - turned[i]) }
    }
}

impl Placement {
    /// The item's own frame to plan (x, y, up): roll about its y, pitch about its x,
    /// yaw about up, then carried to `at`.
    pub fn frame(&self) -> Moved {
        let turn = |p: [f64; 3], axis: [f64; 3], deg: f64| Moved::about([0.0; 3], axis, deg.to_radians(), [0.0; 3]).apply(p);
        let column = |i: usize| -> [f64; 3] {
            let e = std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 });
            turn(turn(turn(e, [0.0, 1.0, 0.0], self.roll_deg), [1.0, 0.0, 0.0], self.pitch_deg), [0.0, 0.0, 1.0], self.yaw_deg)
        };
        let c: [[f64; 3]; 3] = std::array::from_fn(column);
        Moved { rot: std::array::from_fn(|r| std::array::from_fn(|i| c[i][r])), shift: self.at }
    }
}

/// (height, run inward) of the point `d` metres along a track that rises, bends on
/// `radius` and runs level at `track_up` (eo-app `house_interact::garage_track_point`,
/// measured from the door's bottom).
pub fn l_track_point(track_up: f64, radius: f64, d: f64) -> (f64, f64) {
    let y_curve = track_up - radius;
    let d_vert = y_curve.max(0.2);
    let d_arc = std::f64::consts::FRAC_PI_2 * radius;
    if d <= d_vert {
        (d, 0.0)
    } else if d <= d_vert + d_arc {
        let theta = (d - d_vert) / radius;
        (y_curve + radius * theta.sin(), radius * (1.0 - theta.cos()))
    } else {
        (track_up, radius + (d - d_vert - d_arc))
    }
}

/// The most panels or folds one part may have.
const MAX_PANELS: u32 = 256;

impl PartSpec {
    /// The move at `amount` (0 closed, 1 open; ease it before calling): one, or one
    /// per panel for a track (bottom first) and a raise (top first).
    pub fn transforms(&self, amount: f64) -> Vec<Moved> {
        let t = if amount.is_finite() { amount.clamp(0.0, 1.0) } else { 0.0 };
        match self.motion {
            Motion::Hinge { pivot, axis, open_deg } | Motion::Turn { pivot, axis, open_deg } => {
                vec![Moved::about(pivot, axis, (open_deg * t).to_radians(), pivot)]
            }
            Motion::Slide { offset } | Motion::Press { offset } => vec![Moved::by(offset.map(|v| v * t))],
            Motion::Track { bottom, inward, track_up_m, radius_m, travel_m, panels, panel_m } => {
                let len = inward[0].hypot(inward[1]).max(1e-9);
                let (ix, iy) = (inward[0] / len, inward[1] / len);
                (0..panels.min(MAX_PANELS))
                    .map(|i| {
                        let low = f64::from(i) * panel_m + t * travel_m;
                        let (y0, r0) = l_track_point(track_up_m, radius_m, low);
                        let (y1, r1) = l_track_point(track_up_m, radius_m, low + panel_m);
                        let (up, run) = (0.5 * (y0 + y1), 0.5 * (r0 + r1));
                        let rest = [bottom[0], bottom[1], bottom[2] + (f64::from(i) + 0.5) * panel_m];
                        let now = [bottom[0] + ix * run, bottom[1] + iy * run, bottom[2] + up];
                        Moved::about(rest, [-iy, ix, 0.0], (r1 - r0).atan2(y1 - y0), now)
                    })
                    .collect()
            }
            Motion::Raise { folds, height_m, stack_m } => {
                let n = folds.min(MAX_PANELS);
                let pitch = height_m / f64::from(n.max(1));
                let low = height_m - t * (height_m - f64::from(n) * stack_m);
                (0..n)
                    .map(|i| {
                        // depths below the top
                        let rest = (f64::from(i) + 0.5) * pitch;
                        let gathered = low - (f64::from(n - i) - 0.5) * stack_m;
                        Moved::by([0.0, 0.0, rest - rest.min(gathered)])
                    })
                    .collect()
            }
        }
    }

    fn fault(&self) -> Option<&'static str> {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        let length = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if !finite(&self.handle) || !(self.seconds.is_finite() && self.seconds > 0.0) {
            return Some("needs a finite handle and positive seconds");
        }
        if !(0.0..=1.0).contains(&self.open_at_first) || (self.open_at_first > 0.0 && matches!(self.motion, Motion::Press { .. })) {
            return Some("stands open between 0 and 1, and a button does not stand open");
        }
        let ok = match self.motion {
            Motion::Hinge { pivot, axis, open_deg } | Motion::Turn { pivot, axis, open_deg } => {
                finite(&pivot) && finite(&axis) && open_deg.is_finite() && length(axis) > 1e-12
            }
            Motion::Slide { offset } | Motion::Press { offset } => finite(&offset),
            Motion::Track { bottom, inward, track_up_m, radius_m, travel_m, panels, panel_m } => {
                finite(&bottom)
                    && finite(&inward)
                    && finite(&[track_up_m, radius_m, travel_m, panel_m])
                    && inward[0].hypot(inward[1]) > 1e-6
                    && radius_m > 0.0
                    && panel_m > 0.0
                    && travel_m >= 0.0
                    && (1..=MAX_PANELS).contains(&panels)
            }
            Motion::Raise { folds, height_m, stack_m } => {
                finite(&[height_m, stack_m])
                    && (1..=MAX_PANELS).contains(&folds)
                    && height_m > 0.0
                    && stack_m >= 0.0
                    && stack_m * f64::from(folds) <= height_m
            }
        };
        (!ok).then_some("motion values are out of range")
    }
}

impl HousePlan {
    /// Whether `lamp` is lit before anyone has touched the house.
    pub fn lit_at_first(&self, lamp: &PlanLamp) -> bool {
        lamp.lit || !self.parts.iter().any(|p| p.drives.contains(&lamp.id))
    }

    /// Checks the optional fields (a plan without them passes); the error names the id and rule.
    pub fn check(&self) -> Result<(), String> {
        let plan = &self.id;
        let fail = |id: &str, rule: &str| Err(format!("{plan}: '{id}': {rule}"));
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        let levels = self.levels.len();
        if let Some(n) = &self.needs {
            for v in [n.clear_width_m, n.clear_depth_m].into_iter().flatten() {
                if !(v.is_finite() && v > 0.0) {
                    return fail("needs", "a clear size must be positive");
                }
            }
            for r in [n.sill_m, n.door_offset_m, n.door_depth_m].into_iter().flatten() {
                if !(finite(&r) && r[0] <= r[1]) {
                    return fail("needs", "a range is lowest then highest");
                }
            }
            let mut ids = BTreeSet::new();
            for o in &n.openings {
                if !ids.insert(o.id.as_str()) {
                    return fail(&o.id, "ids must be unique");
                }
                if o.level >= levels {
                    return fail(&o.id, "level does not exist");
                }
                let v = [o.at[0], o.at[1], o.width_m, o.sill_m, o.head_m, o.position_tolerance_m, o.size_tolerance_m];
                if !(finite(&v) && o.width_m > 0.0 && o.head_m > o.sill_m && o.position_tolerance_m >= 0.0 && o.size_tolerance_m >= 0.0) {
                    return fail(&o.id, "opening values are out of range");
                }
            }
            for x in &n.exits {
                if !ids.insert(x.id.as_str()) {
                    return fail(&x.id, "ids must be unique");
                }
                if x.level >= levels {
                    return fail(&x.id, "level does not exist");
                }
                if !(finite(&x.at) && x.position_tolerance_m.is_finite() && x.position_tolerance_m >= 0.0) {
                    return fail(&x.id, "exit values are out of range");
                }
                if !((0.6..=6.0).contains(&x.width_m) && (1.5..=6.0).contains(&x.head_m)) {
                    return fail(&x.id, "an exit is 0.6-6 m wide and 1.5-6 m high");
                }
                if x.part.as_ref().is_some_and(|id| !self.parts.iter().any(|p| p.id == *id)) {
                    return fail(&x.id, "its leaf part does not exist");
                }
            }
        }
        let mut area_ids = BTreeSet::new();
        for a in &self.areas {
            if !self.fixed {
                return fail(&a.id, "outdoor areas need a fixed plan");
            }
            if a.id.is_empty() || !area_ids.insert(a.id.as_str()) || self.levels.iter().any(|l| l.rooms.iter().any(|r| r.id == a.id)) {
                return fail(&a.id, "ids must be non-empty and unique");
            }
            let r = a.rect;
            if !(finite(&r) && r[2] > r[0] && r[3] > r[1] && r[1] >= 0.0) {
                return fail(&a.id, "a rect is x0, near, x1, far with near from 0");
            }
            if let Err((id, rule)) = a.check_ground(self.depth_m) {
                return fail(id, rule);
            }
        }
        if self.placements.is_empty() && self.lamps.is_empty() && self.parts.is_empty() && self.anchors.is_empty() {
            return Ok(());
        }
        let mut ids: BTreeSet<&str> = self.levels.iter().flat_map(|l| l.rooms.iter().map(|r| r.id.as_str())).collect();
        let new_ids = self
            .placements
            .iter()
            .map(|p| (&p.id, p.level))
            .chain(self.lamps.iter().map(|l| (&l.id, l.level)))
            .chain(self.parts.iter().map(|p| (&p.id, p.level)))
            .chain(self.anchors.iter().map(|a| (&a.id, a.level)));
        for (id, level) in new_ids {
            if id.is_empty() || !ids.insert(id.as_str()) {
                return fail(id, "ids must be non-empty and unique");
            }
            if level >= levels {
                return fail(id, "level does not exist");
            }
        }
        for p in &self.placements {
            if !(finite(&p.at) && finite(&[p.yaw_deg, p.pitch_deg, p.roll_deg])) || p.asset.is_empty() {
                return fail(&p.id, "needs an asset and finite numbers");
            }
            if let Some(area) = self.areas.iter().find(|a| a.id == p.room) {
                let (r, out) = (area.rect, area.out(self.depth_m, p.at[1]));
                if p.level != 0 || p.at[0] < r[0] - 0.01 || p.at[0] > r[2] + 0.01 || out < r[1] - 0.01 || out > r[3] + 0.01 {
                    return fail(&p.id, "lies outside its area (level 0)");
                }
                // nothing yet moves or lights a thing that stands on the ground
                if self.parts.iter().any(|q| q.placement.as_deref() == Some(&p.id)) || self.lamps.iter().any(|l| l.belongs_to == p.id) {
                    return fail(&p.id, "an outdoor item has no parts or lamps");
                }
                continue;
            }
            let Some(room) = self.levels[p.level].rooms.iter().find(|r| r.id == p.room) else {
                return fail(&p.id, "the room is not on its level");
            };
            let inside = room.all_rects().any(|r| {
                p.at[0] >= r[0] - 0.01 && p.at[0] <= r[2] + 0.01 && p.at[1] >= r[1] - 0.01 && p.at[1] <= r[3] + 0.01
            });
            // a threshold belongs to neither room beside it
            let in_doorway = || {
                self.levels[p.level].doors.iter().any(|d| (d.from == p.room || d.to == p.room) && d.holds([p.at[0], p.at[1]]))
            };
            if !inside && !in_doorway() {
                return fail(&p.id, "lies outside its room and its doorways");
            }
        }
        for p in &self.parts {
            if let Some(rule) = p.fault() {
                return fail(&p.id, rule);
            }
            if p.placement.as_ref().is_some_and(|o| !self.placements.iter().any(|q| q.id == *o)) {
                return fail(&p.id, "its placement does not exist");
            }
            let known = |t: &String| {
                t.starts_with("effect:") || self.lamps.iter().any(|l| l.id == *t) || self.parts.iter().any(|q| q.id == *t && q.id != p.id)
            };
            if !p.drives.iter().all(known) {
                return fail(&p.id, "drives something that does not exist");
            }
        }
        for l in &self.lamps {
            if !(finite(&l.at) && finite(&l.color) && finite(&[l.candela, l.radius_m]))
                || l.candela < 0.0
                || l.radius_m < 0.0
                || l.color.iter().any(|c| *c < 0.0)
            {
                return fail(&l.id, "light values are out of range");
            }
            if !self.placements.iter().any(|p| p.id == l.belongs_to) && !self.parts.iter().any(|p| p.id == l.belongs_to) {
                return fail(&l.id, "a lamp names the placement or part it belongs to");
            }
        }
        for a in &self.anchors {
            if !(finite(&a.at) && a.yaw_deg.is_finite()) {
                return fail(&a.id, "numbers must be finite");
            }
        }
        Ok(())
    }

    /// Whether it may stand under storeys that are not its own (`needs.storeys_above`).
    pub fn leaves_storeys_above(&self) -> bool {
        self.fixed && self.needs.as_ref().is_some_and(|n| n.storeys_above)
    }

    /// The street door it is entered by (`needs.entry`).
    pub fn entry_door(&self) -> EntryDoor {
        self.needs.as_ref().map_or(EntryDoor::Front, |n| n.entry)
    }

    /// Whether it goes into a building of this kind and record (`needs.archetypes`, `needs.records`).
    pub fn goes_into(&self, archetype: &str, record: &str) -> bool {
        let named = |list: &[String], v: &str| list.is_empty() || list.iter().any(|x| x == v);
        self.needs.as_ref().is_none_or(|n| named(&n.archetypes, archetype) && named(&n.records, record))
    }
}

/// What asking for `ids` (one, or several with commas) offers a house of `storeys` storeys: those
/// plans and every plan of their families, in file order. A `fixed` plan that says so may leave storeys above it.
pub fn asked_plans<'a>(plans: &'a [HousePlan], ids: &str, storeys: usize) -> Vec<&'a HousePlan> {
    plans.iter().filter(|p| offers(plans, ids, p) && p.levels.len() == p.storeys && (p.storeys == storeys || (p.storeys < storeys && p.leaves_storeys_above()))).collect()
}

/// The plan ids in what was asked for.
pub fn asked_ids(asked: &str) -> impl Iterator<Item = &str> {
    asked.split(',').map(str::trim).filter(|id| !id.is_empty())
}

/// Whether asking for `ids` offers `p`: it is one of those plans, or of one's family.
fn offers(plans: &[HousePlan], ids: &str, p: &HousePlan) -> bool {
    asked_ids(ids).any(|id| p.id == id || (p.family.is_some() && plans.iter().any(|q| q.id == id && q.family == p.family)))
}

/// The `fixed` plans a run that asked for `asked` can take: an `opt_in` one only when it, or
/// a plan of its family, is asked for.
pub fn fixed_in_play<'a>(plans: &'a [HousePlan], asked: Option<&str>) -> Vec<&'a HousePlan> {
    plans.iter().filter(|p| p.fixed && (!p.opt_in || asked.is_some_and(|id| offers(plans, id, p)))).collect()
}

static ASKED_PLAN: RwLock<Option<String>> = RwLock::new(None);

/// The one setter for the plan asked for by id (`--house-plans <id>`), tried first on
/// houses of its storey count; None asks for nothing.
pub fn set_asked_plan(id: Option<&str>) {
    if let Ok(mut asked) = ASKED_PLAN.write() {
        *asked = id.map(str::to_string);
    }
}

pub fn asked_plan() -> Option<String> {
    ASKED_PLAN.read().ok().and_then(|a| a.clone())
}

fn default_exterior_wall() -> f64 {
    0.28
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Fits {
    #[serde(default)]
    pub width_m: Option<[f64; 2]>,
    #[serde(default)]
    pub depth_m: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Level {
    pub height_m: f64,
    pub rooms: Vec<Room>,
    #[serde(default)]
    pub doors: Vec<Door>,
    #[serde(default)]
    pub stairs: Vec<Stair>,
    #[serde(default)]
    pub windows: Vec<PlanWindow>,
    #[serde(default)]
    pub skylights: Vec<Skylight>,
    #[serde(default)]
    pub bays: Vec<ProjectingBay>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PlanWindow {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    #[serde(default)]
    pub wall: String,
    #[serde(default)]
    pub at: Vec<f64>,
    #[serde(default)]
    pub width_m: f64,
    #[serde(default)]
    pub sill_m: f64,
    #[serde(default)]
    pub head_m: f64,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub faces: Option<String>,
    #[serde(default)]
    pub wall_faces_m: [f64; 2],
}

#[derive(Clone, Debug, Deserialize)]
pub struct Skylight {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    pub rect: [f64; 4],
    #[serde(default)]
    pub frosted: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ProjectingBay {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    #[serde(default)]
    pub wall: String,
    pub span_m: [f64; 2],
    #[serde(default)]
    pub depth_m: f64,
    /// `"curved-5"` or `"canted-3"`.
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub sill_m: f64,
    #[serde(default)]
    pub head_m: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Room {
    pub id: String,
    pub kind: String,
    /// x0, y0, x1, y1 (m).
    pub rect: [f64; 4],
    /// True when the room is open to the sky (e.g., open-air center patio or lightwell).
    #[serde(default)]
    pub open_to_sky: bool,
    /// Optional coved-ceiling drop height (m) for 1940s plaster coves.
    #[serde(default)]
    pub ceiling_cove_m: Option<f64>,
    /// Additional rectangles joined to `rect` for L-shaped unified rooms.
    #[serde(default)]
    pub extra_rects: Vec<[f64; 4]>,
}

impl Room {
    /// A room open through its floor and ceiling (a stair's upper void, a recess, a light well).
    pub fn is_void(&self) -> bool {
        self.kind == "lightwell" || self.id.contains("recess") || self.id.contains("void")
    }

    /// All rectangles forming this room (`rect` followed by `extra_rects`).
    pub fn all_rects(&self) -> impl Iterator<Item = [f64; 4]> + '_ {
        std::iter::once(self.rect).chain(self.extra_rects.iter().copied())
    }

    /// Whether this room is open to the sky (open-air center patio or lightwell).
    pub fn is_open_sky(&self) -> bool {
        self.open_to_sky || self.kind == "patio" || self.kind == "lightwell"
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Door {
    #[serde(default)]
    pub id: String,
    pub from: String,
    pub to: String,
    /// The opening's middle (x, y) on the wall's centre line.
    pub at: [f64; 2],
    #[serde(default = "default_door_width")]
    pub width_m: f64,
    #[serde(default, rename = "type")]
    pub kind: String,
    /// "y": the wall runs along x and the doorway is passed along y; "x" the other way.
    #[serde(default = "default_axis")]
    pub axis: String,
    /// The wall's two faces across the doorway (y for an "y" door, x for an "x" door).
    #[serde(default)]
    pub wall_faces_m: [f64; 2],
    #[serde(default)]
    pub height_m: Option<f64>,
    #[serde(default)]
    pub swing_into: Option<String>,
    /// Optional doorway style: "arched" for scalloped dining/foyer arches, "plain" for one with no
    /// wood round it (plastered, or cased by an item of the plan's own).
    #[serde(default)]
    pub style: Option<String>,
}

fn default_door_width() -> f64 {
    0.86
}

fn default_axis() -> String {
    "y".into()
}

impl Door {
    /// A door with a leaf that swings (not an open passage, a garage door or a pair).
    pub fn swings(&self) -> bool {
        !matches!(self.kind.as_str(), "open_passage" | "vehicle") && self.width_m <= 1.3
    }

    /// Whether plan point (x, y) lies in the doorway, between the wall's two faces (1 cm slack).
    pub fn holds(&self, at: [f64; 2]) -> bool {
        let (across, along) = if self.axis == "x" { (0, 1) } else { (1, 0) };
        let [near, far] = self.wall_faces_m;
        near < far && at[across] >= near - 0.01 && at[across] <= far + 0.01 && (at[along] - self.at[along]).abs() <= self.width_m / 2.0 + 0.01
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Stair {
    #[serde(default)]
    pub id: String,
    pub rect: [f64; 4],
    /// "+y", "-y", "+x" or "-x": the way the flight rises.
    pub run: String,
    pub risers: u32,
    #[serde(default)]
    pub from_room: Option<String>,
    #[serde(default)]
    pub bottom_landing: Option<String>,
    #[serde(default)]
    pub top_landing: Option<String>,
    #[serde(default)]
    pub upper_void: Option<String>,
    #[serde(default)]
    pub rises_from_level: Option<usize>,
    #[serde(default)]
    pub to_level: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Finish {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub by_kind: std::collections::BTreeMap<String, KindFinish>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct KindFinish {
    #[serde(default)]
    pub wall_color_srgb: Option<String>,
    #[serde(default)]
    pub floor: Option<String>,
    #[serde(default)]
    pub ceiling_color_srgb: Option<String>,
    #[serde(default)]
    pub base_trim_color_srgb: Option<String>,
    #[serde(default)]
    pub base_trim_height_m: Option<f64>,
}

/// Every place's plan file (`public/data/<place>/house-plans.json`), by path.
pub fn files() -> Vec<std::path::PathBuf> {
    let Some(places) = crate::repo_root().and_then(|root| std::fs::read_dir(root.join("public/data")).ok()) else { return vec![] };
    let mut files: Vec<_> = places.flatten().map(|d| d.path().join("house-plans.json")).filter(|p| p.is_file()).collect();
    files.sort();
    files
}

/// The templates of every place, read once (none if a file is unreadable: houses keep the open
/// plan). An id met twice keeps its first plan.
pub fn all() -> &'static [HousePlan] {
    static PLANS: OnceLock<Vec<HousePlan>> = OnceLock::new();
    PLANS.get_or_init(|| {
        let mut out: Vec<HousePlan> = vec![];
        for path in files() {
            match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice::<Vec<HousePlan>>(&b).map_err(|e| e.to_string())) {
                Ok(plans) => {
                    for p in plans {
                        if let Err(e) = p.check() {
                            eprintln!("house plans: {e}; left out");
                        } else if out.iter().any(|q| q.id == p.id) {
                            eprintln!("house plans: {} again in {}; left out", p.id, path.display());
                        } else {
                            out.push(p);
                        }
                    }
                }
                Err(e) => eprintln!("house plans: {} unreadable ({e}); walk-in houses keep the open plan", path.display()),
            }
        }
        if out.is_empty() {
            eprintln!("house plans: none; walk-in houses keep the open plan");
        }
        out
    })
}

/// Whether `id` is one of the 1940s Doelger / Outer Sunset blueprint templates
/// (`sunset-doelger-master` Option A or `sunset-terrazzo-open` Option B).
pub fn is_doelger_plan(id: &str) -> bool {
    id.starts_with("sunset-doelger") || id.starts_with("sunset-terrazzo")
}

/// The templates a house may take, in the order to try them: its archetype's with its
/// storey count, first those whose size range holds the frame (with 10 % grace), then the
/// rest nearest in size first; within each, a weighted shuffle by each template's share,
/// from `seed` (the fitter takes the first that fits the house).
///
/// When `doelger_active()`, prioritizes `sunset-doelger-master` (tunnel entry) and
/// `sunset-terrazzo-open` (open terrazzo stair) for 2-storey `stucco-row` houses;
/// when `!doelger_blueprint()`, filters both out so `--no-doelger-blueprint` restores
/// `sunset-classic` 1:1.
pub fn candidates<'a>(plans: &'a [HousePlan], archetype: &str, storeys: usize, width: f64, depth: f64, seed: u32) -> Vec<&'a HousePlan> {
    candidates_for(plans, archetype, storeys, width, depth, seed, None)
}

/// Like `candidates`, with an optional exterior-entry hint (`Some(true)` for a tunnel-entry
/// facade such as `sf-building-ds91422`, `Some(false)` for an open-terrazzo-stair facade).
pub fn candidates_for<'a>(
    plans: &'a [HousePlan],
    archetype: &str,
    storeys: usize,
    width: f64,
    depth: f64,
    seed: u32,
    prefer_tunnel: Option<bool>,
) -> Vec<&'a HousePlan> {
    let within = |r: Option<[f64; 2]>, v: f64| r.is_none_or(|[lo, hi]| v >= lo * 0.9 && v <= hi * 1.1);
    let off = |r: Option<[f64; 2]>, v: f64| r.map_or(0.0, |[lo, hi]| (lo * 0.9 - v).max(v - hi * 1.1).max(0.0) / v.max(1.0));
    let allow_doelger = doelger_active();
    let boost_doelger = allow_doelger && archetype == "stucco-row" && storeys == 2;
    let tier = |p: &HousePlan| -> u8 {
        if !boost_doelger {
            return 0;
        }
        match prefer_tunnel {
            Some(true) => {
                if p.id == "sunset-doelger-master" {
                    0
                } else if p.id == "sunset-terrazzo-open" {
                    1
                } else {
                    2
                }
            }
            Some(false) => {
                if p.id == "sunset-terrazzo-open" {
                    0
                } else if p.id == "sunset-doelger-master" {
                    1
                } else {
                    2
                }
            }
            None => {
                if is_doelger_plan(&p.id) {
                    0
                } else {
                    1
                }
            }
        }
    };
    // Efraimidis-Spirakis: u^(1/w) per template, u from the seed and the template's id
    let key = |p: &HousePlan| {
        let h = crate::rng::hash_seed(&format!("{seed}:{}", p.id));
        let u = (f64::from(h) + 1.0) / (f64::from(u32::MAX) + 2.0);
        u.powf(1.0 / p.selection_weight.max(1e-3))
    };
    let mut all: Vec<(&HousePlan, bool, u8, f64, f64)> = plans
        .iter()
        .filter(|p| p.archetype == archetype && p.storeys == storeys && p.levels.len() == storeys)
        .filter(|p| allow_doelger || !is_doelger_plan(&p.id))
        .filter(|p| !p.opt_in)
        .map(|p| {
            let fits = within(p.fits.width_m, width) && within(p.fits.depth_m, depth);
            (p, fits, tier(p), off(p.fits.width_m, width) + off(p.fits.depth_m, depth), key(p))
        })
        .collect();
    all.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(if a.1 { a.2.cmp(&b.2) } else { a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)) })
            .then(b.4.total_cmp(&a.4))
    });
    all.into_iter().map(|e| e.0).collect()
}

/// The first of `candidates`.
pub fn choose<'a>(plans: &'a [HousePlan], archetype: &str, storeys: usize, width: f64, depth: f64, seed: u32) -> Option<&'a HousePlan> {
    candidates(plans, archetype, storeys, width, depth, seed).into_iter().next()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Held by every test that turns the global house switches.
    pub(crate) static FLAG_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn plans_without_the_optional_fields_load_and_are_picked_as_before() {
        let _guard = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let read = |path| serde_json::from_slice::<Vec<HousePlan>>(&std::fs::read(path).expect("file")).expect("parse");
        let raw: Vec<HousePlan> = files().into_iter().flat_map(read).collect();
        assert_eq!(raw.len(), all().len());
        for p in &raw {
            p.check().expect("valid");
            // only a plan that must be asked for may use the optional fields
            if !p.opt_in {
                assert!(!p.fixed && p.needs.is_none(), "{}", p.id);
                assert!(p.placements.is_empty() && p.lamps.is_empty() && p.parts.is_empty() && p.anchors.is_empty(), "{}", p.id);
            }
        }
        assert!(raw.iter().filter(|p| !p.opt_in).count() >= 15);
        let mut asked_only = raw.clone();
        for p in &mut asked_only {
            p.opt_in = true;
        }
        // the first plan that needs no asking: a place's file may start with one that does
        let first = raw.iter().find(|p| !p.opt_in).expect("a plan offered unasked");
        let (a, s) = (first.archetype.clone(), first.storeys);
        assert!(!candidates(&raw, &a, s, 8.0, 16.0, 1).is_empty());
        assert!(candidates(&asked_only, &a, s, 8.0, 16.0, 1).is_empty());
    }

    #[test]
    fn a_furnished_plan_says_that_its_lamps_are_in_true_lux() {
        assert!(!extended().true_lux, "a plan that says nothing keeps the raised lamps");
        let read = |path| serde_json::from_slice::<Vec<HousePlan>>(&std::fs::read(path).expect("file")).expect("parse");
        let shipped: Vec<HousePlan> = files().into_iter().flat_map(read).collect();
        // the fixed plans are the ones that bring lamps of measured candela
        assert!(shipped.iter().filter(|p| p.fixed).count() >= 3);
        for p in &shipped {
            assert_eq!(p.true_lux, p.fixed, "{}", p.id);
        }
    }

    fn extended() -> HousePlan {
        serde_json::from_str(
            r#"{"id":"t","archetype":"x","storeys":1,"front_width_m":6,"depth_m":9,"opt_in":true,"fixed":true,
                "levels":[{"height_m":2.7,"rooms":[{"id":"room","kind":"living","rect":[0.2,0.2,5.8,8.8]}]}],
                "needs":{"sill_m":[0,0.2]},
                "placements":[{"id":"unit","asset":"items/unit","at":[1,1,0],"room":"room"}],
                "parts":[{"id":"leaf","placement":"unit","handle":[1,1,1],"prompt":"open","seconds":1,"drives":["glow"],
                          "motion":{"type":"hinge","pivot":[0,0,0],"open_deg":90}}],
                "lamps":[{"id":"glow","at":[1,1,1],"color":[1,1,1],"candela":5,"belongs_to":"unit"}],
                "anchors":[{"id":"spot","kind":"stand","at":[2,2,0]}]}"#,
        )
        .expect("plan")
    }

    #[test]
    fn a_check_names_the_bad_id_and_rule() {
        extended().check().expect("valid");
        let bad = |change: fn(&mut HousePlan), id: &str| {
            let mut p = extended();
            change(&mut p);
            let e = p.check().expect_err(id);
            assert!(e.contains(&format!("'{id}'")), "{e}");
        };
        bad(|p| p.lamps[0].belongs_to.clear(), "glow");
        bad(|p| p.placements[0].at[0] = 40.0, "unit");
        bad(|p| p.parts[0].drives = vec!["ghost".into()], "leaf");
        bad(|p| p.parts[0].seconds = 0.0, "leaf");
        bad(|p| p.parts[0].open_at_first = 1.2, "leaf");
        bad(|p| p.parts[0].open_at_first = f64::NAN, "leaf");
        bad(|p| p.anchors[0].id = "unit".into(), "unit");
        bad(|p| p.needs = Some(Needs { sill_m: Some([1.0, 0.0]), ..Default::default() }), "needs");
    }

    fn near(a: [f64; 3], b: [f64; 3]) {
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 1e-9), "{a:?} != {b:?}");
    }

    #[test]
    fn every_motion_at_closed_half_and_open() {
        let mut p = extended().parts.remove(0);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        for (t, want) in [(0.0, [1.0, 0.0, 0.0]), (0.5, [c, c, 0.0]), (1.0, [0.0, 1.0, 0.0])] {
            near(p.transforms(t)[0].apply([1.0, 0.0, 0.0]), want);
        }
        p.motion = Motion::Turn { pivot: [0.0; 3], axis: up_axis(), open_deg: 360.0 };
        near(p.transforms(0.5)[0].apply([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0]);
        for motion in [Motion::Slide { offset: [0.0, -0.4, 0.0] }, Motion::Press { offset: [0.0, -0.4, 0.0] }] {
            p.motion = motion;
            for t in [0.0, 0.5, 1.0] {
                near(p.transforms(t)[0].apply([0.0; 3]), [0.0, -0.4 * t, 0.0]);
            }
        }
        // two 1 m panels, a track 2.3 m up with a 0.3 m bend
        p.motion = Motion::Track { bottom: [0.0; 3], inward: [0.0, 1.0], track_up_m: 2.3, radius_m: 0.3, travel_m: 2.5, panels: 2, panel_m: 1.0 };
        near(p.transforms(0.0)[1].apply([0.0, 0.0, 1.5]), [0.0, 0.0, 1.5]);
        let open = p.transforms(1.0);
        let top = 2.0 + std::f64::consts::FRAC_PI_2 * 0.3;
        near(open[0].apply([0.0, 0.0, 0.5]), [0.0, 0.3 + (3.0 - top), 2.3]);
        near(open[0].apply([0.0, 0.0, 1.0]), [0.0, 0.3 + (3.5 - top), 2.3]);
        assert_eq!(p.transforms(0.5).len(), 2);
        p.motion = Motion::Raise { folds: 4, height_m: 2.0, stack_m: 0.05 };
        let lift = |t: f64, i: usize| p.transforms(t)[i].apply([0.0; 3])[2];
        for i in 0..4 {
            near([lift(0.0, i), 0.0, 0.0], [0.0; 3]);
            near([lift(1.0, i), 0.0, 0.0], [(i as f64 + 0.5) * 0.45, 0.0, 0.0]);
        }
        assert!(lift(0.5, 0).abs() < 1e-9 && lift(0.5, 3) > 0.5);
    }

    #[test]
    fn the_templates_load_and_every_stucco_row_size_has_one() {
        let _guard = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let plans = all();
        assert!(plans.len() >= 15, "{} templates", plans.len());
        for p in plans {
            assert_eq!(p.levels.len(), p.storeys, "{}", p.id);
            for lv in &p.levels {
                let closet = |id: &str| lv.rooms.iter().any(|r| r.id == id && r.kind == "storage");
                for d in &lv.doors {
                    // the 0.70 m capsule passes every door but a closet's (scripts/house-plans/walkable.py)
                    if d.swings() && !closet(&d.from) && !closet(&d.to) {
                        assert!(d.width_m >= 0.80, "{} door {} only {} m", p.id, d.id, d.width_m);
                    }
                }
            }
        }
        // a two-storey Sunset row house of the common size picks a template, and the pick spreads
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..64u32 {
            let p = choose(plans, "stucco-row", 2, 8.0, 16.0, seed.wrapping_mul(0x9e37_79b9)).expect("a two-storey stucco row plan");
            seen.insert(p.id.clone());
        }
        assert!(seen.len() >= 2, "{seen:?}");
        assert!(choose(plans, "stucco-row", 7, 8.0, 16.0, 1).is_none());
    }

    #[test]
    fn doelger_master_and_terrazzo_open_load_and_respect_kill_switch() {
        let _guard = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_bp = doelger_blueprint();
        let prev_bay = crate::archetypes::stucco_row::open_bay_windows();
        let plans = all();

        let master = plans.iter().find(|p| p.id == "sunset-doelger-master").expect("sunset-doelger-master");
        assert_eq!(master.storeys, 2);
        assert!((master.levels[0].height_m - 2.78).abs() < 1e-6);
        assert!((master.levels[1].height_m - 3.28).abs() < 1e-6);
        assert!(master.levels[1].rooms.iter().any(|r| r.id == "center_patio" && r.is_open_sky() && !r.is_void()));
        assert!(master.levels[1].rooms.iter().any(|r| r.id == "entry_void" && r.is_open_sky() && r.is_void()));
        assert!(master.levels[1].rooms.iter().any(|r| r.id == "living" && !r.extra_rects.is_empty() && r.ceiling_cove_m == Some(0.18)));
        assert!(master.levels[1].doors.iter().any(|d| d.from == "living" && d.to == "dining" && d.style.as_deref() == Some("arched")));
        assert!(master.levels[1].skylights.len() >= 2);
        assert!(master.levels[1].bays.iter().any(|b| b.kind == "curved-5" && (b.depth_m - 0.75).abs() < 1e-6 && (b.sill_m - 0.52).abs() < 1e-6 && (b.head_m - 2.58).abs() < 1e-6));
        assert_eq!(master.finishes.first().and_then(|f| f.by_kind.get("living")).and_then(|k| k.base_trim_height_m), Some(0.14));
        assert_eq!(master.finishes.first().and_then(|f| f.by_kind.get("dining")).and_then(|k| k.base_trim_height_m), Some(0.14));

        let open = plans.iter().find(|p| p.id == "sunset-terrazzo-open").expect("sunset-terrazzo-open");
        assert!(open.levels[1].bays.iter().any(|b| b.kind == "canted-3"));
        assert!(open.levels[1].rooms.iter().any(|r| r.id == "center_patio" && r.is_open_sky()));

        // When doelger_active(), tunnel hint picks sunset-doelger-master first, open-stair hint picks sunset-terrazzo-open first.
        set_doelger_blueprint(true);
        crate::archetypes::stucco_row::set_open_bay_windows(true);
        let c_tunnel = candidates_for(plans, "stucco-row", 2, 8.0, 16.0, 42, Some(true));
        assert_eq!(c_tunnel.first().map(|p| p.id.as_str()), Some("sunset-doelger-master"));
        let c_open = candidates_for(plans, "stucco-row", 2, 8.0, 16.0, 42, Some(false));
        assert_eq!(c_open.first().map(|p| p.id.as_str()), Some("sunset-terrazzo-open"));

        // When --no-doelger-blueprint, both new templates are excluded so sunset-classic restores 1:1.
        set_doelger_blueprint(false);
        let c_off = candidates(plans, "stucco-row", 2, 8.0, 16.0, 42);
        assert!(c_off.iter().all(|p| !is_doelger_plan(&p.id)), "kill switch must exclude Doelger plans");
        assert!(c_off.iter().any(|p| p.id == "sunset-classic"));

        set_doelger_blueprint(prev_bp);
        crate::archetypes::stucco_row::set_open_bay_windows(prev_bay);
    }

    #[test]
    fn asking_for_one_plan_offers_its_family_in_file_order() {
        let mut plans = vec![extended(), extended(), extended(), extended()];
        for (p, (id, family)) in plans.iter_mut().zip([("a", Some("f")), ("other", None), ("b", Some("f")), ("alone", None)]) {
            (p.id, p.family) = (id.into(), family.map(Into::into));
        }
        let ids = |asked: &str| asked_plans(&plans, asked, 1).iter().map(|p| p.id.as_str()).collect::<Vec<_>>();
        assert_eq!(ids("b"), ["a", "b"]);
        assert_eq!(ids("alone"), ["alone"]);
        assert_eq!(ids("alone, b"), ["a", "b", "alone"]);
        assert!(ids("nothing").is_empty() && asked_plans(&plans, "a", 2).is_empty());
        plans.iter_mut().for_each(|p| (p.fixed, p.opt_in) = (true, p.id != "alone"));
        let fixed = |asked: Option<&str>| fixed_in_play(&plans, asked).iter().map(|p| p.id.as_str()).collect::<Vec<_>>();
        assert_eq!(fixed(None), ["alone"]);
        assert_eq!(fixed(Some("a")), ["a", "b", "alone"]);
    }

    #[test]
    fn a_plan_goes_only_into_the_buildings_it_names() {
        let mut p = extended();
        p.needs = None;
        assert!(p.goes_into("any", "r1"));
        p.needs = Some(Needs { archetypes: vec!["shop".into()], ..Needs::default() });
        assert!(p.goes_into("shop", "r1") && !p.goes_into("house", "r1"));
        p.needs = Some(Needs { records: vec!["r1".into(), "r2".into()], ..Needs::default() });
        assert!(p.goes_into("house", "r2") && !p.goes_into("house", "r3"));
        assert_eq!(p.entry_door(), EntryDoor::Front);
        p.needs = Some(serde_json::from_str(r#"{"entry": "shop"}"#).expect("needs"));
        assert_eq!(p.entry_door(), EntryDoor::Shop);
    }

    #[test]
    fn a_threshold_may_lie_in_a_doorway_of_its_room() {
        let mut p = extended();
        let hall = r#"{"id":"hall","kind":"hall","rect":[5.92,0.2,7.0,8.8]}"#;
        p.levels[0].rooms.push(serde_json::from_str(hall).expect("room"));
        let door = r#"{"id":"way","from":"room","to":"hall","at":[5.86,4.0],"width_m":1.0,"type":"open_passage","axis":"x","wall_faces_m":[5.8,5.92]}"#;
        p.levels[0].doors = vec![serde_json::from_str(door).expect("door")];
        let at = |x: f64, y: f64, room: &str| {
            let mut q = p.clone();
            q.placements.push(serde_json::from_str(&format!(r#"{{"id":"sill","asset":"items/sill","at":[{x},{y},0],"room":"{room}"}}"#)).expect("item"));
            q.check()
        };
        for room in ["room", "hall"] {
            at(5.86, 4.0, room).expect("in the doorway");
            at(5.86, 4.5, room).expect("at the doorway's end");
        }
        // in the wall beside the doorway; through it into the other room
        assert!(at(5.86, 4.6, "room").expect_err("in the wall").contains("'sill'"));
        assert!(at(6.2, 4.0, "room").expect_err("in the hall").contains("'sill'"));
        p.levels[0].doors[0].from = "other".into();
        let e = { let mut q = p.clone(); q.placements[0].at = [5.86, 4.0, 0.0]; q.check() };
        assert!(e.expect_err("another room's doorway").contains("'unit'"));
    }

    /// `all` leaves a plan out that fails its check, and says so only in the log.
    #[test]
    fn every_shipped_plan_passes_its_check() {
        let read = |path| serde_json::from_slice::<Vec<HousePlan>>(&std::fs::read(path).expect("file")).expect("parse");
        let shipped: Vec<HousePlan> = files().into_iter().flat_map(read).collect();
        assert!(!shipped.is_empty());
        for p in &shipped {
            p.check().expect("a shipped plan");
        }
        assert_eq!(all().len(), shipped.len());
    }

    #[test]
    fn a_placement_may_stand_in_an_outdoor_area() {
        let mut p = extended();
        p.areas = vec![serde_json::from_str(r#"{"id":"yard","from":"back","rect":[0,0,6,8]}"#).expect("area")];
        let item = r#"{"id":"can","asset":"items/can","at":[5,12,0],"room":"yard"}"#;
        p.placements.push(serde_json::from_str(item).expect("item"));
        p.check().expect("3 m behind a 9 m plan");
        let bad = |change: fn(&mut HousePlan), id: &str| {
            let mut q = p.clone();
            change(&mut q);
            let e = q.check().expect_err(id);
            assert!(e.contains(&format!("'{id}'")), "{e}");
        };
        bad(|q| q.placements[1].at[1] = 8.0, "can");
        bad(|q| q.areas[0].from = Face::Front, "can");
        bad(|q| q.fixed = false, "yard");
        bad(|q| q.areas[0].id = "room".into(), "room");
        bad(|q| q.areas[0].rect[1] = -1.0, "yard");
        bad(|q| q.lamps[0].belongs_to = "can".into(), "can");
    }

    /// The walk-in home's yard: fenced on its three open edges with no gap, no fence over
    /// the no-permit height the data was written to, and what leans reaches a fence.
    #[test]
    fn the_walk_in_yard_is_fenced_on_its_edges_and_leaning_items_touch() {
        let plan = all().iter().find(|p| p.id == "walk-in-stucco-home").expect("plan");
        let area = plan.areas.iter().find(|a| a.id == "yard").expect("yard");
        let r = area.rect;
        let (near, far) = (plan.depth_m + r[1], plan.depth_m + r[3]);
        let edge = |p: [f64; 2]| {
            [(p[0] - r[0]).abs(), (p[0] - r[2]).abs(), (p[1] - far).abs()].into_iter().fold(f64::MAX, f64::min)
        };
        for f in &area.fences {
            let mid = [(f.a[0] + f.b[0]) / 2.0, (f.a[1] + f.b[1]) / 2.0];
            assert!([f.a, mid, f.b].into_iter().all(|p| edge(p) <= AREA_REACH_M), "{}", f.id);
            assert!(f.height_m <= 1.83, "{}", f.id);
        }
        // the spans join into one run from the house down one side, across and back
        let ends: Vec<[f64; 2]> = area.fences.iter().flat_map(|f| [f.a, f.b]).collect();
        let lone: Vec<[f64; 2]> = ends.iter().copied().filter(|p| ends.iter().filter(|q| *q == p).count() == 1).collect();
        assert_eq!(lone.len(), 2, "{lone:?}");
        assert!(lone.iter().all(|p| (p[1] - near).abs() < 1e-6), "{lone:?}");
        // the folded ladder's top and the broom's side stand at a fence's boards
        let line = |x: f64| {
            area.fences.iter().filter(|f| f.a[0] == f.b[0]).map(|f| f.a[0]).min_by(|a, b| (a - x).abs().total_cmp(&(b - x).abs())).expect("sides")
        };
        for (id, own) in [("yard_ladder", [0.0, 0.423, 1.72]), ("yard_broom", [0.0, 0.283, 0.6])] {
            let p = plan.placements.iter().find(|p| p.id == id).expect(id);
            let q = p.frame().apply(own);
            let gap = (q[0] - line(q[0])).abs();
            assert!(gap < 0.1, "{id}: {gap:.2} m from the fence line");
        }
    }
}
