//! (`--house-plans`) The items a walk-in house's plan places (`placements`), from the shared item
//! library `public/assets/items/<asset>/`: each house's items are one more streamed model, posed
//! on a worker thread into a fixed slot of the model arenas, for at most `HOUSES` houses at once.
//! The stream plans the houses round the eye itself, so a still capture shows them as play does.
//! With no plan in play that places items, nothing here is read or reserved.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use eo_data::external::HOUSEHOLD_ITEMS;
use eo_kit::fittings::Table;
use eo_kit::house_plans::{Face, GroundKind, HousePlan, Moved, PlanLamp, Placement};
use eo_player::solids::SolidBox;
use eo_sim::interaction::{CounterGeometry, SeatSupport};
use eo_sim::venues::{SmartSlotKind, VenueLayout};
use eo_props::ground_plants::{self, areas::Planting};
use eo_props::model_lods::Levels;
use eo_props::yards::{PlanMap, PlanShape};
use eo_render::Renderer;
use eo_render::authored::{ArenaBase, AuthoredSet, F_ALPHA_MASK, MaterialTable, Uv0HeroLibrary, Uv0HeroStats};
use eo_render::enterable::{KitEntry, PlanPose};
use eo_render::kit::KitRuntime;
use eo_render::model_lods::{self, Ranges};
use eo_render::rt_scene::{RtGeom, RtKey, model_geoms};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use eo_render::shop_lights::{GpuShopLight, INTERIOR_TUBE_Y_KIND, in_true_lux, interior_practical};
use eo_render::upload::{Data, Job, Target, UploadQueue, Write};
use eo_render::wgpu;
use glam::{DQuat, DVec3, Mat3, Vec3};

use crate::cc0_runtime::{GlbUv4kSpec, PackUv4kSpec, Uv4kSpec};
use crate::house_furnishings::DynamicVertSpan;
use crate::house_interact::HouseInteraction;
use crate::house_settings;
use crate::yards::PlanLine;
use crate::kit_doors::{door_distance, inside};
use crate::lamp_faces::LampFaces;

const ITEMS_DIR: &str = "public/assets/items";
/// Houses whose items are drawn at once.
pub const HOUSES: usize = 2;
/// A house's items load this close to it, and go once it is farther than `DROP_M`
/// (under `kit_doors`' look distance, so the house is still planned).
const LOAD_M: f64 = 16.0;
const DROP_M: f64 = 22.0;
/// A house already held counts as this much nearer, so two at a like distance do not swap.
const KEEP_M: f64 = 4.0;
/// A new house the eye faces counts as this much nearer (less than `KEEP_M`: turning the head
/// swaps nothing).
const FACED_M: f64 = 3.0;
/// No new house is started moving faster than this other than on foot (a brisk run).
const START_MPS: f64 = 6.0;
/// Houses are planned within this of the eye, a little past where their windows turn clear (56 m,
/// so each such window has its room's light), and this far above or below.
const PLAN_M: f64 = 60.0;
const PLAN_RISE_M: f64 = 20.0;
/// Upload tag, with the slot's number (no other stream uses bit 55).
const TAG_ITEMS: u64 = 1 << 55;
/// Seconds for a house's panes to turn from the painted room to the real one, and back.
const REVEAL_S: f32 = 0.5;
/// How far a moving part's room is widened for culling.
const PART_REACH_M: f32 = 0.6;
/// A lamp's reach: the plan gives none.
const LAMP_REACH_M: f32 = 6.0;
/// Items whose files are read at once at start-up.
const READ_AT_ONCE: usize = 4;
/// Neighbours with a corner this near the front door are kept off by a yard's items.
const YARD_M: f64 = 60.0;
/// No box for an item flatter than this, nor for one under `LOW_M` that stands on something.
const FLAT_M: f64 = 0.05;
const LOW_M: f64 = 0.25;
/// A placement's `state` while its item is not made yet.
const WAITING: &str = "waiting";

/// A collision box in the GLB's frame; `z_up` boxes are the model's (x, back, up).
fn glb_box(lo: [f64; 3], hi: [f64; 3], z_up: bool) -> [[f64; 3]; 2] {
    if z_up { [[lo[0], lo[2], -hi[1]], [hi[0], hi[2], -lo[1]]] } else { [lo, hi] }
}

/// The lasting name of one item, lamp or part of one house: `<building record id>/<plan id>`.
pub fn thing_name(building_id: &str, id: &str) -> String {
    format!("{building_id}/{id}")
}

/// The final pose and state of one named thing: `at` and the angles as a `Placement` has them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    pub at: [f64; 3],
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
    pub open: bool,
    pub visible: bool,
    pub on: bool,
    pub candela: f64,
    pub color: [f64; 3],
}

impl State {
    /// `of`'s own frame to plan (x, y, up), standing as this state has it.
    pub fn frame(&self, of: &Placement) -> Moved {
        let State { at, yaw_deg, pitch_deg, roll_deg, .. } = *self;
        Placement { at, yaw_deg, pitch_deg, roll_deg, ..of.clone() }.frame()
    }
}

/// What the plan says of a thing; a lamp with whether it is on as worked in the house, and the
/// item it comes out of.
pub enum Thing<'a> {
    Item(&'a Placement),
    Lamp(&'a PlanLamp, bool, Option<&'a Placement>),
    Part,
}

/// The one place a thing's pose and state are decided, and everything reads them here: the plan's
/// own values, with the live settings over them (`house_settings`). `name` is `thing_name`'s.
pub fn resolve(name: &str, thing: Thing) -> State {
    let base = State { visible: true, ..State::default() };
    let (building, id) = name.rsplit_once('/').unwrap_or(("", name));
    match thing {
        Thing::Item(p) => {
            let e = house_settings::item(building, &[id], Some(&p.asset));
            let mut s = State {
                at: p.at,
                yaw_deg: e.turn.unwrap_or(p.yaw_deg),
                pitch_deg: e.pitch.unwrap_or(p.pitch_deg),
                roll_deg: e.roll.unwrap_or(p.roll_deg),
                visible: e.visible.unwrap_or(true),
                ..base
            };
            e.place(&mut s.at);
            s
        }
        Thing::Lamp(l, on, host) => {
            let mut ids = vec![id, l.belongs_to.as_str()];
            ids.extend(host.map(|p| p.id.as_str()));
            ids.retain(|i| !i.is_empty());
            ids.dedup();
            let e = house_settings::item(building, &ids, host.map(|p| p.asset.as_str()));
            State {
                at: l.at,
                on: e.lamp_on.unwrap_or(on),
                candela: e.lamp_intensity.unwrap_or(l.candela),
                color: e.lamp_kelvin.map_or(l.color, eo_render::rooms::kelvin_to_linear),
                visible: e.visible.unwrap_or(true),
                ..base
            }
        }
        Thing::Part => base,
    }
}

/// Every placement's state in one building, to see whether an edit changed any.
fn states(plan: &HousePlan, building_id: &str) -> Vec<State> {
    plan.placements.iter().map(|p| resolve(&thing_name(building_id, &p.id), Thing::Item(p))).collect()
}

/// The placement a lamp comes out of, itself or by one of its parts.
fn lamp_item<'a>(plan: &'a HousePlan, l: &'a PlanLamp) -> &'a str {
    plan.parts.iter().find(|p| p.id == l.belongs_to).and_then(|p| p.placement.as_deref()).unwrap_or(&l.belongs_to)
}

/// What one house's slot holds, at most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    pub vertices: u32,
    pub indices: u32,
    pub objects: u32,
}

/// A moving part's node: its vertices within the house's.
#[derive(Clone, Debug)]
pub struct PartMesh {
    pub part: String,
    pub node: usize,
    pub span: DynamicVertSpan,
}

/// One house's items: vertices in the world, indices and objects counted from its first.
pub struct HouseMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
    /// Per object: a moving part's vertices are among its own.
    pub movable: Vec<bool>,
    /// Per object: the placement whose lamps light it, for a lamp's face.
    pub face_of: Vec<Option<String>>,
    /// Per object (`--model-lods`): its coarser ranges, counted as its own is.
    pub levels: Vec<Ranges>,
    /// (part id, node, first vertex, vertices)
    pub parts: Vec<(String, usize, u32, u32)>,
}

pub struct HouseItems {
    pub lib: Uv0HeroLibrary,
    /// Each split asset's node names (`<asset>__<node>`, `body` apart).
    nodes: BTreeMap<String, Vec<String>>,
    /// Each asset's solid boxes, in its GLB's frame: [min, max].
    boxes: BTreeMap<String, Vec<[[f64; 3]; 2]>>,
    /// The plans in play.
    plans: BTreeSet<String>,
    pub capacity: Capacity,
    pub uv4k_specs: Vec<Uv4kSpec>,
    /// The kit houses planned so far, near ones of any kind (None: no walk-in entry); `kit_doors`
    /// takes them from here.
    entries: Mutex<HashMap<u32, Option<Arc<KitEntry>>>>,
    /// Per building, where its outdoor items stand (plan `at` on the real ground); an item
    /// without one there is left out.
    yards: Mutex<BTreeMap<String, Yard>>,
    unlit: crate::lamp_faces::Unlit,
    /// (`--model-lods`) Per library key, the coarser index lists of each object it is drawn as;
    /// empty without the switch.
    levels: BTreeMap<String, Vec<Option<Levels>>>,
}

/// One item's part of a group's indices: where they are among them, what was added to the
/// item's own, and its coarser lists.
struct Member<'a> {
    full: std::ops::Range<usize>,
    base: u32,
    levels: Option<&'a Levels>,
}

/// A group's coarser ranges, put behind `indices`, where its own already is: in each, every member at its
/// coarsest list up to that level, with the largest of their errors. A level that saves less
/// than three tenths of the one before is left out.
fn group_levels<'a>(members: &[Member<'a>], indices: &mut Vec<u32>) -> Ranges {
    let mut ranges = Ranges::default();
    let mut kept: usize = members.iter().map(|m| m.full.len()).sum();
    for (k, range) in ranges.iter_mut().enumerate() {
        let pick = |m: &Member<'a>| -> Option<&'a eo_props::model_lods::Level> {
            m.levels.and_then(|l| l[..=k].iter().rev().find(|l| !l.indices.is_empty()))
        };
        let count: usize = members.iter().map(|m| pick(m).map_or(m.full.len(), |l| l.indices.len())).sum();
        if count * 10 > kept * 7 {
            continue;
        }
        let (first, mut error) = (indices.len() as u32, 0.0f32);
        for m in members {
            match pick(m) {
                Some(l) => {
                    error = error.max(l.error_m);
                    indices.extend(l.indices.iter().map(|i| i + m.base));
                }
                None => indices.extend_from_within(m.full.clone()),
            }
        }
        *range = (first, count as u32, error);
        kept = count;
    }
    ranges
}

/// The ranges after their indices moved by `by`; a level left out stays all zero.
fn move_levels(levels: &mut [Ranges], by: u32) {
    for (first, count, _) in levels.iter_mut().flatten() {
        if *count > 0 {
            *first += by;
        }
    }
}

type Yard = BTreeMap<String, [f64; 3]>;

/// How far this house's outline reaches back from its front face.
fn house_depth(pose: &PlanPose, ring: &[[f64; 2]]) -> f64 {
    let b = pose.basis;
    ring.iter().map(|p| -((p[0] - b.origin[0]) * b.n[0] + (p[1] - b.origin[1]) * b.n[1])).fold(0.0, f64::max)
}

/// The plan's fences, plantings and kinds of ground round this house, in world (x, z): as for
/// an item, a point behind is measured from the house's own back wall. A planting's id takes
/// the building's, so no two houses' are alike.
fn yard_ground(plan: &HousePlan, building_id: &str, pose: &PlanPose, ring: &[[f64; 2]]) -> (Vec<PlanLine>, Vec<Planting>, Vec<PlanShape>) {
    let depth = house_depth(pose, ring);
    let (mut fences, mut planted, mut shapes) = (vec![], vec![], vec![]);
    for area in &plan.areas {
        let world = |[x, y]: [f64; 2]| {
            let y = match area.from {
                Face::Back => depth + (y - plan.depth_m),
                Face::Front => y,
            };
            let q = pose.to_world(0, [x, y, 0.0]);
            [q[0], q[2]]
        };
        let r = area.rect;
        let out = 0.5 * (r[1] + r[3]);
        let middle = match area.from {
            Face::Back => plan.depth_m + out,
            Face::Front => -out,
        };
        let inside = world([0.5 * (r[0] + r[2]), middle]);
        fences.extend(area.fences.iter().map(|f| PlanLine {
            fence: eo_props::yards::Fence { a: world(f.a), b: world(f.b), height_m: f.height_m },
            rails_in: f.rails_in,
            age: f.age,
            inside,
        }));
        for data in &area.plantings {
            match serde_json::from_value::<Planting>(data.clone()) {
                Ok(mut p) => {
                    p.id = format!("{building_id}/{}", p.id);
                    p.outline = p.outline.into_iter().map(world).collect();
                    p.line = p.line.into_iter().map(world).collect();
                    planted.push(p);
                }
                Err(e) => eprintln!("house items: plan {}: a planting is not read ({e})", plan.id),
            }
        }
        shapes.extend(area.ground.iter().map(|g| PlanShape {
            class: match g.kind {
                GroundKind::Lawn => eo_props::yards::LAWN,
                GroundKind::Soil => eo_props::yards::PLANTING,
                GroundKind::Paving => eo_props::yards::PAVING,
                GroundKind::Deck => eo_props::yards::DECK,
            },
            outline: g.outline.iter().map(|&p| world(p)).collect(),
            tone: g.tone,
            bare: g.kind == GroundKind::Soil,
        }));
    }
    (fences, planted, shapes)
}

/// Where each outdoor item stands behind or before this house. `ring` is the house's outline;
/// `open(x, z)` says the ground there is free to walk out over (no other building, no street),
/// `clear(x, z)` that an item may stand there; `ground(x, z)` is the terrain; `reach` an item's
/// half width. Areas behind are measured from the house's own back wall.
fn yard_places(
    plan: &HousePlan,
    pose: &PlanPose,
    ring: &[[f64; 2]],
    open: &dyn Fn(f64, f64) -> bool,
    clear: &dyn Fn(f64, f64) -> bool,
    ground: &dyn Fn(f64, f64) -> f64,
    reach: &dyn Fn(&Placement) -> f64,
) -> Yard {
    let depth = house_depth(pose, ring);
    let mut out = Yard::new();
    for p in &plan.placements {
        let Some(area) = plan.areas.iter().find(|a| a.id == p.room) else { continue };
        let metres = area.out(plan.depth_m, p.at[1]);
        let (face, sign) = match area.from {
            Face::Back => (depth, 1.0),
            Face::Front => (0.0, -1.0),
        };
        let world = |x: f64, y: f64| {
            let q = pose.to_world(0, [x, y, 0.0]);
            (q[0], q[2])
        };
        let y = face + sign * metres;
        let steps = (metres / 0.2).ceil().max(1.0) as usize;
        let way = (0..=steps).all(|i| {
            let t = 0.05 + (metres - 0.05).max(0.0) * i as f64 / steps as f64;
            let (x, z) = world(p.at[0], face + sign * t);
            open(x, z)
        });
        let r = reach(p);
        let (x, z) = world(p.at[0], y);
        let spot = (0..8).all(|k| {
            let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
            clear(x + r * a.cos(), z + r * a.sin())
        });
        if way && spot && clear(x, z) {
            out.insert(p.id.clone(), [p.at[0], y, ground(x, z) - pose.floors.first().copied().unwrap_or(0.0) + p.at[2]]);
        }
    }
    out
}

fn asset_id(asset: &str) -> Option<&str> {
    let id = asset.strip_prefix("items/").unwrap_or(asset);
    (!id.is_empty() && !id.contains(['/', '\\', '.'])).then_some(id)
}

pub(crate) fn seat_ordinal(placement: &Placement) -> Option<usize> {
    placement.id.strip_prefix("seat-")?.parse().ok()
}

pub(crate) fn chair_key(building: &str, ordinal: usize) -> u64 {
    (u64::from(eo_kit::rng::hash_seed(building)) << 32) | ordinal as u64
}

/// An empty object of a slot.
pub fn placeholder() -> GpuObject {
    GpuObject::new(ObjectKind::Model, [0.0; 3], [0.0; 3], 0, 0, 0)
}

/// An item's GLB frame (x, up, front) to the world. Its own plan frame is (x, -front, up).
/// Under a mirrored house its place mirrors and its turn reverses; the mesh never does.
pub fn item_transform(state: &State, of: &Placement, pose: &PlanPose) -> (Mat3, Vec3) {
    let turn = Moved { shift: [0.0; 3], ..state.frame(of) };
    let column = |axis: [f64; 3]| {
        let x = if pose.mirror { -axis[0] } else { axis[0] };
        DVec3::from_array(pose.world_dir(turn.apply([x, -axis[2], axis[1]]))).as_vec3()
    };
    let linear = Mat3::from_cols(column([1.0, 0.0, 0.0]), column([0.0, 1.0, 0.0]), column([0.0, 0.0, 1.0]));
    (linear, DVec3::from_array(pose.to_world(of.level, state.at)).as_vec3())
}

/// A house near the eye: its distance, and whether the eye faces its door.
#[derive(Clone, Copy)]
struct Candidate {
    building: u32,
    metres: f64,
    faced: bool,
}

/// The houses to hold, the best first. Without `may_start` only held ones stay. A house stood
/// in (at 0 m) comes before all.
fn choose(held: &[u32], near: &[Candidate], may_start: bool) -> Vec<u32> {
    let mut ranked: Vec<(f64, u32)> = near
        .iter()
        .filter_map(|c| {
            let kept = held.contains(&c.building);
            if c.metres > if kept { DROP_M } else { LOAD_M } || !(kept || may_start) {
                return None;
            }
            let bonus = if kept { KEEP_M } else if c.faced { FACED_M } else { 0.0 };
            Some((if c.metres <= 0.0 { f64::MIN } else { c.metres - bonus }, c.building))
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked.into_iter().take(HOUSES).map(|r| r.1).collect()
}

struct Draw<'a> {
    placement: &'a Placement,
    key: String,
    part: Option<(&'a str, usize)>,
    /// Some part moves this placement.
    moving: bool,
}

/// One file of an item, as its provenance lists it.
struct ItemFile {
    key: String,
    path: std::path::PathBuf,
    sha256: String,
    bytes: u64,
    thin: bool,
}

/// What an item's provenance and the plans say of it: the part nodes with a file of their own,
/// and the files to load, the one the others share materials with first.
struct ItemFiles {
    asset: String,
    /// The provenance file, under the repository's root.
    rel: String,
    nodes: Vec<String>,
    files: Vec<ItemFile>,
}

/// The files of `asset` the plans in play draw: the whole model where no part moves it, the split
/// ones where one does.
fn item_files(repo_root: &Path, asset: &str, plans: &[&HousePlan]) -> Option<ItemFiles> {
    let rel = format!("{ITEMS_DIR}/{asset}/{asset}.provenance.json");
    let json = |path: &str| std::fs::read(repo_root.join(path)).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let Some(prov) = json(&rel) else {
        eprintln!("house items: {rel} unreadable; '{asset}' is left out");
        return None;
    };
    let entries = prov.get("assets").and_then(|v| v.as_object())?;
    let prefix = format!("{asset}__");
    let nodes: Vec<String> = entries.keys().filter_map(|k| k.strip_prefix(&prefix)).filter(|n| *n != "body").map(String::from).collect();
    // a part node with no file of its own stays in the whole model, which then does not move there
    let unsplit: BTreeSet<&str> = plans
        .iter()
        .flat_map(|plan| {
            plan.parts.iter().filter(move |s| plan.placements.iter().any(|p| Some(&p.id) == s.placement.as_ref() && asset_id(&p.asset) == Some(asset)))
        })
        .flat_map(|s| &s.nodes)
        .filter(|n| !nodes.contains(n))
        .map(String::as_str)
        .collect();
    if !unsplit.is_empty() {
        eprintln!("house items: '{asset}' has no file for {unsplit:?}; drawn whole there, not moving");
    }
    let mut keys = BTreeSet::new();
    for plan in plans {
        for p in plan.placements.iter().filter(|p| p.state != WAITING && asset_id(&p.asset) == Some(asset)) {
            let moving = plan.parts.iter().any(|s| s.placement.as_deref() == Some(&p.id) && s.nodes.iter().any(|n| nodes.contains(n)));
            if moving {
                keys.insert(format!("{prefix}body"));
                keys.extend(nodes.iter().map(|n| format!("{prefix}{n}")));
            } else {
                keys.insert(asset.to_string());
            }
        }
    }
    let first = |k: &String| (*k != asset, *k != format!("{prefix}body"), k.clone());
    let mut keys: Vec<String> = keys.into_iter().collect();
    keys.sort_by_key(first);
    let files = keys
        .into_iter()
        .filter_map(|key| {
            let entry = entries.get(&key)?;
            let text = |k: &str| entry.get(k).and_then(|v| v.as_str());
            Some(ItemFile {
                path: HOUSEHOLD_ITEMS.file(repo_root, text("path")?)?,
                sha256: text("sha256")?.to_string(),
                bytes: entry.get("bytes")?.as_u64()?,
                thin: entry.get("thinSheet").and_then(|v| v.as_bool()).unwrap_or(false),
                key,
            })
        })
        .collect();
    Some(ItemFiles { asset: asset.to_string(), rel, nodes, files })
}

/// Packs the library's textures four to a layer and returns what to cook: one spec a packed
/// layer, and one for every other texture set. Materials that draw one set share its layer.
fn pack_specs(lib: &mut Uv0HeroLibrary, materials: &mut MaterialTable, mut specs: Vec<GlbUv4kSpec>) -> Vec<Uv4kSpec> {
    specs.sort_by(|a, b| a.material_key.cmp(&b.material_key));
    specs.dedup_by(|a, b| a.material_key == b.material_key);
    let mut out = vec![];
    for pack in lib.pack_quarters(materials) {
        let quarters = std::array::from_fn(|q| {
            pack.rows.iter().filter(|r| r.0 == q).find_map(|r| specs.iter().find(|s| s.material_key == r.1).cloned())
        });
        specs.retain(|s| !pack.rows.iter().any(|r| r.1 == s.material_key));
        out.push(Uv4kSpec::Pack(PackUv4kSpec { material_key: pack.name, quarters }));
    }
    let mut first: BTreeMap<(usize, bool), String> = BTreeMap::new();
    for (layer, id) in lib.layers() {
        let name = materials.names[id as usize].clone();
        let Some(at) = specs.iter().position(|s| s.material_key == name) else { continue };
        if eo_assets::material_tags::height_depth_m(&name) > 0.0 {
            continue; // cooked with its height
        }
        match first.entry((layer, specs[at].has_alpha)) {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(name);
            }
            std::collections::btree_map::Entry::Occupied(e) => {
                materials.names[id as usize] = format!("{}|pack|{name}", e.get());
                specs.remove(at);
            }
        }
    }
    out.extend(specs.into_iter().map(Uv4kSpec::Glb));
    out
}

/// (`--front-fittings`) The fitting table's items, loaded and packed like the house items.
pub struct FrontFittings {
    pub table: Table,
    pub lib: Uv0HeroLibrary,
    pub specs: Vec<Uv4kSpec>,
    pub cache_tag: String,
}

pub fn load_fittings(repo_root: &Path, materials: &mut MaterialTable) -> Option<FrontFittings> {
    let bytes = eo_kit::fittings::table_bytes()?;
    let table: Table = serde_json::from_slice(&bytes).map_err(|e| eprintln!("front fittings: the table is unreadable ({e})")).ok()?;
    let mut lib = Uv0HeroLibrary::new("fittings/");
    let mut specs = vec![];
    let mut digest = bytes;
    let wanted: BTreeSet<(&str, u32)> = table.rules.iter().flat_map(|r| r.variants.iter().map(move |v| (v.as_str(), r.lod))).collect();
    for (asset, lod) in wanted {
        let Some(asset) = asset_id(asset) else { continue };
        let rel = format!("{ITEMS_DIR}/{asset}/{asset}.provenance.json");
        let prov = std::fs::read(repo_root.join(&rel)).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let key = eo_kit::fittings::library_key(asset, lod);
        let Some(entry) = prov.as_ref().and_then(|p| p.get("assets")?.get(&key)) else {
            eprintln!("front fittings: '{key}' is not in the library; its boxes stay");
            continue;
        };
        let text = |k: &str| entry.get(k).and_then(|v| v.as_str());
        let (Some(path), Some(sha), Some(len)) = (text("path"), text("sha256"), entry.get("bytes").and_then(|v| v.as_u64())) else { continue };
        match eo_assets::park_models::load_glb_verified(&HOUSEHOLD_ITEMS.file(repo_root, path)?, len, sha) {
            Ok(mesh) if !mesh.positions.is_empty() => {
                digest.extend_from_slice(sha.as_bytes());
                lib.insert_mesh(key, mesh, false, materials);
                specs.extend(crate::house_furnishings::hero_uv4k_specs(repo_root, &rel, "fitting", &lib, materials));
            }
            Ok(_) => eprintln!("front fittings: '{key}' is empty"),
            Err(e) => eprintln!("front fittings: '{key}' left out ({e:#})"),
        }
    }
    if lib.is_empty() {
        return None;
    }
    let specs = pack_specs(&mut lib, materials, specs);
    lib.drop_images();
    let cache_tag = format!(":fittings-{}", eo_assets::glb::sha256_hex(&digest));
    Some(FrontFittings { table, lib, specs, cache_tag })
}

/// Find a horizontal ring in the lower part of an upright seat. A pair
/// of legs or the seat's bounding box is not evidence of a foot support.
/// Look for a top edge spanning all around the centre in 5 mm bands.
fn ring_support(vertices: &[[f32;3]], height: f32) -> Option<(f32,f32)> {
    let mut bands=BTreeMap::<(i32,i32),(u32,f32,f32,u32)>::new();
    for &[x,y,z] in vertices {
        if !(0.10*height..0.60*height).contains(&y) { continue; }
        let r=x.hypot(z);
        if !r.is_finite() || r <= 0.10*height { continue; }
        let sector=(x.atan2(z).rem_euclid(std::f32::consts::TAU)
            * (24. / std::f32::consts::TAU)) as u32 % 24;
        let key=((y*200.).round() as i32,(r*200.).round() as i32);
        let b=bands.entry(key).or_default();
        b.0 |= 1 << sector;
        b.1 += y;
        b.2 += r;
        b.3 += 1;
    }
    bands.into_iter().rev().find_map(|(_, (sectors, y, r, n))| {
        (sectors.count_ones()>=21).then(|| (y/n as f32, r/n as f32))
    })
}

impl HouseItems {
    /// Building `b`'s entry, once planned.
    pub fn entry(&self, b: u32) -> Option<Option<Arc<KitEntry>>> {
        self.entries.lock().ok()?.get(&b).cloned()
    }

    fn learn(&self, b: u32, e: Option<Arc<KitEntry>>) {
        if let Ok(mut all) = self.entries.lock() {
            all.insert(b, e);
        }
    }

    /// Reads the assets the `fixed` plans in play place, and only those; None (and nothing read
    /// or registered) without such a plan.
    pub fn load(repo_root: &Path, plans: &[HousePlan], asked: Option<&str>, materials: &mut MaterialTable) -> Option<Self> {
        let plans = eo_kit::house_plans::fixed_in_play(plans, asked);
        if plans.is_empty() {
            return None;
        }
        house_settings::drawn(house_settings::ITEM);
        let mut items = Self {
            lib: Uv0HeroLibrary::new("items/"),
            nodes: BTreeMap::new(),
            boxes: BTreeMap::new(),
            plans: plans.iter().map(|p| p.id.clone()).collect(),
            capacity: Capacity::default(),
            uv4k_specs: vec![],
            entries: Mutex::default(),
            yards: Mutex::default(),
            unlit: Default::default(),
            levels: BTreeMap::new(),
        };
        let placed = || plans.iter().flat_map(|p| &p.placements);
        let assets: BTreeSet<&str> = placed().filter(|p| p.state != WAITING).filter_map(|p| asset_id(&p.asset)).collect();
        let waiting: BTreeSet<&str> = placed().filter(|p| p.state == WAITING).map(|p| p.asset.as_str()).collect();
        for asset in waiting {
            eprintln!("house items: '{asset}' is waiting; left out");
        }
        let mut specs = vec![];
        let (mut at, mut read_s, mut add_s) = (std::time::Instant::now(), 0.0, 0.0);
        let assets: Vec<ItemFiles> = assets.into_iter().filter_map(|a| item_files(repo_root, a, &plans)).collect();
        let missing = assets.iter().flat_map(|a| &a.files).filter(|f| !f.path.is_file()).count();
        if missing > 0 {
            eprintln!(
                "house items: {missing} of {} model files are not here; those items are left out (looked in {}; `python3 scripts/assets/household-items/items/src-scripts/install.py --fetch` fills it)",
                assets.iter().map(|a| a.files.len()).sum::<usize>(),
                HOUSEHOLD_ITEMS.root().map_or_else(|| "no folder".into(), |p| p.display().to_string()),
            );
        }
        // the files are read and decoded on threads, a few items at a time: a decoded 4096 set
        // is 200 MB, so an item's pixels go before the next few are read
        for some in assets.chunks(READ_AT_ONCE) {
            let read: Vec<Vec<_>> = std::thread::scope(|s| {
                let threads: Vec<Vec<_>> = some
                    .iter()
                    .map(|a| a.files.iter().map(|f| s.spawn(|| eo_assets::park_models::load_glb_verified(&f.path, f.bytes, &f.sha256))).collect())
                    .collect();
                let done = |t: std::thread::ScopedJoinHandle<'_, _>| t.join().unwrap_or_else(|_| Err(anyhow::anyhow!("the reader stopped")));
                threads.into_iter().map(|t| t.into_iter().map(done).collect()).collect()
            });
            read_s += at.elapsed().as_secs_f64();
            at = std::time::Instant::now();
            for (asset, meshes) in some.iter().zip(read) {
                items.add_asset(repo_root, asset, meshes, materials, &mut specs);
            }
            add_s += at.elapsed().as_secs_f64();
            at = std::time::Instant::now();
        }
        items.uv4k_specs = pack_specs(&mut items.lib, materials, specs);
        eprintln!("startup: house items: files read {read_s:.1} s, taken in {add_s:.1} s, sets packed {:.1} s", at.elapsed().as_secs_f64());
        items.lib.drop_images();
        items.unlit = crate::lamp_faces::Unlit::of(materials);
        if model_lods::on() {
            items.make_levels(materials);
        }
        // the slot's size: the largest plan in play, as built
        for plan in &plans {
            let basis = eo_kit::frame::Basis { origin: [0.0; 2], u: [1.0, 0.0], n: [0.0, 1.0] };
            let pose = PlanPose { basis, shift: 0.0, mirror: false, width: plan.front_width_m, floors: vec![0.0] };
            let mesh = items.build(plan, "", &pose, materials);
            let c = &mut items.capacity;
            c.vertices = c.vertices.max(mesh.vertices.len() as u32);
            c.indices = c.indices.max(mesh.indices.len() as u32);
            c.objects = c.objects.max(mesh.objects.len() as u32);
        }
        eprintln!("house items: {} assets, per house {:?}, {} full-size texture sets", items.lib.len(), items.capacity, items.uv4k_specs.len());
        Some(items)
    }

    /// (`--model-lods`) Makes, or reads from the cache, the coarser lists of every item in its
    /// own frame, so a house's build only copies them. An item is only turned and moved, so
    /// their errors hold wherever it stands.
    fn make_levels(&mut self, materials: &MaterialTable) {
        let at = Instant::now();
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut spans = vec![];
        for key in self.boxes.keys().flat_map(|a| {
            let nodes = self.nodes.get(a).into_iter().flatten().map(move |n| format!("{a}__{n}"));
            [a.clone(), format!("{a}__body")].into_iter().chain(nodes)
        }) {
            let first = scene.objects.len();
            if self.lib.append_instance_transform(&mut scene, materials, &key, Mat3::IDENTITY, Vec3::ZERO, ObjectKind::Model, &mut Uv0HeroStats::default()) {
                spans.push((key, first..scene.objects.len()));
            }
        }
        let made = model_lods::levels(&scene.objects, &scene.vertices, &scene.indices, &materials.gpu);
        let with = made.iter().flatten().count();
        self.levels = spans.into_iter().map(|(key, span)| (key, made[span].to_vec())).collect();
        eprintln!("house items: coarser levels for {with} of {} meshes in {:.2} s", scene.objects.len(), at.elapsed().as_secs_f64());
    }

    /// Takes in an item's decoded files: its materials and texture specs, its parts and boxes.
    fn add_asset(&mut self, repo_root: &Path, item: &ItemFiles, meshes: Vec<anyhow::Result<eo_assets::park_models::ParkAssetMesh>>, materials: &mut MaterialTable, specs: &mut Vec<GlbUv4kSpec>) {
        let ItemFiles { asset, rel, nodes, files } = item;
        for (file, mesh) in files.iter().zip(meshes) {
            let key = &file.key;
            match mesh {
                Ok(mesh) if !mesh.positions.is_empty() => {
                    self.lib.insert_mesh(key.clone(), mesh, file.thin, materials);
                }
                Ok(_) => eprintln!("house items: '{key}' is empty; left out"),
                Err(e) => eprintln!("house items: '{key}' left out ({e:#})"),
            }
        }
        let loaded: Vec<&String> = files.iter().map(|f| &f.key).filter(|k| self.lib.get(k).is_some()).collect();
        if loaded.is_empty() {
            return;
        }
        for (n, key) in loaded.iter().enumerate() {
            // the first file with a material of that name gives it
            for from in loaded[..n].iter().rev() {
                self.lib.share_materials(from, key);
            }
        }
        // specs compare the source images: before their pixels go
        specs.extend(crate::house_furnishings::hero_uv4k_specs(repo_root, rel, "item", &self.lib, materials));
        for key in &loaded {
            self.lib.drop_pixels(key);
        }
        let json = |path: &str| std::fs::read(repo_root.join(path)).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let point = |v: &serde_json::Value| serde_json::from_value::<[f64; 3]>(v.clone()).ok();
        let collision = json(&format!("{ITEMS_DIR}/{asset}/collision.json")).unwrap_or_default();
        // some makers write boxes in the model's own frame (z up, front -y), not the GLB's
        let z_up = collision.get("frame").and_then(|f| f.as_str()).is_some_and(|f| f.starts_with("model"));
        let mut boxes: Vec<[[f64; 3]; 2]> = collision
            .get("boxes")
            .and_then(|b| b.as_array())
            .into_iter()
            .flatten()
            .filter_map(|b| Some(glb_box(point(b.get("min")?)?, point(b.get("max")?)?, z_up)))
            .collect();
        // (an item that lists none is walked through)
        if boxes.is_empty() && collision.get("boxes").is_none() {
            let meshes = loaded.iter().filter_map(|k| self.lib.get(k)).map(|a| (a.mesh.min, a.mesh.max));
            let all = meshes.reduce(|a, b| (std::array::from_fn(|i| a.0[i].min(b.0[i])), std::array::from_fn(|i| a.1[i].max(b.1[i]))));
            boxes.extend(all.map(|(lo, hi)| [lo.map(f64::from), hi.map(f64::from)]));
        }
        self.boxes.insert(asset.to_string(), boxes);
        self.nodes.insert(asset.to_string(), nodes.clone());
    }

    /// Whether this placement's item is there to draw.
    fn present(&self, p: &Placement) -> bool {
        p.state != WAITING && asset_id(&p.asset).is_some_and(|a| self.boxes.contains_key(a))
    }

    /// Match a seat record to its individual, loaded mesh. A fixed bench
    /// serves multiple seats, so never infer mobility from seat height.
    pub(crate) fn seat_supports(&self, entry: &KitEntry, venue: &mut VenueLayout) {
        let (Some(id), Some(pose)) = (entry.interior.template, &entry.interior.plan_pose)
        else { return };
        let Some(plan) = self.plan(id) else { return };
        self.fit_seats(plan, &entry.id, pose, venue);
    }

    fn fit_seats(&self, plan: &HousePlan, building: &str, pose: &PlanPose, venue: &mut VenueLayout) {
        let Some(record) = &mut venue.cafe else { return };
        let record = Arc::make_mut(record);
        // Resolve the original placement keys before compacting the seat
        // records. The simulation reads both arrays by the retained slot order.
        let available = self.assign_seats(plan, building, pose, record, &venue.slots);
        let mut keep = available.iter().copied();
        venue.slots.retain(|s| s.kind != SmartSlotKind::CafeSeat || keep.next().unwrap_or(false));
        let mut keep = available.iter().copied();
        record.seats.retain(|_| keep.next().unwrap_or(false));
        let mut keep = available.into_iter();
        record.seat_support.retain(|_| keep.next().unwrap_or(false));
    }

    /// Register interaction geometry from exactly the static placements
    /// used for drawing, including settings, mirroring and the room floor.
    fn counter_geometry(
        &self, plan: &HousePlan, building: &str, pose: &PlanPose,
        record: &eo_sim::cafe::CafeRecord,
    ) -> Option<CounterGeometry> {
        let triangles = self.draws(plan).into_iter().filter(|draw| !draw.moving)
            .filter_map(|draw| {
                let state = self.standing(plan, building, draw.placement, false)?;
                if !state.visible || draw.placement.level != 0 {
                    return None;
                }
                let mesh = &self.lib.get(&draw.key)?.mesh;
                let (linear, at) = item_transform(&state, draw.placement, pose);
                let local = move |index: u32| {
                    let p = Vec3::from_array(mesh.positions[index as usize]);
                    let [x, z, height] = pose.to_plan(0, (at + linear * p).as_dvec3().to_array());
                    [x - plan.front_width_m * 0.5, height, z - plan.exterior_wall_m]
                };
                Some(mesh.indices.chunks_exact(3).map(move |tri| [local(tri[0]), local(tri[1]), local(tri[2])]))
            })
            .flatten();
        CounterGeometry::measure(record, pose.mirror, triangles)
    }

    fn assign_seats(
        &self, plan: &HousePlan, building: &str, pose: &PlanPose,
        record: &mut eo_sim::cafe::CafeRecord, slots: &[eo_sim::venues::SlotSpec],
    ) -> Vec<bool> {
        record.counter_geometry = self.counter_geometry(plan, building, pose, record);
        record.seat_support = vec![SeatSupport::Fixed; record.seats.len()];
        let mut available = vec![false; record.seats.len()];
        let ring = self.lib.get("cafe_stool").and_then(|a| ring_support(&a.mesh.positions,a.mesh.max[1]));
        let seats: Vec<_> = slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).collect();
        for placement in plan.placements.iter().filter(|p| self.present(p)) {
            let ordinal = seat_ordinal(placement);
            let bench = asset_id(&placement.asset) == Some("cafe_bench");
            if placement.level != 0 || ordinal.is_none() && !bench {
                continue;
            }
            let Some(state) = self.standing(plan, building, placement, false) else { continue };
            if !state.visible {
                continue;
            }
            let (turn, at) = item_transform(&state, placement, pose);
            if !at.is_finite() || !turn.is_finite() || turn.y_axis.dot(Vec3::Y) < 0.99 {
                continue;
            }
            if bench {
                // A bench has one placement and several marks. Its collision
                // volume spans the cushions, including their seat heights.
                let displaced = DVec3::from_array(state.at).distance(DVec3::from_array(placement.at)) > 0.02
                    || (state.yaw_deg - placement.yaw_deg).to_radians().cos() < 0.99
                    || state.pitch_deg != placement.pitch_deg || state.roll_deg != placement.roll_deg;
                if displaced {
                    continue;
                }
                for (i, slot) in seats.iter().enumerate().take(record.seats.len()) {
                    let seat = DVec3::from_array(slot.pos).as_vec3() + Vec3::Y * record.seats[i][3] as f32;
                    let point = (turn.transpose() * (seat - at)).as_dvec3();
                    if self.boxes["cafe_bench"].iter().any(|&[lo, hi]| {
                        point.cmpge(DVec3::from_array(lo)).all() && point.cmple(DVec3::from_array(hi)).all()
                    }) {
                        available[i] = true;
                    }
                }
                continue;
            }
            let Some(ordinal) = ordinal else { continue };
            let Some(slot) = seats.get(ordinal) else { continue };
            let Some(support) = record.seat_support.get_mut(ordinal) else { continue };
            let front = turn * Vec3::Z;
            let alignment = f64::from(front.x) * slot.heading.sin() + f64::from(front.z) * slot.heading.cos();
            if at.as_dvec3().distance(DVec3::from_array(slot.pos)) > 0.02 || alignment < 0.99 {
                continue;
            }
            available[ordinal] = true;
            if self.loaded_chair(placement).is_some() {
                *support = SeatSupport::Chair(chair_key(building, ordinal));
            } else if asset_id(&placement.asset) == Some("cafe_stool")
                && let Some([lo, hi]) = self.boxes["cafe_stool"].first()
            {
                let (rest, radius) = ring.unwrap_or_else(|| (
                    eo_sim::cafe::footrest_height(record.seats[ordinal][3]) as f32,
                    ((hi[0] - lo[0]).min(hi[2] - lo[2]) * 0.5) as f32,
                ));
                if rest > 0. && radius > 0. {
                    *support = SeatSupport::Footrest {
                        height_m: slot.pos[1] as f32 + rest,
                        radius_m: radius,
                    };
                }
            }
        }
        available
    }

    /// Use the authored collision box for both the stationary and moving
    /// chair, even while its mesh is streaming. Plan parts are Z-up.
    pub(crate) fn chair_bounds(&self, p: &Placement) -> Option<([f64; 3], [f64; 3])> {
        let bounds = self.loaded_chair(p)?;
        (crate::shops::on() && crate::shops::life()).then_some(bounds)
    }

    fn loaded_chair(&self, p: &Placement) -> Option<([f64; 3], [f64; 3])> {
        if asset_id(&p.asset) != Some("cafe_chair") || seat_ordinal(p).is_none() || !self.present(p) {
            return None;
        }
        let [[lo, hi]] = self.boxes["cafe_chair"].as_slice() else { return None };
        Some(([lo[0], -hi[2], lo[1]], [hi[0], -lo[2], hi[1]]))
    }

    /// The plan of this id, if it places items in this run.
    pub fn plan(&self, id: &str) -> Option<&'static HousePlan> {
        if !self.plans.contains(id) {
            return None;
        }
        eo_kit::house_plans::all().iter().find(|p| p.id == id)
    }

    /// A placement as it stands in this building; None when it is outdoors and there is no
    /// room for it. Before the building's ground is read, `guess` keeps it at its plan place.
    fn standing(&self, plan: &HousePlan, building_id: &str, p: &Placement, guess: bool) -> Option<State> {
        let mut state = resolve(&thing_name(building_id, &p.id), Thing::Item(p));
        if plan.areas.iter().any(|a| a.id == p.room) {
            let known = self.yards.lock().ok().and_then(|y| y.get(building_id).map(|y| y.get(&p.id).copied()));
            match known {
                Some(at) => {
                    state.at = at?;
                    // an edited position holds over the yard's
                    house_settings::item(building_id, &[&p.id], Some(&p.asset)).place(&mut state.at);
                }
                None if guess => {}
                None => return None,
            }
        }
        Some(state)
    }

    /// An item's half width over the ground.
    fn reach(&self, p: &Placement) -> f64 {
        let boxes = asset_id(&p.asset).and_then(|a| self.boxes.get(a));
        boxes.into_iter().flatten().flat_map(|[lo, hi]| [lo[0], hi[0], lo[2], hi[2]]).fold(0.0, |m, v| m.max(v.abs()))
    }

    fn draws<'a>(&self, plan: &'a HousePlan) -> Vec<Draw<'a>> {
        let mut out = vec![];
        for placement in plan.placements.iter().filter(|p| self.present(p)) {
            let Some(asset) = asset_id(&placement.asset) else { continue };
            if self.chair_bounds(placement).is_some() {
                out.push(Draw { placement, key: asset.to_string(), part: Some((&placement.id, 0)), moving: true });
                continue;
            }
            let nodes = self.nodes.get(asset).map_or(&[][..], Vec::as_slice);
            let driven: Vec<(&str, &str, usize)> = plan
                .parts
                .iter()
                .filter(|s| s.placement.as_deref() == Some(&placement.id))
                .flat_map(|s| s.nodes.iter().enumerate().map(move |(i, n)| (n.as_str(), s.id.as_str(), i)))
                .filter(|d| nodes.iter().any(|n| n == d.0))
                .collect();
            let moving = !driven.is_empty();
            if !moving {
                out.push(Draw { placement, key: asset.to_string(), part: None, moving });
                continue;
            }
            out.push(Draw { placement, key: format!("{asset}__body"), part: None, moving });
            for node in nodes {
                let part = driven.iter().find(|d| d.0 == node).map(|d| (d.1, d.2));
                out.push(Draw { placement, key: format!("{asset}__{node}"), part, moving });
            }
        }
        // a room's vertices and objects lie together
        out.sort_by(|a, b| (a.placement.level, &a.placement.room).cmp(&(b.placement.level, &b.placement.room)));
        out
    }

    /// One house's items posed in the world, one object per room and material; the face of a
    /// lamp stays apart from the other items' faces, for it goes out with its own lamps.
    pub fn build(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose, materials: &MaterialTable) -> HouseMesh {
        struct Group<'a> {
            members: Vec<Member<'a>>,
            indices: Vec<u32>,
            min: Vec3,
            max: Vec3,
            movable: bool,
        }
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut stats = Uv0HeroStats::default();
        let mut groups: BTreeMap<(usize, &str, u32, u32, Option<&str>), Group> = BTreeMap::new();
        let lamps: BTreeSet<&str> = plan.lamps.iter().map(|l| lamp_item(plan, l)).collect();
        let mut parts = vec![];
        for d in self.draws(plan) {
            let Some(state) = self.standing(plan, building_id, d.placement, true) else { continue };
            if !state.visible {
                continue;
            }
            let (linear, at) = item_transform(&state, d.placement, pose);
            let (first_vertex, first_object) = (scene.vertices.len(), scene.objects.len());
            if !self.lib.append_instance_transform(&mut scene, materials, &d.key, linear, at, ObjectKind::Model, &mut stats) {
                continue;
            }
            let reach = Vec3::splat(if d.moving { PART_REACH_M } else { 0.0 });
            let coarser = self.levels.get(&d.key);
            for (n, o) in scene.objects[first_object..].iter().enumerate() {
                let face_of = Some(d.placement.id.as_str()).filter(|id| self.unlit.has(o.material) && lamps.contains(id));
                let key = (d.placement.level, d.placement.room.as_str(), o.material, o.kind, face_of);
                let g = groups.entry(key).or_insert_with(|| Group { members: vec![], indices: vec![], min: Vec3::MAX, max: Vec3::MIN, movable: false });
                g.movable |= d.part.is_some();
                let range = o.first_index as usize..(o.first_index + o.index_count) as usize;
                g.members.push(Member {
                    full: g.indices.len()..g.indices.len() + range.len(),
                    base: o.base_vertex as u32,
                    levels: coarser.and_then(|c| c.get(n)?.as_ref()),
                });
                g.indices.extend(scene.indices[range].iter().map(|i| i + o.base_vertex as u32));
                g.min = g.min.min(Vec3::from(o.min) - reach);
                g.max = g.max.max(Vec3::from(o.max) + reach);
            }
            if let Some((part, node)) = d.part {
                parts.push((part.to_string(), node, first_vertex as u32, (scene.vertices.len() - first_vertex) as u32));
            }
        }
        let (mut indices, mut objects, mut movable, mut faces, mut levels) = (vec![], vec![], vec![], vec![], vec![]);
        for ((_, _, material, kind, face_of), mut g) in groups {
            let mut o = GpuObject::new(ObjectKind::Model, g.min.to_array(), g.max.to_array(), indices.len() as u32, g.indices.len() as u32, 0);
            o.material = material;
            o.kind = kind;
            let mut coarser = [group_levels(&g.members, &mut g.indices)];
            move_levels(&mut coarser, o.first_index);
            levels.extend(coarser);
            indices.extend(g.indices);
            objects.push(o);
            movable.push(g.movable);
            faces.push(face_of.map(str::to_string));
        }
        HouseMesh { vertices: scene.vertices, indices, objects, movable, face_of: faces, levels, parts }
    }

    /// The boxes a body walks round: one per box of each item's JSON.
    pub fn colliders(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose) -> Vec<SolidBox> {
        self.furniture_boxes(plan, building_id, pose, false)
    }

    /// The player walks around active chairs through their movable boxes.
    /// Other callers, including tour planning, still need every solid.
    pub(crate) fn walking_colliders(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose) -> Vec<SolidBox> {
        self.furniture_boxes(plan, building_id, pose, true)
    }

    fn furniture_boxes(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose, live: bool) -> Vec<SolidBox> {
        let mut out = vec![];
        for p in plan.placements.iter().filter(|p| self.present(p)) {
            if live && self.chair_bounds(p).is_some() {
                continue;
            }
            let Some(boxes) = asset_id(&p.asset).and_then(|a| self.boxes.get(a)) else { continue };
            let Some(state) = self.standing(plan, building_id, p, false) else { continue };
            if !state.visible {
                continue;
            }
            let (linear, at) = item_transform(&state, p, pose);
            let x = linear.x_axis.as_dvec3();
            let yaw = (-x.z).atan2(x.x);
            let turn = DQuat::from_rotation_y(yaw);
            let solids: Vec<(DVec3, DVec3)> = boxes
                .iter()
                .map(|[lo, hi]| {
                    let corner = |c: usize| {
                        let v: [f64; 3] = std::array::from_fn(|a| if c & (1 << a) == 0 { lo[a] } else { hi[a] });
                        turn.inverse() * (at.as_dvec3() + linear.as_dmat3() * DVec3::from_array(v))
                    };
                    (1..8).map(corner).fold((corner(0), corner(0)), |(a, b), q| (a.min(q), b.max(q)))
                })
                .collect();
            let top = solids.iter().map(|s| s.1.y).fold(f64::MIN, f64::max);
            let bottom = solids.iter().map(|s| s.0.y).fold(f64::MAX, f64::min);
            // `p.at`: a height over its floor or its ground, not the ground's own rise
            if top - bottom < FLAT_M || (top - bottom < LOW_M && p.at[2] > FLAT_M) {
                continue;
            }
            out.extend(solids.iter().map(|&(lo, hi)| SolidBox {
                center: (turn * ((lo + hi) * 0.5)).to_array(),
                half: ((hi - lo) * 0.5).to_array(),
                yaw,
                support: false,
            }));
        }
        out.extend(crate::yards::plan_solids(building_id));
        out
    }

    /// The plan's lamps that are on, each with the placement it comes out of; `worked` is None
    /// where no one has worked one by hand. A lamp whose item is not there gives no light.
    fn lamp_lights<'a>(&self, plan: &'a HousePlan, building_id: &str, pose: &PlanPose, worked: impl Fn(&str) -> Option<bool>) -> Vec<(&'a str, GpuShopLight)> {
        plan.lamps
            .iter()
            .filter(|l| plan.placements.iter().find(|p| p.id == l.belongs_to).is_none_or(|p| self.present(p)))
            .filter_map(|l| {
                let on = worked(&l.id).unwrap_or_else(|| !plan.parts.iter().any(|p| p.drives.contains(&l.id)));
                let item = lamp_item(plan, l);
                let host = plan.placements.iter().find(|p| p.id == item);
                let mut s = resolve(&thing_name(building_id, &l.id), Thing::Lamp(l, on, host));
                if let Some(p) = host {
                    // a lamp goes where its item is moved
                    let now = resolve(&thing_name(building_id, &p.id), Thing::Item(p));
                    s.visible &= now.visible;
                    s.at = std::array::from_fn(|i| s.at[i] + (now.at[i] - p.at[i]));
                }
                if !(s.on && s.visible) {
                    return None;
                }
                let at = DVec3::from_array(pose.to_world(l.level, s.at)).as_vec3().to_array();
                let aim = DVec3::from_array(pose.world_dir(l.aim)).normalize_or(DVec3::NEG_Y).as_vec3().to_array();
                let colour = s.color.map(|c| c as f32);
                let light = interior_practical(at, aim, colour, s.candela as f32, LAMP_REACH_M, l.radius_m as f32, INTERIOR_TUBE_Y_KIND, false);
                Some((item, if plan.true_lux { in_true_lux(light) } else { light }))
            })
            .collect()
    }
}

/// One object of a held house in the traced scene.
struct Traced {
    key: RtKey,
    geoms: Vec<RtGeom>,
    min: Vec3,
    max: Vec3,
    movable: bool,
    added: bool,
}

struct Held {
    building: u32,
    id: String,
    plan: &'static HousePlan,
    pose: PlanPose,
    /// The worker's mesh, until it arrives.
    mesh_rx: Option<Receiver<HouseMesh>>,
    parts: Vec<PartMesh>,
    traced: Vec<Traced>,
    resident: bool,
    /// Nothing of it could be drawn: its panes keep the painted room.
    bare: bool,
    /// Something of it changed since its mesh was built.
    stale: bool,
    /// The settings revision last looked at, and the placements' states then.
    seen: u64,
    states: Vec<State>,
    /// A part of it is moving its vertices.
    moving: bool,
    /// The lamps' states worked by hand.
    lamps: BTreeMap<String, bool>,
    faces: LampFaces,
}

/// Takes a house's objects into the traced scene or out of it, as it stands now. A moving
/// part's objects stay out while it moves, and are built again where it stops.
fn trace(renderer: &Renderer, h: &mut Held, held: bool) {
    let Some(scene) = renderer.rt_scene() else { return };
    for t in &mut h.traced {
        let want = held && h.resident && !(t.movable && h.moving);
        if want != t.added {
            if want {
                scene.add(t.key, t.geoms.clone(), t.min, t.max);
            } else {
                scene.remove(t.key);
            }
            t.added = want;
        }
    }
}

/// The player, where play knows one; a still has only its eye.
#[derive(Clone, Copy)]
struct Walker {
    feet: DVec3,
    forward: Vec3,
    on_foot: bool,
    at: Instant,
    mps: f64,
}

/// The houses' items on the GPU.
pub struct ItemStream {
    items: Arc<HouseItems>,
    base: ArenaBase,
    /// The house a worker plans now.
    planning: Option<(u32, Receiver<Option<KitEntry>>)>,
    /// Some house near the eye is not planned yet.
    unplanned: bool,
    walker: Option<Walker>,
    /// The houses with a plan in play round the player (or a still's eye), with their distances.
    round: Vec<(Arc<KitEntry>, f64)>,
    slots: [Option<Held>; HOUSES],
    lights: Vec<GpuShopLight>,
    /// How much of its real rooms a house's panes show, by building; the houses left out show none.
    shown: BTreeMap<u32, f32>,
    shown_at: Instant,
    /// A house's panes are still turning, or it is leaving.
    turning: bool,
}

impl ItemStream {
    pub fn new(items: Arc<HouseItems>, base: ArenaBase) -> Self {
        Self {
            items,
            base,
            planning: None,
            unplanned: true,
            walker: None,
            round: vec![],
            slots: std::array::from_fn(|_| None),
            lights: vec![],
            shown: BTreeMap::new(),
            shown_at: Instant::now(),
            turning: false,
        }
    }

    /// Houses are still to plan, a house's mesh to build or upload, or its panes to turn.
    pub fn busy(&self) -> bool {
        self.unplanned || self.turning || self.slots.iter().flatten().any(|h| !h.resident || h.stale || h.mesh_rx.is_some())
    }

    /// How much of its real rooms a building's plan panes show, 0 to 255 (`KitRuntime::show_rooms`).
    pub fn shown(&self, building: u32) -> u8 {
        self.shown.get(&building).map_or(0, |s| (s * 255.0).round() as u8)
    }

    /// Turns each house's panes towards its real rooms while they are drawn and `want`ed, and back.
    fn turn_panes(&mut self, want: &[u32]) {
        let step = std::mem::replace(&mut self.shown_at, Instant::now()).elapsed().as_secs_f32().min(0.1) / REVEAL_S;
        self.turning = false;
        for h in self.slots.iter().flatten() {
            let wanted = want.contains(&h.building);
            let there = h.resident && wanted && !h.bare;
            let s = self.shown.entry(h.building).or_insert(0.0);
            *s = if there { *s + step } else { *s - step }.clamp(0.0, 1.0);
            self.turning |= !wanted || *s != f32::from(there);
        }
        let held: Vec<u32> = self.slots.iter().flatten().map(|h| h.building).collect();
        self.shown.retain(|b, _| held.contains(b));
    }

    pub fn lights(&self) -> &[GpuShopLight] {
        &self.lights
    }

    /// The houses with a plan in play round the player as of the last pump, with their distances.
    pub fn houses(&self) -> &[(Arc<KitEntry>, f64)] {
        &self.round
    }

    /// Poses the house of building `building_id` again after one of its items changed: its
    /// worker job runs again (all its items, then one upload of the slot), with no restart.
    /// Its collision boxes follow when the house next opens.
    #[allow(dead_code)]
    pub fn repose(&mut self, building_id: &str) {
        for h in self.slots.iter_mut().flatten().filter(|h| h.id == building_id) {
            h.stale = true;
        }
    }

    /// The houses round `eye` that take a plan with items, planning at most one more a call.
    fn near(&mut self, kit: &KitRuntime, eye: DVec3, forward: Vec3) -> Vec<Candidate> {
        let (Some(kc), Some(sw)) = (kit.kit_city(), kit.set.streets.clone()) else { return vec![] };
        let (tx, tz) = ((eye.x / eo_render::kit::KIT_TILE_M).floor() as i32, (eye.z / eo_render::kit::KIT_TILE_M).floor() as i32);
        let look = DVec3::new(f64::from(forward.x), 0.0, f64::from(forward.z)).normalize_or_zero();
        let mut out = vec![];
        if let Some((b, rx)) = &self.planning {
            match rx.try_recv() {
                Ok(e) => self.items.learn(*b, e.map(Arc::new)),
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(_) => self.items.learn(*b, None),
            }
            if self.items.entry(*b).is_some() {
                self.planning = None;
            }
        }
        // the nearest house not planned yet
        let mut next: Option<(f64, u32)> = None;
        self.round.clear();
        for dz in -1..=1 {
            for dx in -1..=1 {
                let Some(&t) = kit.set.tile_of_key.get(&(tx + dx, tz + dz)) else { continue };
                for &b in &kit.set.tiles[t as usize].buildings {
                    let poly = &kc.records[b as usize].polygon;
                    let n = poly.len().max(1) as f64;
                    let (cx, cz) = poly.iter().fold((0.0, 0.0), |a, p| (a.0 + p.x / n, a.1 + p.z / n));
                    let off = (cx - eye.x).hypot(cz - eye.z);
                    if off > PLAN_M {
                        continue;
                    }
                    let Some(known) = self.items.entry(b) else {
                        if next.is_none_or(|n| off < n.0) {
                            next = Some((off, b));
                        }
                        continue;
                    };
                    let Some(e) = &known else { continue };
                    let takes = eo_render::enterable::furnished_building() != Some(b) && e.interior.plan_pose.is_some() && e.interior.template.is_some_and(|id| self.items.plans.contains(id));
                    if !takes || (eye.y - e.sill).abs() > PLAN_RISE_M {
                        continue;
                    }
                    let metres = if inside(&e.ring, eye.x, eye.z) { 0.0 } else { door_distance(e, eye) };
                    let to_door = DVec3::new(e.mouth[0] - eye.x, 0.0, e.mouth[1] - eye.z).normalize_or_zero();
                    self.round.push((e.clone(), metres));
                    out.push(Candidate { building: b, metres, faced: to_door.dot(look) > 0.7 });
                }
            }
        }
        self.unplanned = next.is_some();
        if let Some((_, b)) = next.filter(|_| self.planning.is_none()) {
            let (tx, rx) = std::sync::mpsc::channel();
            let (kc, sw) = (kc.clone(), sw.clone());
            std::thread::spawn(move || {
                eo_render::hitch::worker_started();
                let _ = tx.send(eo_render::enterable::kit_entry(&kc, &sw, b));
            });
            self.planning = Some((b, rx));
        }
        out
    }

    /// Reads the ground round a house for its outdoor items.
    fn read_yard(&self, kit: &KitRuntime, e: &KitEntry, plan: &HousePlan, pose: &PlanPose) {
        if plan.areas.is_empty() || self.items.yards.lock().is_ok_and(|y| y.contains_key(&e.id)) {
            return;
        }
        let (Some(kc), Some(sw)) = (kit.kit_city(), kit.set.streets.clone()) else { return };
        let tile = |v: f64| (v / eo_render::kit::KIT_TILE_M).floor() as i32;
        let (tx, tz) = (tile(e.mouth[0]), tile(e.mouth[1]));
        let others: Vec<Vec<[f64; 2]>> = (-1..=1)
            .flat_map(|dz| (-1..=1).map(move |dx| (tx + dx, tz + dz)))
            .filter_map(|key| kit.set.tile_of_key.get(&key))
            .flat_map(|&t| &kit.set.tiles[t as usize].buildings)
            .filter(|&&b| b != e.building)
            .filter(|&&b| kc.records[b as usize].polygon.iter().any(|p| (p.x - e.mouth[0]).hypot(p.z - e.mouth[1]) < YARD_M))
            .map(|&b| kc.records[b as usize].polygon.iter().map(|p| [p.x, p.z]).collect())
            .collect();
        let open = |x: f64, z: f64| !others.iter().any(|r| eo_player::world::point_in_ring(x, z, r)) && !sw.in_right_of_way(x, z);
        // not on an exit's stair, nor in the house
        let on_stair = |x: f64, z: f64| {
            e.interior.exits.iter().flat_map(|x| &x.steps).any(|b| {
                let (dx, dz) = (x - b.basis.origin[0], z - b.basis.origin[1]);
                let (s, w) = (dx * b.basis.u[0] + dz * b.basis.u[1], dx * b.basis.n[0] + dz * b.basis.n[1]);
                s > b.s0 && s < b.s1 && w > b.w0 && w < b.w1
            })
        };
        let clear = |x: f64, z: f64| {
            !others.iter().any(|r| eo_player::world::point_in_ring(x, z, r)) && !sw.in_right_of_way(x, z) && !on_stair(x, z)
        };
        let ground = |x: f64, z: f64| sw.ground(x, z);
        let (fences, planted, shapes) = yard_ground(plan, &e.id, pose, &e.ring);
        // (`--yard-detail`) the fences, as the measured yards' are drawn and solid
        if eo_props::yards::enabled() && !fences.is_empty() {
            crate::yards::set_plan_fences(&e.id, &fences, &ground, &|x, z| !open(x, z));
        }
        // (`--plan-yard-ground`) its lawn, soil and paving, as the surveyed yards' are drawn
        if eo_props::yards::plan_ground()
            && let Some(map) = PlanMap::of(&shapes)
        {
            eo_props::yards::set_plan_map(&e.id, map);
        }
        // (`--planted-areas`) the ground plants
        if ground_plants::on(ground_plants::AREAS)
            && let Err(err) = ground_plants::areas::set(&format!("house-plan/{}", e.id), planted)
        {
            eprintln!("house items: building {}: its plantings are refused: {err:#}", e.id);
        }
        let yard = yard_places(plan, pose, &e.ring, &open, &clear, &ground, &|p| self.items.reach(p));
        if let Ok(mut yards) = self.items.yards.lock() {
            yards.insert(e.id.clone(), yard);
        }
    }

    fn object_at(&self, slot: usize) -> usize {
        self.base.object as usize + slot * self.items.capacity.objects as usize
    }

    /// Cancels a slot's upload and empties its objects.
    fn clear(&self, slot: usize, renderer: &Renderer, queue: &wgpu::Queue, uploads: &mut UploadQueue) {
        uploads.cancel(|tag| tag != TAG_ITEMS | slot as u64);
        let empty = vec![placeholder(); self.items.capacity.objects as usize];
        let offset = (self.object_at(slot) * std::mem::size_of::<GpuObject>()) as u64;
        renderer.write(queue, Target::Object, offset, bytemuck::cast_slice(&empty));
    }

    fn start(&self, h: &mut Held, authored: &Arc<AuthoredSet>) {
        let (tx, rx) = std::sync::mpsc::channel();
        h.seen = house_settings::revision();
        h.states = states(h.plan, &h.id);
        let (items, authored, plan, id, pose) = (self.items.clone(), authored.clone(), h.plan, h.id.clone(), h.pose.clone());
        std::thread::spawn(move || {
            eo_render::hitch::worker_started();
            let _ = tx.send(items.build(plan, &id, &pose, &authored.materials));
        });
        h.mesh_rx = Some(rx);
        h.stale = false;
    }

    /// Drops the houses left behind, starts the nearer ones, queues the meshes that arrived and
    /// keeps the traced scene in step. True when the lamps' lights changed. `eye` and `forward`
    /// stand in for the player in a still.
    #[allow(clippy::too_many_arguments)]
    pub fn pump(
        &mut self,
        renderer: &Renderer,
        queue: &wgpu::Queue,
        authored: &Arc<AuthoredSet>,
        uploads: &mut UploadQueue,
        kit: &KitRuntime,
        eye: Vec3,
        forward: Vec3,
    ) -> bool {
        let (at, look, may_start) = match self.walker {
            Some(w) => (w.feet, w.forward, w.on_foot || w.mps <= START_MPS),
            None => (eye.as_dvec3(), forward, true),
        };
        let near = self.near(kit, at, look);
        let held: Vec<u32> = self.slots.iter().flatten().map(|h| h.building).collect();
        let want = choose(&held, &near, may_start);
        let cap = self.items.capacity;
        for k in 0..HOUSES {
            // a house leaves once its panes show the painted room again
            if self.slots[k].as_ref().is_some_and(|h| !want.contains(&h.building) && self.shown(h.building) == 0) {
                if let Some(mut h) = self.slots[k].take() {
                    trace(renderer, &mut h, false);
                    self.clear(k, renderer, queue, uploads);
                }
            }
        }
        for &building in &want {
            if self.slots.iter().flatten().any(|h| h.building == building) {
                continue;
            }
            let Some(k) = self.slots.iter().position(Option::is_none) else { continue };
            let Some(Some(e)) = self.items.entry(building) else { continue };
            let (Some(plan), Some(pose)) = (e.interior.template.and_then(|id| self.items.plan(id)), e.interior.plan_pose.clone()) else { continue };
            let mut h = Held {
                building,
                id: e.id.clone(),
                plan,
                pose,
                mesh_rx: None,
                parts: vec![],
                traced: vec![],
                resident: false,
                bare: false,
                stale: false,
                seen: 0,
                states: vec![],
                moving: false,
                lamps: BTreeMap::new(),
                faces: LampFaces::default(),
            };
            self.read_yard(kit, &e, h.plan, &h.pose);
            self.start(&mut h, authored);
            self.slots[k] = Some(h);
        }
        for k in 0..HOUSES {
            let Some(mut h) = self.slots[k].take() else { continue };
            let revision = house_settings::revision();
            if revision != h.seen {
                h.seen = revision;
                h.stale |= states(h.plan, &h.id) != h.states;
            }
            if h.stale {
                self.start(&mut h, authored);
            }
            let arrived = h.mesh_rx.as_ref().map(Receiver::try_recv);
            if matches!(arrived, Some(Err(TryRecvError::Disconnected))) {
                eprintln!("house items: building {}: its worker stopped; not drawn", h.id);
                h.mesh_rx = None;
                h.resident = true;
                h.bare = true;
            }
            if let Some(Ok(mut mesh)) = arrived {
                h.mesh_rx = None;
                // a re-posed house goes blank while its slot is written again
                trace(renderer, &mut h, false);
                self.clear(k, renderer, queue, uploads);
                h.parts.clear();
                h.traced.clear();
                h.resident = false;
                h.bare = false;
                if mesh.vertices.len() > cap.vertices as usize || mesh.indices.len() > cap.indices as usize || mesh.objects.len() > cap.objects as usize {
                    eprintln!("house items: building {} does not fit its slot; not drawn", h.id);
                    h.resident = true;
                    h.bare = true;
                } else if mesh.vertices.is_empty() {
                    h.resident = true;
                    h.bare = !h.plan.placements.is_empty();
                } else {
                    let vertex_at = self.base.vertex + k as u32 * cap.vertices;
                    let index_at = self.base.index + k as u32 * cap.indices;
                    for (i, (o, &movable)) in mesh.objects.iter_mut().zip(&mesh.movable).enumerate() {
                        o.first_index += index_at;
                        o.base_vertex = vertex_at as i32;
                        let cut = authored.materials.gpu.get(o.material as usize).is_some_and(|m| m.flags & F_ALPHA_MASK != 0);
                        if o.kind & BLEND_BIT != 0 || cut {
                            continue;
                        }
                        let (geoms, min, max) = model_geoms(std::slice::from_ref(o), index_at, &mesh.indices);
                        let key = RtKey::Model((self.object_at(k) + i) as u32);
                        h.traced.push(Traced { key, geoms, min, max, movable, added: false });
                    }
                    h.faces = LampFaces::of(&mesh.objects, &mesh.face_of, &self.items.unlit);
                    mesh.objects.resize(cap.objects as usize, placeholder());
                    move_levels(&mut mesh.levels, index_at);
                    renderer.write_model_levels(queue, self.object_at(k), &mesh.objects, &mesh.levels);
                    for (part, node, first, count) in mesh.parts {
                        let rest = mesh.vertices[first as usize..(first + count) as usize].to_vec();
                        h.parts.push(PartMesh { part, node, span: DynamicVertSpan { vertex_at: vertex_at + first, rest } });
                    }
                    let bytes = mesh.vertices.len() * std::mem::size_of::<Vertex>() + mesh.indices.len() * 4 + mesh.objects.len() * std::mem::size_of::<GpuObject>();
                    eprintln!("house items: building {} writes {:.1} MB", h.id, bytes as f64 / 1e6);
                    let offset = (self.object_at(k) * std::mem::size_of::<GpuObject>()) as u64;
                    uploads.push(Job::new(
                        TAG_ITEMS | k as u64,
                        vec![
                            Write { target: Target::Vertex, offset: u64::from(vertex_at) * std::mem::size_of::<Vertex>() as u64, data: Data::Vertices(mesh.vertices) },
                            Write { target: Target::Index, offset: u64::from(index_at) * 4, data: Data::Words(mesh.indices) },
                        ],
                        vec![Write { target: Target::Object, offset, data: Data::Objects(mesh.objects) }],
                    ));
                }
            }
            trace(renderer, &mut h, true);
            self.slots[k] = Some(h);
        }
        self.turn_panes(&want);
        renderer.yards.update_plans(queue, [at.x, at.z]);
        let mut lights = vec![];
        let first = std::array::from_fn::<_, HOUSES, _>(|k| self.object_at(k));
        for (h, first) in self.slots.iter_mut().zip(first).filter_map(|(h, first)| Some((h.as_mut()?, first))).filter(|h| h.0.resident) {
            let shut = crate::shops::shut(&h.id); // a closed shop's are off, whatever the plan says
            let on = self.items.lamp_lights(h.plan, &h.id, &h.pose, |id| if shut { Some(false) } else { h.lamps.get(id).copied() });
            // a face whose item has no lamp of its own goes with any lamp of the house
            let lit = |of: Option<&str>| of.map_or(!on.is_empty(), |of| on.iter().any(|(item, _)| *item == of));
            h.faces.light(lit, |at, o| {
                renderer.write(queue, Target::Object, ((first + at) * std::mem::size_of::<GpuObject>()) as u64, bytemuck::bytes_of(o));
            });
            lights.extend(on.into_iter().map(|(_, light)| light));
        }
        let changed = lights != self.lights;
        self.lights = lights;
        changed
    }

    /// Uploads that finished.
    pub fn done(&mut self, tags: &[u64]) {
        for (k, slot) in self.slots.iter_mut().enumerate() {
            if let Some(h) = slot
                && tags.contains(&(TAG_ITEMS | k as u64))
            {
                h.resident = true;
            }
        }
    }
}

/// Before the models' pump in play: where the player is, and the held houses' lamps.
pub fn before_pump(stream: Option<&mut ItemStream>, hi: Option<&HouseInteraction>, feet: DVec3, forward: Vec3, on_foot: bool) {
    let Some(stream) = stream else { return };
    let at = Instant::now();
    let mps = stream.walker.map_or(0.0, |w| w.feet.distance(feet) / at.duration_since(w.at).as_secs_f64().max(1e-3));
    stream.walker = Some(Walker { feet, forward, on_foot, at, mps });
    crate::house_sound::scene(&stream.round, hi);
    for h in stream.slots.iter_mut().flatten() {
        h.lamps = h.plan.lamps.iter().filter_map(|l| Some((l.id.clone(), hi?.plan_lamp_on(h.building, &l.id)?))).collect();
    }
}

/// The player is no longer known: the camera's place counts again.
pub fn forget_walker(stream: Option<&mut ItemStream>) {
    if let Some(stream) = stream {
        stream.walker = None;
    }
}

/// After it: the moving parts of the houses now drawn.
pub fn after_pump(stream: Option<&mut ItemStream>, hi: Option<&mut HouseInteraction>) {
    let (Some(stream), Some(hi)) = (stream, hi) else { return };
    let houses: Vec<(u32, &[PartMesh])> =
        stream.slots.iter().flatten().filter(|h| h.resident).map(|h| (h.building, h.parts.as_slice())).collect();
    hi.sync_item_meshes(&houses);
    for h in stream.slots.iter_mut().flatten() {
        h.moving = hi.items_moving(h.building);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_assets::glb::AlphaMode;
    use eo_assets::park_models::{ParkAssetMaterial, ParkAssetMesh, ParkAssetPart};

    /// One triangle reaching `size` along each of the GLB's axes.
    fn mesh(size: [f32; 3]) -> ParkAssetMesh {
        let [x, y, z] = size;
        ParkAssetMesh {
            positions: vec![[0.0, 0.0, 0.0], [x, y, 0.0], [0.0, y, z]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0]; 3],
            indices: vec![0, 1, 2],
            parts: vec![ParkAssetPart { material: 0, first_index: 0, index_count: 3, min: [0.0; 3], max: size }],
            materials: vec![ParkAssetMaterial {
                name: "wood".into(),
                base_color: [0.5, 0.4, 0.3, 1.0],
                metallic: 0.0,
                roughness: 0.6,
                emissive: [0.0; 3],
                emissive_strength: 0.0,
                alpha_mode: AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                double_sided: false,
                albedo: None,
                normal: None,
                orm: None,
            }],
            min: [0.0; 3],
            max: size,
            missing_uv_primitives: 0,
        }
    }

    fn items(materials: &mut MaterialTable) -> HouseItems {
        let mut lib = Uv0HeroLibrary::new("items/");
        for (key, size) in [("cup", [0.1, 0.1, 0.1]), ("cab__body", [1.0, 0.9, 0.5]), ("cab__door", [0.5, 0.8, 0.02])] {
            lib.insert_mesh(key, mesh(size), false, materials);
        }
        lib.share_materials("cab__body", "cab__door");
        HouseItems {
            lib,
            nodes: [("cab".to_string(), vec!["door".to_string()])].into(),
            boxes: [("cup", [0.1, 0.1, 0.1]), ("cab", [1.0, 0.9, 0.5])].map(|(k, s)| (k.to_string(), vec![[[0.0; 3], s]])).into(),
            plans: BTreeSet::new(),
            capacity: Capacity::default(),
            uv4k_specs: vec![],
            entries: Mutex::default(),
            yards: Mutex::default(),
            unlit: Default::default(),
            levels: BTreeMap::new(),
        }
    }

    #[test]
    fn a_stripped_part_borrows_the_pictures_and_a_textured_one_keeps_its_own() {
        let picture = |v: u8| Some(eo_assets::park_models::DecodedImage { width: 1, height: 1, rgba: vec![v; 4] });
        let mut materials = MaterialTable::new();
        let mut lib = Uv0HeroLibrary::new("items/");
        for (key, albedo) in [("a__body", picture(9)), ("a__lid", None), ("b__body", None), ("b__lid", picture(7))] {
            let mut m = mesh([1.0; 3]);
            m.materials[0].albedo = albedo;
            lib.insert_mesh(key, m, false, &mut materials);
        }
        let id = |lib: &Uv0HeroLibrary, key: &str| lib.get(key).expect("asset").materials[0];
        let own = id(&lib, "b__lid");
        lib.share_materials("a__body", "a__lid");
        lib.share_materials("b__body", "b__lid");
        assert_eq!(id(&lib, "a__lid"), id(&lib, "a__body"));
        assert_eq!(id(&lib, "b__lid"), own);
    }

    fn plan() -> HousePlan {
        serde_json::from_str(
            r#"{"id":"t","archetype":"x","storeys":1,"front_width_m":6,"depth_m":9,"fixed":true,"levels":[{"height_m":2.7,"rooms":[]}],
                "placements":[{"id":"unit","asset":"items/cab","at":[1,2,0],"yaw_deg":30,"room":"room"},
                              {"id":"mug","asset":"cup","at":[1,2,0.9],"room":"room"}],
                "parts":[{"id":"leaf","placement":"unit","nodes":["door"],"handle":[0,0,0],"prompt":"open","seconds":1,
                          "motion":{"type":"hinge","pivot":[0,0,0],"open_deg":90}}]}"#,
        )
        .expect("plan")
    }

    fn pose(mirror: bool) -> PlanPose {
        let basis = eo_kit::frame::Basis { origin: [10.0, 20.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        PlanPose { basis, shift: 0.2, mirror, width: 6.0, floors: vec![3.0] }
    }

    fn unit_state(plan: &HousePlan) -> State {
        resolve("a/unit", Thing::Item(&plan.placements[0]))
    }

    #[test]
    fn fitted_footrest_uses_the_loaded_ring_instead_of_the_seat_bounds() {
        let pair = [[0.18,0.24,0.],[-0.18,0.24,0.]];
        assert!(ring_support(&pair,0.75).is_none());
        let ring = (0..72).map(|i| {
            let (s,c)=(i as f32 * std::f32::consts::TAU / 72.).sin_cos();
            [0.194*s,0.214,0.194*c]
        }).chain(pair).collect::<Vec<_>>();
        let (y,r)=ring_support(&ring,0.76).unwrap();
        assert!((y-0.214).abs()<1e-4 && (r-0.194).abs()<1e-4);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan=eo_kit::house_plans::all().iter().find(|p|p.id=="cafe-01").unwrap();
        let Some(source) = item_files(&root,"cafe_stool",&[plan]) else {
            eprintln!("cafe_stool not installed");
            return;
        };
        let Some(file) = source.files.iter().find(|f| f.key=="cafe_stool" && f.path.is_file()) else {
            eprintln!("cafe_stool not installed");
            return;
        };
        let mesh = eo_assets::park_models::load_glb_verified(&file.path, file.bytes, &file.sha256).unwrap();
        let (height,radius)=ring_support(&mesh.positions,mesh.max[1]).expect("the loaded stool has a foot ring");
        println!("measured stool ring height={height:.5} radius={radius:.5}");
        assert!((height - 0.20).abs() < 0.003 && (radius - 0.236).abs() < 0.003);
    }

    #[test]
    fn fitted_barista_controls_hit_the_first_visible_surface_of_each_station() {
        use eo_sim::cafe::Work;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let record = eo_sim::cafe::CafeRecord::parse(include_str!("../../../public/data/interiors/cafe-01.json")).unwrap();
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        for key in ["cafe_bar", "cafe_back_bar"] {
            let Some(source) = item_files(&root, key, &[plan]) else { return };
            let Some(file) = source.files.iter().find(|f| f.key == key && f.path.is_file()) else {
                eprintln!("{key} not installed");
                return;
            };
            let mesh = eo_assets::park_models::load_glb_verified(&file.path, file.bytes, &file.sha256).unwrap();
            items.boxes.insert(file.key.clone(), vec![[mesh.min.map(f64::from), mesh.max.map(f64::from)]]);
            items.lib.insert_mesh(file.key.clone(), mesh, false, &mut materials);
        }
        let mut frame = pose(false);
        frame.width = plan.front_width_m;
        let geometry = items.counter_geometry(plan, "staff-test", &frame, &record).unwrap();
        let back = plan.placements.iter().find(|p| p.asset == "items/cafe_back_bar").unwrap();
        let mesh = &items.lib.get("cafe_back_bar").unwrap().mesh;
        let point = |i: u32| {
            let [x, y, z] = mesh.positions[i as usize].map(f64::from);
            DVec3::new(back.at[0] - plan.front_width_m * 0.5 + x, y, back.at[1] - plan.exterior_wall_m - z)
        };
        let prep = geometry.preparation.expect("physical preparation support");
        let [brew_x, brew_z, _] = record.work[Work::Brew.name()];
        let centre = DVec3::new(brew_x - prep[0], prep[1], brew_z + prep[2]);
        let mut minimum = f64::INFINITY;
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [point(tri[0]), point(tri[1]), point(tri[2])];
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            if hi.y < centre.y - 0.072 || lo.y > centre.y + 0.081 {
                continue;
            }
            let dx = (lo.x - centre.x).max(centre.x - hi.x).max(0.);
            let dz = (lo.z - centre.z).max(centre.z - hi.z).max(0.);
            minimum = minimum.min(dx.hypot(dz));
        }
        assert!(minimum >= 0.074, "cup at {centre:?} near a baked object: {minimum} m");
        assert!((prep[1] - 0.995).abs() < 0.001);
        for task in [Work::Grind, Work::Brew, Work::Steam, Work::Stock] {
            let [station_x, station_z, _] = record.work[task.name()];
            let (aim, normal) = geometry.work[task as usize].expect("exposed station");
            assert!(normal[2] < -0.35);
            let from = DVec3::new(station_x, aim[1], station_z);
            let mut nearest = f64::INFINITY;
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [point(tri[0]), point(tri[1]), point(tri[2])];
                let n = (b - a).cross(c - a).normalize_or_zero();
                if n.z.abs() < 1e-7 { continue; }
                let distance = (a - from).dot(n) / n.z;
                let hit = from + DVec3::Z * distance;
                if distance > 0. && [(a, b), (b, c), (c, a)].into_iter()
                    .all(|(p, q)| (q - p).cross(hit - p).dot(n) >= -1e-7)
                {
                    nearest = nearest.min(distance);
                }
            }
            assert!((nearest - aim[2]).abs() < 0.001, "{task:?} nearest={nearest} aim={aim:?}");
            assert!((aim[2].powi(2) + (aim[1] - 1.37).powi(2) + 0.18f64.powi(2)).sqrt() < 0.81);
            println!("{task:?} y={:.3} depth={:.3} first surface={nearest:.3}", aim[1], aim[2]);
        }
    }

    #[test]
    fn fitted_counter_keeps_the_terminal_on_the_mesh_and_the_slide_clear_of_its_mugs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let record = eo_sim::cafe::CafeRecord::parse(include_str!("../../../public/data/interiors/cafe-01.json")).unwrap();
        let Some(source) = item_files(&root, "cafe_bar", &[plan]) else { return };
        let Some(file) = source.files.iter().find(|f| f.key == "cafe_bar" && f.path.is_file()) else {
            eprintln!("cafe bar not installed");
            return;
        };
        let mesh = eo_assets::park_models::load_glb_verified(&file.path, file.bytes, &file.sha256).unwrap();
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        items.boxes.insert(file.key.clone(), vec![[mesh.min.map(f64::from), mesh.max.map(f64::from)]]);
        items.lib.insert_mesh(file.key.clone(), mesh, false, &mut materials);
        let bar = plan.placements.iter().find(|p| p.asset == "items/cafe_bar").unwrap();
        let mesh = &items.lib.get(&file.key).unwrap().mesh;
        // This plan explicitly excludes reflected fits. Its one-piece bar
        // cannot be mirrored independently of its register and mugs.
        assert_eq!(plan.needs.as_ref().and_then(|n| n.mirror), Some(false));
        for angle in [0.0f64, 0.6, -1.4] {
            let mirrored = false;
            let mut frame = pose(mirrored);
            let (sin, cos) = angle.sin_cos();
            frame.basis.u = [cos, sin];
            frame.basis.n = [-sin, cos];
            frame.width = plan.front_width_m;
            let geometry = items.counter_geometry(plan, "shop-test", &frame, &record)
                .expect("loaded counter");
            let (press, normal) = geometry.terminal.expect("reachable terminal face");
            assert!(normal[2] < -0.35 && press[1] > 1.18);
            assert!(geometry.pickup_offsets.len() >= 2);
            let sign = if mirrored { 1. } else { -1. };
            let local = |i: u32| {
                let [x, up, front] = mesh.positions[i as usize].map(f64::from);
                DVec3::new(
                    bar.at[0] - plan.front_width_m * 0.5 + x, up,
                    bar.at[1] - plan.exterior_wall_m - front,
                )
            };
            let target = DVec3::new(record.till[0] + sign * press[0], press[1], record.till[1] + press[2]);
            let mut on_face = false;
            let mut minimum = f64::INFINITY;
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [local(tri[0]), local(tri[1]), local(tri[2])];
                let n = (b - a).cross(c - a).normalize_or_zero();
                if (target - a).dot(n).abs() < 0.0005 && n.length_squared() > 0.5
                    && [(a, b), (b, c), (c, a)].into_iter()
                        .all(|(p, q)| (q - p).cross(target - p).dot(n) >= -0.00001)
                {
                    on_face = true;
                }
                let lo = a.min(b).min(c);
                let hi = a.max(b).max(c);
                if hi.y < 1.063 || lo.y > 1.216 || hi.z < 4.51 || lo.z > 5.24 {
                    continue;
                }
                for offset in &geometry.pickup_offsets {
                    let x = record.pickup[0] + sign * offset;
                    minimum = minimum.min((x - hi.x).max(lo.x - x));
                }
            }
            assert!(on_face, "press {target:?} misses the verified register");
            assert!(minimum > 0.074, "cup corridor margin {minimum}");
            println!("counter yaw={angle} press={target:?} margin={minimum:.4} m");
        }
    }

    #[test]
    fn fitted_seats_require_visible_anchored_furniture_and_preserve_chair_keys() {
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let record = eo_sim::cafe::CafeRecord::parse(include_str!("../../../public/data/interiors/cafe-01.json")).unwrap();
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        let mut pose = pose(false);
        pose.width = plan.front_width_m;
        pose.basis.u = [0.6, 0.8];
        pose.basis.n = [-0.8, 0.6];
        let placing = crate::shops::placing(plan, &pose);
        let building = "shop-seats";
        let original = record.layout(building, &plan.id, &placing);
        let marks: Vec<_> = original.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).collect();
        let check = |items: &HouseItems, expected: &[usize]| {
            let mut layout = original.clone();
            items.fit_seats(plan, building, &pose, &mut layout);
            let venue = eo_sim::venues::Venue::from_layout(5, layout);
            let fitted = venue.cafe.as_ref().unwrap();
            let seats: Vec<_> = venue.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).collect();
            assert_eq!(seats.len(), expected.len());
            assert_eq!(fitted.seats.len(), expected.len());
            assert_eq!(fitted.seat_support.len(), expected.len());
            for (i, &ordinal) in expected.iter().enumerate() {
                assert_eq!(seats[i].pos, marks[ordinal].pos);
                assert_eq!(seats[i].group, marks[ordinal].group);
                assert_eq!(fitted.seats[i], record.seats[ordinal]);
                match ordinal {
                    5 | 7 => assert_eq!(fitted.seat_support[i], SeatSupport::Fixed),
                    8 | 9 => assert!(matches!(fitted.seat_support[i], SeatSupport::Footrest { .. })),
                    _ => assert_eq!(fitted.seat_support[i], SeatSupport::Chair(chair_key(building, ordinal))),
                }
            }
        };
        check(&items, &[]);
        items.boxes.insert("cafe_bench".into(), vec![[[-0.5, 0., -0.965], [-0.03, 0.98, 0.965]]]);
        check(&items, &[5, 7]);
        items.boxes.insert("cafe_chair".into(), vec![[[-0.205, 0., -0.254], [0.205, 0.925, 0.214]]]);
        check(&items, &[0, 1, 2, 3, 4, 5, 6, 7]);
        items.boxes.insert("cafe_stool".into(), vec![[[-0.2414, 0., -0.2429], [0.2414, 0.751, 0.2428]]]);
        check(&items, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        house_settings::test_edit(r#"{
            "object/shop-seats/seat-0": {"interior/item.visible": false},
            "object/shop-seats/seat-2": {"interior/item.x": 1.5},
            "object/shop-seats/seat-3": {"interior/item.turn": 0},
            "object/shop-seats/bench": {"interior/item.visible": false}
        }"#);
        check(&items, &[1, 4, 6, 8, 9]);
        house_settings::test_edit(r#"{"object/shop-seats/bench": {"interior/item.y": 3.5}}"#);
        check(&items, &[0, 1, 2, 3, 4, 6, 8, 9]);
        house_settings::test_edit("{}");
    }

    #[test]
    fn only_individually_placed_chairs_move_and_stools_support_their_occupants() {
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let mut record = eo_sim::cafe::CafeRecord::parse(include_str!("../../../public/data/interiors/cafe-01.json")).unwrap();
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        let mut pose = pose(false);
        pose.width = plan.front_width_m;
        let placing = crate::shops::placing(plan, &pose);
        let layout = record.layout("shop-test", &plan.id, &placing);
        items.assign_seats(plan, "shop-test", &pose, &mut record, &layout.slots);
        assert!(record.seat_support.iter().all(|s| *s == SeatSupport::Fixed));
        items.boxes.insert("cafe_chair".into(), vec![[[-0.205, 0., -0.254], [0.205, 0.925, 0.214]]]);
        items.boxes.insert("cafe_stool".into(), vec![[[-0.2414, 0., -0.2429], [0.2414, 0.751, 0.2428]]]);
        items.assign_seats(plan, "shop-test", &pose, &mut record, &layout.slots);
        for (i, support) in record.seat_support.iter().enumerate() {
            match i {
                0..=4 | 6 => assert_eq!(*support, SeatSupport::Chair(chair_key("shop-test", i))),
                5 | 7 => assert_eq!(*support, SeatSupport::Fixed),
                _ => {
                    let SeatSupport::Footrest { height_m, radius_m } = *support else { panic!("{i}: {support:?}") };
                    assert!((height_m - 3.295).abs() < 0.001 && (radius_m - 0.2414).abs() < 0.001);
                }
            }
        }
        assert_ne!(chair_key("shop-test", 0), chair_key("shop-elsewhere", 0));
    }

    #[test]
    fn a_placement_stands_where_the_pose_puts_it_and_its_mesh_is_never_mirrored() {
        let plan = plan();
        let p = &plan.placements[0];
        for mirror in [false, true] {
            let pose = pose(mirror);
            let (linear, at) = item_transform(&unit_state(&plan), p, &pose);
            assert!((linear.determinant() - 1.0).abs() < 1e-5, "mirror {mirror}: {linear:?}");
            // a point of the item: its x runs the other way in a mirrored plan
            let v = Vec3::new(0.3, 0.5, 0.2);
            let x = if mirror { -0.3 } else { 0.3 };
            let want = DVec3::from_array(pose.to_world(0, p.frame().apply([x, -0.2, 0.5]))).as_vec3();
            assert!((linear * v + at).distance(want) < 1e-4, "mirror {mirror}");
        }
    }

    #[test]
    fn a_name_is_the_buildings_record_and_the_plans_id_whatever_the_list_order() {
        let plan = plan();
        let names = |records: &[&str]| -> BTreeSet<String> {
            records.iter().flat_map(|b| plan.placements.iter().map(move |p| thing_name(b, &p.id))).collect()
        };
        let two = names(&["sf-building-1", "sf-building-2"]);
        assert_eq!(two.len(), 4, "two houses of one plan");
        assert_eq!(two, names(&["sf-building-2", "sf-building-1"]));
        assert!(two.contains("sf-building-2/mug"));
    }

    #[test]
    fn nothing_is_read_or_registered_without_a_fixed_plan_in_play() {
        let mut stretched = plan();
        stretched.fixed = false;
        let mut asked_only = plan();
        asked_only.opt_in = true;
        let mut materials = MaterialTable::new();
        let before = materials.gpu.len();
        assert!(HouseItems::load(Path::new("/no/such/place"), &[stretched, asked_only], None, &mut materials).is_none());
        assert_eq!(materials.gpu.len(), before);
    }

    #[test]
    fn four_small_sets_share_a_layer_and_a_tiling_one_keeps_its_own() {
        use eo_assets::park_models::DecodedImage;
        let mut materials = MaterialTable::new();
        let mut lib = Uv0HeroLibrary::new("items/");
        for (n, key) in ["a", "b", "c", "d", "tiled"].into_iter().enumerate() {
            let mut m = mesh([1.0, 1.0, 1.0]);
            m.materials[0].albedo = Some(DecodedImage { width: 2, height: 2, rgba: [n as u8 * 40, 0, 0, 255].repeat(4) });
            m.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, if key == "tiled" { 3.0 } else { 1.0 }]];
            lib.insert_mesh(key, m, false, &mut materials);
        }
        let packs = lib.pack_quarters(&mut materials);
        assert_eq!((packs.len(), packs[0].rows.len(), lib.texture_layer_count()), (1, 4, 2));
        let uv = lib.get("d").expect("d").mesh.uvs[2];
        assert_eq!(uv, eo_render::authored::quarter_uv(3, [1.0, 1.0]));
        assert!(uv[0] < 1.0 && uv[0] > 0.99, "{uv:?}");
        assert_eq!(lib.get("tiled").expect("tiled").mesh.uvs[2], [1.0, 3.0]);
        let row = &materials.names[lib.get("a").expect("a").materials[0] as usize];
        assert!(row.starts_with("items/pack0|pack|items/a/"), "{row}");
    }

    fn at(building: u32, metres: f64) -> Candidate {
        Candidate { building, metres, faced: false }
    }

    #[test]
    fn houses_load_near_drop_far_and_two_at_most() {
        let pick = |held: &[u32], near: &[Candidate]| choose(held, near, true);
        assert_eq!(pick(&[], &[at(1, LOAD_M + 1.0)]), Vec::<u32>::new());
        assert_eq!(pick(&[1], &[at(1, LOAD_M + 1.0)]), vec![1]);
        assert_eq!(pick(&[1], &[at(1, DROP_M + 0.1)]), Vec::<u32>::new());
        assert_eq!(pick(&[], &[at(1, 9.0), at(2, 3.0), at(3, 6.0)]), vec![2, 3]);
        // a held house is not swapped for one barely nearer, and is for a clearly nearer one
        assert_eq!(pick(&[1, 2], &[at(1, 3.0), at(2, 9.0), at(3, 6.0)]), vec![1, 2]);
        assert_eq!(pick(&[1, 2], &[at(1, 3.0), at(2, 12.0), at(3, 6.0)]), vec![1, 3]);
        // faced before unfaced, stood in before all, nothing new at speed
        let faced = Candidate { faced: true, ..at(3, 9.0) };
        assert_eq!(pick(&[], &[at(1, 7.0), at(2, 8.0), faced]), vec![3, 1]);
        assert_eq!(pick(&[1, 2], &[at(1, 3.0), at(2, 3.0), at(3, 0.0)]), vec![3, 1]);
        assert_eq!(choose(&[1], &[at(1, 9.0), at(2, 1.0)], false), vec![1]);
    }

    #[test]
    fn a_part_takes_its_own_nodes_vertices_and_the_rest_merge_by_room() {
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        let plan = plan();
        let mesh = items.build(&plan, "a", &pose(false), &materials);
        assert_eq!((mesh.vertices.len(), mesh.indices.len()), (9, 9));
        // the cup has a material of its own; the cabinet's body and door share one
        assert_eq!(mesh.objects.len(), 2);
        let [(part, node, first, count)] = &mesh.parts[..] else { panic!("{:?}", mesh.parts) };
        assert_eq!((part.as_str(), *node, *count), ("leaf", 0, 3));
        let (linear, at) = item_transform(&unit_state(&plan), &plan.placements[0], &pose(false));
        let corner = linear * Vec3::new(0.5, 0.8, 0.0) + at;
        assert!(Vec3::from(mesh.vertices[*first as usize + 1].pos).distance(corner) < 1e-4);
    }

    #[test]
    fn a_groups_coarser_ranges_take_each_items_own_with_the_largest_error() {
        use eo_props::model_lods::Level;
        let level = |error_m: f32, n: u32| Level { error_m, indices: (0..n).collect() };
        let fine: Levels = [level(0.001, 60), level(0.002, 30), Level::default(), level(0.02, 3)];
        let coarse: Levels = [Level::default(), level(0.004, 27), Level::default(), Level::default()];
        let member = |full, base, levels| Member { full, base, levels };
        let members = [member(0..90, 0, Some(&fine)), member(90..180, 100, Some(&coarse)), member(180..210, 200, None)];
        let mut indices: Vec<u32> = (0..210).collect();
        let ranges = group_levels(&members, &mut indices);
        // the first saves too little (180 of 210), the third nothing
        assert_eq!(ranges, [(0, 0, 0.0), (210, 87, 0.004), (0, 0, 0.0), (297, 60, 0.02)]);
        let second: Vec<u32> = (0..30).chain(100..127).chain(180..210).collect();
        assert_eq!(indices[210..297], second);
        assert_eq!(indices[..210], (0..210).collect::<Vec<u32>>()[..], "the full mesh stays");
        // nothing to take: nothing added
        let before = indices.len();
        assert_eq!(group_levels(&members[2..], &mut indices), Ranges::default());
        assert_eq!(indices.len(), before);
    }

    #[test]
    fn a_house_without_the_switch_has_no_levels_and_with_them_the_same_mesh() {
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        let plan = plan();
        let plain = items.build(&plan, "a", &pose(false), &materials);
        assert!(plain.levels.iter().all(|l| *l == Ranges::default()));
        // the cup with a made-up list of two of its three indices
        let list = |indices: Vec<u32>| eo_props::model_lods::Level { error_m: 0.003, indices };
        items.levels.insert("cup".into(), vec![Some([list(vec![0, 1]), Default::default(), Default::default(), Default::default()])]);
        let mesh = items.build(&plan, "a", &pose(false), &materials);
        assert_eq!(mesh.vertices.len(), plain.vertices.len());
        let own = |m: &HouseMesh, i: usize| {
            let o = &m.objects[i];
            m.indices[o.first_index as usize..(o.first_index + o.index_count) as usize].to_vec()
        };
        let cup = (0..2).find(|&i| mesh.levels[i][0].1 > 0).expect("a level");
        for i in 0..2 {
            assert_eq!(own(&mesh, i), own(&plain, i), "object {i}");
        }
        let (first, count, error) = mesh.levels[cup][0];
        assert_eq!((count, error), (2, 0.003));
        assert_eq!(mesh.indices[first as usize..(first + count) as usize], own(&mesh, cup)[..2]);
    }

    /// Not a check: the triangles the homes' items draw from each distance.
    #[test]
    #[ignore = "requires the household item files (external/household-items)"]
    fn house_item_levels_measure() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let was = model_lods::on();
        model_lods::set_on(true);
        let mut materials = MaterialTable::new();
        // a plan with placed items may be opt-in, so each is asked for by its id
        let asked = eo_kit::house_plans::all().iter().filter(|p| p.fixed).map(|p| p.id.as_str()).collect::<Vec<_>>().join(",");
        let items = HouseItems::load(&root, eo_kit::house_plans::all(), Some(&asked), &mut materials).expect("a home in play");
        model_lods::set_on(was);
        for plan in eo_kit::house_plans::all().iter().filter(|p| items.plan(&p.id).is_some()) {
            let pose = PlanPose { width: plan.front_width_m, shift: 0.0, floors: vec![0.0; plan.levels.len()], ..pose(false) };
            let mesh = items.build(plan, "", &pose, &materials);
            let full: u32 = mesh.objects.iter().map(|o| o.index_count / 3).sum();
            println!("{}: {} objects, {full} triangles, {} indices of {} are levels", plan.id, mesh.objects.len(), mesh.indices.len() - 3 * full as usize, mesh.indices.len());
            // one pixel of 1,080 rows at 60 degrees
            for metres in [0.5f32, 1.0, 1.5, 4.0, 10.0] {
                let allowed = metres * 2.0 * 30f32.to_radians().tan() / 1080.0;
                let drawn = |i: usize| mesh.levels[i].iter().filter(|l| l.1 > 0 && l.2 <= allowed).map(|l| l.1).last().unwrap_or(mesh.objects[i].index_count) / 3;
                println!("  {metres} m ({:.1} mm): {} triangles", allowed * 1000.0, (0..mesh.objects.len()).map(drawn).sum::<u32>());
            }
        }
    }

    #[test]
    fn a_lamps_face_is_apart_and_goes_with_the_lamps_of_its_item() {
        let mut materials = MaterialTable::new();
        let mut items = items(&mut materials);
        let mut globe = mesh([0.1; 3]);
        globe.materials[0].name = "globe:nits".into();
        (globe.materials[0].emissive, globe.materials[0].emissive_strength) = ([1.0; 3], 5000.0);
        items.lib.insert_mesh("globe", globe, false, &mut materials);
        items.boxes.insert("globe".into(), vec![]);
        let mut plan = plan();
        let globes = ["left", "right", "spare"].map(|id| serde_json::from_str(&format!(r#"{{"id":"{id}","asset":"globe","at":[1,2,2],"room":"room"}}"#)).expect("item"));
        plan.placements.extend(globes);
        // the left globe's lamp is its own, the right one's comes by a part of it, the spare has none
        plan.parts[0].placement = Some("right".into());
        plan.lamps = [("a", "left"), ("b", "leaf")]
            .map(|(id, of)| serde_json::from_str(&format!(r#"{{"id":"{id}","at":[1,1,1],"color":[1,1,1],"candela":5,"belongs_to":"{of}"}}"#)).expect("lamp"))
            .into();
        let count = |items: &HouseItems| items.build(&plan, "a", &pose(false), &materials).face_of.iter().flatten().count();
        assert_eq!(count(&items), 0, "no lamp faces known: one object for the three");
        items.unlit = crate::lamp_faces::Unlit::of(&mut materials);
        let mesh = items.build(&plan, "a", &pose(false), &materials);
        let faces: Vec<_> = mesh.objects.iter().zip(&mesh.face_of).filter(|(o, _)| items.unlit.has(o.material)).map(|(_, of)| of.as_deref()).collect();
        assert_eq!(faces, [None, Some("left"), Some("right")]);
        let on = |lamp: &str| items.lamp_lights(&plan, "a", &pose(false), |l| Some(l == lamp)).into_iter().map(|(of, _)| of).collect::<Vec<_>>();
        assert_eq!((on("a"), on("b"), on("")), (vec!["left"], vec!["right"], vec![]));
    }

    #[test]
    fn a_waiting_or_missing_item_is_left_out_with_its_lamp() {
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        let mut plan = plan();
        plan.placements[1].state = WAITING.into();
        plan.placements[0].asset = "items/not_made".into();
        assert!(items.build(&plan, "a", &pose(false), &materials).vertices.is_empty());
        assert!(items.colliders(&plan, "a", &pose(false)).is_empty());
        let lamp = r#"{"id":"glow","at":[1,1,1],"color":[1,1,1],"candela":5,"belongs_to":"mug"}"#;
        plan.lamps = vec![serde_json::from_str(lamp).expect("lamp")];
        assert!(items.lamp_lights(&plan, "a", &pose(false), |_| Some(true)).is_empty());
        assert_eq!(glb_box([-1.0, -2.0, 0.0], [1.0, 3.0, 4.0], true), [[-1.0, 0.0, -3.0], [1.0, 4.0, 2.0]]);
    }

    #[test]
    fn a_body_walks_round_the_cabinet_and_not_the_cup_on_it() {
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        let boxes = items.colliders(&plan(), "a", &pose(true));
        assert_eq!(boxes.len(), 1);
        let h = boxes[0].half;
        assert!((h[0] - 0.5).abs() < 1e-4 && (h[1] - 0.45).abs() < 1e-4 && (h[2] - 0.25).abs() < 1e-4, "{h:?}");
    }

    #[test]
    fn an_outdoor_item_stands_on_the_ground_behind_the_house_or_is_left_out() {
        let mut plan = plan();
        plan.areas = vec![serde_json::from_str(r#"{"id":"yard","from":"back","rect":[0,0,6,20]}"#).expect("area")];
        plan.placements = [("near", 10.0), ("far", 25.0)]
            .map(|(id, y)| {
                serde_json::from_str(&format!(r#"{{"id":"{id}","asset":"cup","at":[1,{y},0.1],"room":"yard"}}"#)).expect("item")
            })
            .into();
        // a house 11 m deep, 2 m deeper than the plan, and another building 5 m behind it
        let ring = [[10.0, 20.0], [16.0, 20.0], [16.0, 9.0], [10.0, 9.0]];
        let open = |_: f64, z: f64| z > 4.0;
        let yard = yard_places(&plan, &pose(false), &ring, &open, &open, &|_, z| z * 0.1, &|_| 0.05);
        assert_eq!(yard.keys().collect::<Vec<_>>(), ["near"]);
        // 1 m behind the real back wall (z = 9), on the ground there, under a floor at 3
        let at = yard["near"];
        assert!((at[1] - 12.0).abs() < 1e-9 && (at[2] - (0.8 - 3.0 + 0.1)).abs() < 1e-9, "{at:?}");
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        items.yards.lock().expect("yards").insert("a".into(), yard);
        assert_eq!(items.build(&plan, "a", &pose(false), &materials).vertices.len(), 3);
        // unread ground: drawn at its plan place only to size the slot, and nothing to walk into
        assert!(items.colliders(&plan, "b", &pose(false)).is_empty());
    }

    #[test]
    fn a_plans_fences_and_plantings_start_at_the_houses_own_back_wall() {
        let mut plan = plan();
        plan.areas = vec![serde_json::from_str(
            r#"{"id":"yard","from":"back","rect":[0,0,6,20],
                "fences":[{"id":"left","a":[0,9],"b":[0,29],"height_m":1.8}],
                "plantings":[{"id":"grass","outline":[[1,10],[2,10],[2,11]],"plants":[["poa",1]],"cover":0.4}],
                "ground":[{"id":"slab","kind":"paving","outline":[[0,9],[6,9],[6,12]]},{"id":"bed","kind":"soil","outline":[[0,12],[6,12],[6,13]]}]}"#,
        )
        .expect("area")];
        // a house 11 m deep, 2 m deeper than the 9 m plan
        let ring = [[10.0, 20.0], [16.0, 20.0], [16.0, 9.0], [10.0, 9.0]];
        let (fences, planted, shapes) = yard_ground(&plan, "a", &pose(false), &ring);
        let near = |p: [f64; 2], x: f64, z: f64| assert!((p[0] - x).abs() < 1e-9 && (p[1] - z).abs() < 1e-9, "{p:?}");
        near(fences[0].fence.a, 10.2, 9.0);
        near(fences[0].fence.b, 10.2, -11.0);
        assert_eq!(planted[0].id, "a/grass");
        near(planted[0].outline[0], 11.2, 8.0);
        near(shapes[0].outline[2], 16.2, 6.0);
        assert_eq!(shapes.iter().map(|s| (s.class, s.bare)).collect::<Vec<_>>(), [(eo_props::yards::PAVING, false), (eo_props::yards::PLANTING, true)]);
    }

    #[test]
    fn the_walk_in_yards_plantings_are_ones_the_ground_plants_take() {
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "walk-in-stucco-home").expect("plan");
        let ring = [[10.0, 20.0], [17.4, 20.0], [17.4, 5.7], [10.0, 5.7]];
        let (fences, planted, shapes) = yard_ground(plan, "a", &pose(false), &ring);
        assert_eq!((fences.len(), planted.len()), (5, 8));
        let ground = PlanMap::of(&shapes).expect("ground").map.areas();
        assert!([1, 2, 3].iter().all(|&c| ground[c] > 10.0), "lawn, soil and paving: {ground:?}");
        ground_plants::areas::check(&planted).expect("plantings");
    }

    #[test]
    fn an_edit_moves_one_item_in_one_building_and_clearing_it_restores_the_plan() {
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        let plan = plan();
        let made = |b: &str| items.build(&plan, b, &pose(false), &materials).vertices.iter().map(|v| v.pos).collect::<Vec<_>>();
        let own = made("a");
        house_settings::test_edit(r#"{"object/a/mug": {"interior/item.x": 3.0, "interior/item.turn": 90}}"#);
        let mug = resolve("a/mug", Thing::Item(&plan.placements[1]));
        assert_eq!((mug.at, mug.yaw_deg), ([3.0, 2.0, 0.9], 90.0));
        assert_eq!(resolve("a/unit", Thing::Item(&plan.placements[0])), State { at: [1.0, 2.0, 0.0], yaw_deg: 30.0, visible: true, ..State::default() });
        assert_ne!(made("a"), own);
        assert_eq!(made("b"), own, "the same item in another building stays");
        house_settings::test_edit(r#"{"object/a/mug": {"interior/item.visible": false}}"#);
        assert_eq!(made("a").len(), own.len() - 3);
        house_settings::test_edit("{}");
        assert_eq!(made("a"), own);
    }

    #[test]
    fn a_lamp_edit_reaches_the_lamp_list() {
        let mut materials = MaterialTable::new();
        let items = items(&mut materials);
        let mut plan = plan();
        let lamp = r#"{"id":"glow","at":[1,1,1],"color":[1,1,1],"candela":5,"belongs_to":"mug"}"#;
        plan.lamps = vec![serde_json::from_str(lamp).expect("lamp")];
        let lights = |b: &str| items.lamp_lights(&plan, b, &pose(false), |_| None);
        let own = lights("a");
        house_settings::test_edit(r#"{"object/a/mug": {"interior/item.lamp_intensity": 40, "interior/item.lamp_colour": 2000, "interior/item.z": 1.9}}"#);
        let edited = lights("a");
        assert_eq!(edited[0].1.candela, 40.0);
        assert!(edited[0].1.colour[2] < edited[0].1.colour[0]);
        assert!((edited[0].1.pos[1] - own[0].1.pos[1] - 1.0).abs() < 1e-5, "the lamp goes with its item");
        assert_eq!(lights("b"), own);
        house_settings::test_edit(r#"{"object/a/glow": {"interior/item.lamp_on": false}}"#);
        assert!(lights("a").is_empty());
        house_settings::test_edit("{}");
        assert_eq!(lights("a"), own);
    }

    #[test]
    fn an_id_the_plans_do_not_have_is_refused_with_a_reason() {
        let mut plan = plan();
        let lamp = r#"{"id":"glow","at":[1,1,1],"color":[1,1,1],"candela":5,"belongs_to":"mug"}"#;
        plan.lamps = vec![serde_json::from_str(lamp).expect("lamp")];
        let check = |scope: &str, name: &str| house_settings::check_in(std::slice::from_ref(&plan), scope, name);
        for (scope, name) in [("object/a/mug", "interior/item.x"), ("object/a/leaf", "interior/item.open"), ("object/a/unit", "interior/item.open"), ("object/a/glow", "interior/item.lamp_on"), ("building/a", "interior/item.visible")] {
            assert!(check(scope, name).is_ok(), "{scope} {name}");
        }
        for (scope, name) in [("object/a/nothing", "interior/item.x"), ("object/mug", "interior/item.x"), ("object/a/mug", "interior/item.open"), ("object/a/leaf", "interior/door.open"), ("asset/items/sofa", "interior/item.visible")] {
            let e = check(scope, name).expect_err(scope);
            assert!(e.to_string().contains(scope), "{e}");
        }
    }
}
