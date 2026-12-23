//! (`--house-plans`) The items a walk-in house's plan places (`placements`), from the shared item
//! library `public/assets/items/<asset>/`: each house's items are one more streamed model, posed
//! on a worker thread into a fixed slot of the model arenas, for at most `HOUSES` houses at once.
//! With no plan in play that places items, nothing here is read or reserved.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use eo_kit::house_plans::{HousePlan, Moved, PlanLamp, Placement};
use eo_player::solids::SolidBox;
use eo_render::Renderer;
use eo_render::authored::{ArenaBase, AuthoredSet, MaterialTable, Uv0HeroLibrary, Uv0HeroStats};
use eo_render::enterable::PlanPose;
use eo_render::scene::{GpuObject, ObjectKind, Scene, Vertex};
use eo_render::shop_lights::{GpuShopLight, INTERIOR_TUBE_Y_KIND, interior_practical};
use eo_render::upload::{Data, Job, Target, UploadQueue, Write};
use eo_render::wgpu;
use glam::{DQuat, DVec3, Mat3, Vec3};

use crate::cc0_runtime::GlbUv4kSpec;
use crate::house_furnishings::DynamicVertSpan;
use crate::house_interact::HouseInteraction;
use crate::kit_doors::KitDoors;

const ITEMS_DIR: &str = "public/assets/items";
/// Houses whose items are drawn at once.
pub const HOUSES: usize = 2;
/// A house's items load this close to it, and go once it is farther than `DROP_M`
/// (under `kit_doors`' look distance, so the house is still planned).
const LOAD_M: f64 = 16.0;
const DROP_M: f64 = 22.0;
/// A house already held counts as this much nearer, so two at a like distance do not swap.
const KEEP_M: f64 = 2.0;
/// Upload tag, with the slot's number (no other stream uses bit 55).
const TAG_ITEMS: u64 = 1 << 55;
/// How far a moving part's room is widened for culling.
const PART_REACH_M: f32 = 0.6;
/// A lamp's reach: the plan gives none.
const LAMP_REACH_M: f32 = 6.0;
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

/// What the plan says of a thing; a lamp with whether it is on as worked in the house.
pub enum Thing<'a> {
    Item(&'a Placement),
    Lamp(&'a PlanLamp, bool),
    Part,
}

/// The one place a thing's pose and state are decided, and everything reads them here.
/// Today the plan's own values; the shared live settings will answer by `name` first.
pub fn resolve(_name: &str, thing: Thing) -> State {
    let base = State { visible: true, ..State::default() };
    match thing {
        Thing::Item(p) => State { at: p.at, yaw_deg: p.yaw_deg, pitch_deg: p.pitch_deg, roll_deg: p.roll_deg, ..base },
        Thing::Lamp(l, on) => State { at: l.at, on, candela: l.candela, color: l.color, ..base },
        Thing::Part => base,
    }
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
    pub uv4k_specs: Vec<GlbUv4kSpec>,
}

/// The plans that can be taken in this run and place items.
pub fn in_play<'a>(plans: &'a [HousePlan], asked: Option<&str>) -> Vec<&'a HousePlan> {
    plans.iter().filter(|p| p.fixed && !p.placements.is_empty() && (!p.opt_in || asked == Some(p.id.as_str()))).collect()
}

fn asset_id(asset: &str) -> Option<&str> {
    let id = asset.strip_prefix("items/").unwrap_or(asset);
    (!id.is_empty() && !id.contains(['/', '\\', '.'])).then_some(id)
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

/// The houses to hold, nearest first: `near` is (building, metres from it).
fn choose(held: &[u32], near: &[(u32, f64)]) -> Vec<u32> {
    let mut ranked: Vec<(f64, u32)> = near
        .iter()
        .filter_map(|&(b, d)| {
            let kept = held.contains(&b);
            (d <= if kept { DROP_M } else { LOAD_M }).then_some((if kept { d - KEEP_M } else { d }, b))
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

impl HouseItems {
    /// Reads the assets the plans in play place, and only those; None (and nothing read or
    /// registered) without such a plan.
    pub fn load(repo_root: &Path, plans: &[HousePlan], asked: Option<&str>, materials: &mut MaterialTable) -> Option<Self> {
        let plans = in_play(plans, asked);
        if plans.is_empty() {
            return None;
        }
        let mut items = Self {
            lib: Uv0HeroLibrary::new("items/"),
            nodes: BTreeMap::new(),
            boxes: BTreeMap::new(),
            plans: plans.iter().map(|p| p.id.clone()).collect(),
            capacity: Capacity::default(),
            uv4k_specs: vec![],
        };
        let placed = || plans.iter().flat_map(|p| &p.placements);
        let assets: BTreeSet<&str> = placed().filter(|p| p.state != WAITING).filter_map(|p| asset_id(&p.asset)).collect();
        let waiting: BTreeSet<&str> = placed().filter(|p| p.state == WAITING).map(|p| p.asset.as_str()).collect();
        for asset in waiting {
            eprintln!("house items: '{asset}' is waiting; left out");
        }
        for asset in assets {
            items.load_asset(repo_root, asset, &plans, materials);
        }
        items.lib.drop_images();
        if items.lib.is_empty() {
            return None;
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

    fn load_asset(&mut self, repo_root: &Path, asset: &str, plans: &[&HousePlan], materials: &mut MaterialTable) {
        let rel = format!("{ITEMS_DIR}/{asset}/{asset}.provenance.json");
        let json = |path: &str| std::fs::read(repo_root.join(path)).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let Some(prov) = json(&rel) else {
            eprintln!("house items: {rel} unreadable; '{asset}' is left out");
            return;
        };
        let Some(entries) = prov.get("assets").and_then(|v| v.as_object()) else { return };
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
        // the whole model where no part moves it, the split ones where one does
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
        for key in &keys {
            let Some(entry) = entries.get(key) else { continue };
            let text = |k: &str| entry.get(k).and_then(|v| v.as_str());
            let (Some(path), Some(sha), Some(len)) = (text("path"), text("sha256"), entry.get("bytes").and_then(|v| v.as_u64())) else { continue };
            let thin = entry.get("thinSheet").and_then(|v| v.as_bool()).unwrap_or(false);
            match eo_assets::park_models::load_glb_verified(&repo_root.join(path), len, sha) {
                Ok(mesh) if !mesh.positions.is_empty() => {
                    self.lib.insert_mesh(key.clone(), mesh, thin, materials);
                }
                Ok(_) => eprintln!("house items: '{key}' is empty; left out"),
                Err(e) => eprintln!("house items: '{key}' left out ({e:#})"),
            }
        }
        let loaded: Vec<&String> = keys.iter().filter(|k| self.lib.get(k).is_some()).collect();
        let Some(&first) = loaded.first() else { return };
        for key in &loaded[1..] {
            self.lib.share_materials(first, key);
        }
        // specs compare the source images: before `drop_images`
        self.uv4k_specs.extend(crate::house_furnishings::hero_uv4k_specs(repo_root, &rel, "item", &self.lib, materials));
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
        if boxes.is_empty() {
            let meshes = loaded.iter().filter_map(|k| self.lib.get(k)).map(|a| (a.mesh.min, a.mesh.max));
            let all = meshes.reduce(|a, b| (std::array::from_fn(|i| a.0[i].min(b.0[i])), std::array::from_fn(|i| a.1[i].max(b.1[i]))));
            boxes.extend(all.map(|(lo, hi)| [lo.map(f64::from), hi.map(f64::from)]));
        }
        self.boxes.insert(asset.to_string(), boxes);
        self.nodes.insert(asset.to_string(), nodes);
    }

    /// Whether this placement's item is there to draw.
    fn present(&self, p: &Placement) -> bool {
        p.state != WAITING && asset_id(&p.asset).is_some_and(|a| self.boxes.contains_key(a))
    }

    /// The plan of this id, if it places items in this run.
    pub fn plan(&self, id: &str) -> Option<&'static HousePlan> {
        if !self.plans.contains(id) {
            return None;
        }
        eo_kit::house_plans::all().iter().find(|p| p.id == id)
    }

    fn draws<'a>(&self, plan: &'a HousePlan) -> Vec<Draw<'a>> {
        let mut out = vec![];
        for placement in plan.placements.iter().filter(|p| self.present(p)) {
            let Some(asset) = asset_id(&placement.asset) else { continue };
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

    /// One house's items posed in the world, one object per room and material.
    pub fn build(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose, materials: &MaterialTable) -> HouseMesh {
        struct Group {
            indices: Vec<u32>,
            min: Vec3,
            max: Vec3,
        }
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut stats = Uv0HeroStats::default();
        let mut groups: BTreeMap<(usize, &str, u32, u32), Group> = BTreeMap::new();
        let mut parts = vec![];
        for d in self.draws(plan) {
            let state = resolve(&thing_name(building_id, &d.placement.id), Thing::Item(d.placement));
            if !state.visible {
                continue;
            }
            let (linear, at) = item_transform(&state, d.placement, pose);
            let (first_vertex, first_object) = (scene.vertices.len(), scene.objects.len());
            if !self.lib.append_instance_transform(&mut scene, materials, &d.key, linear, at, ObjectKind::Model, &mut stats) {
                continue;
            }
            let reach = Vec3::splat(if d.moving { PART_REACH_M } else { 0.0 });
            for o in &scene.objects[first_object..] {
                let key = (d.placement.level, d.placement.room.as_str(), o.material, o.kind);
                let g = groups.entry(key).or_insert_with(|| Group { indices: vec![], min: Vec3::MAX, max: Vec3::MIN });
                let range = o.first_index as usize..(o.first_index + o.index_count) as usize;
                g.indices.extend(scene.indices[range].iter().map(|i| i + o.base_vertex as u32));
                g.min = g.min.min(Vec3::from(o.min) - reach);
                g.max = g.max.max(Vec3::from(o.max) + reach);
            }
            if let Some((part, node)) = d.part {
                parts.push((part.to_string(), node, first_vertex as u32, (scene.vertices.len() - first_vertex) as u32));
            }
        }
        let (mut indices, mut objects) = (vec![], vec![]);
        for ((_, _, material, kind), g) in groups {
            let mut o = GpuObject::new(ObjectKind::Model, g.min.to_array(), g.max.to_array(), indices.len() as u32, g.indices.len() as u32, 0);
            o.material = material;
            o.kind = kind;
            indices.extend(g.indices);
            objects.push(o);
        }
        HouseMesh { vertices: scene.vertices, indices, objects, parts }
    }

    /// The boxes a body walks round: one per box of each item's JSON.
    pub fn colliders(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose) -> Vec<SolidBox> {
        let mut out = vec![];
        for p in plan.placements.iter().filter(|p| self.present(p)) {
            let Some(boxes) = asset_id(&p.asset).and_then(|a| self.boxes.get(a)) else { continue };
            let state = resolve(&thing_name(building_id, &p.id), Thing::Item(p));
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
            if top - bottom < FLAT_M || (top - bottom < LOW_M && state.at[2] > FLAT_M) {
                continue;
            }
            out.extend(solids.iter().map(|&(lo, hi)| SolidBox {
                center: (turn * ((lo + hi) * 0.5)).to_array(),
                half: ((hi - lo) * 0.5).to_array(),
                yaw,
                support: false,
            }));
        }
        out
    }

    /// The plan's lamps that are on; `worked` is None where no one has worked one by hand.
    /// A lamp whose item is not there gives no light.
    fn lamp_lights(&self, plan: &HousePlan, building_id: &str, pose: &PlanPose, worked: impl Fn(&str) -> Option<bool>) -> Vec<GpuShopLight> {
        plan.lamps
            .iter()
            .filter(|l| plan.placements.iter().find(|p| p.id == l.belongs_to).is_none_or(|p| self.present(p)))
            .filter_map(|l| {
                let on = worked(&l.id).unwrap_or_else(|| !plan.parts.iter().any(|p| p.drives.contains(&l.id)));
                let s = resolve(&thing_name(building_id, &l.id), Thing::Lamp(l, on));
                if !(s.on && s.visible) {
                    return None;
                }
                let at = DVec3::from_array(pose.to_world(l.level, s.at)).as_vec3().to_array();
                let colour = s.color.map(|c| c as f32);
                Some(interior_practical(at, [0.0, -1.0, 0.0], colour, s.candela as f32, LAMP_REACH_M, l.radius_m as f32, INTERIOR_TUBE_Y_KIND, false))
            })
            .collect()
    }
}

struct Held {
    building: u32,
    id: String,
    plan: &'static HousePlan,
    pose: PlanPose,
    /// The worker's mesh, until it arrives.
    mesh_rx: Option<Receiver<HouseMesh>>,
    parts: Vec<PartMesh>,
    resident: bool,
    /// Something of it changed since its mesh was built.
    stale: bool,
}

struct Near {
    building: u32,
    id: String,
    metres: f64,
    plan: &'static HousePlan,
    pose: PlanPose,
    /// The lamps' states worked by hand.
    lamps: BTreeMap<String, bool>,
}

/// The houses' items on the GPU.
pub struct ItemStream {
    items: Arc<HouseItems>,
    base: ArenaBase,
    near: Vec<Near>,
    slots: [Option<Held>; HOUSES],
    lights: Vec<GpuShopLight>,
}

impl ItemStream {
    pub fn new(items: Arc<HouseItems>, base: ArenaBase) -> Self {
        Self { items, base, near: vec![], slots: std::array::from_fn(|_| None), lights: vec![] }
    }

    /// A house's mesh is still being built or uploaded.
    pub fn busy(&self) -> bool {
        self.slots.iter().flatten().any(|h| !h.resident || h.stale || h.mesh_rx.is_some())
    }

    pub fn lights(&self) -> &[GpuShopLight] {
        &self.lights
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

    fn object_offset(&self, slot: usize) -> u64 {
        (self.base.object as usize + slot * self.items.capacity.objects as usize) as u64 * std::mem::size_of::<GpuObject>() as u64
    }

    /// Cancels a slot's upload and empties its objects.
    fn clear(&self, slot: usize, renderer: &Renderer, queue: &wgpu::Queue, uploads: &mut UploadQueue) {
        uploads.cancel(|tag| tag != TAG_ITEMS | slot as u64);
        let empty = vec![placeholder(); self.items.capacity.objects as usize];
        renderer.write(queue, Target::Object, self.object_offset(slot), bytemuck::cast_slice(&empty));
    }

    fn start(&self, h: &mut Held, authored: &Arc<AuthoredSet>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (items, authored, plan, id, pose) = (self.items.clone(), authored.clone(), h.plan, h.id.clone(), h.pose.clone());
        std::thread::spawn(move || {
            eo_render::hitch::worker_started();
            let _ = tx.send(items.build(plan, &id, &pose, &authored.materials));
        });
        h.mesh_rx = Some(rx);
        h.stale = false;
    }

    /// Drops the houses left behind, starts the nearer ones and queues the meshes that
    /// arrived. True when the lamps' lights changed.
    pub fn pump(&mut self, renderer: &Renderer, queue: &wgpu::Queue, authored: &Arc<AuthoredSet>, uploads: &mut UploadQueue) -> bool {
        let held: Vec<u32> = self.slots.iter().flatten().map(|h| h.building).collect();
        let near: Vec<(u32, f64)> = self.near.iter().map(|n| (n.building, n.metres)).collect();
        let want = choose(&held, &near);
        let cap = self.items.capacity;
        for k in 0..HOUSES {
            if self.slots[k].as_ref().is_some_and(|h| !want.contains(&h.building)) {
                self.clear(k, renderer, queue, uploads);
                self.slots[k] = None;
            }
        }
        for &building in &want {
            if self.slots.iter().flatten().any(|h| h.building == building) {
                continue;
            }
            let (Some(k), Some(n)) = (self.slots.iter().position(Option::is_none), self.near.iter().find(|n| n.building == building)) else { continue };
            let mut h = Held { building, id: n.id.clone(), plan: n.plan, pose: n.pose.clone(), mesh_rx: None, parts: vec![], resident: false, stale: false };
            self.start(&mut h, authored);
            self.slots[k] = Some(h);
        }
        for k in 0..HOUSES {
            let Some(mut h) = self.slots[k].take() else { continue };
            if h.stale {
                self.start(&mut h, authored);
            }
            if let Some(mut mesh) = h.mesh_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
                h.mesh_rx = None;
                // a re-posed house goes blank while its slot is written again
                self.clear(k, renderer, queue, uploads);
                h.parts.clear();
                h.resident = false;
                if mesh.vertices.len() > cap.vertices as usize || mesh.indices.len() > cap.indices as usize || mesh.objects.len() > cap.objects as usize {
                    eprintln!("house items: building {} does not fit its slot; not drawn", h.id);
                    h.resident = true;
                } else {
                    let vertex_at = self.base.vertex + k as u32 * cap.vertices;
                    let index_at = self.base.index + k as u32 * cap.indices;
                    for o in &mut mesh.objects {
                        o.first_index += index_at;
                        o.base_vertex = vertex_at as i32;
                    }
                    mesh.objects.resize(cap.objects as usize, placeholder());
                    for (part, node, first, count) in mesh.parts {
                        let rest = mesh.vertices[first as usize..(first + count) as usize].to_vec();
                        h.parts.push(PartMesh { part, node, span: DynamicVertSpan { vertex_at: vertex_at + first, rest } });
                    }
                    uploads.push(Job::new(
                        TAG_ITEMS | k as u64,
                        vec![
                            Write { target: Target::Vertex, offset: u64::from(vertex_at) * std::mem::size_of::<Vertex>() as u64, data: Data::Vertices(mesh.vertices) },
                            Write { target: Target::Index, offset: u64::from(index_at) * 4, data: Data::Words(mesh.indices) },
                        ],
                        vec![Write { target: Target::Object, offset: self.object_offset(k), data: Data::Objects(mesh.objects) }],
                    ));
                }
            }
            self.slots[k] = Some(h);
        }
        let mut lights = vec![];
        for h in self.slots.iter().flatten().filter(|h| h.resident) {
            let worked = self.near.iter().find(|n| n.building == h.building).map(|n| &n.lamps);
            lights.extend(self.items.lamp_lights(h.plan, &h.id, &h.pose, |id| worked.and_then(|w| w.get(id).copied())));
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

/// Before the models' pump: the houses round the player and their lamps.
pub fn before_pump(stream: Option<&mut ItemStream>, doors: Option<&KitDoors>, hi: Option<&HouseInteraction>, feet: DVec3) {
    let Some(stream) = stream else { return };
    let houses = doors.map(|d| d.item_houses(feet)).unwrap_or_default();
    stream.near = houses
        .into_iter()
        .filter_map(|(e, metres)| {
            let plan = stream.items.plan(e.interior.template?)?;
            let pose = e.interior.plan_pose.clone()?;
            let lamps = plan.lamps.iter().filter_map(|l| Some((l.id.clone(), hi?.plan_lamp_on(e.building, &l.id)?))).collect();
            Some(Near { building: e.building, id: e.id.clone(), metres, plan, pose, lamps })
        })
        .collect();
}

/// After it: the moving parts of the houses now drawn.
pub fn after_pump(stream: Option<&ItemStream>, hi: Option<&mut HouseInteraction>) {
    let (Some(stream), Some(hi)) = (stream, hi) else { return };
    let houses: Vec<(u32, &[PartMesh])> =
        stream.slots.iter().flatten().filter(|h| h.resident).map(|h| (h.building, h.parts.as_slice())).collect();
    hi.sync_item_meshes(&houses);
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
        }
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
    fn nothing_is_read_or_registered_without_a_plan_that_places_items() {
        let mut bare = plan();
        bare.parts.clear();
        bare.placements.clear();
        let mut asked_only = plan();
        asked_only.opt_in = true;
        let mut materials = MaterialTable::new();
        let before = materials.gpu.len();
        assert!(HouseItems::load(Path::new("/no/such/place"), &[bare, asked_only.clone()], None, &mut materials).is_none());
        assert_eq!(materials.gpu.len(), before);
        assert_eq!(in_play(std::slice::from_ref(&asked_only), Some("t")).len(), 1);
    }

    #[test]
    fn houses_load_near_drop_far_and_two_at_most() {
        assert_eq!(choose(&[], &[(1, LOAD_M + 1.0)]), Vec::<u32>::new());
        assert_eq!(choose(&[1], &[(1, LOAD_M + 1.0)]), vec![1]);
        assert_eq!(choose(&[1], &[(1, DROP_M + 0.1)]), Vec::<u32>::new());
        assert_eq!(choose(&[], &[(1, 9.0), (2, 3.0), (3, 6.0)]), vec![2, 3]);
        // a held house is not swapped for one barely nearer, and is for a clearly nearer one
        assert_eq!(choose(&[1, 2], &[(1, 3.0), (2, 8.0), (3, 7.0)]), vec![1, 2]);
        assert_eq!(choose(&[1, 2], &[(1, 3.0), (2, 12.0), (3, 7.0)]), vec![1, 3]);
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
}
