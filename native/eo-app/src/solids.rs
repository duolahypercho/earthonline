//! Play's drawn solids (eo-player solids.rs): what the world draws besides the
//! ground, the street and the record prisms, as the collision world meets it.
//!
//! * the landmarks' meshes as drawn (`landmark_solids`, eo-landmarks
//!   `LandmarkSet::solid_meshes`: not paving, moving parts, water, wires or
//!   leaves), less Golden Gate Park's own structures (its ground, bridges and
//!   interiors are the park's collision, park.rs `ParkGround`);
//! * the records a landmark draws lose their prism where its own walls stand
//!   over their footprint (`drop_claimed_prisms`);
//! * the kit (`KitSolids`, late: the planner's city is built beside the load):
//!   each building's prism from its drawn floor to its roof top, and the near
//!   rung's parts and clutter the prism does not hold (out of the footprint or
//!   over its top, eo-player `KitPrism`) as whole boxes (a stoop's treads and
//!   steps support a body; the rest are walls);
//! * the props (`props.rs` `PropSolids`, late: built with the renderer's
//!   library), through `prop_slot`; the parked cars only without the contact
//!   traffic, whose own bodies are the parked cars near the body
//!   (`parked_car_boxes`).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use eo_props::Model;
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2 as lib2;

use eo_player::solids::{KitPrism, LateSolids, MeshSolids, SOLID_REACH_M, SolidBox, SolidSource, TileSolids};
use eo_player::world::{BuildingSet, TileKey};

/// (play, `--no-street-near-ring` off) The street tiles within the collision
/// ring keep their near packs out of view too (eo-render street.rs
/// `set_collision_ring`): a body never stands on a near street drawn as far
/// strips. Off: near packs in view only, as before.
pub fn street_near_ring() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| street_near_ring_in(std::env::args()))
}

pub fn street_near_ring_in(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    !args.into_iter().any(|a| a.as_ref() == "--no-street-near-ring")
}

/// The late slot the props runtime fills with its solids once its library is
/// built (`props.rs`), shared by every collision world of the process.
pub fn prop_slot() -> &'static LateSolids {
    static SLOT: OnceLock<LateSolids> = OnceLock::new();
    SLOT.get_or_init(LateSolids::new)
}

/// The planner's city on its way to the renderer (`eo_render::kit::spawn_kit_city`), set into
/// `shared` as it passes (for `KitSolids`): the renderer receives it as before.
#[allow(clippy::type_complexity)]
pub fn tee_kit_city(
    rx: std::sync::mpsc::Receiver<Result<(Arc<eo_kit::city::KitCity>, String), String>>,
    shared: Arc<OnceLock<Arc<eo_kit::city::KitCity>>>,
) -> std::sync::mpsc::Receiver<Result<(Arc<eo_kit::city::KitCity>, String), String>> {
    let (tx, out) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("eo-kit-city-tee".into())
        .spawn(move || {
            while let Ok(r) = rx.recv() {
                if let Ok((c, _)) = &r {
                    let _ = shared.set(c.clone());
                }
                if tx.send(r).is_err() {
                    break;
                }
            }
        })
        .expect("spawn kit city tee");
    out
}

/// (`--no-prop-colliders` off) The props' solids: each library model's profile
/// (its level-0 opaque and glass triangles in height bands, `Profile::of`),
/// and per props tile (the collision tile's square, eo-street `STREET_TILE_M`)
/// the boxes of the props and parked cars its cook placed, published by the
/// props workers as they cook (`publish`). A collision tile waits for its
/// props tile (`ready_for`), then cooks again with them.
pub struct PropSolids {
    profiles: Vec<eo_player::solids::Profile>,
    /// (`--breakaway-props`) each model's name in the breakaway table; empty with it off.
    names: HashMap<u32, String>,
    tiles: std::sync::Mutex<HashMap<(i32, i32), Arc<Published>>>,
    /// (`--grown-palms`) solids that stand in a tile without being in its pack, by tile.
    fixed: HashMap<(i32, i32), Vec<GpuPropInstance>>,
}

/// A props tile's solids, and the drawn instances (by their place in the tile's) of each prop
/// that can give way, by its number in `TileSolids::breakables`.
#[derive(Default)]
struct Published {
    solids: TileSolids,
    drawn: Vec<Vec<(u32, GpuPropInstance)>>,
}

/// Models past the catalogue's own that are of one of its kinds, by the kind's name in
/// `eo-player/data/breakaway.json`. A model that is neither here nor in the catalogue holds.
const DRAWN_AS: [(u32, &str); 8] = [
    (Model::SignPost as u32, "signPole"),
    (lib2::OH_CORNER_SIGN, "signPole"),
    (lib2::OH_CABINET, "signalCabinet"),
    (lib2::SIGNAL_POLE_BASE + eo_props::signal_poles::Part::Cabinet as u32, "signalCabinet"),
    (lib2::RECOLOGY_CART_CLUSTER, "wasteCarts"),
    (lib2::SF_GAMEWELL_BOX, "alarmBox"),
    (lib2::SF_AWSS_HYDRANT, "highPressureHydrant"),
    (lib2::SF_BIGBELLY_BIN, "compactorBin"),
];

/// The breakaway table's name for each of a library's `models` that it knows.
fn kind_names(models: u32) -> HashMap<u32, String> {
    let table = eo_player::breakaway::table();
    let catalogue = table.kinds.iter().filter_map(|k| Some((Model::from_furniture_kind(&k.name)? as u32, k.name.clone())));
    let trees = (lib2::TREE_BASE..lib2::TREE_BASE + lib2::MAX_TREE_SPECIES).chain(lib2::arbor_models::ARBOR_BASE..models);
    let others = DRAWN_AS.iter().map(|&(m, name)| (m, name.to_owned()));
    catalogue.chain(trees.map(|m| (m, "tree".to_owned()))).chain(others).collect()
}

/// A sign's plate is drawn apart from its post. It is the post's when it is this near to it (m on
/// the plan): the plates stand at the post's face.
const PLATE_REACH_M: f32 = 0.25;

fn is_plate(model: u32) -> bool {
    model == Model::SignPlate as u32 || (lib2::SIGN_MODEL_BASE..lib2::SIGNAL_POLE_BASE).contains(&model)
}

/// `to` as `from` sees it, both standing: its place and yaw in `from`'s own frame.
fn seen_from(from: &GpuPropInstance, to: &GpuPropInstance) -> ([f64; 3], f64) {
    let d = [0, 1, 2].map(|k| f64::from(to.pos[k]) - f64::from(from.pos[k]));
    let (sin, cos) = f64::from(from.yaw).sin_cos();
    ([d[0] * cos - d[2] * sin, d[1], d[0] * sin + d[2] * cos], f64::from(to.yaw) - f64::from(from.yaw))
}

/// The parked cars get boxes of their own only without the contact traffic
/// (`--no-contact-physics`). With it (play's default) each parked car within
/// a step's reach of the body is a physical car already (agents.rs
/// `parked_target`, eo-player traffic_contact.rs), and a box in the same place
/// would throw that car out of its stall into the lane.
pub fn parked_car_boxes() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::args().any(|a| a == "--no-contact-physics"))
}

/// A prop drawn lower than this (a cover, a pad, a basin's grate) is part of
/// the surface it lies on: the street's collision already carries it.
pub const PROP_MIN_HEIGHT_M: f64 = 0.1;

/// (`--grown-palms`) A grown palm's triangles wholly under this (m at scale 1) are its solid.
pub const PALM_SOLID_M: f32 = 2.2;

impl PropSolids {
    /// The profiles of every model in the library (`lib.models`, level 0).
    pub fn new(lib: &eo_render::props_lib::PropLibrary) -> Self {
        // (`--grown-palms`) the first grown palm's model: a palm is solid as far as its trunk
        // goes over a walker's head, its hanging leaves and crown are not
        let grown = if eo_props::palm_kinds::enabled() { eo_render::props_lib2::grown_palm_base(lib.models.len()) as usize } else { usize::MAX };
        let profiles = lib
            .models
            .iter()
            .enumerate()
            .map(|(id, m)| {
                let Some(gm) = lib.meshes.get(m.meshes[0] as usize).filter(|_| m.meshes[0] != eo_render::props_lib::NONE) else { return Default::default() };
                // opaque, and glass (a shelter's panes): the alpha-tested range (leaves) is no solid
                let ranges = [(gm.first, gm.count), (gm.cut_first, gm.glass_count)];
                let tris = ranges.into_iter().flat_map(|(first, count)| {
                    lib.indices[first as usize..(first + count) as usize].chunks_exact(3).map(move |t| [t[0], t[1], t[2]].map(|i| lib.vertices[(gm.base_vertex + i as i32) as usize].pos))
                });
                let trunk = |t: &[[f32; 3]; 3]| {
                    // the trunk's and the boss's triangles alone: the leaves are a leaf material
                    id < grown || t.iter().all(|p| p[1] < PALM_SOLID_M)
                };
                eo_player::solids::Profile::of(tris.filter(trunk))
            })
            .collect();
        let names = if eo_player::breakaway::breakaway_props() { kind_names(lib.models.len() as u32) } else { HashMap::new() };
        Self { profiles, names, tiles: Default::default(), fixed: HashMap::new() }
    }

    /// (`--grown-palms`) Instances drawn from a block of their own (the corridor's palms):
    /// each is solid in the tile it stands in, and none can give way. Before any publish.
    pub fn stand(&mut self, instances: impl Iterator<Item = GpuPropInstance>) {
        for i in instances {
            self.fixed.entry(eo_street::tile_key(i.pos[0] as f64, i.pos[2] as f64)).or_default().push(i);
        }
    }

    /// Models with a profile (some solid level-0 triangles).
    pub fn solid_models(&self) -> usize {
        self.profiles.iter().filter(|p| !p.boxes.is_empty()).count()
    }

    /// Publish props tile `key`'s solids from its cook: each instance's profile
    /// boxes up to a walker's reach over the street (`ground`), and (without the
    /// contact traffic, `parked_car_boxes`) each parked car (its body centre
    /// `pos`, datum `y`, `yaw`, `dims` length, width, height) a box of its
    /// body. A prop drawn wholly over that reach (a signal's head, a sign on
    /// its pole) gives none.
    pub fn publish(&self, key: (i32, i32), instances: &[eo_render::props::GpuPropInstance], cars: impl Iterator<Item = ([f64; 3], f64, f64, [f64; 3])>, ground: impl Fn(f64, f64) -> f64) {
        let mut out = Published::default();
        let plates = self.plates(instances);
        let solid = |i: &GpuPropInstance| self.profiles.get(i.model as usize).filter(|p| !p.boxes.is_empty());
        for (n, i) in instances.iter().enumerate() {
            let Some(profile) = solid(i).filter(|_| !plates.values().flatten().any(|p| *p == n)) else { continue };
            let pos = i.pos.map(f64::from);
            let top = ground(pos[0], pos[2]) + SOLID_REACH_M;
            let Some(name) = self.names.get(&i.model) else {
                eo_player::solids::profile_boxes(profile, pos, i.yaw as f64, i.scale, top, PROP_MIN_HEIGHT_M, &mut out.solids.boxes);
                continue;
            };
            // it and its plates, standing, and whole in its own frame
            let parts: Vec<usize> = std::iter::once(n).chain(plates.get(&n).into_iter().flatten().copied()).collect();
            let mut standing = vec![];
            for p in parts.iter().map(|&p| &instances[p]) {
                let Some(profile) = solid(p) else { continue };
                eo_player::solids::profile_boxes(profile, p.pos.map(f64::from), p.yaw as f64, p.scale, top, PROP_MIN_HEIGHT_M, &mut standing);
            }
            let whole = || {
                let mut whole = vec![];
                for p in parts.iter().map(|&p| &instances[p]) {
                    let (at, yaw) = seen_from(i, p);
                    let Some(profile) = solid(p) else { continue };
                    eo_player::solids::profile_boxes(profile, at, yaw, p.scale, f64::INFINITY, 0.0, &mut whole);
                }
                whole
            };
            out.solids.add_object(name, out.drawn.len() as u32, pos, i.yaw as f64, standing, whole);
            if out.solids.breakables.len() > out.drawn.len() {
                out.drawn.push(parts.iter().map(|&p| (p as u32, instances[p])).collect());
            }
        }
        for i in self.fixed.get(&key).into_iter().flatten() {
            let Some(profile) = solid(i) else { continue };
            let pos = i.pos.map(f64::from);
            eo_player::solids::profile_boxes(profile, pos, i.yaw as f64, i.scale, ground(pos[0], pos[2]) + SOLID_REACH_M, PROP_MIN_HEIGHT_M, &mut out.solids.boxes);
        }
        let boxes = &mut out.solids.boxes;
        for (pos, y, yaw, [length, width, height]) in cars.filter(|_| parked_car_boxes()) {
            if !(length > 0.0 && width > 0.0 && height > 0.0) {
                continue;
            }
            let top = (y + height).min(ground(pos[0], pos[2]) + SOLID_REACH_M);
            boxes.push(SolidBox { center: [pos[0], (y + top) * 0.5, pos[2]], half: [width * 0.5, (top - y) * 0.5, length * 0.5], yaw, support: false });
        }
        self.tiles.lock().unwrap().insert(key, Arc::new(out));
    }

    /// The sign plates each post that can give way carries (their places in `instances`). A plate
    /// on a post that holds stays its own.
    fn plates(&self, instances: &[GpuPropInstance]) -> HashMap<usize, Vec<usize>> {
        let mut out = HashMap::<usize, Vec<usize>>::new();
        if self.names.is_empty() {
            return out;
        }
        let table = eo_player::breakaway::table();
        let posts: Vec<(usize, &GpuPropInstance)> = instances.iter().enumerate().filter(|(_, i)| self.names.contains_key(&i.model)).collect();
        for (n, plate) in instances.iter().enumerate().filter(|(_, i)| is_plate(i.model)) {
            let away = |p: &GpuPropInstance| (p.pos[0] - plate.pos[0]).hypot(p.pos[2] - plate.pos[2]);
            let near = posts.iter().filter(|(_, p)| away(p) <= PLATE_REACH_M && p.pos[1] <= plate.pos[1]);
            let Some((post, p)) = near.min_by(|a, b| away(a.1).total_cmp(&away(b.1))) else { continue };
            if table.breakable(&self.names[&p.model]).is_some() && self.profiles.get(p.model as usize).is_some_and(|p| !p.boxes.is_empty()) {
                out.entry(*post).or_default().push(n);
            }
        }
        out
    }

    /// The drawn instances of prop `index` of tile `key` (eo-player `Loose::index`), as cooked,
    /// each with its place among the tile's: the prop itself first, then what it carries.
    pub fn drawn(&self, key: (i32, i32), index: u32) -> Option<Vec<(u32, GpuPropInstance)>> {
        self.tiles.lock().unwrap().get(&key)?.drawn.get(index as usize).cloned()
    }

    /// The props tiles published (each kept: a few hundred boxes a tile).
    pub fn published(&self) -> usize {
        self.tiles.lock().unwrap().len()
    }
}

impl SolidSource for PropSolids {
    fn tile(&self, key: TileKey, _buildings: &[u32]) -> TileSolids {
        match self.tiles.lock().unwrap().get(&(key.x, key.z)) {
            Some(p) => p.solids.clone(),
            None => TileSolids { incomplete: true, ..Default::default() },
        }
    }

    fn ready_for(&self, key: TileKey) -> bool {
        self.tiles.lock().unwrap().contains_key(&(key.x, key.z))
    }

    fn late(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "props"
    }
}

/// Play's collision world takes the props' solids (`collision_world`, before the props load):
/// without it the library's profiles are never made and no tile publishes.
pub fn want_props() {
    PROPS_WANTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn props_wanted() -> bool {
    PROPS_WANTED.load(std::sync::atomic::Ordering::Relaxed)
}

static PROPS_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The props' solids once the library is built (`props.rs` sets it; read by its workers).
pub fn prop_solids() -> &'static OnceLock<Arc<PropSolids>> {
    static SOLIDS: OnceLock<Arc<PropSolids>> = OnceLock::new();
    &SOLIDS
}

/// The landmark set's solids (eo-landmarks `LandmarkSet::solid_meshes`): `park` names
/// the park's own structures, left to its ground.
pub fn landmark_solids(set: &eo_landmarks::LandmarkSet, park: &HashSet<String>) -> MeshSolids {
    let mut out = MeshSolids::new();
    for (_, m) in set.solid_meshes(park) {
        out.push(&m.positions, &m.indices);
    }
    out
}

/// (`--no-claimed-prism-swap` off) Take the prisms of the records a landmark
/// draws (`claims`: record ids without the `sf-building-` prefix) out of
/// `buildings` where the landmark's own walls (`solids`) cover them
/// (`MeshSolids::covers_record`). Returns (dropped, kept).
pub fn drop_claimed_prisms(city: &eo_data::City, claims: &HashSet<String>, solids: &MeshSolids, buildings: &mut BuildingSet) -> (usize, usize) {
    let mut drop: HashSet<u32> = HashSet::new();
    let mut kept = 0;
    for (i, b) in city.buildings.iter().enumerate() {
        if !claims.contains(b.id.trim_start_matches("sf-building-")) || b.ring.len() < 3 {
            continue;
        }
        let ring: Vec<[f64; 2]> = b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        if solids.covers_record(&ring, b.height as f64) {
            drop.insert(i as u32);
        } else {
            kept += 1;
        }
    }
    for ids in buildings.by_tile.values_mut() {
        ids.retain(|id| !drop.contains(id));
    }
    (drop.len(), kept)
}

/// Kit parts of these kinds carry weight (a stoop's flight, treads and steps):
/// their blocks reach down to the ground, so a body climbs them as it climbs a
/// kerb (a flight drawn as one profile: one block a tread, `stair_boxes`).
const SUPPORT_KINDS: &[&str] = &["stoop", "entry-stoop", "entry-steps", "stoop-tread", "stoop-step"];

/// A kit part's box is not cut (`part_box`'s `reach`): the drawn part whole.
const WHOLE: f64 = f64::INFINITY;

/// The kit tiles a `KitSolids` keeps: a tile cooked again (once its props
/// arrive) or streamed back in takes its parts as planned before. Past this
/// many the oldest goes (a load radius holds about a dozen tiles).
const KIT_MEMO_TILES: usize = 64;

/// The kit's solids per tile (see the module), from the planner's city once it
/// is built (late until then).
pub struct KitSolids {
    pub city: Arc<OnceLock<Arc<eo_kit::city::KitCity>>>,
    pub streets: Arc<eo_street::StreetWorld>,
    /// Records the kit does not draw (a landmark draws them).
    pub claimed: Arc<HashSet<usize>>,
    pub prisms: bool,
    pub parts: bool,
    /// The city was built when this source was made: then nothing of it comes later, and a
    /// lockstep world (a film clip's, made long after the load) takes it from its first tile.
    whole: bool,
    /// The last `KIT_MEMO_TILES` tiles planned, oldest first.
    memo: std::sync::Mutex<std::collections::VecDeque<(TileKey, Arc<TileSolids>)>>,
}

impl SolidSource for KitSolids {
    fn ready(&self) -> bool {
        self.city.get().is_some()
    }

    fn late(&self) -> bool {
        !self.whole
    }

    fn name(&self) -> &'static str {
        "kit"
    }

    fn tile(&self, key: TileKey, buildings: &[u32]) -> TileSolids {
        let Some(kc) = self.city.get() else { return TileSolids { incomplete: true, ..Default::default() } };
        if let Some(t) = self.memo.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, t)| t.clone()) {
            return (*t).clone();
        }
        let out = self.plan_tile(kc, key, buildings);
        let mut memo = self.memo.lock().unwrap();
        if memo.len() >= KIT_MEMO_TILES {
            memo.pop_front();
        }
        memo.push_back((key, Arc::new(out.clone())));
        out
    }
}

impl KitSolids {
    pub fn new(city: Arc<OnceLock<Arc<eo_kit::city::KitCity>>>, streets: Arc<eo_street::StreetWorld>, claimed: Arc<HashSet<usize>>, prisms: bool, parts: bool) -> Self {
        let whole = city.get().is_some();
        Self { city, streets, claimed, prisms, parts, whole, memo: Default::default() }
    }

    /// Tile `key`'s prism spans and part boxes from the planner's city `kc`.
    fn plan_tile(&self, kc: &eo_kit::city::KitCity, key: TileKey, buildings: &[u32]) -> TileSolids {
        let mut out = TileSolids::default();
        let (tmin, tmax) = eo_player::solids::tile_rect(key);
        // a building over two tiles gives its parts to the tile each stands in (its span to both: each has its prism)
        let mine = |b: &SolidBox| b.center[0] >= tmin[0] && b.center[0] < tmax[0] && b.center[2] >= tmin[1] && b.center[2] < tmax[1];
        for &b in buildings {
            let i = b as usize;
            if i >= kc.records.len() || kc.excluded.contains(&i) || self.claimed.contains(&i) {
                continue;
            }
            // planned as its tiles draw it (eo-render kit.rs `cook_tile`)
            let (floor, foundation, _) = eo_render::kit::kit_floor(kc, &self.streets, b);
            let Some(planned) = eo_render::kit::plan_kit_building(kc, Some(&self.streets), b, floor.y) else { continue };
            let base_y = if planned.plan.base_y.is_nan() { floor.y } else { planned.plan.base_y };
            let planned = eo_render::front_fit::with_foot_steps(planned, &self.streets, b, base_y);
            if self.prisms {
                // from the foundation's bottom (where the street falls away under it) to the top of the
                // storeys' roof (`envelope.roof_top`, where the emitter's clamp stops the drawn roof)
                out.spans.push((b, foundation.bottom_y.min(base_y), base_y + planned.plan.envelope.roof_top));
            }
            if !self.parts {
                continue;
            }
            let ring: Vec<[f64; 2]> = kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect();
            // what the prism holds (eo-player solids.rs `KitPrism`): the rest are boxes of their own, whole
            let prism = KitPrism { ring: &ring, top: base_y + planned.plan.envelope.roof_top };
            // the near rung as `build_rung_split` draws it at the game's clutter level (its parts through
            // the emitter's clamp, the escapes the clutter draws in their place left out)
            let level = eo_kit::clutter::level();
            let clutter = (level > 0).then(|| eo_kit::clutter::plan(&planned, level));
            let mut parts = eo_kit::pipeline::rung_parts(&planned, 0);
            if let Some(cp) = clutter.as_ref().filter(|cp| !cp.replaced.is_empty()) {
                parts.retain(|p| !(p.kind.starts_with("fire-escape") && p.edge.is_some_and(|e| cp.replaced.contains(&e))));
            }
            // a part with no wall of its own lies square to the building's longest edge
            let main = planned.frame.edges.iter().max_by(|a, b| a.length.total_cmp(&b.length)).map(|e| &e.basis);
            let mut clamp = eo_kit::mesh::Clamp::new(&planned.plan, &planned.frame);
            for part in &parts {
                let mut sink = eo_kit::mesh::Sink::default();
                eo_kit::mesh::emit_part(&mut sink, part, &mut clamp);
                if sink.positions.is_empty() {
                    continue;
                }
                if prism.holds(&sink.positions) {
                    continue;
                }
                let basis = match part.shape {
                    eo_kit::elevation::Shape::Box | eo_kit::elevation::Shape::Profile(_) => Some(&part.basis),
                    _ => main,
                };
                if SUPPORT_KINDS.contains(&part.kind.as_str()) {
                    let ground = self.ground_under(&sink.positions);
                    match &part.shape {
                        eo_kit::elevation::Shape::Profile(profile) => {
                            out.boxes.extend(stair_boxes(part, profile, ground).into_iter().filter(|b| mine(b)));
                        }
                        _ => out.boxes.extend(part_box(sink.positions.iter().copied(), basis, WHOLE, Some(ground)).map(|b| SolidBox { support: true, ..b }).filter(|b| mine(b))),
                    }
                    continue;
                }
                out.boxes.extend(part_box(sink.positions.iter().copied(), basis, WHOLE, None).filter(|b| mine(b)));
            }
            if let Some(cp) = &clutter {
                // the street-face pieces in their edge's basis
                for (_, edge, _, bx) in &cp.boxes {
                    let Some(e) = planned.frame.edges.iter().find(|e| e.index == *edge) else { continue };
                    let mut corners = vec![];
                    for s in [bx.s0, bx.s1] {
                        for w in [bx.w0, bx.w1] {
                            let (x, z) = e.basis.at(s, w);
                            corners.extend([bx.y0, bx.y1].map(|y| [x, y, z]));
                        }
                    }
                    if !prism.holds(&corners) {
                        out.boxes.extend(part_box(corners.into_iter(), Some(&e.basis), WHOLE, None).filter(|b| mine(b)));
                    }
                }
                // the roof pieces (tanks, units, hatches): world boxes on the roof
                for (_, lo, hi) in &cp.roof_boxes {
                    let corners: Vec<[f64; 3]> = (0..8).map(|k| [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }]).collect();
                    if !prism.holds(&corners) {
                        out.boxes.extend(part_box(corners.into_iter(), None, WHOLE, None).filter(|b| mine(b)));
                    }
                }
            }
        }
        out
    }

    /// The street surface under a part (its lowest point's (x, z)): where a stoop's steps stand.
    fn ground_under(&self, points: &[[f64; 3]]) -> f64 {
        let p = points.iter().min_by(|a, b| a[1].total_cmp(&b[1])).copied().unwrap_or([0.0; 3]);
        self.streets.surface_at(p[0], p[2], None).min(p[1])
    }
}

/// A stair profile's solid as supporting blocks: under each level run of its
/// outline above its foot (a tread, the landing), a block from `ground` up to
/// it over that run, across the part's width. Their union is the stair as
/// drawn, each tread a step a body climbs.
fn stair_boxes(part: &eo_kit::elevation::Part, profile: &[[f64; 2]], ground: f64) -> Vec<SolidBox> {
    let foot = profile.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let mut out = vec![];
    for k in 0..profile.len() {
        let (a, b) = (profile[k], profile[(k + 1) % profile.len()]);
        if (a[1] - b[1]).abs() > STAIR_LEVEL_M || a[1] <= foot + STAIR_LEVEL_M || (a[0] - b[0]).abs() < STAIR_LEVEL_M {
            continue;
        }
        let mut corners = vec![];
        for s in [part.s0, part.s1] {
            for w in [a[0], b[0]] {
                let (x, z) = part.basis.at(s, w);
                corners.extend([ground, a[1].max(b[1])].map(|y| [x, y, z]));
            }
        }
        out.extend(part_box(corners.into_iter(), Some(&part.basis), WHOLE, None).map(|b| SolidBox { support: true, ..b }));
    }
    out
}

/// A run of a stair outline is level (a tread) within this (m).
const STAIR_LEVEL_M: f64 = 0.005;

/// The box of a part's drawn points: in its edge's basis when it has one
/// (along the wall, out of it), else upright in world axes; cut at `reach`;
/// down to `ground` when given (a step's block).
fn part_box(points: impl Iterator<Item = [f64; 3]>, basis: Option<&eo_kit::frame::Basis>, reach: f64, ground: Option<f64>) -> Option<SolidBox> {
    let (o, u, n) = match basis {
        Some(b) => (b.origin, b.u, b.n),
        None => ([0.0, 0.0], [0.0, 1.0], [1.0, 0.0]),
    };
    let (mut s0, mut s1, mut w0, mut w1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for q in points {
        let (dx, dz) = (q[0] - o[0], q[2] - o[1]);
        let (s, w) = (dx * u[0] + dz * u[1], dx * n[0] + dz * n[1]);
        s0 = s0.min(s);
        s1 = s1.max(s);
        w0 = w0.min(w);
        w1 = w1.max(w);
        y0 = y0.min(q[1]);
        y1 = y1.max(q[1]);
    }
    if let Some(g) = ground {
        y0 = y0.min(g);
    }
    let y1 = y1.min(reach);
    if !(s1 >= s0 && w1 >= w0 && y1 > y0) {
        return None;
    }
    let (sc, wc) = ((s0 + s1) * 0.5, (w0 + w1) * 0.5);
    Some(SolidBox {
        center: [o[0] + u[0] * sc + n[0] * wc, (y0 + y1) * 0.5, o[1] + u[1] * sc + n[1] * wc],
        // local z along the wall (u), local x across it
        half: [(w1 - w0) * 0.5, (y1 - y0) * 0.5, (s1 - s0) * 0.5],
        yaw: u[0].atan2(u[1]),
        support: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of the library as one block of this size (width, height, depth) on its origin.
    fn block([w, h, d]: [f32; 3], up: f32) -> eo_player::solids::Profile {
        eo_player::solids::Profile { boxes: vec![([-w / 2.0, up, -d / 2.0], [w / 2.0, up + h, d / 2.0])] }
    }

    fn library(on: bool) -> PropSolids {
        let mut profiles = vec![eo_player::solids::Profile::default(); lib2::RENDER_MODEL_COUNT];
        profiles[Model::Hydrant as usize] = block([0.5, 0.8, 0.44], 0.0);
        profiles[Model::SignPost as usize] = block([0.06, 1.0, 0.06], 0.0);
        profiles[Model::SignPlate as usize] = block([1.0, 1.0, 0.01], -0.5);
        profiles[Model::Bollard as usize] = block([0.2, 0.9, 0.2], 0.0);
        PropSolids { profiles, names: if on { kind_names(lib2::RENDER_MODEL_COUNT as u32) } else { HashMap::new() }, tiles: Default::default(), fixed: HashMap::new() }
    }

    fn street() -> Vec<GpuPropInstance> {
        let at = |model: Model, pos: [f32; 3], yaw: f32, scale: [f32; 3]| GpuPropInstance { pos, yaw, scale, model: model as u32, ..Default::default() };
        vec![
            at(Model::Bollard, [6.0, 0.0, 20.0], 0.0, [1.0; 3]),
            at(Model::SignPost, [2.0, 0.0, 9.0], 0.5, [1.0, 3.0, 1.0]),
            at(Model::Hydrant, [5.0, 0.0, 30.0], 0.0, [1.0; 3]),
            at(Model::SignPlate, [2.0 + 0.05 * 0.5_f32.sin(), 1.6, 9.0 + 0.05 * 0.5_f32.cos()], 0.5, [0.3, 0.45, 1.0]),
            at(Model::SignPlate, [6.05, 0.7, 20.0], 0.0, [0.3, 0.3, 1.0]),
        ]
    }

    #[test]
    fn with_breakaway_off_a_tile_has_its_boxes_and_nothing_else() {
        let ps = library(false);
        ps.publish((0, 0), &street(), std::iter::empty(), |_, _| 0.0);
        let mut boxes = vec![];
        for i in street() {
            eo_player::solids::profile_boxes(&ps.profiles[i.model as usize], i.pos.map(f64::from), i.yaw as f64, i.scale, SOLID_REACH_M, PROP_MIN_HEIGHT_M, &mut boxes);
        }
        let t = ps.tile(TileKey { x: 0, z: 0 }, &[]);
        assert_eq!((t.boxes, t.breakables.len()), (boxes, 0));
        assert!(ps.drawn((0, 0), 0).is_none());
    }

    #[test]
    fn a_fixed_prop_is_solid_in_its_own_tile_and_never_gives_way() {
        let mut ps = library(true);
        let at = [6.0, 0.0, 40.0];
        ps.stand(std::iter::once(GpuPropInstance { pos: at, scale: [1.0; 3], model: Model::Bollard as u32, ..Default::default() }));
        let here = eo_street::tile_key(at[0] as f64, at[2] as f64);
        ps.publish(here, &[], std::iter::empty(), |_, _| 0.0);
        ps.publish((here.0 + 9, here.1), &[], std::iter::empty(), |_, _| 0.0);
        let t = ps.tile(TileKey { x: here.0, z: here.1 }, &[]);
        assert_eq!((t.boxes.len(), t.breakables.len()), (1, 0));
        assert!(ps.tile(TileKey { x: here.0 + 9, z: here.1 }, &[]).boxes.is_empty());
    }

    #[test]
    fn a_post_takes_its_plate_with_it_and_a_bollard_keeps_its_own() {
        let ps = library(true);
        ps.publish((0, 0), &street(), std::iter::empty(), |_, _| 0.0);
        let t = ps.tile(TileKey { x: 0, z: 0 }, &[]);
        assert_eq!(t.boxes.len(), 5, "every prop is as solid as before");
        assert_eq!(t.breakables.len(), 2);
        let (post, hydrant) = (&t.breakables[0], &t.breakables[1]);
        assert_eq!((post.boxes.len(), post.whole.len(), hydrant.boxes.len()), (2, 2, 1));
        // the plate in the post's own frame: 5 cm in front of it
        let plate = &post.whole[1];
        assert!(plate.center[0].abs() < 1e-6 && (plate.center[2] - 0.05).abs() < 1e-6 && plate.yaw.abs() < 1e-6, "{plate:?}");
        assert!((post.whole[0].half[1] - 1.5).abs() < 1e-6, "all of the post, over a walker's height too");
        let slots = |i: u32| ps.drawn((0, 0), i).unwrap().iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!((slots(post.index), slots(hydrant.index)), (vec![1, 3], vec![2]));
    }

    /// Every kind the table says gives way is one that some drawn model is.
    #[test]
    fn each_kind_that_gives_way_is_drawn_by_some_model() {
        let names: HashSet<String> = kind_names(lib2::RENDER_MODEL_COUNT as u32 + 1).into_values().collect();
        for k in eo_player::breakaway::table().kinds.iter().filter(|k| k.gives.is_some()) {
            assert!(names.contains(&k.name), "no model is a {}", k.name);
        }
        for (_, name) in DRAWN_AS {
            assert!(eo_player::breakaway::table().kinds.iter().any(|k| k.name == name), "{name} is not in the table");
        }
    }

    #[test]
    fn parked_cars_take_no_box_while_the_contact_traffic_makes_them_bodies() {
        // play's default: the contact traffic (`--contact-physics`) gives each parked car near the body its own body
        assert!(!parked_car_boxes());
    }

    #[test]
    fn a_part_box_lies_along_its_wall() {
        // a wall along +x (u = (1, 0)), its outward normal -z
        let basis = eo_kit::frame::Basis { origin: [10.0, 5.0], u: [1.0, 0.0], n: [0.0, -1.0] };
        let pts = [[11.0, 0.0, 5.0], [13.0, 0.0, 5.0], [11.0, 1.0, 4.5], [13.0, 1.0, 4.5]];
        let b = part_box(pts.into_iter(), Some(&basis), 10.0, None).unwrap();
        assert!((b.center[0] - 12.0).abs() < 1e-9 && (b.center[2] - 4.75).abs() < 1e-9, "{b:?}");
        // local z (the wall's length) along world x
        assert!((b.half[2] - 1.0).abs() < 1e-9 && (b.half[0] - 0.25).abs() < 1e-9, "{b:?}");
        assert!((b.yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-9, "{b:?}");
    }

    #[test]
    fn a_step_box_reaches_the_ground_and_a_wall_is_cut_at_reach() {
        let pts = [[0.0, 0.5, 0.0], [1.0, 0.55, 1.0]];
        let b = part_box(pts.into_iter(), None, 10.0, Some(0.0)).unwrap();
        assert!((b.center[1] - 0.275).abs() < 1e-9 && (b.half[1] - 0.275).abs() < 1e-9, "{b:?}");
        let tall = [[0.0, 0.0, 0.0], [1.0, 5.0, 1.0]];
        let w = part_box(tall.into_iter(), None, 1.8, None).unwrap();
        assert!((w.center[1] + w.half[1] - 1.8).abs() < 1e-9, "{w:?}");
    }
}
