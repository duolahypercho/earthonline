//! One explicitly requested local survey. The simulation thread owns the
//! publication, never the I/O, graph cook or local inventory compilation.
//! A ready map proves geometry only. The current registry remains the sole
//! authority for entry and object use, and the live door feed owns its pose.

use super::property_chairs::Snapshot;
use anyhow::{Context, Result, ensure};
use eo_render::enterable::KitEntry;
use eo_sim::{
    LifeSim,
    interaction::{MeasuredChair, Use, fixture},
    life::property_access::{LoadedProperty, LoadedSlot},
    property::{Action, Address, Document, Node, Registry, SCHEMA, Scope, Witness},
    spatial::{
        Destination,
        mesh::Point,
        recorded::{Map, Parameters, Station},
    },
    venues::{SmartSlotKind, Venue},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
    time::SystemTime,
};

const FILES: [(&str, u64); 6] = [
    ("site.json", 8 << 20),
    ("surface.json", 4096),
    ("surface.bin", 8 << 20),
    ("obstacles.json", 16 << 20),
    ("neighbors.json", 4 << 20),
    ("threshold.json", 4096),
];
const MAX_SLOTS: usize = 128;
const MAX_ROOMS: usize = 64;
const MAX_ITEMS: usize = 512;
const EPS: f64 = 1e-6;

fn local(path: &Path) -> bool {
    if !path.is_absolute() || path.components().any(|x| x == Component::ParentDir) {
        return false;
    }
    #[cfg(windows)]
    if !matches!(path.components().next(), Some(Component::Prefix(p))
        if matches!(p.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_)))
    {
        return false;
    }
    true
}

fn stamps(dir: &Path) -> Result<Vec<(u64, SystemTime)>> {
    ensure!(
        local(dir) && dir.is_dir(),
        "expected a local survey directory"
    );
    ensure!(local(&dir.canonicalize()?), "nonlocal survey directory");
    FILES
        .iter()
        .map(|&(name, max)| {
            let meta = fs::symlink_metadata(dir.join(name))?;
            ensure!(
                meta.is_file() && (1..=max).contains(&meta.len()),
                "invalid survey file {name}"
            );
            Ok((meta.len(), meta.modified()?))
        })
        .collect()
}

fn near<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.iter().zip(b).all(|(&x, y)| (x - y).abs() <= EPS)
}

#[derive(Deserialize)]
struct Slot {
    index: u32,
    kind: String,
    at: Point,
    heading: f64,
    group: u16,
}

#[derive(Deserialize)]
struct Item {
    id: String,
    room: String,
    level: usize,
    asset: String,
    at: Point,
    state: String,
}

#[derive(Deserialize)]
struct Room {
    id: String,
    kind: String,
    rects: Vec<[Point; 4]>,
}

#[derive(Deserialize)]
struct Opening {
    leaf: Point,
    hinge: Point,
    half: Point,
    swing: f64,
    orientation: f64,
    mid: [f64; 2],
    mouth: [f64; 2],
}

#[derive(Deserialize)]
struct Site {
    building: String,
    place: u32,
    entry_index: u32,
    template: String,
    floor: f64,
    sill: f64,
    address: [f64; 2],
    normal: [f64; 2],
    door: Point,
    outside: Point,
    inside: Point,
    opening: Opening,
    ring: Vec<[f64; 2]>,
    walk: Vec<[Point; 3]>,
    rooms: Vec<Room>,
    items: Vec<Item>,
    slots: Vec<Slot>,
}

#[derive(Deserialize)]
struct Leaf {
    id: String,
    source: String,
    kind: String,
    shape: String,
    center: Point,
    half: Point,
    yaw: f64,
    hinge: Point,
    swing: f64,
    footprint: [[f64; 2]; 4],
    y: [f64; 2],
}

impl Leaf {
    fn matches(&self, entry: &KitEntry) -> bool {
        let [x, y, z] = entry.leaf_centre;
        let [w, h, d] = entry.leaf_half;
        let (s, c) = entry.leaf_yaw.sin_cos();
        self.id == format!("leaf:{}", entry.id)
            && self.source == "entry.leaf"
            && self.kind == "door"
            && self.shape == "box"
            && near(self.center, entry.leaf_centre)
            && near(self.half, entry.leaf_half)
            && near(self.hinge, entry.hinge)
            && (self.yaw - entry.leaf_yaw).abs() <= EPS
            && self.swing == entry.swing
            && near(self.y, [y - h, y + h])
            && self
                .footprint
                .iter()
                .zip([[-w, -d], [w, -d], [w, d], [-w, d]])
                .all(|(&p, [u, v])| near(p, [x + c * u + s * v, z - s * u + c * v]))
    }
}

struct Source {
    dir: PathBuf,
    stamps: Vec<(u64, SystemTime)>,
    site: Site,
    leaf: Leaf,
    walls: Vec<[Point; 3]>,
}

impl Source {
    fn read(dir: PathBuf) -> Result<Self> {
        let initial = stamps(&dir)?;
        let site: Site = serde_json::from_slice(&fs::read(dir.join("site.json"))?)?;
        ensure!(
            !site.building.is_empty()
                && !site.template.is_empty()
                && (1..=MAX_SLOTS).contains(&site.slots.len())
                && (1..=MAX_ROOMS).contains(&site.rooms.len())
                && (1..=MAX_ITEMS).contains(&site.items.len())
                && (3..=512).contains(&site.ring.len())
                && (1..=4096).contains(&site.walk.len()),
            "invalid local survey size"
        );
        ensure!(
            site.slots
                .iter()
                .enumerate()
                .all(|(i, s)| s.index as usize == i)
                && site
                    .rooms
                    .iter()
                    .map(|r| &r.id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == site.rooms.len()
                && site
                    .items
                    .iter()
                    .map(|p| &p.id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == site.items.len(),
            "duplicate or missing site keys"
        );
        let blocks: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("obstacles.json"))?)?;
        let mut leaves = Vec::new();
        let mut walls = Vec::new();
        let mut count = 0;
        for name in ["obstacles", "moving"] {
            let list = blocks[name].as_array().context("missing obstacle list")?;
            count += list.len();
            ensure!(count <= 12_000, "too many local obstacles");
            for b in list {
                let ring = b["footprint"]
                    .as_array()
                    .context("missing obstacle footprint")?;
                ensure!((2..=8).contains(&ring.len()), "invalid obstacle footprint");
                if b["source"] == "entry.leaf" {
                    ensure!(name == "moving", "stationary entrance leaf");
                    leaves.push(serde_json::from_value::<Leaf>(b.clone())?);
                } else if b["source"] == "entry.barrier" {
                    let face: [Point; 3] = serde_json::from_value(b["vertices"].clone())?;
                    let y = face.map(|p| p[1]);
                    let height: [f64; 2] = serde_json::from_value(b["y"].clone())?;
                    let projection: [[f64; 2]; 3] = serde_json::from_value(b["footprint"].clone())?;
                    ensure!(
                        name == "obstacles"
                            && b["kind"] == "wall"
                            && b["shape"] == "triangle"
                            && b["id"] == format!("barrier:{}:{}", site.building, walls.len())
                            && near(
                                height,
                                [
                                    y.into_iter().fold(f64::INFINITY, f64::min),
                                    y.into_iter().fold(f64::NEG_INFINITY, f64::max),
                                ]
                            )
                            && projection
                                .iter()
                                .zip(face)
                                .all(|(&p, q)| near(p, [q[0], q[2]])),
                        "changed barrier projection"
                    );
                    walls.push(face);
                }
            }
        }
        ensure!(leaves.len() == 1, "missing or duplicate physical door");
        let neighbors: Vec<serde_json::Value> =
            serde_json::from_slice(&fs::read(dir.join("neighbors.json"))?)?;
        ensure!(
            neighbors.len() <= 512
                && neighbors
                    .iter()
                    .all(|n| n["ring"].as_array().is_some_and(|r| r.len() <= 512)),
            "oversized neighboring footprints"
        );
        let grid: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("surface.json"))?)?;
        ensure!(
            grid["n"].as_u64().is_some_and(|n| (2..=1024).contains(&n))
                && grid["file"] == "surface.bin",
            "invalid ground grid"
        );
        ensure!(
            stamps(&dir)? == initial,
            "local survey changed while reading"
        );
        Ok(Self {
            dir,
            stamps: initial,
            site,
            leaf: leaves.pop().unwrap(),
            walls,
        })
    }

    // Bind the recorded room, physical collider and entry to a single live
    // shell before cooking. Neither a common template nor a nearby address
    // is sufficient to select a property.
    fn verify(&self, entry: &KitEntry, room: &Venue, registry: &Registry) -> Result<Vec<Node>> {
        let s = &self.site;
        let door = &s.opening;
        ensure!(
            entry.id == s.building
                && room.building_id == s.building
                && entry.building == s.entry_index
                && entry.interior.template == Some(s.template.as_str())
                && (entry.floor - s.floor).abs() <= EPS
                && (entry.sill - s.sill).abs() <= EPS
                && near(s.normal, entry.normal)
                && near(s.normal, room.door_normal)
                && near(s.door, room.door_center)
                && near(s.outside, room.entrance_outside)
                && near(s.inside, room.entrance_inside)
                && near(door.leaf, entry.leaf_centre)
                && near(door.hinge, entry.hinge)
                && near(door.half, entry.leaf_half)
                && near(door.mid, entry.leaf_mid)
                && near(door.mouth, entry.mouth)
                && (door.orientation - entry.leaf_yaw).abs() <= EPS
                && door.swing == entry.swing
                && self.leaf.matches(entry),
            "unmatched surveyed doorway"
        );
        ensure!(
            self.walls.len() == entry.barrier.len()
                && self
                    .walls
                    .iter()
                    .zip(&entry.barrier)
                    .all(|(a, b)| a.iter().zip(b).all(|(&p, &q)| near(p, q))),
            "changed entrance or shell walls"
        );
        ensure!(
            s.ring.len() == entry.ring.len()
                && s.ring.iter().zip(&entry.ring).all(|(&a, &b)| near(a, b))
                && s.walk.len() == entry.walk.len()
                && s.walk
                    .iter()
                    .zip(&entry.walk)
                    .all(|(a, b)| a.iter().zip(b).all(|(&p, &q)| near(p, q))),
            "changed floor geometry"
        );
        // The source and the independently registered venue must agree
        // on every seat, including the leg clearance of a swivel stool.
        ensure!(
            s.slots.len() == room.slots.len(),
            "changed station count: {} vs {}",
            s.slots.len(),
            room.slots.len()
        );
        for (a, b) in s.slots.iter().zip(&room.slots) {
            ensure!(
                a.index == b.id && a.kind == format!("{:?}", b.kind) && a.group == b.group,
                "changed station identity at slot {}",
                b.id
            );
            if b.kind == SmartSlotKind::CafeSeat {
                ensure!(
                    near(a.at, b.pos) && (a.heading - b.heading).abs() <= EPS,
                    "changed seat pose at slot {}",
                    b.id
                );
            }
        }
        let plan = eo_kit::house_plans::all()
            .iter()
            .find(|p| p.id == s.template)
            .context("missing survey plan")?;
        let pose = entry
            .interior
            .plan_pose
            .as_ref()
            .context("missing plan pose")?;
        let level = plan.levels.first().context("missing plan level")?;
        ensure!(
            s.rooms.len() == level.rooms.len() && s.items.len() == plan.placements.len(),
            "changed room or placement count"
        );
        let mut nodes = BTreeMap::new();
        let mut pin = |at: Address| -> Result<()> {
            let mut at = Some(at);
            while let Some(path) = at {
                let node = registry
                    .node(&path)
                    .context("missing surveyed registry key")?;
                ensure!(
                    node.plan.as_deref() == Some(s.template.as_str()),
                    "changed registry template"
                );
                nodes.insert(path.clone(), node.clone());
                at = path.parent();
            }
            Ok(())
        };
        for (a, b) in s.rooms.iter().zip(&level.rooms) {
            ensure!(
                a.id == b.id && a.kind == b.kind && a.rects.len() == b.all_rects().count(),
                "changed room identity"
            );
            for (actual, [x0, z0, x1, z1]) in a.rects.iter().zip(b.all_rects()) {
                let expected = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]
                    .map(|[x, z]| pose.to_world(0, [x, z, 0.]));
                ensure!(
                    actual.iter().zip(expected).all(|(&p, q)| near(p, q)),
                    "changed room bounds"
                );
            }
            pin(Address {
                building: s.building.clone(),
                level: Some(0),
                room: Some(a.id.clone()),
                ..Default::default()
            })?;
        }
        for (a, b) in s.items.iter().zip(&plan.placements) {
            ensure!(
                a.id == b.id
                    && a.room == b.room
                    && a.level == b.level
                    && a.asset == b.asset
                    && a.state == b.state
                    && near(a.at, pose.to_world(b.level, b.at)),
                "changed item {}",
                a.id
            );
        }
        Ok(nodes.into_values().collect())
    }
}

#[derive(Clone)]
struct Pin {
    identity: MeasuredChair,
    station: Station,
    witness: Witness,
    position: Point,
}

impl Pin {
    fn matches(&self, life: &LifeSim, room: &Venue, slot: &LoadedSlot) -> bool {
        let id = fixture(room.id, slot.slot);
        slot.kind == SmartSlotKind::CafeSeat
            && slot.slot == self.identity.slot
            && slot.at == self.station.address
            && slot.witness == self.witness
            && slot.pos == self.position
            && room
                .slots
                .get(slot.slot as usize)
                .is_some_and(|s| s.id == slot.slot && s.kind == slot.kind && s.pos == slot.pos)
            && room.measured_pan(slot.slot) == Some((self.identity, self.station.face))
            && room
                .chair_aisle(slot.slot)
                .is_some_and(|(stand, _)| stand == self.station.stand)
            && life.interactions.get(id).is_some_and(|c| {
                c.venue == room.id
                    && c.id == id
                    && c.action == Use::Sit
                    && !c.suspended
                    && c.point == self.station.face
            })
    }
}

#[derive(Clone)]
struct Key {
    scope: Scope,
    venue: u32,
    place: u32,
    revision: u64,
    address: Address,
    witness: Witness,
    entry: Arc<KitEntry>,
    pins: Vec<Pin>,
}

// The game adapter pins the exact live shell. A CPU integration test
// supplies the already-registered entry without manufacturing KitDoors.
type Lookup<'a> = dyn Fn(&str, u64) -> Option<Arc<KitEntry>> + 'a;

impl Key {
    fn current(&self, life: &LifeSim, lookup: &Lookup<'_>) -> bool {
        let Some((registry, loaded, room)) = live(life, self.place) else {
            return false;
        };
        self.scope == *registry.scope()
            && self.venue == loaded.venue
            && self.revision == loaded.revision
            && self.address == loaded.at
            && self.witness == loaded.witness
            && lookup(&loaded.at.building, loaded.revision)
                .is_some_and(|e| Arc::ptr_eq(&self.entry, &e))
            && self.pins.len() == loaded.slots.len()
            && self
                .pins
                .iter()
                .zip(&loaded.slots)
                .all(|(p, s)| p.matches(life, room, s))
    }
}

fn live(life: &LifeSim, place: u32) -> Option<(&Registry, &LoadedProperty, &Venue)> {
    let registry = life.property_registry()?;
    let loaded = life.observed_property(place)?;
    let room = life.venues.get(loaded.venue)?;
    Some((registry, loaded, room))
}

fn request(
    source: &Source,
    life: &LifeSim,
    lookup: &Lookup<'_>,
) -> Result<Option<(Arc<Key>, Vec<Node>)>> {
    let Some((registry, loaded, room)) = live(life, source.site.place) else {
        return Ok(None);
    };
    let Some(entry) = lookup(&loaded.at.building, loaded.revision) else {
        return Ok(None);
    };
    let tenant = life
        .places
        .get(loaded.place)
        .context("missing survey tenant")?;
    ensure!(
        registry.scope().seed == life.seed
            && loaded.place == source.site.place
            && loaded.revision != 0
            && loaded.venue == room.id
            && loaded.at.building == source.site.building
            && tenant.id == loaded.place
            && near(tenant.door.pos, source.site.address)
            && registry
                .node(&loaded.at)
                .is_some_and(|n| n.witness() == loaded.witness)
            && (1..=MAX_SLOTS).contains(&loaded.slots.len()),
        "unmatched survey scope or tenant"
    );
    let mut nodes = source.verify(&entry, room, registry)?;
    let mut pins = Vec::new();
    let mut seen = BTreeSet::new();
    for s in &loaded.slots {
        let (identity, face) = room.measured_pan(s.slot).context("missing measured pan")?;
        let (stand, _) = room.chair_aisle(s.slot).context("missing side approach")?;
        let node = registry.node(&s.at).context("missing live station path")?;
        let item = source
            .site
            .items
            .iter()
            .find(|p| s.at.object.as_deref() == Some(p.id.as_str()))
            .context("missing station placement")?;
        let original = identity.key as u32;
        ensure!(
            identity.venue == room.id
                && identity.slot == s.slot
                && identity.generation != 0
                && identity.key == crate::house_items::chair_key(&entry.id, original as usize)
                && item.id == format!("seat-{original}")
                && item.asset == node.asset.as_deref().unwrap_or("")
                && s.at.parent().as_ref() == Some(&loaded.at)
                && node.witness() == s.witness
                && node.possible.contains(&Action::Sit)
                && seen.insert(s.slot)
                && near(item.at, s.pos)
                && stand.into_iter().chain(face).all(f64::is_finite),
            "unmatched measured station"
        );
        let pin = Pin {
            identity,
            station: Station {
                address: s.at.clone(),
                stand,
                face,
            },
            witness: s.witness.clone(),
            position: s.pos,
        };
        ensure!(pin.matches(life, room, s), "changed live fixture");
        pins.push(pin);
        nodes.push(node.clone());
    }
    let key = Key {
        scope: registry.scope().clone(),
        venue: room.id,
        place: loaded.place,
        revision: loaded.revision,
        address: loaded.at.clone(),
        witness: loaded.witness.clone(),
        entry,
        pins,
    };
    Ok(Some((Arc::new(key), nodes)))
}

#[derive(Clone)]
pub(super) struct Ready {
    pub map: Arc<Map>,
    pub destinations: Arc<[(u32, Destination)]>,
    pub venue: u32,
}

impl Ready {
    fn matches(&self, key: &Key) -> bool {
        self.venue == key.venue
            && self.map.place == key.place
            && self.map.survey.scope == key.scope
            && self.map.survey.revision == key.revision
    }

    pub fn destination(&self, slot: u32) -> Option<&Destination> {
        let index = self
            .destinations
            .binary_search_by_key(&slot, |p| p.0)
            .ok()?;
        Some(&self.destinations[index].1)
    }
}

fn cook(source: &Source, key: &Key, nodes: Vec<Node>) -> Result<Ready> {
    // The geometry reader needs only the actual room/target witnesses.
    // Never copy a city-sized registry or infer permission from this subset.
    let registry = Registry::compile(
        Document {
            version: SCHEMA,
            scope: key.scope.clone(),
            tags: vec![],
        },
        &key.scope,
        nodes,
        &[],
    )?;
    let pins: Vec<_> = key.pins.iter().map(|p| p.station.stand).collect();
    let params = Parameters {
        radius: 0.34,
        standing: 1.84,
        step: 0.30,
        extent: [-29., -31., 29., 14.],
    };
    ensure!(
        stamps(&source.dir)? == source.stamps,
        "changed survey before cook"
    );
    let map = Map::load(&source.dir, &registry, key.revision, &pins, params)?;
    ensure!(
        stamps(&source.dir)? == source.stamps
            && map.place == key.place
            && map.survey.scope == key.scope
            && map.survey.revision == key.revision
            && map.survey.spaces.len() == source.site.rooms.len()
            && map.pins.len() == key.pins.len()
            && near(map.address, source.site.address)
            && near(map.door.hinge, key.entry.hinge)
            && near(map.door.centre, key.entry.leaf_centre)
            && near(map.door.half, key.entry.leaf_half)
            && near(map.door.outward, key.entry.normal)
            && (map.door.yaw - key.entry.leaf_yaw).abs() <= EPS
            && map.door.swing == key.entry.swing,
        "changed survey or door during cook"
    );
    let mut destinations = Vec::new();
    for (index, pin) in key.pins.iter().enumerate() {
        if let Ok(dest) = map.destination(&registry, &pin.station, index, Action::Sit) {
            destinations.push((pin.identity.slot, dest));
        }
    }
    ensure!(
        !destinations.is_empty(),
        "no supported measured approach pins"
    );
    destinations.sort_by_key(|(slot, _)| *slot);
    Ok(Ready {
        map: Arc::new(map),
        destinations: destinations.into(),
        venue: key.venue,
    })
}

fn spawn<T: Send + 'static>(
    task: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<mpsc::Receiver<Result<T>>> {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("eo-property-survey".into())
        .spawn(move || {
            let _ = tx.send(task());
        })?;
    Ok(rx)
}

enum State {
    Disabled,
    Idle(PathBuf),
    Reading(mpsc::Receiver<Result<Source>>),
    Observing(Arc<Source>),
    Cooking(Arc<Source>, Arc<Key>, mpsc::Receiver<Result<Ready>>, bool),
    Published(Arc<Source>, Arc<Key>, Arc<Ready>),
    Failed(Arc<Source>, Arc<Key>),
}

pub(super) struct Worker {
    state: State,
}

impl Default for Worker {
    fn default() -> Self {
        let state = std::env::var_os("EO_SPATIAL_SURVEY")
            .map(PathBuf::from)
            .filter(|dir| local(dir))
            .map_or(State::Disabled, State::Idle);
        Self { state }
    }
}

impl Worker {
    /// Poll once after publishing the measured property. Only a complete,
    /// still-current packet may escape. One in-flight task at most; a stale
    /// task is drained and discarded, never reactivated after withdrawal.
    pub fn update(&mut self, life: &LifeSim, chairs: &Snapshot) -> Option<Arc<Ready>> {
        self.poll(life, &|building, revision| {
            chairs.survey_entry(building, revision)
        })
    }

    fn poll(&mut self, life: &LifeSim, lookup: &Lookup<'_>) -> Option<Arc<Ready>> {
        match self.tick(life, lookup) {
            Ok(ready) => ready,
            Err(error) => {
                self.state = State::Disabled;
                eprintln!("resident spatial survey unavailable: {error:#}");
                None
            }
        }
    }

    fn tick(&mut self, life: &LifeSim, lookup: &Lookup<'_>) -> Result<Option<Arc<Ready>>> {
        match &mut self.state {
            State::Disabled => {}
            State::Idle(dir) if life.property_registry().is_some() => {
                let dir = dir.clone();
                self.state = State::Reading(spawn(move || Source::read(dir))?);
            }
            State::Idle(_) => {}
            State::Reading(rx) => match rx.try_recv() {
                Ok(loaded) => self.state = State::Observing(Arc::new(loaded?)),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("survey reader exited"),
            },
            State::Observing(source) => {
                let Some((key, nodes)) = request(source, life, lookup)? else {
                    return Ok(None);
                };
                let input = source.clone();
                let job = key.clone();
                let rx = spawn(move || cook(&input, &job, nodes))?;
                self.state = State::Cooking(source.clone(), key, rx, false);
            }
            State::Cooking(source, key, rx, stale) => {
                *stale |= !key.current(life, lookup);
                match rx.try_recv() {
                    Ok(_) if *stale => self.state = State::Observing(source.clone()),
                    Ok(Ok(packet)) if !packet.matches(key) => {
                        self.state = State::Failed(source.clone(), key.clone());
                    }
                    Ok(Ok(packet)) => {
                        let packet = Arc::new(packet);
                        self.state = State::Published(source.clone(), key.clone(), packet.clone());
                        return Ok(Some(packet));
                    }
                    Ok(Err(error)) => {
                        eprintln!(
                            "resident survey revision {} unavailable: {error:#}",
                            key.revision
                        );
                        self.state = State::Failed(source.clone(), key.clone());
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                    Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("survey cook exited"),
                }
            }
            State::Published(source, key, packet) => {
                if key.current(life, lookup) {
                    return Ok(Some(packet.clone()));
                }
                self.state = State::Observing(source.clone());
            }
            State::Failed(source, key) => {
                if !key.current(life, lookup) {
                    self.state = State::Observing(source.clone());
                }
            }
        }
        Ok(None)
    }
}

/// The site scan has already installed the building, registry and pans.
/// Borrow that publication without changing the shell state or any files.
/// Only the test's lookup is withdrawn. Every graph and destination comes
/// from the normal asynchronous loader and its normal polling state machine.
#[cfg(test)]
pub(in crate::agents) fn verify_local(
    dir: &Path,
    life: &LifeSim,
    entry: &Arc<KitEntry>,
    place: u32,
) -> Result<serde_json::Value> {
    use serde_json::json;
    use std::time::{Duration, Instant};
    let (registry, loaded, room) = live(life, place).context("missing installed property")?;
    let revision = loaded.revision;
    ensure!(
        local(dir) && revision != 0 && loaded.at.building == entry.id,
        "unmatched integration fixture"
    );
    let lookup =
        |building: &str, rev: u64| (building == entry.id && rev == revision).then(|| entry.clone());
    let mut worker = Worker {
        state: State::Idle(dir.to_path_buf()),
    };
    let start = Instant::now();
    let mut polls = 0usize;
    let mut peak_ms = 0f64;
    let mut saw_read = false;
    let mut saw_cook = false;
    let packet = loop {
        ensure!(
            start.elapsed() < Duration::from_secs(60),
            "survey worker timeout"
        );
        polls += 1;
        let before = Instant::now();
        let result = worker.tick(life, &lookup)?;
        peak_ms = peak_ms.max(before.elapsed().as_secs_f64() * 1000.);
        if let Some(packet) = result {
            break packet;
        }
        match &worker.state {
            State::Reading(_) => saw_read = true,
            State::Cooking(_, _, _, _) => saw_cook = true,
            State::Failed(..) | State::Disabled => anyhow::bail!("survey worker did not publish"),
            State::Observing(source) => ensure!(source.site.place == place, "wrong survey tenant"),
            _ => {}
        }
        // This is a CPU-only test, never called by the game loop.
        thread::sleep(Duration::from_millis(2));
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    let State::Published(source, key, _) = &worker.state else {
        anyhow::bail!("map escaped before publication");
    };
    let source = source.clone();
    let key = key.clone();
    ensure!(
        saw_read
            && saw_cook
            && packet.matches(&key)
            && key.current(life, &lookup)
            && Arc::ptr_eq(&key.entry, entry)
            && packet.map.place == place
            && packet.map.survey.revision == revision
            && packet.map.survey.scope == *registry.scope(),
        "invalid asynchronous publication"
    );
    let cached = worker
        .poll(life, &lookup)
        .context("publication not retained")?;
    ensure!(
        Arc::ptr_eq(&packet, &cached),
        "repeated polls replaced a ready packet"
    );
    let mut identities = Vec::new();
    let mut unsupported = Vec::new();
    for (index, slot) in loaded.slots.iter().enumerate() {
        let (chair, pan) = room
            .measured_pan(slot.slot)
            .context("lost measured chair")?;
        let (stand, _) = room.chair_aisle(slot.slot).context("lost chair approach")?;
        let Some(dest) = packet.destination(slot.slot) else {
            unsupported.push(slot.slot);
            continue;
        };
        let map = &packet.map;
        ensure!(
            dest.target.address == slot.at
                && dest.target.source == slot.witness
                && dest.action == Action::Sit
                && dest.entrance == map.door.id
                && dest.frontage == map.frontage
                && dest.face == pan
                && map.pins.get(index) == Some(&Some(dest.landing))
                && map.survey.mesh.point(dest.landing) == stand
                && map
                    .survey
                    .zone_at(dest.landing)
                    .is_some_and(|space| space.address == loaded.at)
                && registry
                    .node(&slot.at)
                    .is_some_and(|n| n.witness() == slot.witness),
            "wrong destination identity for {}",
            slot.slot
        );
        identities.push(json!({
            "slot":slot.slot,"address":slot.at,"fixture":fixture(loaded.venue,slot.slot).to_string(),
            "chair_key":chair.key.to_string(),"generation":chair.generation,
            "stand":stand,"pan":pan,"landing":dest.landing,"action":dest.action
        }));
    }
    ensure!(
        identities.len() == packet.destinations.len()
            && !identities.is_empty()
            && packet.destination(u32::MAX).is_none(),
        "unmatched measured destinations"
    );
    ensure!(
        worker.poll(life, &|_, _| None).is_none() && matches!(&worker.state, State::Observing(_)),
        "withdrawn shell kept a map"
    );

    // Deliver the same completed result to a now stale request. No second
    // graph build, edits to the shell, or changes to the authoritative save.
    let mut stale_key = (*key).clone();
    stale_key.revision = if revision > 1 {
        revision - 1
    } else {
        revision + 1
    };
    let (tx, rx) = mpsc::sync_channel(1);
    tx.send(Ok((*packet).clone()))?;
    worker.state = State::Cooking(source.clone(), Arc::new(stale_key), rx, false);
    ensure!(
        worker.tick(life, &lookup)?.is_none() && matches!(&worker.state, State::Observing(_)),
        "stale result was published"
    );

    // A stale direction can leave the same chair and support point in
    // place. The copied record must fail without moving the installed seat.
    let mut rotated = Source::read(dir.to_path_buf())?;
    rotated.verify(entry, room, registry)?;
    let slot = loaded.slots.first().context("no seat to verify")?.slot;
    let seat = rotated
        .site
        .slots
        .iter_mut()
        .find(|s| s.index == slot)
        .context("missing seat to verify")?;
    seat.heading += 0.1;
    ensure!(
        rotated.verify(entry, room, registry).is_err(),
        "changed seat heading was accepted"
    );

    // A bad shell with otherwise identical authority must fail before a
    // second cook starts. Only this detached test copy has a shifted hinge.
    let mut altered = (**entry).clone();
    altered.hinge[0] += 0.01;
    let altered = Arc::new(altered);
    let reject = worker.tick(life, &|_, _| Some(altered.clone()));
    ensure!(
        reject.is_err() && matches!(&worker.state, State::Observing(_)),
        "changed hinge was accepted"
    );
    ensure!(
        key.current(life, &lookup)
            && std::ptr::eq(life.property_registry().unwrap(), registry)
            && std::ptr::eq(life.observed_property(place).unwrap(), loaded),
        "survey proof changed live authority"
    );
    Ok(json!({
        "status":"ready","place":place,"venue":loaded.venue,"building":entry.id,
        "revision":revision,"scope":registry.scope(),"observed_slots":loaded.slots.len(),
        "registry_nodes":registry.nodes().count(),"registry_tags":registry.tags().count(),
        "polls":polls,"elapsed_ms":elapsed_ms,"peak_poll_ms":peak_ms,
        "points":packet.map.survey.mesh.len(),"edges":packet.map.edges,
        "obstructed":packet.map.obstructed,"frontage":packet.map.frontage,
        "door":{"center":packet.map.door.centre,"hinge":packet.map.door.hinge,
            "half":packet.map.door.half,"yaw":packet.map.door.yaw,"swing":packet.map.door.swing},
        "destinations":identities,"unsupported_slots":unsupported,
        "same_packet_on_repeat":true,"withdrawn":true,"stale_revision_rejected":true,
        "changed_hinge_rejected":true,"changed_seat_rejected":true,"registry_unchanged":true,
        "proof":"Live registered property, asynchronous worker, test shell lookup and stale completion injection"
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn survey_rejects_relative_and_parent_traversal() {
        assert!(!local(Path::new("site")));
        assert!(!local(&std::env::temp_dir().join("../site")));
        assert!(local(&std::env::temp_dir()));
        #[cfg(windows)]
        assert!(!local(Path::new(r"\\server\share\site")));
    }
    #[test]
    fn physical_comparison_is_finite_and_submillimetre() {
        assert!(near([1., 2., 3.], [1., 2., 3.0000001]));
        assert!(!near([1., 2., 3.], [1., 2., 3.001]));
        assert!(!near([1., 2., 3.], [1., 2., f64::NAN]));
    }
}
