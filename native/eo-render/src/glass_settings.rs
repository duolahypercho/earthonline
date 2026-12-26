//! Live settings of window glass (`window/glass.tv`, `.reflect`, `.dirt`, `.tint`): what the
//! panes of one building, block, drawn area, city or of the world let through and mirror, all of
//! them or one kind (`material/glass/office@building/<id>`), set in the running game (eo-data
//! `scoped`). With nothing set a pane is its kind's shared record, `glass/<kind>` (glass_types.rs).
//!
//! What holds everywhere goes with the kinds' rows (`everywhere`, `Look.lx`). A building that
//! differs has the number of a *set*, every kind's rows with its settings over them, in a tail of
//! the table the facades already read by building (`FacadeGpu::age_buf`, rooms.wgsl
//! `rw_glass_set`): no binding, material or field is for this. Buildings with equal glass share a
//! set. The table is numbered by LOD group, the same near and far, so the city's far layer takes
//! a home's glass from it too, and a landmark's or a region's building is one like any other.
//!
//! With nothing set below a city a frame costs one atomic read.

use crate::glass_types::{ROWS, Rows, TYPES};
use eo_data::geo::GeoFrame;
use eo_data::material_live::{self, LiveRecords};
use eo_data::material_record::{Reach, Value};
use eo_data::scoped::{Here, LatLon, Scope};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const RECORD: &str = "window/glass";
const SETTINGS: [&str; 4] = ["window/glass.tv", "window/glass.reflect", "window/glass.dirt", "window/glass.tint"];

/// Sets of glass a table holds beside everyone's (rooms.wgsl `RW_GLASS_SETS`).
pub const SETS: usize = 255;
/// Of one frame, for buildings an edit may reach. An edit to a block is done in one frame; one to
/// an area as large as a city (`city/<id>` costs nothing) takes about a second, a part a frame.
const BUDGET: Duration = Duration::from_millis(1);

/// A building with windows: its row in the facades' table, its id and where it stands.
#[derive(Clone)]
pub struct Owner {
    pub group: u32,
    pub id: Box<str>,
    pub at: LatLon,
}

type Owners = Box<dyn Fn() -> Vec<Owner> + Send + Sync>;
/// The outline of the block a point names.
type Block = fn(&str) -> Option<Vec<LatLon>>;

struct City {
    owners: Owners,
    block: Block,
    made: OnceLock<Arc<[Owner]>>,
}
static CITY: OnceLock<City> = OnceLock::new();

/// The city the renderer draws. `owners` is asked for once, at the first edit that needs it.
pub fn set_city(owners: Owners, block: Block) {
    CITY.get_or_init(|| City { owners, block, made: OnceLock::new() });
}

/// Every building of the city by its LOD group: the kit's, the ones built in Blender, landmarks.
/// The ids are the walls' (wall_settings.rs): `sf-building-<record>`, or a landmark's own.
pub fn city_owners(city: &eo_data::City, kit: Option<&crate::kit::KitSet>, authored: &HashMap<String, u32>, landmarks: Option<&crate::landmarks::LandmarkStatic>) -> Vec<Owner> {
    let frame = GeoFrame::of_city(&city.meta);
    let at = |x: f64, z: f64| {
        let (lat, lon) = frame.lat_lon(x, z);
        [lat, lon]
    };
    let mut out = vec![];
    for (i, b) in city.buildings.iter().enumerate() {
        let kit = || kit.and_then(|k| k.building_group.get(i).copied()).filter(|g| *g != crate::scene::NO_GROUP);
        let Some(group) = authored.get(&b.id).copied().or_else(kit) else { continue };
        let n = b.ring.len().max(1) as f64;
        let (x, z) = b.ring.iter().fold((0.0, 0.0), |a, p| (a.0 + f64::from(p[0]), a.1 + f64::from(p[1])));
        let id = format!("sf-building-{}", b.id.trim_start_matches("sf-building-")).into();
        out.push(Owner { group, id, at: at(x / n, z / n) });
    }
    if let Some(l) = landmarks {
        out.extend(l.boxes.iter().zip(l.group_base..).map(|((id, lo, hi), group)| {
            let middle = |k: usize| f64::from(lo[k] + hi[k]) / 2.0;
            Owner { group, id: id.as_str().into(), at: at(middle(0), middle(2)) }
        }));
    }
    out
}

/// Rows the set numbers of `groups` buildings take, four a row.
fn number_rows(groups: u32) -> u32 {
    groups.max(1).div_ceil(4)
}

/// Rows after the buildings' own in the facades' table: the set numbers, then the sets.
pub fn tail_rows(groups: u32) -> u32 {
    number_rows(groups) + (SETS * ROWS) as u32
}

/// `base` with what is set at `here` over it, each kind of glass on its own.
fn rows_at(s: &LiveRecords, here: &Here, base: &Rows) -> Rows {
    let mut rows = *base;
    for (k, name) in TYPES.iter().enumerate() {
        let id = format!("glass/{name}");
        let here = Here { material: Some(&id), ..*here };
        let get = |setting: &str, own: Value| s.resolve(setting, &here, &own).unwrap_or_else(|e| panic!("{setting}: {e:#}"));
        let number = |setting: &str, v: &mut f32| match get(setting, Value::Number(f64::from(*v))) {
            f if f.from.is_none() => false,
            f => {
                if let Value::Number(set) = f.value {
                    *v = set as f32;
                }
                true
            }
        };
        let (optics, rest) = rows[2 * k..2 * k + 2].split_at_mut(1);
        let [tv_a, tv_b, reflect_a, reflect_b] = &mut optics[0];
        // both of the kind's products: a building with its glass set has that one
        for (tv, reflect) in [(tv_a, reflect_a), (tv_b, reflect_b)] {
            let (passes, mirrors) = (number(SETTINGS[0], tv), number(SETTINGS[1], reflect));
            // no pane gives more light than it gets: what is not set gives way, else what passes
            if *tv + *reflect > 1.0 {
                if passes && !mirrors { *reflect = 1.0 - *tv } else { *tv = 1.0 - *reflect }
            }
        }
        number(SETTINGS[2], &mut rest[0][0]);
        let tint = Value::Vector(rest[0][1..].iter().map(|v| f64::from(*v)).collect());
        if let Value::Vector(set) = get(SETTINGS[3], tint).value {
            rest[0][1..].iter_mut().zip(set).for_each(|(v, set)| *v = set as f32);
        }
    }
    rows
}

/// The kinds' rows where no building has its own: `base`, the shared records as they are now, with
/// what is set for the city or the world over it. A region is no part of the city.
pub(crate) fn everywhere(s: &mut LiveRecords, regional: bool, base: &Rows) -> Rows {
    if s.scoped_revision() == 0 || !ready(s) {
        return *base;
    }
    let city = if regional { Here::default() } else { crate::wall_settings::everywhere(s) };
    rows_at(s, &city, base)
}

fn ready(s: &mut LiveRecords) -> bool {
    s.add_settings().and_then(|()| s.add_shared()).inspect_err(|e| eprintln!("window glass: {e:#}")).is_ok()
}

/// The places below a city where glass is set, as a first test of whether a building is in one.
#[derive(Default)]
struct Places {
    buildings: HashSet<String>,
    /// South-west and north-east corners.
    boxes: Vec<[LatLon; 2]>,
}

impl Places {
    fn is_empty(&self) -> bool {
        self.buildings.is_empty() && self.boxes.is_empty()
    }

    fn may_hold(&self, o: &Owner) -> bool {
        self.buildings.contains(&*o.id) || self.boxes.iter().any(|[lo, hi]| (0..2).all(|k| lo[k] <= o.at[k] && o.at[k] <= hi[k]))
    }

    fn add(&mut self, outline: &[LatLon]) {
        let side = |k: usize, f: fn(f64, f64) -> f64| outline.iter().map(|p| p[k]).reduce(f).unwrap_or(0.0);
        let (mut lo, mut hi) = ([side(0, f64::min), side(1, f64::min)], [side(0, f64::max), side(1, f64::max)]);
        if hi[1] - lo[1] > 180.0 {
            // across the 180th meridian
            (lo[1], hi[1]) = (-180.0, 180.0);
        }
        self.boxes.push([lo, hi]);
    }
}

/// Which glass each building of one facades' table has.
pub struct BuildingGlass {
    groups: u32,
    /// Each building's set, 0: everyone's.
    number: Vec<u8>,
    /// The sets and how many buildings have each.
    sets: Vec<(Rows, u32)>,
    full: bool,
    /// The settings' and the records' revisions the numbers are from.
    seen: (u64, u64),
    base: Rows,
    all: Rows,
    places: Places,
    blocks: HashMap<String, Option<Vec<LatLon>>>,
    /// Owners with a set of their own before this edit: they are looked at first.
    before: Vec<u32>,
    with_own: Vec<u32>,
    /// The next owner to look at.
    next: usize,
}

impl BuildingGlass {
    pub fn new(groups: u32) -> Self {
        let groups = groups.max(1);
        Self {
            groups, number: vec![], sets: vec![], full: false, seen: (0, 0), base: [[0.0; 4]; ROWS], all: [[0.0; 4]; ROWS],
            places: Places::default(), blocks: HashMap::new(), before: vec![], with_own: vec![], next: usize::MAX,
        }
    }

    /// Once a frame, for the city's table.
    pub fn city(&mut self, write: impl FnMut(u64, &[[f32; 4]])) {
        if self.idle() {
            return;
        }
        let Some(city) = CITY.get() else { return };
        self.update(&mut material_live::store(), crate::wall_settings::everywhere, &|| city.made.get_or_init(|| (city.owners)().into()).clone(), city.block, write);
    }

    /// Once a frame, for a region's table.
    pub fn region(&mut self, owners: &Arc<[Owner]>, write: impl FnMut(u64, &[[f32; 4]])) {
        if self.idle() {
            return;
        }
        self.update(&mut material_live::store(), |_| Here::default(), &|| owners.clone(), |_| None, write);
    }

    /// Nothing is set anywhere, and no building has a set from before.
    fn idle(&self) -> bool {
        material_live::scoped_revision() == 0 && self.with_own.is_empty() && self.before.is_empty()
    }

    fn update(&mut self, s: &mut LiveRecords, city: fn(&LiveRecords) -> Here<'static>, owners: &dyn Fn() -> Arc<[Owner]>, block: Block, mut write: impl FnMut(u64, &[[f32; 4]])) {
        if !ready(s) {
            return;
        }
        let now = (s.scoped_revision(), s.revision());
        if now != self.seen {
            self.seen = now;
            self.begin(s, &city(s), block);
        }
        if self.before.is_empty() && self.next == usize::MAX {
            return;
        }
        let owners = owners();
        let started = Instant::now();
        while !self.before.is_empty() || self.next < owners.len() {
            let had = self.before.pop();
            let i = had.unwrap_or_else(|| {
                self.next += 1;
                self.next as u32 - 1
            });
            let o = &owners[i as usize];
            let rows = if self.places.may_hold(o) { rows_at(s, &Here { building: Some(&o.id), at: Some(o.at), ..city(s) }, &self.base) } else { self.all };
            let (old, new) = self.give(o.group, &rows, &mut write);
            // (one looked at first is met again on the way through)
            if new != 0 && (had.is_some() || old == 0) {
                self.with_own.push(i);
            }
            // (the clock is read now and then: most owners are out of every place and cost nothing)
            if (i % 64 == 0 || rows != self.all) && started.elapsed() > BUDGET {
                return;
            }
        }
        self.next = usize::MAX;
    }

    /// An edit: look at the buildings that have their own glass again, then at every one if any
    /// place below the city is set.
    fn begin(&mut self, s: &LiveRecords, city: &Here, block: Block) {
        self.base = crate::glass_types::of(s);
        self.all = rows_at(s, city, &self.base);
        self.places = Places::default();
        let of_glass = |name: &String| SETTINGS.contains(&name.as_str());
        for (text, edits) in &s.layer().at {
            if !edits.values.keys().any(of_glass) {
                continue;
            }
            // (the layer's scopes were read when it was taken)
            let Some((kind, id)) = Scope::parse(text).ok().and_then(|scope| scope.place) else { continue };
            match kind {
                Reach::Building => {
                    self.places.buildings.insert(id.to_owned());
                }
                Reach::Block => {
                    if let Some(ring) = self.blocks.entry(id.to_owned()).or_insert_with(|| block(id)) {
                        self.places.add(ring);
                    }
                }
                // (`material/<id>@area/<name>` names an area whose own edits hold the outline)
                Reach::Area => {
                    if let Some(ring) = s.layer().at.get(&format!("area/{id}")).and_then(|e| e.outline.as_ref()) {
                        self.places.add(ring);
                    }
                }
                _ => {}
            }
        }
        // (with those the edit before this one had not come to)
        self.before.append(&mut self.with_own);
        self.next = if self.places.is_empty() { usize::MAX } else { 0 };
    }

    /// The building at `group` of the table has `rows` from here on. Its set until now, and its set.
    fn give(&mut self, group: u32, rows: &Rows, write: &mut impl FnMut(u64, &[[f32; 4]])) -> (u8, u8) {
        if group >= self.groups {
            return (0, 0);
        }
        if self.number.is_empty() {
            self.number = vec![0; self.groups as usize];
        }
        let old = self.number[group as usize];
        let new = if *rows == self.all { 0 } else { self.set(rows, old, write) };
        if new == old {
            return (old, new);
        }
        if old != 0 {
            self.sets[old as usize - 1].1 -= 1;
        }
        if new != 0 {
            self.sets[new as usize - 1].1 += 1;
        }
        self.number[group as usize] = new;
        let first = group / 4 * 4;
        let row: [f32; 4] = std::array::from_fn(|k| self.number.get(first as usize + k).map_or(0.0, |n| f32::from(*n)));
        write(u64::from(self.groups + number_rows(self.groups) - 1 - group / 4), &[row]);
        (old, new)
    }

    /// The number of the set `rows`, made if no building has it. `old`: the asker's until now,
    /// free to be written over when it has it alone.
    fn set(&mut self, rows: &Rows, old: u8, write: &mut impl FnMut(u64, &[[f32; 4]])) -> u8 {
        if let Some(i) = self.sets.iter().position(|(r, uses)| *uses > 0 && r == rows) {
            return i as u8 + 1;
        }
        let alone = (old != 0 && self.sets[old as usize - 1].1 == 1).then(|| old as usize - 1);
        let free = alone.or_else(|| self.sets.iter().position(|(_, uses)| *uses == 0)).or_else(|| (self.sets.len() < SETS).then_some(self.sets.len()));
        let Some(i) = free else {
            if !std::mem::replace(&mut self.full, true) {
                eprintln!("window glass: more than {SETS} different glasses are set at once; the rest have the nearest of them");
            }
            let far = |r: &Rows| r.iter().flatten().zip(rows.iter().flatten()).map(|(a, b)| (a - b).abs()).sum::<f32>();
            let near = self.sets.iter().enumerate().min_by(|a, b| far(&a.1.0).total_cmp(&far(&b.1.0))).map_or(0, |(i, _)| i);
            return near as u8 + 1;
        };
        if i == self.sets.len() {
            self.sets.push((*rows, 0));
        } else {
            self.sets[i].0 = *rows;
        }
        write(u64::from(self.groups + number_rows(self.groups)) + (i * ROWS) as u64, rows);
        i as u8 + 1
    }
}

#[cfg(test)]
#[path = "glass_settings_tests.rs"]
mod tests;
