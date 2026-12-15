//! (`--low-frontage-floor`, off by default; `--no-low-frontage-floor`: the
//! fronts as before) A kit building that fronts two streets at different
//! levels stands on the lower one where the records say it opens onto it.
//!
//! The planner picks a building's front in plan alone (eo-kit
//! `choose_archetype_front_edge`: the nearest street, longer edges first), and
//! the floor is read off that front (`kit_floor`, eo-street
//! `street_front_floor`). Where the front is the upper of two streets the
//! building meets (Bush over Stockton at the Stockton Street Tunnel, a corner
//! on a bridge approach, a through lot on a hillside) the floor stands at the
//! upper walk and a blank skirt wall a storey or more tall faces the lower
//! street, where the real building has its shopfronts and doors.
//!
//! With the switch, the pick installed here (eo-kit `set_front_pick`) moves the
//! front to another street edge of the probe frame when all of these hold:
//! * the edge is a street return as eo-kit `promote_street_returns` takes one:
//!   not a party wall, at least `MIN_STREET_RETURN_M` long, facing another way
//!   than the front (not a piece of the front's own line), facing a street
//!   (`edge_street_score`, rank 0: not a service lane) within
//!   `STREET_RETURN_REACH_M`, with no footprint between (`return_occluded`);
//! * the drawn surface just past the outlines in front of it is paving at most
//!   of the floor probe stations (as `front_walk_level` marches out to it);
//! * the floor it would give (eo-street `street_front_floor` off the edge the
//!   planned frame stands on, eo-kit `planned_front_edge`, as the kit floor
//!   reads its front: the surface in front of it raised to its walk) lies at
//!   least one of the building's own storeys (recorded height over recorded
//!   storeys) below the floor read off the chooser's front;
//! * a record puts the building's ground on that street, in this order: its
//!   OSM address names the street the edge faces; else, when the address names
//!   no street the chooser's front faces either (none recorded, or another
//!   street), the lidar survey's lowest ground under the footprint
//!   (sf-building-record `lidar.groundM`, DataSF `gnd_min_m`, joined for the
//!   whole footprint with no deck over it) stands within half a storey of that
//!   floor. An address on the upper street keeps the front where it is.
//! Of several such edges the lowest floor wins. Everything that plans the
//! building (the kit tiles, collision, the far layer, the shop lights, the
//! yards) then reads that front, so the floor, the shop ground and the entrance
//! move to the lower street together; the old front becomes a street return
//! whose lower storeys stand behind the upper street's paving.

use eo_kit::pipeline::{FrontPick, FrontPickInput, planned_front_edge};
use eo_kit::street::{FrontChoice, MIN_FRONT_EDGE_M, MIN_PARALLEL, MIN_STREET_RETURN_M, STREET_FRONT_REACH_M, STREET_RETURN_REACH_M, edge_street_score, facing_distance, return_occluded};
use eo_street::grounding::FrontEdge;
use eo_street::{GroundClass, StreetWorld};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

/// eo-app's switch: `--low-frontage-floor` / `--no-low-frontage-floor`.
pub fn set(on: bool) {
    eo_kit::pipeline::set_low_frontage_floor(on);
}

/// Whether `--low-frontage-floor` is on.
pub fn on() -> bool {
    eo_kit::pipeline::low_frontage_floor()
}

/// The centreline pieces' cell (m) for finding the street an edge faces.
const NAME_CELL_M: f64 = 64.0;

/// How near the lidar's lowest ground stands to the lower walk to put the
/// building's ground there, in the building's own storeys: within half a
/// storey it is that street's ground storey, not the one above it.
const SURVEY_REACH_STOREYS: f64 = 0.5;

/// A digest of this file (build.rs), so tiles cooked by another pick are never read.
const SOURCE_HASH: &str = env!("LOW_FRONTAGE_SOURCE_HASH");

struct Pieces {
    /// (start, unit direction, length, normalised street name)
    pieces: Vec<([f64; 2], [f64; 2], f64, String)>,
    cells: HashMap<(i64, i64), Vec<u32>>,
}

struct Ctx {
    sw: Arc<StreetWorld>,
    /// The city's record id per building (the building record's key).
    ids: Vec<String>,
    /// The normalised street names a building's recorded address names.
    addr: HashMap<u32, Vec<String>>,
    pieces: OnceLock<Pieces>,
    /// The lidar lowest ground per record id (whole-footprint join, no deck over it).
    ground: OnceLock<HashMap<String, f64>>,
    picks: RwLock<HashMap<u32, Option<FrontChoice>>>,
}

/// A street name as an address and a centreline both write it, for comparing:
/// lower case, letters and digits only ("Stockton Street" -> "stocktonstreet").
fn norm(name: &str) -> String {
    name.chars().filter(|c| c.is_ascii_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// The streets an OSM address names: each `;`-separated part without its
/// house number ("600;604 Bush Street" -> ["bushstreet"]).
pub fn address_streets(addr: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for part in addr.split(';') {
        let part = part.trim();
        let street = match part.split_once(' ') {
            Some((first, rest)) if first.chars().next().is_some_and(|c| c.is_ascii_digit()) => rest,
            _ => part,
        };
        let n = norm(street);
        if !n.is_empty() && !n.chars().all(|c| c.is_ascii_digit()) && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

fn front_edge(e: &eo_kit::frame::Edge) -> FrontEdge {
    FrontEdge { start: [e.start.x, e.start.z], u: [e.u.x, e.u.z], n: [e.n.x, e.n.z], length: e.length }
}

impl Ctx {
    fn pieces(&self) -> &Pieces {
        self.pieces.get_or_init(|| {
            let mut pieces = vec![];
            let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
            for s in &self.sw.city.segments {
                let name = norm(&s.street_name);
                if name.is_empty() {
                    continue;
                }
                for w in s.points.windows(2) {
                    let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                    let len = dx.hypot(dz);
                    if !(len > 1e-6) {
                        continue;
                    }
                    let id = pieces.len() as u32;
                    pieces.push((w[0], [dx / len, dz / len], len, name.clone()));
                    let (x0, x1) = (w[0][0].min(w[1][0]), w[0][0].max(w[1][0]));
                    let (z0, z1) = (w[0][1].min(w[1][1]), w[0][1].max(w[1][1]));
                    for gx in (x0 / NAME_CELL_M).floor() as i64..=(x1 / NAME_CELL_M).floor() as i64 {
                        for gz in (z0 / NAME_CELL_M).floor() as i64..=(z1 / NAME_CELL_M).floor() as i64 {
                            cells.entry((gx, gz)).or_default().push(id);
                        }
                    }
                }
            }
            Pieces { pieces, cells }
        })
    }

    /// The name of the street `e` faces: the nearest named centreline piece out in front of it.
    fn street_faced(&self, e: &eo_kit::frame::Edge) -> Option<String> {
        let p = self.pieces();
        let (mx, mz) = (e.midpoint.x, e.midpoint.z);
        let r = (STREET_FRONT_REACH_M / NAME_CELL_M).ceil() as i64;
        let (cx, cz) = ((mx / NAME_CELL_M).floor() as i64, (mz / NAME_CELL_M).floor() as i64);
        let mut best: Option<(f64, u32)> = None;
        for gx in cx - r..=cx + r {
            for gz in cz - r..=cz + r {
                for &id in p.cells.get(&(gx, gz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let (a, u, len, _) = &p.pieces[id as usize];
                    if let Some(d) = facing_distance(e, a[0], a[1], u[0], u[1], *len)
                        && best.is_none_or(|b| d < b.0)
                    {
                        best = Some((d, id));
                    }
                }
            }
        }
        best.map(|(_, id)| p.pieces[id as usize].3.clone())
    }

    /// The lidar survey's lowest ground under building `b`, in drawn metres.
    fn lidar_ground(&self, b: u32) -> Option<f64> {
        let map = self.ground.get_or_init(|| {
            let Some(root) = eo_kit::repo_root() else { return HashMap::new() };
            let path = root.join("public/data/sf").join(eo_data::building_record::FILE);
            let h = eo_data::groundscale::height_scale();
            match eo_data::building_record::load(&path, None) {
                Ok((_, recs)) => recs
                    .into_iter()
                    .filter_map(|(id, r)| {
                        let l = r.lidar?;
                        (l.conf.whole() && !l.overhead).then_some(())?;
                        Some((id, l.ground_m? * h))
                    })
                    .collect(),
                Err(e) => {
                    eprintln!("low frontage floor: building record not read ({e:#}); addresses only");
                    HashMap::new()
                }
            }
        });
        map.get(self.ids.get(b as usize)?).copied()
    }

    /// Whether most floor probe stations in front of `e` meet paving past the outlines.
    fn paved_majority(&self, e: &FrontEdge) -> bool {
        let o = &self.sw.o;
        let reach = o.frontage_reach + o.frontage_past_line;
        let step = o.frontage_step.max(0.05);
        let mut paved = 0;
        for k in 0..o.floor_probe_stations {
            let t = self.sw.floor_probe_t(k);
            let (bx, bz) = (e.start[0] + e.u[0] * e.length * t, e.start[1] + e.u[1] * e.length * t);
            let mut d = o.walk_probe_m;
            while d <= reach + 1e-9 {
                let (x, z) = (bx + e.n[0] * d, bz + e.n[1] * d);
                if !self.sw.buildings.contains(x, z) {
                    if matches!(self.sw.ground_at(x, z).class, GroundClass::Paving(_)) {
                        paved += 1;
                    }
                    break;
                }
                d += step;
            }
        }
        2 * paved > o.floor_probe_stations
    }

    fn pick(&self, i: &FrontPickInput) -> Option<FrontChoice> {
        if let Some(v) = self.picks.read().ok().and_then(|p| p.get(&i.self_id).cloned()) {
            return v;
        }
        let v = self.decide(i);
        if let Ok(mut p) = self.picks.write() {
            p.insert(i.self_id, v.clone());
        }
        v
    }

    fn decide(&self, i: &FrontPickInput) -> Option<FrontChoice> {
        if i.front.source != "street" && i.front.source != "service" {
            return None;
        }
        let storey = i.classified.height / i.classified.storeys.max(1.0);
        if !(storey > 0.0) {
            return None;
        }
        let ring: Vec<[f64; 2]> = i.rec.polygon.iter().map(|p| [p.x, p.z]).collect();
        let front = i.frame.edges.iter().find(|e| e.index == i.front.index)?;
        // floors read off the edge the planned frame stands on (`kit_floor`), as the probe's edge
        // and a stucco row's rebuilt front differ
        let planned = |f: &FrontChoice| planned_front_edge(i.rec, i.classified, i.frame, f).map(|e| front_edge(&e));
        let floor = self.sw.street_front_floor(&ring, planned(i.front).as_ref()).y;
        let streets = self.addr.get(&i.self_id);
        let names = |e: &eo_kit::frame::Edge| streets.is_some_and(|s| self.street_faced(e).is_some_and(|n| s.contains(&n)));
        let mut front_named: Option<bool> = None;
        let mut best: Option<(f64, FrontChoice)> = None;
        for e in &i.frame.edges {
            if e.index == i.front.index {
                continue;
            }
            // a street return as eo-kit `promote_street_returns` takes one: not a party wall, long
            // enough, facing another way than the front (a piece of the front's own line meets the
            // same street), a street (not a service lane) within the return reach, no footprint between
            if e.party || !(e.length >= MIN_STREET_RETURN_M) || e.n.x * front.n.x + e.n.z * front.n.z >= MIN_PARALLEL {
                continue;
            }
            let Some(score) = edge_street_score(e, &i.world.streets, MIN_FRONT_EDGE_M) else { continue };
            if score.rank != 0 || score.distance > STREET_RETURN_REACH_M || return_occluded(e, score.distance, &i.world.occlusion, i.self_id) {
                continue;
            }
            // the floor this edge would give, read as the kit floor reads its front (a yard or bank
            // between the outline and a lower walk holds it up)
            let choice = FrontChoice { index: e.index, source: "street", distance: Some(score.distance), occluded: Some(false) };
            let Some(fe) = planned(&choice) else { continue };
            let low = self.sw.street_front_floor(&ring, Some(&fe)).y;
            if floor - low < storey || best.as_ref().is_some_and(|b| low >= b.0) || !self.paved_majority(&fe) {
                continue;
            }
            // a record puts the building's ground on this street: the address names it; else, with
            // no address on the upper street, the survey's lowest ground stands at that floor
            let surveyed = || self.lidar_ground(i.self_id).is_some_and(|g| (g - low).abs() <= SURVEY_REACH_STOREYS * storey);
            if !names(e) && (*front_named.get_or_insert_with(|| names(front)) || !surveyed()) {
                continue;
            }
            best = Some((low, choice));
        }
        best.map(|(_, f)| f)
    }
}

/// Install the pick over `sw` (the street world every kit floor stands on) for
/// `city`'s buildings, replacing any before it. Cheap: the building record is
/// digested for the cache key here and parsed on the first pick that needs it.
/// (The addresses come from the city file, which the kit key already reads.)
pub fn install(sw: Arc<StreetWorld>, city: &eo_data::City) {
    use sha2::{Digest, Sha256};
    let record = eo_kit::repo_root().and_then(|r| std::fs::read(r.join("public/data/sf").join(eo_data::building_record::FILE)).ok()).unwrap_or_default();
    let record: String = Sha256::digest(&record).iter().take(8).map(|b| format!("{b:02x}")).collect();
    let ids = city.buildings.iter().map(|b| b.id.clone()).collect();
    let addr = city
        .buildings
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.tags.addr.is_empty())
        .map(|(i, b)| (i as u32, address_streets(&b.tags.addr)))
        .filter(|(_, s)| !s.is_empty())
        .collect();
    let ctx = Arc::new(Ctx { sw, ids, addr, pieces: OnceLock::new(), ground: OnceLock::new(), picks: RwLock::new(HashMap::new()) });
    let pick: FrontPick = Arc::new(move |i: &FrontPickInput| ctx.pick(i));
    eo_kit::pipeline::set_front_pick(pick, format!("{SOURCE_HASH}-{record}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_names_its_streets_without_house_numbers() {
        assert_eq!(address_streets("427 Stockton Street"), vec!["stocktonstreet"]);
        assert_eq!(address_streets("600;604;608;610 Bush Street"), vec!["bushstreet"]);
        assert_eq!(address_streets("2550;2552;2554 California Street"), vec!["californiastreet"]);
        assert_eq!(address_streets("1 Main Street;2 Beale Street"), vec!["mainstreet", "bealestreet"]);
        assert_eq!(address_streets("12;14"), Vec::<String>::new());
        assert_eq!(norm("Stockton Street"), address_streets("427 Stockton Street")[0]);
    }
}
