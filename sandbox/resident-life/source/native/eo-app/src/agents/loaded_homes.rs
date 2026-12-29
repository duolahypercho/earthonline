//! Observations of loaded, private residential doors. The life thread binds
//! ownership and verifies route support. This module does not open a door,
//! select an occupant or create a home from a generic location.
#[path = "home_anchor.rs"]
pub(super) mod home_anchor;
use crate::kit_doors::KitDoors;
use anyhow::{Context, Result, ensure};
use eo_data::places::{Place, PlaceIndex, PlaceKind};
use eo_render::enterable::{KitEntry, Tri};
use eo_sim::life::residence::LoadedResidence;
use serde_json::Value;
use std::{collections::{HashMap, HashSet}, fs, path::Path, sync::Arc};

const LIMIT: usize = 256;

/// Resolve a stable set of original candidates before population. The
/// caller supplies the renderer's finished kit and its street world.
/// No renderer state, leaf animation or runtime cache is consulted.
pub(super) fn resolve_near(
    catalog: &PlaceIndex,
    units: &HomeUnits,
    city: &eo_kit::city::KitCity,
    set: &eo_render::kit::KitSet,
    focus: [f64; 2],
    radius: f64,
    occupied: &HashSet<u32>,
) -> Result<PlaceIndex> {
    let streets = set.streets.as_deref().context("no kit street world")?;
    ensure!(set.building_group.len() == city.records.len(), "mismatched kit city");
    resolve_with(catalog, units, focus, radius, occupied,
        city.records.iter().enumerate().map(|(i, record)| {
            let group = set.building_group[i];
            let eligible = !city.excluded.contains(&i)
                && record.tenancy.is_empty()
                && raw_key(&record.id) == raw_key(&record.key)
                && group != eo_render::scene::NO_GROUP
                && group.checked_sub(set.group_base)
                    .and_then(|index| set.groups.get(index as usize))
                    .is_some_and(|g| g.kind == eo_render::kit::GROUP_KIND_KIT);
            (record.key.as_str(), i as u32, eligible)
        }),
        |building| eo_render::enterable::kit_entry(city, streets, building))
}

/// Match only local home addresses. The city scan is an identity lookup,
/// never a city-wide entrance cook. Keep duplicates ambiguous even when
/// only one of the records is eligible for a kit shell.
fn resolve_with<'a>(
    catalog: &PlaceIndex,
    units: &HomeUnits,
    focus: [f64; 2],
    radius: f64,
    occupied: &HashSet<u32>,
    records: impl Iterator<Item = (&'a str, u32, bool)>,
    mut entry: impl FnMut(u32) -> Option<KitEntry>,
) -> Result<PlaceIndex> {
    ensure!(focus.iter().all(|n| n.is_finite()) && radius.is_finite()
        && radius > 0. && radius <= 10_000., "invalid local home survey bounds");
    let nearby = catalog.places_of_kind_in_radius(PlaceKind::Home, focus[0], focus[1], radius);
    enum Match { Unknown, Eligible(u32), Rejected }
    let mut local = HashMap::new();
    for id in &nearby {
        let Some(place) = catalog.get(*id) else { continue };
        let Some(key) = raw_key(&place.building_id) else { continue };
        if units.address(key, catalog).is_some_and(|p| p.id == *id) {
            local.insert(key, Match::Unknown);
        }
    }
    if local.is_empty() { return Ok(catalog.clone()); }
    for (id, building, eligible) in records {
        let Some(key) = raw_key(id) else { continue };
        let Some(slot) = local.get_mut(key) else { continue };
        *slot = if matches!(slot, Match::Unknown) && eligible && !occupied.contains(&building) {
            Match::Eligible(building)
        } else {
            Match::Rejected
        };
    }
    // The PlaceIndex orders ties by place ID. Count attempts, including
    // failed plans, to keep the expensive work bounded on difficult blocks.
    let mut entries = Vec::new();
    let mut attempts = 0;
    for id in nearby {
        let Some(place) = catalog.get(id) else { continue };
        let Some(key) = raw_key(&place.building_id) else { continue };
        let Some(Match::Eligible(building)) = local.get(key) else { continue };
        if attempts == LIMIT { break; }
        attempts += 1;
        let Some(door) = entry(*building) else { continue };
        if door.building == *building && raw_key(&door.id) == Some(key)
            && distance(door.mouth, focus) <= radius
        {
            entries.push(Arc::new(door));
        }
    }
    if entries.is_empty() { return Ok(catalog.clone()); }
    home_anchor::align(catalog, units, &entries, occupied)
}

/// PlaceIndex can infer one unit from residential use when the source
/// count is absent. Retain only independently observed single-unit houses.
#[derive(Default)]
pub(crate) struct HomeUnits {
    houses: HashSet<String>,
}

fn raw_key(id: &str) -> Option<&str> {
    let raw = id.strip_prefix("sf-building-").unwrap_or(id);
    (!raw.is_empty() && raw.trim() == raw && !raw.starts_with("sf-building-")).then_some(raw)
}

fn single_house(key: &str, row: &Value) -> bool {
    let identity = row["id"].as_str() == Some(key)
        || row["id"].as_u64().is_some_and(|id| id.to_string() == key);
    identity && row["use"] == "house" && row["residentialUnits"].as_u64() == Some(1)
        && row["enterable"]["access"] == "residents"
        && row["enterable"]["levels"].as_array().is_some_and(|v| v.len() == 1 && v[0] == 0)
        && row["groundFloor"]["units"].as_array().is_some_and(Vec::is_empty)
        && row["groundFloor"]["lobby"].is_null()
}

impl HomeUnits {
    /// One-time local source audit, outside the frame loop. Each tile is
    /// dropped before the next one is read. Duplicate source keys are
    /// ambiguous even if the two advertised counts happen to agree.
    pub(crate) fn load(repo: &Path) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut source = Self::default();
        for name in ["v1", "v1-pack"] {
            let dir = repo.join("public/data/sf/building-metadata").join(name);
            let index = dir.join("index.json");
            if !index.is_file() { continue; }
            let index: Value = serde_json::from_slice(&fs::read(index)?)?;
            for tile in index["tiles"].as_object().context("missing building tiles")?.values() {
                let file = tile["file"].as_str().context("missing tile name")?;
                ensure!(Path::new(file).file_name().and_then(|s| s.to_str()) == Some(file)
                    && file.ends_with(".json"), "invalid building tile path");
                let tile: Value = serde_json::from_slice(&fs::read(dir.join(file))?)?;
                ensure!(tile["schema"] == "eo-building-metadata-v1", "unverified housing metadata");
                let records = tile["buildings"].as_object().context("missing building records")?;
                for (id, row) in records {
                    let Some(key) = raw_key(id) else { continue };
                    if !seen.insert(key.to_owned()) {
                        source.houses.remove(key);
                    } else if single_house(key, row) {
                        source.houses.insert(key.to_owned());
                    }
                }
            }
        }
        Ok(source)
    }

    fn address<'a>(&self, id: &str, places: &'a PlaceIndex) -> Option<&'a Place> {
        let raw = raw_key(id)?;
        if !self.houses.contains(raw) { return None; }
        let full = format!("sf-building-{raw}");
        let mut ids = places.by_building(raw).iter().chain(places.by_building(&full));
        let place = places.get(*ids.next()?)?;
        // A qualified lookup falls back to the bare building key.
        // Only a distinct tenant makes the address ambiguous.
        (ids.all(|&id| id == place.id) && place.kind == PlaceKind::Home
            && place.residential_units == 1 && raw_key(&place.building_id) == Some(raw))
            .then_some(place)
    }
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn matches_door(place: &Place, door: [f64; 2], normal: [f64; 2]) -> bool {
    let [x, z] = normal;
    let [a, b] = place.door.normal;
    (x.hypot(z) - 1.).abs() <= 1e-5 && (a.hypot(b) - 1.).abs() <= 1e-5
        && x * a + z * b >= 0.99 && distance(door, place.door.pos) <= 0.10
}

/// Point on an actual level walking triangle, including its shared edges.
/// Ignore sloping ramps and degenerate projections. Coordinates are world
/// metres, so subtract the local origin before taking signed areas.
fn supported(tri: &Tri, at: [f64; 2], floor: f64) -> bool {
    if !tri.iter().all(|p| p.iter().all(|v| v.is_finite()) && (p[1] - floor).abs() < 1e-5) {
        return false;
    }
    let [a, b, c] = tri.map(|p| [p[0] - at[0], p[2] - at[1]]);
    let cross = |p: [f64; 2], q: [f64; 2]| p[0] * q[1] - p[1] * q[0];
    let areas = [cross(a,b), cross(b,c), cross(c,a)];
    let total = areas.iter().sum::<f64>();
    total.abs() > 1e-10 && areas.iter().all(|v| v * total.signum() >= -1e-9)
}

/// The standard apron is exactly 0.30 m deep. Subtracting two world
/// coordinates at its edge can round below the native minimum. Try the
/// adjacent representable point along the dominant normal component;
/// the actual walking triangles still decide support at that point.
fn stance(mouth: [f64; 2], normal: [f64; 2], depth: f64) -> [f64; 2] {
    let mut p = std::array::from_fn(|i| mouth[i] + normal[i] * depth);
    let projected = (p[0] - mouth[0]) * normal[0] + (p[1] - mouth[1]) * normal[1];
    if depth == 0.30 && projected < depth {
        let axis = usize::from(normal[1].abs() > normal[0].abs());
        p[axis] = if normal[axis] > 0. { p[axis].next_up() } else { p[axis].next_down() };
    }
    p
}

fn observe(entry: &KitEntry, place: &Place, revision: u64) -> Option<LoadedResidence> {
    let door = &entry.door;
    let inner = &entry.interior;
    let (floor, polygons) = inner.floors.first()?;
    let [nx, nz] = entry.normal;
    let mouth = entry.mouth;
    let (lx, lz) = door.leaf_centre_xz();
    let offset = [mouth[0] - lx, mouth[1] - lz];
    // Only a level front entrance. A porch stair or an upper-floor
    // threshold needs its own supported transition before it can qualify.
    if revision == 0 || !floor.is_finite() || !entry.sill.is_finite()
        || !entry.floor.is_finite() || (entry.floor - floor).abs() > 1e-5
        || ![door.s0, door.s1, door.y0, door.y1, lx, lz].iter().all(|v| v.is_finite())
        || (door.y0 - entry.sill - 0.02).abs() > 1e-5
        || !entry.leaf_mid.iter().all(|v| v.is_finite())
        || (entry.sill - floor).abs() > 0.03 || !door.steps.is_empty()
        || !inner.exits.is_empty() || entry.entry_gate.is_some() || door.aperture.trim().is_empty()
        || !entry.normal.iter().all(|v| v.is_finite()) || entry.normal != door.basis.n
        || !matches_door(place, mouth, entry.normal) || distance([lx,lz], entry.leaf_mid) > 1e-5
        || !(door.s1 - door.s0 >= 0.7 && door.y1 - door.y0 >= 1.8)
        || (offset[0] * nz - offset[1] * nx).abs() > 0.1
        || !(0. ..=2.).contains(&(offset[0] * nx + offset[1] * nz))
        || polygons.is_empty() || polygons.iter().any(|p| p.len() < 3 || !p.iter().flatten().all(|n| n.is_finite()))
        || inner.rooms.iter().any(|r| matches!(r.kind.as_str(), "shop" | "office" | "restaurant" | "cafe"))
        || crate::shops::is_shop(entry)
    {
        return None;
    }
    // Prefer an actual exterior landing. The kit's level entrance apron
    // can end at exactly 30 cm. Keep the original position, never the
    // inferred place anchor, and test the mouth, midpoint and stance.
    let at = |d: f64| stance(mouth, entry.normal, d);
    let outside = [0.60, 0.45, 0.30].into_iter().map(at).find(|p| {
        let d = (p[0] - mouth[0]) * nx + (p[1] - mouth[1]) * nz;
        (0.30..=2.).contains(&d) && !crate::kit_doors::inside(&entry.ring, p[0], p[1])
            && [mouth, at(d * 0.5), *p].iter()
            .all(|&q| entry.walk.iter().any(|tri| supported(tri, q, *floor)))
    })?;
    Some(LoadedResidence {
        building_id: entry.id.clone(), units: place.residential_units, door: mouth,
        outside, normal: entry.normal, floor_y: *floor, level: 0, revision,
    })
}

/// Call on a change of the open entry set, using a fresh nonzero revision.
/// The result is a current snapshot, in KitDoors' stable building order.
pub(crate) fn loaded_homes(
    doors: &KitDoors, places: &PlaceIndex, source: &HomeUnits, revision: u64,
) -> Vec<LoadedResidence> {
    let entries = doors.open_entries();
    if revision == 0 || entries.is_empty() { return Vec::new(); }
    let mut keys = HashMap::new();
    for entry in &entries {
        if let Some(key) = raw_key(&entry.id) {
            *keys.entry(key).or_insert(0usize) += 1;
        }
    }
    let mut homes = Vec::new();
    for entry in &entries {
        let Some(key) = raw_key(&entry.id) else { continue };
        if keys.get(key) != Some(&1) { continue; }
        let Some(place) = source.address(&entry.id, places) else { continue };
        let Some(home) = observe(entry, place, revision) else { continue };
        if entries.iter().any(|other| other.building != entry.building
            && distance(home.door, other.mouth) <= 0.10)
        {
            continue;
        }
        homes.push(home);
        if homes.len() == LIMIT { break; }
    }
    homes
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::places::DoorAnchor;
    use serde_json::json;

    fn place(id: &str, kind: PlaceKind, units: u32) -> Place {
        Place { id: 0, building_id: id.into(), name: String::new(), kind,
            door: DoorAnchor { pos: [3., 4.], normal: [0., 1.] }, centroid: [3., 2.],
            residential_units: units, storeys: 1, open_hours: [0., 24.] }
    }

    #[test]
    fn rejects_inferred_and_mixed_capacity() {
        let mut row = json!({"id":7,"use":"house","residentialUnits":1,
            "groundFloor":{"units":[],"lobby":null},"enterable":{"access":"residents","levels":[0]}});
        assert!(single_house("7", &row));
        assert!(!single_house("8", &row));
        for units in [Value::Null, json!(0), json!(2)] {
            row["residentialUnits"] = units;
            assert!(!single_house("7", &row));
        }
        row["residentialUnits"] = json!(1);
        row["groundFloor"]["units"] = json!([{"category":"office"}]);
        assert!(!single_house("7", &row));
        row["groundFloor"]["units"] = json!([]);
        row["enterable"]["levels"] = json!([1]);
        assert!(!single_house("7", &row));
    }

    #[test]
    fn only_unique_nearby_available_houses_are_planned_in_catalog_order() {
        let mut homes: Vec<_> = (1..=8).map(|i| place(&i.to_string(), PlaceKind::Home, 1)).collect();
        homes[0].door.pos = [4., 4.];
        homes[6].door.pos = [900., 4.];
        let source = HomeUnits { houses: (1..=7).map(|i| i.to_string()).collect() };
        let catalog = PlaceIndex::from_places(homes);
        let records = [
            ("1", 10, true), ("2", 11, false), ("3", 12, true), ("4", 13, true),
            ("sf-building-4", 14, false), ("5", 15, true), ("6", 16, true),
            ("7", 17, true), ("8", 18, true),
        ];
        let check = |mut records: Vec<(&str,u32,bool)>| {
            let mut planned = Vec::new();
            let out = resolve_with(&catalog, &source, [3.,4.], 100., &HashSet::from([12]),
                records.drain(..), |id| { planned.push(id); None }).unwrap();
            assert_eq!(planned, [15,16,10]);
            assert_eq!(out.len(), catalog.len());
            assert!(out.all().iter().zip(catalog.all()).all(|(a,b)| a.id == b.id && a.door == b.door));
        };
        check(records.to_vec());
        check(records.into_iter().rev().collect());
    }

    #[test]
    fn failed_entrances_still_consume_the_planning_budget() {
        let keys: Vec<_> = (0..LIMIT + 3).map(|i| i.to_string()).collect();
        let source = HomeUnits { houses: keys.iter().cloned().collect() };
        let catalog = PlaceIndex::from_places(keys.iter().map(|id| place(id,PlaceKind::Home,1)).collect());
        let mut count = 0;
        let records = keys.iter().enumerate().map(|(i,k)| (k.as_str(),i as u32,true));
        resolve_with(&catalog, &source, [3.,4.], 1., &HashSet::new(), records, |id| {
            assert_eq!(id as usize, count);
            count += 1;
            None
        }).unwrap();
        assert_eq!(count, LIMIT);
        assert!(resolve_with(&catalog, &source, [f64::NAN,4.], 1., &HashSet::new(),
            std::iter::empty(), |_| panic!("planned with invalid bounds")).is_err());
    }

    #[test]
    fn qualified_key_must_resolve_to_one_private_address() {
        let source = HomeUnits { houses: HashSet::from(["7".to_owned()]) };
        let home = place("7", PlaceKind::Home, 1);
        let places = PlaceIndex::from_places(vec![home.clone()]);
        assert!(source.address("sf-building-7", &places).is_some());
        assert!(source.address("7", &places).is_some());
        let qualified = PlaceIndex::from_places(vec![place("sf-building-7", PlaceKind::Home, 1)]);
        assert!(source.address("7", &qualified).is_some());
        assert!(source.address("sf-building-sf-building-7", &places).is_none());
        let shop = place("sf-building-7", PlaceKind::Cafe, 0);
        assert!(source.address("7", &PlaceIndex::from_places(vec![home, shop])).is_none());
        assert!(source.address("7", &PlaceIndex::from_places(vec![place("7",PlaceKind::Home,2)])).is_none());
    }

    #[test]
    #[ignore = "requires the installed city metadata"]
    fn installed_front_door_source_has_unambiguous_homes() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let units = HomeUnits::load(&repo).expect("original house tile manifests");
        eprintln!("{} documented single-unit addresses before entry and ownership checks", units.houses.len());
        assert!(!units.houses.is_empty());
        assert!(units.houses.iter().all(|s| raw_key(s) == Some(s.as_str())));
    }

    /// CPU-only installed-data proof. The city, streets and kit indices
    /// are shared across the sample. Only one candidate is kept for the
    /// identity/ownership test, even if several pass the geometry checks.
    #[test]
    #[ignore = "requires EO_REPO_ROOT, the installed SF city and a full CPU street index"]
    fn installed_private_entrance_aligns_and_admits_its_owner() {
        use eo_sim::{LifeSim, Network, ParkingDims, SignalTiming, StallRegistry, Standards,
                     VenueRegistry, life::residence::ResidenceAdmission};
        use std::collections::BTreeMap;

        let _world = crate::play::world_lock();
        let _flags = crate::house_furnishings::house_plan_guard();
        eo_render::kit::set_enterable_houses(true);
        let root = Path::new(&std::env::var_os("EO_REPO_ROOT").expect("set EO_REPO_ROOT")).to_path_buf();
        let paths = eo_data::DataPaths::discover().unwrap();
        assert_eq!(paths.repo_root, root);
        let units = HomeUnits::load(&root).unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let catalog = PlaceIndex::load(&paths, &city).unwrap();
        let tenancy = eo_kit::tenancy::Tenancy::load(&root).unwrap();
        let kit = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        drop(tenancy);
        let options = eo_street::StreetOptions::load().unwrap();
        let streets = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&streets, &options);
        let terrain = eo_street::Terrain {
            grid: Arc::new(eo_data::ElevationGrid::load(&paths).unwrap()),
            carpet_lift: options.open_ground_lift,
        };
        let rings = city.buildings.iter().map(|b| b.ring.iter()
            .map(|p| [f64::from(p[0]), f64::from(p[1])]).collect()).collect();
        let street = eo_street::StreetWorld::from_plan(options, streets, plan, terrain,
            eo_street::BuildingIndex::new(rings));

        let mut candidates = Vec::new();
        let mut counts = BTreeMap::<&str, usize>::new();
        let mut seen = HashSet::new();
        let mut ambiguous = HashSet::new();
        for (i, record) in kit.records.iter().enumerate() {
            let Some(key) = raw_key(&record.key) else { continue };
            if !units.houses.contains(key) { continue; }
            if !seen.insert(key) { ambiguous.insert(key); }
            if kit.excluded.contains(&i) || !record.tenancy.is_empty() {
                *counts.entry("excluded_or_tenanted").or_default() += 1;
                continue;
            }
            let Some(place) = units.address(key, &catalog) else {
                *counts.entry("ambiguous_address").or_default() += 1;
                continue;
            };
            candidates.push((place.id, i as u32, key));
        }
        candidates.retain(|(_,_,key)| !ambiguous.contains(key));
        candidates.sort_unstable_by_key(|&(id, building, _)| (id, building));
        let sample = candidates.len().min(LIMIT);
        let mut measured_entries = Vec::new();
        for n in 0..sample {
            let (id, building, key) = candidates[n * candidates.len() / sample];
            let original = catalog.get(id).unwrap();
            let Some(entry) = eo_render::enterable::kit_entry(&kit, &street, building) else {
                *counts.entry("no_kit_entry").or_default() += 1;
                continue;
            };
            assert_eq!(entry.building, building);
            assert_eq!(raw_key(&entry.id), Some(key));
            assert_eq!(raw_key(&city.buildings[building as usize].id), Some(key));
            if matches_door(original, entry.mouth, entry.normal) {
                *counts.entry("already_aligned").or_default() += 1;
                continue;
            }
            if entry.door.edge.is_none() || !entry.door.steps.is_empty()
                || (entry.sill - entry.floor).abs() > 0.03
            {
                *counts.entry("missing_edge_or_raised_entry").or_default() += 1;
                continue;
            }
            let mut measured = original.clone();
            measured.door = DoorAnchor { pos: entry.mouth, normal: entry.normal };
            let Some(receipt) = observe(&entry, &measured, 1) else {
                *counts.entry("unsupported_entry").or_default() += 1;
                continue;
            };
            let edge = entry.door.edge.unwrap();
            let ring = &city.buildings[building as usize].ring;
            if edge >= ring.len() || eo_data::places::doorway_on_ring(ring, Some(edge), None, 1.) != original.door {
                *counts.entry("different_frontage").or_default() += 1;
                continue;
            }
            if catalog.places_in_radius(entry.mouth[0], entry.mouth[1], 0.10)
                .iter().any(|&other| other != id)
            {
                *counts.entry("shared_entrance").or_default() += 1;
                continue;
            }
            *counts.entry("measured_candidates").or_default() += 1;
            measured_entries.push((id, Arc::new(entry), receipt));
        }
        let entries: Vec<_> = measured_entries.iter().map(|(_,e,_)| Arc::clone(e)).collect();
        let aligned = home_anchor::align(&catalog, &units, &entries, &HashSet::new()).unwrap();
        let mut witness = None;
        let mut threshold = None;
        for (id, entry, receipt) in measured_entries {
            if aligned.get(id).unwrap().door.pos != entry.mouth {
                *counts.entry("anchor_refused").or_default() += 1;
                continue;
            }
            *counts.entry("aligned").or_default() += 1;
            let proof = super::super::home_passage::check_installed(&entry, &receipt, None);
            if proof.is_some() {
                *counts.entry("clear_body_and_latch").or_default() += 1;
            }
            if witness.is_none() || (threshold.is_none() && proof.is_some()) {
                witness = Some((id, entry, receipt));
                threshold = proof;
            }
        }
        eprintln!("private entrances: documented={} candidates={} sampled={} reasons={counts:?}",
            units.houses.len(), candidates.len(), sample);
        let (id, entry, receipt) = witness.expect("no newly aligned measured entrance in bounded sample");
        let original = catalog.get(id).unwrap();
        let corrected = aligned.get(id).unwrap();
        assert_eq!(aligned.len(), catalog.len());
        assert_eq!(aligned.counts(), catalog.counts());
        assert_eq!(corrected.id, original.id);
        assert_eq!(corrected.building_id, original.building_id);
        assert_eq!(corrected.kind, PlaceKind::Home);
        assert_eq!(corrected.residential_units, 1);
        assert_eq!(corrected.centroid, original.centroid);
        assert_eq!(corrected.storeys, original.storeys);
        assert_eq!(corrected.open_hours, original.open_hours);
        assert_eq!(corrected.name, original.name);
        assert!(catalog.all().iter().zip(aligned.all()).all(|(a,b)| a.id == b.id
            && a.building_id == b.building_id && a.kind == b.kind && a.residential_units == b.residential_units
            && (a.door == b.door || entries.iter().any(|e| raw_key(&e.id) == raw_key(&a.building_id)
                && b.door.pos == e.mouth && b.door.normal == e.normal))));
        assert!(observe(&entry, original, 1).is_none());
        assert_eq!(observe(&entry, corrected, 1), Some(receipt.clone()));
        assert_eq!(receipt.door, entry.mouth);
        assert_eq!(receipt.normal, entry.door.basis.n);
        assert_eq!(receipt.floor_y, entry.interior.floors[0].0);
        assert!(entry.door.s1 - entry.door.s0 >= 0.70 && entry.door.y1 - entry.door.y0 >= 1.80);
        let (x,z) = entry.door.leaf_centre_xz();
        assert!(distance([x,z], entry.leaf_mid) < 1e-5);
        assert!((entry.sill - receipt.floor_y).abs() <= 0.03);
        assert!((entry.door.y0 - entry.sill - 0.02).abs() < 1e-5);
        assert!(distance(corrected.door.pos, receipt.door) <= 0.10);
        assert!(distance(original.door.pos, receipt.door) > 0.10);
        let [nx, nz] = receipt.normal;
        let [dx, dz] = [receipt.outside[0] - receipt.door[0], receipt.outside[1] - receipt.door[1]];
        assert!((0.30..=2.).contains(&(dx*nx + dz*nz)));
        assert!((dx*nz - dz*nx).abs() <= 0.10);
        assert!(entry.walk.iter().any(|t| supported(t, receipt.outside, receipt.floor_y)));
        let blocked = home_anchor::align(&catalog, &units, std::slice::from_ref(&entry),
            &HashSet::from([entry.building])).unwrap();
        assert_eq!(blocked.get(id).unwrap().door, original.door);
        eprintln!("private entrance: place={id} source={} building={} old={:?} door={:?} outside={:?} floor={} width={} height={}",
            corrected.building_id, entry.building, original.door.pos, receipt.door, receipt.outside,
            receipt.floor_y, entry.door.s1-entry.door.s0, entry.door.y1-entry.door.y0);
        drop((kit, city, street, catalog, blocked));

        // Generate an ordinary resident from the corrected index. The
        // tiny focus radius isolates this unique home, without editing
        // the resident, granting occupancy or creating a synthetic venue.
        let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        let mut life = LifeSim::new(5, Arc::new(aligned),
            StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.enable_vehicles = false;
        life.populate_near(&net, receipt.door, 0.01, 1, 0.);
        let resident = &life.citizens[0];
        assert_eq!(resident.home_place, id);
        assert_eq!(resident.pos, receipt.door);
        let owner = resident.id;
        let household = resident.profile.household_id;
        life.set_daily_residents(&[owner]).unwrap();
        assert_eq!(life.register_residence(receipt.clone(), &[owner]).unwrap(), id);
        assert_eq!(life.residence_admission(&life.citizens[0], id), ResidenceAdmission::Owner);
        assert_eq!(life.residence_receipt(id), Some(&receipt));
        assert_eq!(life.residence_status(id).unwrap()["household"], household);
        assert!(life.venues.is_empty());
        let layout = threshold.expect("no installed private entry with full body and latch clearance");
        let venue = life.register_home_passage(id, &receipt, layout).unwrap();
        assert_eq!(life.home_passage(id), Some(venue));
        // An installed passage alone can never grant an open leaf.
        assert!(!life.begin_home_passage(0, id, false));
    }

    #[test]
    fn support_and_frontage_are_measured_on_the_loaded_level() {
        let tri = [[2., 12., 4.], [4., 12., 4.], [3., 12., 4.3]];
        assert!(supported(&tri, [3., 4.3], 12.));
        assert!(!supported(&tri, [3., 4.31], 12.));
        assert!(!supported(&tri, [3., 4.3], 0.));
        assert!(!supported(&[tri[0]; 3], [3., 4.], 12.));
        let home = place("7", PlaceKind::Home, 1);
        assert!(matches_door(&home, [3.09, 4.], [0., 1.]));
        assert!(!matches_door(&home, [3.11, 4.], [0., 1.]));
        assert!(!matches_door(&home, [3., 4.], [0., -1.]));
    }

    #[test]
    fn exact_apron_edge_survives_world_coordinate_rounding() {
        let mouth = [3., 4.];
        let normal = [0., 1.];
        let p = stance(mouth, normal, 0.30);
        assert!(p[1] - mouth[1] >= 0.30);
        assert!(supported(&[[2., 12., 4.], [4., 12., 4.], [3., 12., 4.3]], p, 12.));
        assert!(!supported(&[[2., 12., 4.], [4., 12., 4.], [3., 12., 4.29]], p, 12.));
        assert_eq!(stance(mouth, normal, 0.60), [3., 4.6]);
    }
}
