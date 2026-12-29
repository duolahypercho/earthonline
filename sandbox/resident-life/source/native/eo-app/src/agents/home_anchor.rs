//! Bind planned, supported private entrances to the original residential
//! frontage before the first resident is generated. This is a child of
//! loaded_homes so the startup and live paths share the same source proof.
use super::{HomeUnits, LIMIT, distance, observe, raw_key};
use anyhow::{Result, ensure};
use eo_data::places::{DoorAnchor, Place, PlaceIndex};
use eo_render::enterable::KitEntry;
use std::{collections::HashSet, sync::Arc};

// PlaceIndex's footprint coordinates are f32; the kit plans in f64.
const RING_EPS_M: f64 = 0.002;

fn frontage(place: &Place, entry: &KitEntry) -> bool {
    let ring = &entry.ring;
    let Some(edge) = entry.door.edge else { return false };
    if ring.len() < 3 || edge >= ring.len()
        || !ring.iter().flatten().all(|v| v.is_finite())
    {
        return false;
    }
    let a = ring[edge];
    let b = ring[(edge + 1) % ring.len()];
    let [dx, dz] = [b[0] - a[0], b[1] - a[1]];
    let length = dx.hypot(dz);
    if !(length > 0. && length.is_finite()) { return false; }
    let [ux, uz] = [dx / length, dz / length];
    // Use the same outward winding convention as doorway_on_ring, with a
    // local origin to avoid cancellation at distant world coordinates.
    let area: f64 = ring.iter().zip(ring.iter().cycle().skip(1))
        .map(|(p, q)| (p[0]-a[0]) * (q[1]-a[1]) - (p[1]-a[1]) * (q[0]-a[0]))
        .sum();
    if !area.is_finite() || area.abs() < 1e-8 { return false; }
    let normal = [uz * area.signum(), -ux * area.signum()];
    let axis = |p: [f64; 2]| (p[0]-a[0]) * ux + (p[1]-a[1]) * uz;
    let depth = |p: [f64; 2]| (p[0]-a[0]) * normal[0] + (p[1]-a[1]) * normal[1];
    let midpoint = [(a[0]+b[0]) * 0.5, (a[1]+b[1]) * 0.5];
    let [nx, nz] = place.door.normal;
    let [tx, tz] = entry.door.basis.u;
    let half = 0.5 * (entry.door.s1 - entry.door.s0);
    let centre = axis(entry.mouth);
    // The original anchor is the midpoint of a specific edge. A nearby
    // parallel wall, a corner wrap or a reversed leaf cannot replace it.
    distance(place.door.pos, midpoint) <= RING_EPS_M
        && (nx.hypot(nz) - 1.).abs() <= 1e-5
        && nx * normal[0] + nz * normal[1] >= 1. - 1e-5
        && distance(entry.normal, normal) <= 1e-5
        && (tx.hypot(tz) - 1.).abs() <= 1e-5 && (tx * ux + tz * uz).abs() >= 1. - 1e-5
        && depth(entry.mouth).abs() <= RING_EPS_M
        && half.is_finite() && half > 0.
        && centre >= half && centre <= length - half
}

/// Inputs are already resolved on the background builder. Occupied is
/// keyed by kit building index, never a place or citizen ID. Reject the
/// entire batch if it exceeds the same bound as live observations.
pub(crate) fn align(
    catalog: &PlaceIndex,
    units: &HomeUnits,
    entries: &[Arc<KitEntry>],
    occupied: &HashSet<u32>,
) -> Result<PlaceIndex> {
    ensure!(entries.len() <= LIMIT, "too many residential anchor candidates");
    let mut places = catalog.all().to_vec();
    for entry in entries {
        let Some(key) = raw_key(&entry.id) else { continue };
        if occupied.contains(&entry.building) || entries.iter().any(|other| {
            !std::ptr::eq(entry, other) && (other.building == entry.building
                || raw_key(&other.id) == Some(key)
                || distance(entry.mouth, other.mouth) <= 0.10)
        }) {
            continue;
        }
        let Some(place) = units.address(&entry.id, catalog) else { continue };
        if !frontage(place, entry)
            || catalog.places_in_radius(entry.mouth[0], entry.mouth[1], 0.10)
                .iter().any(|&id| id != place.id)
        {
            continue;
        }
        let mut candidate = place.clone();
        candidate.door = DoorAnchor { pos: entry.mouth, normal: entry.normal };
        // A local validation only. No receipt is published here. The live
        // stream must still observe this same door with a fresh revision.
        if observe(entry, &candidate, 1).is_none() { continue; }
        places[place.id as usize].door = candidate.door;
    }
    ensure!(places.iter().enumerate().all(|(i, p)| p.id as usize == i),
        "unstable residential catalog order");
    Ok(PlaceIndex::from_places(places))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::resolve_with;
    use eo_data::places::PlaceKind;
    use eo_kit::{doors::FrontDoor, frame::Basis};
    use eo_render::enterable::Interior;

    fn place(id: &str, x: f64) -> Place {
        Place {
            id: 0, building_id: id.into(), name: String::new(), kind: PlaceKind::Home,
            door: DoorAnchor { pos: [x + 3., 4.], normal: [0., 1.] },
            centroid: [x + 3., 2.], residential_units: 1, storeys: 1, open_hours: [0., 24.],
        }
    }

    fn entry(id: &str, building: u32, x: f64) -> KitEntry {
        let ring = vec![[x,0.], [x+6.,0.], [x+6.,4.], [x,4.]];
        let basis = Basis { origin: [x+6., 4.], u: [-1., 0.], n: [0., 1.] };
        let floor = 12.;
        let p = |s,z| [x+s, floor, z];
        let walk = vec![
            [p(1.,3.8),p(3.,3.8),p(3.,4.4)],
            [p(1.,3.8),p(3.,4.4),p(1.,4.4)],
        ];
        KitEntry {
            building, id: id.into(), floor, sill: floor, walk, barrier: vec![],
            door: FrontDoor {
                aperture: "front".into(), edge: Some(2), basis,
                s0: 3.5, s1: 4.5, y0: floor+0.02, y1: floor+2.1,
                w0: -0.2, w1: -0.2, hinge_s: 3.5, hinge_w: -0.2,
                recess_s0: 3.4, recess_s1: 4.6, steps: vec![],
            },
            leaf_centre: [x+2., floor+1.06, 3.8], leaf_half: [0.5,1.04,0.03],
            leaf_yaw: 0., hinge: [x+2.5,floor,3.8], swing: 1.,
            mouth: [x+2.,4.], leaf_mid: [x+2.,3.8], normal: basis.n, ring: ring.clone(),
            interior: Interior { floors: vec![(floor,vec![ring])], ..Default::default() },
            entry_gate: None,
        }
    }

    fn source() -> HomeUnits {
        HomeUnits { houses: HashSet::from(["7".to_owned(), "8".to_owned()]) }
    }

    #[test]
    fn order_independent_rebinding_preserves_ids_and_reindexes_cells() {
        let original = PlaceIndex::from_places(vec![place("8", 100.), place("7", 0.)]);
        let a = Arc::new(entry("sf-building-7", 10, 0.));
        let b = Arc::new(entry("8", 11, 100.));
        let p = align(&original, &source(), &[a.clone(),b.clone()], &HashSet::new()).unwrap();
        let q = align(&original, &source(), &[b,a.clone()], &HashSet::new()).unwrap();
        assert!(observe(&a, original.get(1).unwrap(), 1).is_none());
        assert!(observe(&a, p.get(1).unwrap(), 1).is_some());
        assert_eq!(p.len(), original.len());
        for i in 0..2 {
            let before = original.get(i).unwrap();
            let after = p.get(i).unwrap();
            assert_eq!(after.id, before.id);
            assert_eq!(after.building_id, before.building_id);
            assert_eq!(after.door, q.get(i).unwrap().door);
            assert_eq!(after.door.pos[0], before.door.pos[0] - 1.);
            assert_eq!(p.places_in_radius(after.door.pos[0], 4., 0.01), vec![i]);
            assert!(p.places_in_radius(before.door.pos[0], 4., 0.01).is_empty());
        }
    }

    #[test]
    fn resolved_entry_must_correspond_to_the_requested_building_and_radius() {
        let original = PlaceIndex::from_places(vec![place("7", 0.)]);
        let check = |e: KitEntry, radius: f64| {
            resolve_with(&original, &source(), [3.,4.], radius, &HashSet::new(),
                [("7", 10, true)].into_iter(), |_| Some(e.clone())).unwrap().get(0).unwrap().door
        };
        let expected = original.get(0).unwrap().door;
        assert_eq!(check(entry("7", 11, 0.), 10.), expected);
        assert_eq!(check(entry("8", 10, 0.), 10.), expected);
        assert_eq!(check(entry("7", 10, 0.), 0.5), expected);
        assert_eq!(check(entry("7", 10, 0.), 10.).pos, [2.,4.]);
    }

    #[test]
    fn wrong_face_missing_floor_unknown_house_and_occupied_entry_are_unchanged() {
        let original = PlaceIndex::from_places(vec![place("7", 0.)]);
        let check = |e: KitEntry, occupied: HashSet<u32>| {
            let updated = align(&original, &source(), &[Arc::new(e)], &occupied).unwrap();
            assert_eq!(updated.get(0).unwrap().door, original.get(0).unwrap().door);
        };
        let mut e = entry("7", 10, 0.);
        e.normal = [0., -1.];
        check(e, HashSet::new());
        let mut e = entry("7", 10, 0.);
        e.door.edge = Some(0);
        check(e, HashSet::new());
        let mut e = entry("7", 10, 0.);
        e.walk.clear();
        check(e, HashSet::new());
        let mut e = entry("7", 10, 0.);
        for point in e.walk.iter_mut().flatten() {
            if point[2] > 4. { point[2] = 4.29; }
        }
        check(e, HashSet::new());
        check(entry("9", 10, 0.), HashSet::new());
        check(entry("7", 10, 0.), HashSet::from([10]));
    }

    #[test]
    fn duplicate_candidates_and_mixed_addresses_are_rejected() {
        let original = PlaceIndex::from_places(vec![place("7", 0.)]);
        let a = Arc::new(entry("7", 10, 0.));
        let duplicate = Arc::new(entry("sf-building-7", 11, 0.));
        let p = align(&original, &source(), &[a.clone(),duplicate], &HashSet::new()).unwrap();
        assert_eq!(p.get(0).unwrap().door, original.get(0).unwrap().door);
        let p = align(&original, &source(), &[a.clone(),a.clone()], &HashSet::new()).unwrap();
        assert_eq!(p.get(0).unwrap().door, original.get(0).unwrap().door);
        let mut shop = place("sf-building-7", 0.);
        shop.kind = PlaceKind::Cafe;
        shop.residential_units = 0;
        let mixed = PlaceIndex::from_places(vec![place("7",0.),shop]);
        let p = align(&mixed, &source(), &[a], &HashSet::new()).unwrap();
        assert_eq!(p.get(0).unwrap().door, mixed.get(0).unwrap().door);
        assert_eq!(p.get(1).unwrap().door, mixed.get(1).unwrap().door);
    }
}
