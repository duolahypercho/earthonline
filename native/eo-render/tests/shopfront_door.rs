//! The street door of a shop (`shopfront_door`), on the city's own cafes. No GPU.

use eo_data::places::{PlaceIndex, PlaceKind};
use eo_render::shopfront_door::{shopfront_door, swings_with};

/// The cafes the places name whose building has a shop door: what the door is, and how much room
/// there is behind the shop's front for the walk-in cafe (`cafe-01`, 5.3 m wide and 6.7 m deep).
#[test]
fn the_citys_cafes_have_a_shop_door_to_open() {
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
    let places = PlaceIndex::load_from_paths(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let at: std::collections::HashMap<&str, usize> = kc.records.iter().enumerate().map(|(i, r)| (r.id.as_str(), i)).collect();
    let (mut seen, mut planned, mut doors, mut beside_flats) = (0, 0, 0, 0);
    let mut fits = vec![];
    for place in places.places_of_kind(PlaceKind::Cafe).iter().filter_map(|&p| places.get(p)) {
        seen += 1;
        let id = &place.building_id;
        let Some(&i) = at.get(id.as_str()) else { continue };
        let Some(p) = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        planned += 1;
        let Some(d) = shopfront_door(&p.plan) else { continue };
        doors += 1;
        assert!(d.s1 - d.s0 >= 0.75 && d.y1 - d.y0 >= 1.9, "{id}: leaf {:.2} x {:.2} m", d.s1 - d.s0, d.y1 - d.y0);
        assert!(d.hinge_s >= d.s0 - 0.1 && d.hinge_s <= d.s1 + 0.1, "{id}: hinge off the leaf");
        let hung: Vec<&str> = p.plan.parts.iter().filter(|q| swings_with(&d, q)).map(|q| q.kind.as_str()).collect();
        assert!(hung.contains(&"door-leaf") && hung.contains(&"shop-detail"), "{id}: {hung:?}");
        beside_flats += usize::from(eo_kit::doors::front_door(&p.plan).is_some_and(|f| f.aperture != d.aperture));
        let num = |b: &serde_json::Value, k: &str| b.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bays = p.plan.extra.get("shopBays").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let of_edge: Vec<_> = bays.iter().filter(|b| b.get("edge").and_then(|v| v.as_u64()).map(|e| e as usize) == d.edge).collect();
        let s0 = of_edge.iter().map(|b| num(b, "s0")).fold(d.s0, f64::min);
        let s1 = of_edge.iter().map(|b| num(b, "s1")).fold(d.s1, f64::max);
        let deep = of_edge.iter().map(|b| num(b, "maxRoomDepth")).fold(0.0, f64::max);
        let high = p.plan.storeys.first().map_or(0.0, |s| s.height);
        if s1 - s0 >= 5.0 && deep >= 6.7 && high >= 3.6 {
            fits.push(format!("{} | {} | {} | front {:.1} m, {:.1} m deep, {:.1} m high, door at {:.1} of it, {} storeys, at {:.0} {:.0}", place.name, id, p.classified.archetype, s1 - s0, deep, high, (d.s0 + d.s1) / 2.0 - s0, p.plan.storeys.len(), place.door.pos[0], place.door.pos[1]));
        }
    }
    fits.sort();
    println!("{seen} cafes, {planned} planned, {doors} with a shop door ({beside_flats} beside the flats' own), {} with room for cafe-01", fits.len());
    for f in &fits {
        println!("{f}");
    }
    assert!(planned > 100 && doors * 2 > planned, "{doors} of {planned} planned cafes have a shop door");
}
