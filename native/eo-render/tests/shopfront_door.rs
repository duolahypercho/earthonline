//! The street door of a shop (`shopfront_door`), on the city's own cafes. No GPU.

use eo_data::places::{PlaceIndex, PlaceKind};
use eo_render::enterable_plans::fit_template;
use eo_render::shopfront_door::{shopfront_door, swings_with};

/// The cafes the places name whose building has a shop door: what the door is, and whether the
/// walk-in cafe (`cafe-01`) fits behind it, or the rule that refuses it.
#[test]
fn the_citys_cafes_have_a_shop_door_to_open() {
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
    let places = PlaceIndex::load_from_paths(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let at: std::collections::HashMap<&str, usize> = kc.records.iter().enumerate().map(|(i, r)| (r.key.as_str(), i)).collect();
    let (mut seen, mut planned, mut doors, mut beside_flats) = (0, 0, 0, 0);
    let (mut fits, mut refusals, mut refused) = (vec![], vec![], std::collections::BTreeMap::<String, usize>::new());
    let cafe = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").expect("the cafe's plan");
    for place in places.places_of_kind(PlaceKind::Cafe).iter().filter_map(|&p| places.get(p)) {
        seen += 1;
        let Some(&i) = at.get(place.building_id.trim_start_matches("sf-building-")) else { continue };
        let id = &kc.records[i].id; // as a plan's `needs.records` names it
        let Some(p) = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        planned += 1;
        let Some(d) = shopfront_door(&p.plan) else { continue };
        doors += 1;
        assert!(d.s1 - d.s0 >= 0.75 && d.y1 - d.y0 >= 1.9, "{id}: leaf {:.2} x {:.2} m", d.s1 - d.s0, d.y1 - d.y0);
        assert!(d.hinge_s >= d.s0 - 0.1 && d.hinge_s <= d.s1 + 0.1, "{id}: hinge off the leaf");
        let hung: Vec<&str> = p.plan.parts.iter().filter(|q| swings_with(&d, q)).map(|q| q.kind.as_str()).collect();
        assert!(hung.contains(&"door-leaf") && hung.contains(&"shop-detail"), "{id}: {hung:?}");
        beside_flats += usize::from(eo_kit::doors::front_door(&p.plan).is_some_and(|f| f.aperture != d.aperture));
        let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
        match fit_template(cafe, &p, &d, 0.0, &ring, 1) {
            Ok(inner) => fits.push(format!("{} | {} | {} | {} panes, mirrored {}, {} storeys, at {:.0} {:.0}", place.name, id, p.classified.archetype, inner.panes.len(), inner.plan_pose.is_some_and(|q| q.mirror), p.plan.storeys.len(), place.door.pos[0], place.door.pos[1])),
            Err(e) => {
                for rule in e.trim_start_matches("cafe-01: ").split(", ").filter(|r| !r.starts_with("got")).map(|r| r.split_whitespace().next().unwrap_or("?").to_string()) {
                    *refused.entry(rule).or_insert(0) += 1;
                }
                if refusals.len() < 12 {
                    refusals.push(format!("{} | {id} | {e}", place.name));
                }
            }
        }
    }
    fits.sort();
    println!("{seen} cafes, {planned} planned, {doors} with a shop door ({beside_flats} beside the flats' own), {} with room for cafe-01", fits.len());
    println!("refused by: {refused:?}");
    for line in fits.iter().chain(&refusals) {
        println!("{line}");
    }
    // the plan goes into these buildings and no others
    let records = &cafe.needs.as_ref().expect("needs").records;
    for id in records {
        assert!(fits.iter().any(|f| f.contains(&format!("| {id} |"))), "{id} is named by the plan and does not take it");
    }
    assert!(planned > 100 && doors * 2 > planned, "{doors} of {planned} planned cafes have a shop door");
}
