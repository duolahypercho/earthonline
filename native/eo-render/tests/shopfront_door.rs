//! The street door of a shop (`shopfront_door`), on the city's own cafes. No GPU.

use eo_data::places::{PlaceIndex, PlaceKind};
use eo_kit::classify::ShopUnit;
use eo_kit::clutter::sign_family;
use eo_kit::doors::FrontDoor;
use eo_kit::elevation::{PartArgs, Plan};
use eo_kit::frame::Basis;
use eo_render::enterable_plans::{fit_template, fits_behind};
use eo_render::shopfront_door::{door_for, letter, nearest_to, shop_doors, shopfront_door, swings_with, trade};
use serde_json::json;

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
        // the door is chosen by the kit's own outline and the plan is cooked in the recorded one
        for d in shop_doors(&p.plan) {
            assert_eq!(fits_behind(cafe, &p, &d), fit_template(cafe, &p, &d, 0.0, &ring, 1).is_ok(), "{id}: door {}", d.aperture);
        }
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
    // the plan goes into these buildings and no others, behind the door of the building's own cafe
    // where it fits there, and the sign over that door says so
    let cafes = trade(&cafe.id).expect("the trade in the record beside the plan");
    for id in &cafe.needs.as_ref().expect("needs").records {
        let i = at[id.trim_start_matches("sf-building-")];
        let mut p = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 0.0).expect("a plan");
        let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
        let d = door_for(cafe, &p).expect("a shop door");
        fit_template(cafe, &p, &d, 0.0, &ring, 1).unwrap_or_else(|e| panic!("{id} is named by the plan and does not take it: {e}"));
        let own: Vec<&ShopUnit> = p.classified.shop_units.iter().filter(|u| u.category == cafes.recorded_as[0]).collect();
        let walls: Vec<usize> = own.iter().map(|u| u.edge).collect();
        let first = shopfront_door(&p.plan).is_some_and(|f| f.aperture == d.aperture);
        let over = |plan: &Plan| {
            let middle = (d.s0 + d.s1) / 2.0;
            let band = plan.parts.iter().find(|q| q.kind == "signband" && q.edge == d.edge && q.s0 - 2.0 < middle && q.s1 + 2.0 > middle);
            band.and_then(|b| b.meta.get("text")?.as_str().map(String::from))
        };
        let was = over(&p.plan);
        letter(&mut p.plan, &d, &cafes.sign);
        let now = over(&p.plan).unwrap_or_else(|| panic!("{id}: no sign over the door"));
        println!("{id}: door {:.1} m along wall {:?}, {:.2} m back (the first shop door: {first}), its cafe is recorded on wall {walls:?}; sign {was:?} -> {now:?}", (d.s0 + d.s1) / 2.0, d.edge, -d.w0);
        assert!(sign_family(Some(&now), "").iter().all(|w| sign_family(Some(&cafes.sign), "").contains(w)), "{id}: a cafe under {now}");
    }
    assert!(planned > 100 && doors * 2 > planned, "{doors} of {planned} planned cafes have a shop door");
}

/// A front 20 m long along x, facing +z.
fn wall(origin: [f64; 2]) -> Basis {
    Basis { origin, u: [1.0, 0.0], n: [0.0, 1.0] }
}

fn door(aperture: &str, basis: Basis, s: f64) -> FrontDoor {
    let (s0, s1) = (s - 0.6, s + 0.6);
    FrontDoor { aperture: aperture.into(), edge: Some(0), basis, s0, s1, y0: 0.02, y1: 2.1, w0: -0.5, w1: -0.45, hinge_s: s0, hinge_w: -0.45, recess_s0: s0, recess_s1: s1, steps: vec![] }
}

fn unit(category: &str, x: f64, z: f64) -> ShopUnit {
    ShopUnit { x, z, category: category.into(), ..Default::default() }
}

/// A shop takes the door nearest to where it is recorded, in the wall it is recorded on.
#[test]
fn a_units_door_is_the_nearest_in_its_own_wall() {
    let doors = [door("a", wall([0.0, 0.0]), 4.0), door("b", wall([0.0, 0.0]), 11.0), door("back", wall([0.0, -15.0]), 12.0)];
    let names = |units: &[&ShopUnit]| nearest_to(&doors, units).iter().map(|d| d.aperture.clone()).collect::<Vec<_>>();
    assert_eq!(names(&[&unit("cafe", 12.5, 0.4)]), ["b", "a"]);
    assert_eq!(names(&[&unit("cafe", 1.0, 0.0)]), ["a", "b"]);
    assert!(names(&[&unit("cafe", 12.0, -7.0)]).is_empty(), "a unit on a wall without a shop door");
    assert!(names(&[]).is_empty());
}

/// The sign over the walk-in shop's door, and the front under it, change trade; the next shop's stay,
/// and so does a sign that is right already.
#[test]
fn the_sign_over_the_door_says_the_trade() {
    let mut plan = Plan::empty();
    for (s0, s1, text) in [(1.0, 7.0, "RESTAURANT"), (8.0, 14.0, "BEAN & BAR|CAFE")] {
        plan.add_box(&wall([0.0, 0.0]), PartArgs::new("signband", "signage", s0, s1, 3.0, 3.6, 0.0, 0.07).edge(0).meta(json!({ "text": text })));
    }
    let bays = json!([{ "edge": 0, "s0": 1.0, "s1": 3.0, "text": "RESTAURANT" }, { "edge": 0, "s0": 5.0, "s1": 7.0, "text": "RESTAURANT" }, { "edge": 0, "s0": 8.0, "s1": 14.0, "text": "BEAN & BAR|CAFE" }]);
    plan.extra.insert("shopBays".into(), bays);
    let texts = |plan: &Plan| {
        let bands = plan.parts.iter().map(|p| p.meta["text"].as_str().unwrap().to_string());
        bands.chain(plan.extra["shopBays"].as_array().unwrap().iter().map(|b| b["text"].as_str().unwrap().to_string())).collect::<Vec<_>>()
    };
    letter(&mut plan, &door("a", wall([0.0, 0.0]), 4.0), "CAFE");
    let own = "BEAN & BAR|CAFE";
    assert_eq!(texts(&plan), ["CAFE", own, "CAFE", "CAFE", own]);
    letter(&mut plan, &door("b", wall([0.0, 0.0]), 11.0), "CAFE");
    assert_eq!(texts(&plan), ["CAFE", own, "CAFE", "CAFE", own]);
}
