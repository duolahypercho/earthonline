//! `--tree-walk-room` (eo-props `furniture::set_tree_walk_room`): a list tree whose seat
//! leaves the tree kind's through route short of the band's outer edge, on a walk narrower
//! than SF's minimum sidewalk for a street tree, takes its through route on the footway the
//! street draws behind that edge (to the first building footprint), up to that minimum.
//!
//! Under the play look's street survey (`--survey-parking` narrows Valencia Street's east
//! footway between 20th and 21st to 2.23 m and holds its building line; the frontage paving
//! still runs to the facades), the Brisbane box and four London planes DataSF lists there are
//! refused `blocks-through-route` with the switch off, and placed with it on. The same holds,
//! with the same rule, at other streets and species (`OTHER_SITES`). Every list tree the walk
//! placed with the switch off it places on the same seat with it on, there and where a nearer
//! ribbon's owner test would take it (`KEEP_OWNER`).
//!
//! A binary of its own: the street's survey switches and the furniture's are process-wide.
//!
//!   cargo test --release -p eo-props --test tree_walk_room -- --nocapture

use std::sync::Arc;

use eo_props::furniture::{set_species_table, set_surveyed_first, set_tree_keep, set_tree_sizes, set_tree_species, set_tree_walk_room};

/// The Valencia Street row between 20th and 21st the list carries: a Brisbane box and four
/// London planes (sf-tree-sizes treeids).
const VALENCIA: [i64; 5] = [229174, 235590, 235592, 235593, 235594];

/// The same rule at other streets and species, from the play-look census with the switch
/// (`examples/tree_probe.rs --tree-walk-room --city`): curb-side cutouts refused
/// `blocks-through-route` on their export walk (m) with it off, placed with it on.
const OTHER_SITES: [(i64, &str, f64); 5] = [
    (1353, "Prunus serrulata 'Kwanzan'", 1.50),
    (5097, "Magnolia grandiflora", 2.02),
    (13171, "Ficus retusa nitida", 1.65),
    (51714, "Syagrus romanzoffianum", 1.70),
    (83462, "Ginkgo biloba", 1.35),
];

/// List trees placed with the switch off that a nearer ribbon's owner test took while it
/// tried every kerb shift (its walk then refused them at their own station): the owner test
/// tries the shifts as the walk does, so each keeps its owner and seat.
const KEEP_OWNER: [i64; 4] = [188582, 201317, 226564, 230399];

/// The street and street-tree switches as the play look sets them (eo-app play.rs; as the
/// tree_probe example sets them).
fn play_switches(on: bool) {
    eo_street::options::set_tapers(on);
    eo_street::options::set_bikeways(on);
    eo_street::options::set_bike_lane_green(on);
    eo_street::options::set_survey_parking(on);
    eo_street::options::set_midblock(on);
    eo_street::options::set_market_brick(on);
    eo_street::options::set_urban_curb_edges(on);
    eo_props::basins::set_tree_basins(on);
    set_surveyed_first(on);
    for f in [set_tree_keep, set_tree_sizes, set_tree_species, set_species_table] {
        f(on);
    }
}

fn world(street: &Arc<eo_street::StreetWorld>, city: &eo_data::City, walk_room: bool) -> eo_props::PropsWorld {
    let p = eo_data::DataPaths::discover().unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&p).unwrap()).unwrap();
    let w = eo_props::PropsWorld::new(street.clone(), Arc::new(eo_props::JsProps::load().unwrap()), std);
    set_tree_walk_room(walk_room);
    w.install_furniture(&city.buildings).unwrap();
    set_tree_walk_room(false);
    w
}

#[test]
fn tree_walk_room_seats_the_valencia_row_under_the_street_survey() {
    assert!(!eo_props::furniture::tree_walk_room(), "off by default");
    let p = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&p).unwrap();
    play_switches(true);
    let street = eo_props::load_street_world(&p).unwrap();
    assert!(street.o.survey_parking, "the street survey's parking lanes");
    let off = world(&street, &city, false);
    let on = world(&street, &city, true);
    // The inventory adds the hornbeam between the planes. Exercise it with
    // both switch positions without changing the exported-list cases below.
    eo_props::inventory_trees::set_enabled(true);
    eo_props::furniture::set_allometry_fix(true);
    eo_props::furniture::set_young_trees(true);
    let inventory_off = world(&street, &city, false);
    let inventory_on = world(&street, &city, true);
    eo_props::furniture::set_young_trees(false);
    eo_props::furniture::set_allometry_fix(false);
    eo_props::inventory_trees::set_enabled(false);
    play_switches(false);
    let (f0, f1) = (off.furniture(), on.furniture());
    assert!(!f0.tree_walk_room && f1.tree_walk_room);
    let table = eo_data::tree_sizes::TreeSizes::load(&p).unwrap();
    let j = f1.tree_join.as_ref().expect("the join");
    let list_of = |id: i64| {
        let k = table.trees.iter().position(|r| r.treeid == id).unwrap() as u32;
        j.record.iter().position(|r| *r == Some(k)).map(|i| i as u32).unwrap_or_else(|| panic!("DataSF {id} is a list tree"))
    };
    let fate = |w: &eo_props::PropsWorld, li: u32| {
        let f = w.furniture();
        let ei = f.tree_owner(w, li).expect("owned");
        let t = f.entry(w, ei as usize).tree_fates.iter().find(|t| t.id == li).cloned().expect("offered");
        (ei, t)
    };
    let mut ribbons = vec![];
    for (id, name, walk) in OTHER_SITES {
        let k = table.trees.iter().position(|r| r.treeid == id).unwrap();
        assert!(table.species[table.trees[k].species as usize].starts_with(name), "DataSF {id} is a {name}");
        let li = list_of(id);
        let (e0, t0) = fate(&off, li);
        let (e1, t1) = fate(&on, li);
        println!("DataSF {id} ({name}): list tree {li}: off ribbon {e0} {}, on ribbon {e1} {} at {:.2?}", t0.why, t1.why, t1.at);
        let e = &street.plan.entries[e0 as usize];
        assert!(e.walks.iter().any(|w| (w - walk).abs() < 0.006), "DataSF {id}: an export walk of {walk} m ({:?})", e.walks);
        assert_eq!((t0.why, t1.why, e0), ("blocks-through-route", "placed", e1), "DataSF {id} ({name})");
        assert_eq!(street.paved_layer_at(t1.at[0], t1.at[1]), Some(eo_street::Layer::Sidewalk), "DataSF {id} stands on the drawn walk");
    }
    for id in KEEP_OWNER {
        let li = list_of(id);
        let (e0, t0) = fate(&off, li);
        let (e1, t1) = fate(&on, li);
        println!("DataSF {id}: list tree {li}: off ribbon {e0} {} at {:.2?}, on ribbon {e1} {} at {:.2?}", t0.why, t0.at, t1.why, t1.at);
        assert_eq!((t0.why, e0), ("placed", e1), "DataSF {id} keeps its owner");
        assert_eq!((t1.why, t1.at), (t0.why, t0.at), "DataSF {id} keeps its seat");
    }
    for id in VALENCIA {
        let li = list_of(id);
        let (e0, t0) = fate(&off, li);
        let (e1, t1) = fate(&on, li);
        println!("DataSF {id}: list tree {li}: off ribbon {e0} {}, on ribbon {e1} {} at {:.2?}", t0.why, t1.why, t1.at);
        assert_eq!(t0.why, "blocks-through-route", "DataSF {id}: the narrowed footway refuses it with the switch off");
        assert_eq!(t1.why, "placed", "DataSF {id}: the drawn footway behind the band holds its through route");
        let key = eo_street::tile_key(t1.at[0], t1.at[1]);
        assert!(on.plan_tile(key).walk_room_feet.contains(&t1.at));
        assert!(off.plan_tile(key).walk_room_feet.is_empty());
        assert_eq!(e0, e1, "DataSF {id}: the same ribbon owns it");
        // its seat is on the drawn walk, a basin's width off the kerb, short of the facades.
        let layer = street.paved_layer_at(t1.at[0], t1.at[1]);
        assert_eq!(layer, Some(eo_street::Layer::Sidewalk), "DataSF {id} stands on the drawn walk");
        assert!(!street.buildings.contains(t1.at[0], t1.at[1]));
        ribbons.push(e0);
    }
    ribbons.dedup();
    // every list tree its ribbon placed with the switch off it places on the same seat.
    for ei in ribbons {
        let a = f0.entry(&off, ei as usize);
        let b = f1.entry(&on, ei as usize);
        for t in a.tree_fates.iter().filter(|t| t.why == "placed") {
            let u = b.tree_fates.iter().find(|u| u.id == t.id).expect("offered with the switch on");
            assert_eq!((u.why, u.at), (t.why, t.at), "ribbon {ei}: list tree {} keeps its seat", t.id);
        }
        let changed: Vec<_> = a.tree_fates.iter().filter_map(|t| b.tree_fates.iter().find(|u| u.id == t.id).filter(|u| u.why != t.why).map(|u| (t.id, t.why, u.why))).collect();
        println!("ribbon {ei}: fates changed {changed:?}");
        assert!(changed.iter().all(|c| c.1 == "blocks-through-route"), "ribbon {ei}: only through-route refusals change");
    }
    check_inventory_row(&inventory_off, &inventory_on, &table);
}

fn check_inventory_row(off: &eo_props::PropsWorld, on: &eo_props::PropsWorld, table: &eo_data::tree_sizes::TreeSizes) {
    let join = on.furniture().tree_join.as_ref().unwrap();
    for id in VALENCIA.into_iter().chain([235591]) {
        let row = table.trees.iter().position(|r| r.treeid == id).unwrap() as u32;
        let li = join.record.iter().position(|r| *r == Some(row)).expect("inventory tree joined") as u32;
        let ei = on.furniture().tree_owner(on, li).expect("inventory tree has an owner") as usize;
        let entry = on.furniture().entry(on, ei);
        let t = entry.tree_fates.iter().find(|t| t.id == li).unwrap();
        assert_eq!(t.why, "placed", "DataSF {id}");
        assert_eq!(on.street.paved_layer_at(t.at[0], t.at[1]), Some(eo_street::Layer::Sidewalk));
        let key = eo_street::tile_key(t.at[0], t.at[1]);
        let tile = on.plan_tile(key);
        assert!(tile.walk_room_feet.contains(&t.at));
        assert!(off.plan_tile(key).walk_room_feet.is_empty());
        let tree = tile.props.iter().find(|p| p.model == eo_props::Model::Tree && [p.pos[0], p.pos[2]] == t.at).unwrap();
        let variant = eo_props::arbor::untag_variant(tree.variant).0 as usize;
        let radius = 0.5 * eo_props::eztree::street_crown_widths()[variant] * f64::from(tree.scale[0]);
        // The lens must be clear even when the head belongs to a different tile.
        let e = &on.street.plan.entries[ei];
        let mut checked = 0;
        for (node, _) in [e.approach_start, e.approach_end].into_iter().flatten() {
            if !on.street.plan.nodes[node].signalised() {
                continue;
            }
            for face in on.signal_node_props(node).iter().filter(|h| h.model == eo_props::Model::SignalHead) {
                let (dx, dz) = (t.at[0] - face.pos[0], t.at[1] - face.pos[2]);
                let distance = dx.hypot(dz);
                let half_width = on.js.num("signalHardware", "headHalfHeightM") * 0.55;
                assert!(distance > radius + half_width, "DataSF {id} crown radius {radius:.3} m, signal half-width {half_width:.3} m, centres {distance:.3} m apart");
                // No tree in the row may hide the near lenses by sliding
                // into the approach within the permitted kerb shifts.
                if distance <= on.furniture().js.consts.kerb_shifts.iter().copied().fold(0.0, f64::max) {
                    let (sx, sz) = face.yaw.sin_cos();
                    let facing = dx * sx + dz * sz;
                    let across = (dx * sz - dz * sx).abs();
                    assert!(facing <= -radius || across > radius + half_width, "DataSF {id} blocks the approach at {facing:.3} m ahead, {across:.3} m across");
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "DataSF {id} must be checked against a signalised junction");
    }
}
