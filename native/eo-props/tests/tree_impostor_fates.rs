//! (eo-render `--tree-impostors`) What a tile tells the distant impostors on the real city:
//! every list tree it settles placed has its tree prop in the tile at that foot (so eo-app
//! patches the far tree to the near tier's own transform), every walk tree prop in the tile is
//! one it settles, and `Furniture::tree_estimate` (the far tree before its tile is planned) is
//! close to where and how big the walk draws it. Its own test binary: the modes are process-wide.
//!
//!   cargo test --release -p eo-props --test tree_impostor_fates -- --nocapture

use std::collections::HashMap;
use std::sync::Arc;

use eo_props::furniture::{set_species_table, set_steady_far_trees, set_tree_keep, set_tree_sizes, set_tree_species};
use eo_props::{Model, PropsWorld};

fn world(steady: bool) -> PropsWorld {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let _switches = crate::furniture_switches();
    set_tree_keep(true);
    set_tree_sizes(true);
    set_tree_species(true);
    set_species_table(steady);
    set_steady_far_trees(steady);
    let w = PropsWorld::new(street, Arc::new(eo_props::JsProps::load().unwrap()), std);
    w.install_furniture(&city.buildings).unwrap();
    // read at the install: set back, so the tests run after it install as they would alone.
    set_tree_keep(false);
    set_tree_sizes(false);
    set_tree_species(false);
    set_species_table(false);
    set_steady_far_trees(false);
    w
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

#[test]
fn tiles_settle_their_list_trees_and_the_estimates_are_close() {
    let w = world(false);
    let f = w.furniture().clone();
    let mut keys: Vec<(i32, i32)> = w.street.tiles.keys().copied().collect();
    keys.sort();
    let (mut placed, mut refused, mut props, mut unsettled, mut same_form, mut estimated) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut moved, mut width, mut height) = (vec![], vec![], vec![]);
    for k in keys.into_iter().step_by(40) {
        let t = w.plan_tile(k);
        let at: HashMap<(u64, u64), &eo_props::Prop> = t.props.iter().filter(|p| matches!(p.model, Model::Tree | Model::Palm)).map(|p| ((p.pos[0].to_bits(), p.pos[2].to_bits()), p)).collect();
        let settled: HashMap<(u64, u64), u32> = t.trees.iter().filter_map(|&(id, a)| a.map(|a| ((a[0].to_bits(), a[1].to_bits()), id))).collect();
        for &(id, a) in &t.trees {
            match a {
                Some(a) => {
                    placed += 1;
                    assert_eq!(eo_street::tile_key(a[0], a[1]), k, "list tree {id}: placed in the tile that settles it");
                    let p = at.get(&(a[0].to_bits(), a[1].to_bits())).unwrap_or_else(|| panic!("list tree {id}: no tree prop at its foot {a:?} in tile {k:?}"));
                    if let (Model::Tree, Some(e)) = (p.model, f.tree_estimate(&w, id)) {
                        moved.push(((e.pos[0] - p.pos[0]).powi(2) + (e.pos[2] - p.pos[2]).powi(2)).sqrt());
                        width.push((e.scale[0] / p.scale[0]) as f64);
                        height.push((e.scale[1] / p.scale[1]) as f64);
                        estimated += 1;
                        same_form += (e.variant == p.variant) as usize;
                    }
                }
                None => refused += 1,
            }
        }
        for p in t.props.iter().filter(|p| p.model == Model::Tree) {
            props += 1;
            // (an observed overlay's added trees are not list trees: they keep their cards' absence)
            unsettled += !settled.contains_key(&(p.pos[0].to_bits(), p.pos[2].to_bits())) as usize;
        }
    }
    let (m, wd, ht) = (median(moved.clone()), median(width), median(height));
    let p90 = {
        let mut v = moved.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() * 9 / 10]
    };
    println!("{placed} placed and {refused} refused list trees settled, {props} tree props ({unsettled} not a list tree's); estimate vs walk: the walk's form {same_form} of {estimated}, foot {m:.2} m median, {p90:.2} m p90; width x{wd:.3}, height x{ht:.3} (medians)");
    assert!(placed > 200 && props > 150, "the sample holds street trees");
    assert!(unsettled * 50 <= props, "nearly every walk tree prop is a list tree the tile settles");
    assert!(same_form * 10 >= estimated * 8, "the estimates mostly take the walk's form");
    assert!(m < 3.0 && (0.9..1.1).contains(&wd) && (0.9..1.1).contains(&ht), "the estimates stand near the walk's trees at their size");
}

/// (`--steady-far-trees`) The far estimate and the planned tree are one look: the same street
/// form, scale and height, and the same yaw unless the form leans to the road. Only an alley's
/// fitted oak (a fact of the ribbon's width, not the tree) may differ. The species table is on,
/// as in play, which the estimate without the switch does not read.
#[test]
fn steady_far_trees_estimate_the_planned_look() {
    let w = world(true);
    let f = w.furniture().clone();
    let forms = eo_props::eztree::street_tree_species().unwrap();
    let leans = |v: u16| eo_props::eztree::ez_species(&forms[v as usize]).unwrap().street_lean_m.is_some_and(|l| l > 0.0);
    let mut keys: Vec<(i32, i32)> = w.street.tiles.keys().copied().collect();
    keys.sort();
    let (mut same, mut alley) = (0usize, 0usize);
    for k in keys.into_iter().step_by(40) {
        let t = w.plan_tile(k);
        let at: HashMap<(u64, u64), &eo_props::Prop> = t.props.iter().filter(|p| p.model == Model::Tree).map(|p| ((p.pos[0].to_bits(), p.pos[2].to_bits()), p)).collect();
        // two list trees at one foot share one prop: left out
        let mut feet: HashMap<(u64, u64), usize> = HashMap::new();
        for a in t.trees.iter().filter_map(|&(_, a)| a) {
            *feet.entry((a[0].to_bits(), a[1].to_bits())).or_default() += 1;
        }
        for &(id, a) in &t.trees {
            let Some(a) = a else { continue };
            let foot = (a[0].to_bits(), a[1].to_bits());
            let (Some(p), Some(e), 1) = (at.get(&foot), f.tree_estimate(&w, id), feet[&foot]) else { continue };
            if e.variant != p.variant {
                assert_eq!(forms[p.variant as usize], "street-oak", "list tree {id}: only the alley's oak differs");
                alley += 1;
                continue;
            }
            assert_eq!(e.scale, p.scale, "list tree {id}: scale and height");
            if !leans(p.variant) {
                assert_eq!(e.yaw, p.yaw, "list tree {id}: yaw");
            }
            same += 1;
        }
    }
    println!("{same} list trees estimated as planned, {alley} alley oaks");
    assert!(same > 200 && alley * 10 < same, "the sample holds street trees, few of them alley oaks");
}
