//! (eo-render `--tree-impostors`) What a tile tells the distant impostors on the real city:
//! every list tree it settles placed has its tree prop in the tile at that foot (so eo-app
//! patches the far tree to the near tier's own transform), every walk tree prop in the tile is
//! one it settles, and `Furniture::tree_estimate` (the far tree before its tile is planned) is
//! close to where and how big the walk draws it. Its own test binary: the modes are process-wide.
//!
//!   cargo test --release -p eo-props --test tree_impostor_fates -- --nocapture

use std::collections::HashMap;
use std::sync::Arc;

use eo_props::furniture::{set_tree_keep, set_tree_sizes, set_tree_species};
use eo_props::{Model, PropsWorld};

fn world() -> PropsWorld {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let _switches = crate::furniture_switches();
    set_tree_keep(true);
    set_tree_sizes(true);
    set_tree_species(true);
    let w = PropsWorld::new(street, Arc::new(eo_props::JsProps::load().unwrap()), std);
    w.install_furniture(&city.buildings).unwrap();
    // read at the install: set back, so the tests run after it install as they would alone.
    set_tree_keep(false);
    set_tree_sizes(false);
    set_tree_species(false);
    w
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

#[test]
fn tiles_settle_their_list_trees_and_the_estimates_are_close() {
    let w = world();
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
