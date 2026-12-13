//! `--inventory-trees` (eo-props `inventory_trees`): the DataSF inventory's trees the
//! game's exported list lacks are appended to it, after its own; off, the list as exported.
//! The European hornbeam on Valencia Street (DataSF 235591, planted 2025-06-12), which the
//! export does not carry, becomes a list tree and reaches the furniture walk with its
//! neighbours. The switch itself is not set here (it is process-wide): `append` is called
//! on a list loaded without it.
//!
//!   cargo test --release -p eo-props --test integration inventory_trees -- --nocapture

use std::sync::Arc;

use eo_data::tree_sizes::TreeSizes;
use eo_props::furniture::{set_species_table, set_tree_keep, set_tree_sizes, set_tree_species};
use eo_props::tree_survey::JOIN_M;

/// The Valencia Street row between 20th and 21st: the hornbeam the list lacks, and the
/// Brisbane box and four London planes it carries (sf-tree-sizes treeids).
const HORNBEAM: i64 = 235591;
const LISTED: [i64; 5] = [229174, 235590, 235592, 235593, 235594];
/// A listed southern magnolia (DataSF 137927, a curb-side cutout) an appended tree took the
/// seat of while the walk seated every tree by station alone.
const MAGNOLIA: i64 = 137927;

fn table() -> TreeSizes {
    TreeSizes::load(&eo_data::DataPaths::discover().unwrap()).unwrap()
}

fn listed_near(t: &eo_props::data::TreeSurvey, n: usize, x: f64, z: f64) -> bool {
    (0..n).any(|i| (t.data[i * t.stride] as f64 / 10.0 - x).hypot(t.data[i * t.stride + 1] as f64 / 10.0 - z) <= JOIN_M)
}

#[test]
fn inventory_trees_append_what_the_list_lacks() {
    assert!(!eo_props::inventory_trees::enabled(), "off by default");
    let table = table();
    let js = eo_props::JsProps::load().unwrap();
    let before = js.trees.data.clone();
    let mut t = eo_props::JsProps::load().unwrap().trees;
    let a = eo_props::inventory_trees::append(&mut t, &table);
    let n = a.listed;
    assert_eq!(n * t.stride, before.len());
    // the export's trees as they were, every one first.
    assert_eq!(&t.data[..before.len()], &before[..], "the exported list is unchanged");
    assert_eq!(t.data.len(), (n + a.appended) * t.stride);
    assert_eq!(a.appended + a.export_skipped + a.no_model, a.missing);
    assert_eq!((js.trees.exported, t.exported), (None, Some(n)), "the first appended id is the export's count");
    // what `JsProps::load` appends under the switch (worked out once, copied after) is this.
    let mut u = eo_props::JsProps::load().unwrap().trees;
    assert_eq!(eo_props::inventory_trees::apply(&mut u).unwrap(), a);
    assert_eq!((&u.data, u.exported), (&t.data, t.exported));
    let b = t.bounds;
    let outside = (n..n + a.appended).filter(|&i| {
        let (x, z) = (t.data[i * t.stride] as f64 / 10.0, t.data[i * t.stride + 1] as f64 / 10.0);
        !(b.min_x..=b.max_x).contains(&x) || !(b.min_z..=b.max_z).contains(&z)
    });
    println!(
        "{} records, {} list trees: {} with no list tree within {JOIN_M} m, {} appended ({} outside the list's bounds), {} the export skipped by name, {} with no street model",
        table.trees.len(),
        n,
        a.missing,
        a.appended,
        outside.count(),
        a.export_skipped,
        a.no_model
    );
    // each appended tree stands on a record no exported tree stands within JOIN_M of.
    let rec = |id: i64| table.trees.iter().find(|r| r.treeid == id).unwrap();
    let appended_at = |x: f64, z: f64| (n..n + a.appended).find(|&i| (t.data[i * t.stride] as f64 / 10.0 - x).abs() < 0.051 && (t.data[i * t.stride + 1] as f64 / 10.0 - z).abs() < 0.051);
    for i in (n..n + a.appended).step_by(97) {
        let (x, z) = (t.data[i * t.stride] as f64 / 10.0, t.data[i * t.stride + 1] as f64 / 10.0);
        assert!(!listed_near(&js.trees, n, x, z), "appended tree {i} stands beside an exported one");
        assert!(table.nearest(x, z, 0.1).is_some(), "appended tree {i} is on a record");
    }
    // the Valencia hornbeam is appended, as the export's other hornbeams are classed; its
    // listed neighbours are not appended again.
    let h = rec(HORNBEAM);
    let hi = appended_at(h.x, h.z).expect("the Valencia hornbeam is appended");
    let classes: Vec<(i32, i32)> = (0..n)
        .filter(|&i| table.nearest(js.trees.data[i * t.stride] as f64 / 10.0, js.trees.data[i * t.stride + 1] as f64 / 10.0, JOIN_M).is_some_and(|k| table.trees[k].species == h.species))
        .map(|i| (js.trees.data[i * t.stride + 2], js.trees.data[i * t.stride + 5]))
        .collect();
    assert!(!classes.is_empty(), "the export lists other trees of the hornbeam's name ({})", table.species[h.species as usize]);
    let mine = (t.data[hi * t.stride + 2], t.data[hi * t.stride + 5]);
    let share = classes.iter().filter(|c| **c == mine).count();
    assert!(classes.iter().all(|c| classes.iter().filter(|d| *d == c).count() <= share), "the hornbeam takes its name's most common form and genus class");
    let (crown, height) = table.size(table.trees.iter().position(|r| r.treeid == HORNBEAM).unwrap()).expect("its trunk is sized");
    assert_eq!((t.data[hi * t.stride + 3], t.data[hi * t.stride + 4]), ((crown * 10.0).round() as i32, (height * 10.0).round() as i32));
    for id in LISTED {
        let r = rec(id);
        assert!(listed_near(&js.trees, n, r.x, r.z) && appended_at(r.x, r.z).is_none(), "DataSF {id} is listed, not appended");
    }
    // the export skipped the cabbage tree by name, in whole: none is appended. A name it
    // skipped a few rows of (as "Agonis flexuosa", 2) stays in.
    let whole = eo_props::inventory_trees::skipped_in_whole(&js.trees, &table);
    assert_eq!(whole.iter().filter(|k| k.starts_with("Cordyline australis")).count(), 1, "{whole:?}");
    assert!(!whole.iter().any(|k| k.starts_with("Agonis flexuosa") || k.starts_with("Tristaniopsis laurina")), "{whole:?}");
    let cordyline = table.trees.iter().filter(|r| table.species[r.species as usize].starts_with("Cordyline australis") && !listed_near(&js.trees, n, r.x, r.z)).count();
    assert!(cordyline > 0 && a.export_skipped >= cordyline, "{cordyline} cabbage trees, {} left out by name", a.export_skipped);
    assert!((n..n + a.appended).all(|i| {
        let (x, z) = (t.data[i * t.stride] as f64 / 10.0, t.data[i * t.stride + 1] as f64 / 10.0);
        table.nearest(x, z, 0.1).is_none_or(|k| !table.species[table.trees[k].species as usize].starts_with("Cordyline"))
    }), "no cabbage tree appended");
    // the records the export could not name (its `unknown`, 84: `::` and `:: To Be Determine`)
    // it skipped in whole: none is appended. A blank name (no `::`), which it listed, may be.
    assert!(whole.iter().any(|k| k == eo_props::inventory_trees::UNKNOWN_KEY), "{whole:?}");
    let blank = |s: &str| s.split_once("::").is_some_and(|(sci, _)| sci.trim().is_empty());
    let unnamed = table.trees.iter().filter(|r| blank(&table.species[r.species as usize])).count();
    assert_eq!(js.trees.source["skipped"][eo_props::inventory_trees::UNKNOWN_KEY].as_u64(), Some(unnamed as u64), "the export's unknown are the unnamed records");
    // no appended tree stands on (the decimetre point of) a record with no scientific name.
    let unnamed_at: std::collections::HashSet<(i32, i32)> =
        table.trees.iter().filter(|r| blank(&table.species[r.species as usize])).map(|r| ((r.x * 10.0).round() as i32, (r.z * 10.0).round() as i32)).collect();
    let on_unnamed = (n..n + a.appended).filter(|&i| unnamed_at.contains(&(t.data[i * t.stride], t.data[i * t.stride + 1]))).count();
    assert_eq!(on_unnamed, 0, "no record the export could not name is appended");
}

/// A world with its furniture under the play look's street-tree switches (eo-app play.rs), the
/// street as built by default, its list as exported or with the inventory's trees appended.
fn walk_world(street: &Arc<eo_street::StreetWorld>, city: &eo_data::City, table: &TreeSizes, appended: bool) -> (eo_props::PropsWorld, eo_props::inventory_trees::Appended) {
    let p = eo_data::DataPaths::discover().unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&p).unwrap()).unwrap();
    let mut js = eo_props::JsProps::load().unwrap();
    let a = if appended { eo_props::inventory_trees::append(&mut js.trees, table) } else { Default::default() };
    let w = eo_props::PropsWorld::new(street.clone(), Arc::new(js), std);
    let _switches = crate::furniture_switches();
    for f in [set_tree_keep, set_tree_sizes, set_tree_species, set_species_table] {
        f(true);
    }
    w.install_furniture(&city.buildings).unwrap();
    for f in [set_tree_keep, set_tree_sizes, set_tree_species, set_species_table] {
        f(false);
    }
    (w, a)
}

#[test]
fn inventory_trees_valencia_hornbeam_reaches_the_walk() {
    let p = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&p).unwrap();
    let street = eo_props::load_street_world(&p).unwrap();
    let table = table();
    let (w, a) = walk_world(&street, &city, &table, true);
    let f = w.furniture();
    let j = f.tree_join.as_ref().expect("the join");
    let list_of = |id: i64| {
        let k = table.trees.iter().position(|r| r.treeid == id).unwrap() as u32;
        j.record.iter().position(|r| *r == Some(k)).map(|i| i as u32)
    };
    let h = list_of(HORNBEAM).expect("the hornbeam is a list tree, joined to its own record");
    assert!(h as usize >= a.listed, "after the export's trees");
    // the walk that owns it offers it, as it offers its listed neighbours.
    let fate = |li: u32| {
        let ei = f.tree_owner(&w, li)?;
        f.entry(&w, ei as usize).tree_fates.iter().find(|t| t.id == li).map(|t| (ei, t.why))
    };
    let mine = fate(h).expect("the hornbeam is owned and offered");
    for id in LISTED {
        let li = list_of(id).unwrap();
        let theirs = fate(li).expect("listed and offered");
        println!("DataSF {id}: list tree {li} on ribbon {}: {}", theirs.0, theirs.1);
        assert_eq!(theirs.0, mine.0, "DataSF {id} is on the hornbeam's ribbon");
    }
    println!("DataSF {HORNBEAM}: list tree {h} on ribbon {}: {}", mine.0, mine.1);
    // On the street as built by default (no `--survey-parking`) the footway holds the row.
    assert_eq!(mine.1, "placed", "the hornbeam on the default street");
    // The export's trees take their seats before the appended ones: on the hornbeam's ribbon
    // and the magnolia's, every listed tree's fate is the one it has with the list as exported.
    let (w0, _) = walk_world(&street, &city, &table, false);
    let f0 = w0.furniture();
    let magnolia = list_of(MAGNOLIA).expect("the magnolia is listed");
    assert!((magnolia as usize) < a.listed);
    let ribbon = f.tree_owner(&w, magnolia).expect("the magnolia is owned");
    assert_eq!(f0.tree_owner(&w0, magnolia), Some(ribbon));
    for ei in [mine.0, ribbon] {
        let listed = |fates: &[eo_props::furniture::TreeFate]| -> Vec<(u32, &'static str, [u64; 2])> {
            fates.iter().filter(|t| (t.id as usize) < a.listed).map(|t| (t.id, t.why, [t.at[0].to_bits(), t.at[1].to_bits()])).collect()
        };
        let with = listed(&f.entry(&w, ei as usize).tree_fates);
        let without = listed(&f0.entry(&w0, ei as usize).tree_fates);
        assert!(!without.is_empty());
        assert_eq!(with, without, "ribbon {ei}: the listed trees' fates and seats as with the list as exported");
    }
    let seat = f.entry(&w, ribbon as usize).tree_fates.iter().find(|t| t.id == magnolia).map(|t| t.why);
    assert_eq!(seat, Some("placed"), "DataSF {MAGNOLIA} keeps its seat");
}
