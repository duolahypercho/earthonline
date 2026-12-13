//! The vegetation plan's V2 street-tree data on the real city: the species table
//! (`arbor::species`, eo-app `--species-table`) maps every raw list name; with the
//! three switches off the join and the trees are as before; `--species-table`
//! draws a tree as its row's street form; `--allometry-fix` and `--young-trees`
//! correct the joined sizes. Its own test binary: the switches are process-wide.
//!
//!   cargo test --release -p eo-props --test species_table -- --nocapture

use std::collections::BTreeMap;
use std::sync::Arc;

use eo_data::tree_sizes::{SizeSource, TreeSizes};
use eo_props::arbor::species::SpeciesTable;
use eo_props::furniture::{TreeFate, set_allometry_fix, set_species_table, set_tree_sizes, set_tree_species, set_young_trees};
use eo_props::tree_survey::{JoinOptions, TreeJoin};
use eo_props::PropsWorld;

fn paths() -> eo_data::DataPaths {
    eo_data::DataPaths::discover().unwrap()
}

fn bare_world() -> PropsWorld {
    let p = paths();
    let street = eo_props::load_street_world(&p).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&p).unwrap()).unwrap();
    PropsWorld::new(street, Arc::new(eo_props::JsProps::load().unwrap()), std)
}

/// A world with its furniture, under the switches given (restored to off after).
fn world(sizes: bool, species: bool, table: bool, fix: bool, young: bool) -> PropsWorld {
    let city = eo_data::City::load(&paths()).unwrap();
    let _switches = crate::furniture_switches();
    set_tree_sizes(sizes);
    set_tree_species(species);
    set_species_table(table);
    set_allometry_fix(fix);
    set_young_trees(young);
    let w = bare_world();
    w.install_furniture(&city.buildings).unwrap();
    for f in [set_tree_sizes, set_tree_species, set_species_table, set_allometry_fix, set_young_trees] {
        f(false);
    }
    w
}

#[test]
fn every_list_name_maps_to_a_row() {
    let sizes = TreeSizes::load(&paths()).unwrap();
    let t = SpeciesTable::get().unwrap();
    assert_eq!(sizes.species.len(), 658);
    assert_eq!(t.name_count(), sizes.species.len());
    let mut missing = vec![];
    for s in &sizes.species {
        if t.of_name(s).is_none() {
            missing.push(s.clone());
        }
    }
    assert!(missing.is_empty(), "{} names with no row: {missing:?}", missing.len());
    // the rows cover every tree, once.
    assert_eq!(t.rows.iter().map(|r| r.trees).sum::<usize>(), sizes.trees.len());
    let by: BTreeMap<&str, usize> = t.rows.iter().fold(BTreeMap::new(), |mut m, r| {
        *m.entry(r.archetype.as_str()).or_insert(0) += r.trees;
        m
    });
    println!("{} rows; trees by archetype {by:?}", t.rows.len());
}

#[test]
fn the_switches_off_and_on() {
    // --- off: the join and every list tree's form and size as before ------------------------
    let bare = bare_world();
    let (a, b) = (TreeJoin::new(&bare, TreeSizes::load(&paths()).unwrap()), TreeJoin::new_with(&bare, TreeSizes::load(&paths()).unwrap(), JoinOptions::default()));
    assert_eq!(a.record, b.record);
    assert_eq!(a.size, b.size);
    assert_eq!((b.changed, b.sized), (0, a.sized));
    assert!(b.source.iter().flatten().all(|s| matches!(s, SizeSource::Dbh | SizeSource::None)));

    // --- the corrections on the join ------------------------------------------------------------
    let on = TreeJoin::new_with(&bare, TreeSizes::load(&paths()).unwrap(), JoinOptions { allometry_fix: true, young_trees: true });
    assert_eq!(on.record, a.record, "the corrections change sizes, not the join");
    let mut by: BTreeMap<String, usize> = BTreeMap::new();
    for s in on.source.iter().flatten() {
        *by.entry(format!("{s:?}")).or_insert(0) += 1;
    }
    println!("join: {} of {} list trees changed size; sized from {by:?}", on.changed, on.record.len());
    assert!(on.changed > 20_000, "{}", on.changed);
    // a water gum is no longer sized as the paperbark.
    let gum = (0..a.record.len() as u32).find(|&i| a.species(i) == Some("Tristaniopsis laurina :: Swamp Myrtle") && a.size[i as usize].is_some()).expect("a joined water gum");
    let k = a.record[gum as usize].unwrap() as usize;
    let mel = a.table.species_size(a.table.trees[k].species, a.table.trees[k].dbh_in.unwrap()).unwrap();
    assert_eq!(a.size[gum as usize], Some([mel.0 as f32, mel.1 as f32]));
    assert_ne!(on.size[gum as usize], a.size[gum as usize]);
    // a 2025 planting at the 3.0 in placeholder is no taller than 4 m.
    let young: Vec<u32> = (0..a.record.len() as u32)
        .filter(|&i| a.record[i as usize].is_some_and(|k| a.table.trees[k as usize].dbh_in == Some(3.0) && a.table.trees[k as usize].planted.is_some_and(|p| p / 10000 == 2025)))
        .collect();
    assert!(young.len() > 50, "{}", young.len());
    let tallest = young.iter().filter_map(|&i| on.size[i as usize]).map(|s| s[1]).fold(0.0f32, f32::max);
    let before = young.iter().filter_map(|&i| a.size[i as usize]).map(|s| s[1]).fold(0.0f32, f32::max);
    println!("{} list trees planted in 2025 at 3.0 in: tallest {before:.2} m -> {tallest:.2} m", young.len());
    assert!(tallest <= 4.0 + 1e-6);

    // --- --species-table: each tree as its row's street form, on a citywide sample -------------
    let legacy = world(true, true, false, false, false);
    let table = world(true, false, true, false, false);
    let ids = eo_props::eztree::street_tree_species().unwrap();
    let t = SpeciesTable::get().unwrap();
    let j = table.furniture().tree_join.as_ref().expect("the join");
    let (mut placed, mut as_row, mut differ) = (0usize, 0usize, 0usize);
    let mut changes: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen: BTreeMap<&str, (u32, u32)> = BTreeMap::new();
    for ei in sample_entries(&table) {
        let before: BTreeMap<u32, TreeFate> = legacy.furniture().entry(&legacy, ei as usize).tree_fates.iter().map(|f| (f.id, *f)).collect();
        for x in table.furniture().entry(&table, ei as usize).tree_fates.iter().filter(|f| f.why == "placed") {
            let (Some(y), Some(name)) = (before.get(&x.id).filter(|y| y.why == "placed"), j.species(x.id)) else { continue };
            placed += 1;
            let form = ids[x.variant as usize].as_str();
            seen.entry(name).or_insert((x.id, x.variant));
            // the drawn form is the row's (its bare leaf state's, or an alley's fitted oak), else the survey's for a palm row.
            match t.street_form(name) {
                Some(want) if form == want || form.starts_with(want) || form == "street-oak" => as_row += 1,
                None => as_row += 1,
                _ => {}
            }
            if x.variant != y.variant {
                differ += 1;
                *changes.entry(format!("{} -> {form}", ids[y.variant as usize])).or_insert(0) += 1;
            }
        }
    }
    let mut top: Vec<_> = changes.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    println!("--species-table: {placed} placed trees sampled, {as_row} drawn as their row's form, {differ} drawn otherwise than --tree-species: {:?}", &top[..top.len().min(8)]);
    assert!(placed > 3000 && as_row * 100 > placed * 95, "{as_row} of {placed}");
    assert!(differ * 20 > placed, "{differ} of {placed}");
    // the water gum, the hybrid strawberry tree and Little Gem, as their rows say.
    for raw in ["Tristaniopsis laurina :: Swamp Myrtle", "Arbutus 'Marina' :: Hybrid Strawberry Tree", "Magnolia grandiflora 'Little Gem' :: Little Gem Magnolia"] {
        let (_, v) = seen.get(raw).copied().unwrap_or_else(|| panic!("no {raw} in the sample"));
        assert_eq!(Some(ids[v as usize].as_str()), t.street_form(raw), "{raw}");
    }
}

/// The ribbons of every 60th street tile of the city, in key order (as street_trees.rs samples).
fn sample_entries(w: &PropsWorld) -> Vec<u32> {
    let mut keys: Vec<(i32, i32)> = w.street.tiles.keys().copied().collect();
    keys.sort();
    let mut out: Vec<u32> = keys.into_iter().step_by(60).flat_map(|k| w.street.tiles[&k].spans.iter().map(|s| s.0).collect::<Vec<_>>()).collect();
    out.sort_unstable();
    out.dedup();
    out
}
