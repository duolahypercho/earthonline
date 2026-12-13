//! (`--arbor-fit`) The fitted plan on the real city, for every arbor taxon alike: the table compiled
//! in (`data/arbor-fit-plan.json`) is the one the play look's list trees give today, and the fit's
//! walk rule (`arbor::assign_variants_fit` over `grow2::plan_fit`) against the reviewed `--arbor2`
//! rule (`assign_variants_sized` over `grow2::plan`) on the same list trees: every tree drawn by a
//! variant of its own size class, the variety and the maintenance histories kept, the grown trunk
//! no further from the tree's, and the heights drawn. The switches are process-wide: they are set
//! for the world's furniture and restored.
//!
//!   cargo test --release -p eo-props --test integration arbor_fit -- --nocapture

use std::sync::{Arc, OnceLock};

use eo_props::arbor::fit::{self, CensusTree, FitTable};
use eo_props::arbor::{self, TAXA, TreePoint, VARIANTS, grow2};
use eo_props::furniture::{set_allometry_fix, set_species_table, set_tree_keep, set_tree_sizes, set_tree_species, set_young_trees};

/// The world with its furniture under the play look's street-tree switches (`fit::FIT_TABLE_SWITCHES`).
fn world() -> &'static Arc<eo_props::PropsWorld> {
    static W: OnceLock<Arc<eo_props::PropsWorld>> = OnceLock::new();
    W.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sets: [fn(bool); 6] = [set_tree_keep, set_tree_sizes, set_tree_species, set_species_table, set_allometry_fix, set_young_trees];
        for f in sets {
            f(true);
        }
        let w = Arc::new(eo_props::load_world(&paths).unwrap());
        let _ = w.furniture();
        for f in sets {
            f(false);
        }
        w
    })
}

/// The table compiled in is the one `examples/arbor_fit.rs --plan` writes from today's inputs: the
/// same inputs (by digest) and the same rows.
#[test]
fn the_fit_table_is_the_inventorys() {
    let w = world();
    let f = w.furniture();
    let paths = eo_data::DataPaths::discover().unwrap();
    let have = FitTable::get();
    assert_eq!(have.inputs, fit::table_inputs(&paths.repo_root), "an input changed: run examples/arbor_fit.rs --plan native/eo-props/data/arbor-fit-plan.json");
    assert_eq!((have.version, have.about.as_str(), have.switches.as_str(), have.licence.as_str()), (1, fit::FIT_TABLE_ABOUT, fit::FIT_TABLE_SWITCHES, fit::FIT_TABLE_LICENCE));
    let rows = FitTable::rows(&f.arbor_fit_samples(w));
    assert_eq!(rows, have.taxa, "the list trees' sizes changed: run examples/arbor_fit.rs --plan");
}

/// Per taxon, the fit's walk rule against the reviewed `--arbor2` rule on the play look's list
/// trees (each with its position, sizing diameter and drawn height estimate):
/// * every tree with a sizing diameter drawn by a variant of its size class;
/// * no variant drawing more than 1.3 times the share it would draw were its size class's trees
///   spread evenly over the class's variants (`Census::peak`), so the three most drawn at most 1.3
///   times that share too (INFERRED: `--arbor2`'s own walk, neighbours of a species unlike each
///   other, reaches 1.22; the fit's most is 1.27, the magnolia's small class, where a fifth of the
///   trees are drawn at one shorter height that one variant stands for). A rule that keeps each
///   tree to its own size class can do no better than even: a species whose young trees fill its
///   small class draws more of its five small variants than `--arbor2`, which drew a third of
///   them with medium and large variants;
/// * each maintenance history drawn within 5 points of the share the pool's classes hold of it
///   (INFERRED: a tree in twenty; `--arbor2`'s plane pollards drew 36.0 % against the pool's
///   37.5 %);
/// * the grown trunk (the variant's planned diameter) outside 0.6..1/0.6 of the tree's sizing
///   diameter for no larger a share than with `--arbor2`, and under 0.6 for at most 5 % (INFERRED:
///   under `--arbor2`'s worst, the plane's 7.7 %);
/// * 97 % of the trees drawn within 5 % (the walk's own height jitter) of the height they are
///   estimated to draw at once the variant is held to `FIT_RANGE` (INFERRED: the classes' tails
///   past their outermost variants held at `FIT_RANGE`; the most is the fig's, 1.8 %, large figs
///   drawn 12 to 17.6 m tall against its tallest large variant's 9.9 m).
#[test]
fn the_fit_keeps_variety_histories_and_trunks_in_every_taxon() {
    let w = world();
    let f = w.furniture();
    let t = &w.js.trees;
    let n = (t.data.len() / t.stride.max(1)) as u32;
    let mut pts: Vec<TreePoint> = vec![];
    let (mut sizing, mut recorded, mut drawn) = (vec![], vec![], vec![]);
    for i in 0..n {
        let r = eo_props::trees::record(w, i);
        let taxon = if r.form == "palm" { None } else { arbor::taxon_for_genus(&r.genus) };
        pts.push(([r.x, r.z], taxon, None));
        sizing.push(taxon.and_then(|_| f.arbor_sizing_dbh(i)));
        // (`--arbor2`: the recorded diameter over the list's 3.0 in placeholder)
        recorded.push(taxon.and_then(|_| {
            let j = f.tree_join.as_ref()?;
            let k = (*j.record.get(i as usize)?)?;
            j.table.trees.get(k as usize)?.dbh_in.filter(|d| *d > 3.0)
        }));
        drawn.push(taxon.and_then(|_| f.drawn_size_estimate(w, i)).map(|s| s[1]));
    }
    let before = arbor::assign_variants_sized(&pts, &recorded, arbor::NEIGHBOUR_M);
    let after = arbor::assign_variants_fit(&pts, &sizing, &drawn, fit::planned_heights(), arbor::NEIGHBOUR_M);
    let census = |out: &[u8], fitted: bool| -> (Vec<fit::Census>, Vec<f64>) {
        let trees: Vec<CensusTree> = (0..pts.len())
            .filter_map(|i| {
                let taxon = pts[i].1?;
                let v = out[i] as usize;
                let g = if fitted { grow2::plan_fit(taxon, v) } else { grow2::plan(taxon, v) }.height_m as f32;
                let sy = drawn[i].map_or(1.0, |d| d as f32 / g);
                Some(CensusTree { taxon, variant: v, dbh_in: sizing[i], sx: 1.0, sy })
            })
            .collect();
        // per taxon, the share drawn within 5 % of its estimate once held to FIT_RANGE
        let held: Vec<f64> = fit::census(&trees, fitted)
            .iter()
            .map(|c| {
                let of: Vec<&CensusTree> = trees.iter().filter(|r| r.taxon == c.taxon).collect();
                let near = of.iter().filter(|r| (r.sy.clamp(fit::FIT_RANGE[0], fit::FIT_RANGE[1]) / r.sy - 1.0).abs() <= 0.05 + 1e-4).count();
                near as f64 / of.len() as f64
            })
            .collect();
        (fit::census(&trees, fitted), held)
    };
    let ((b, _), (a, held)) = (census(&before, false), census(&after, true));
    for ((b, a), h) in b.iter().zip(&a).zip(&held) {
        eprintln!("before {}\nafter  {}  held within 5 % {:.1} %", b.line(), a.line(), h * 100.0);
    }
    for ((b, a), h) in b.iter().zip(&a).zip(&held) {
        let k = eo_props::arbor::species(a.taxon).key;
        assert!(a.class_match == 1.0, "{k}: {:.4} of its trees drawn by their class", a.class_match);
        assert!(a.peak <= 1.3, "{k}: a variant draws {:.2} times its class's even share (--arbor2 {:.2})", a.peak, b.peak);
        assert!(a.top3 <= 1.3 * a.top3_even, "{k}: the three most drawn variants draw {:.3} (evenly {:.3}; --arbor2 {:.3})", a.top3, a.top3_even, b.top3);
        for (g, d, p) in &a.regimes {
            assert!((d - p).abs() <= 0.05, "{k} {}: drawn {d:.3}, the pool's classes {p:.3}", g.name());
        }
        let (out_a, out_b) = (a.trunk_thin + a.trunk_thick, b.trunk_thin + b.trunk_thick);
        assert!(out_a <= out_b + 1e-9, "{k}: grown trunk outside 0.6..1/0.6 of the tree's for {out_a:.3} (--arbor2 {out_b:.3})");
        assert!(a.trunk_thin <= 0.05, "{k}: grown trunk under 0.6 of the tree's for {:.3} (--arbor2 {:.3})", a.trunk_thin, b.trunk_thin);
        assert!(*h >= 0.97, "{k}: {h:.3} drawn within 5 % of their estimated height");
    }
}
