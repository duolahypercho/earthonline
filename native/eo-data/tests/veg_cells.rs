//! (V0) The vegetation cell layers over the real files in public/data/sf/: every record, pixel
//! and crown lands in exactly one cell.
//!
//!   cargo test --release -p eo-data --test integration veg_cells -- --nocapture
use eo_data::veg_cells::{self, CELL_M, CellKey};

fn paths() -> eo_data::DataPaths {
    eo_data::DataPaths::discover().expect("repo data")
}

#[test]
fn veg_cells_inventory_counts_every_list_record_once() {
    let p = paths();
    let t = eo_data::tree_sizes::TreeSizes::load(&p).unwrap();
    let l = veg_cells::inventory(&p).unwrap();
    assert!(l.is_ready() && l.inputs.len() == 2 && l.height_basis == "stems");
    let stems: u64 = l.cells.iter().map(|r| r.stats.stems.unwrap() as u64).sum();
    assert_eq!(stems, t.trees.len() as u64);
    // heights only where the DBH is measured: the list's placeholder (sf-tree-allometry.json
    // young.placeholderDbhIn) and the unsized species (palms) have none
    let heights: u64 = l.cells.iter().map(|r| r.stats.n_obs as u64).sum();
    let placeholder = t.young.as_ref().unwrap().placeholder_dbh_in;
    let measured = t.trees.iter().filter(|r| r.dbh_in.is_some_and(|d| d != placeholder)).count() as u64;
    assert!(heights <= measured && heights * 10 >= measured * 8, "{heights} heights of {measured} measured records");
    for r in &l.cells {
        let s = &r.stats;
        assert!(s.cover.is_none() && s.observed.is_none());
        assert!(s.h_p50 <= s.h_p95 && s.h_p95 <= s.h_max, "cell ({}, {})", r.i, r.j);
    }
    eprintln!("inventory: {stems} stems in {} cells, {heights} with a measured height", l.cells.len());
}

#[test]
fn veg_cells_worldcover_shares_every_pixel_once() {
    let p = paths();
    let l = veg_cells::worldcover(&p).unwrap();
    let (mut px, mut trees) = (0u64, 0.0f64);
    for r in &l.cells {
        px += r.stats.n_obs as u64;
        trees += r.stats.cover.unwrap() * r.stats.n_obs as f64;
    }
    // the pack's 2162 x 1922 pixels; tree cover 12.3 % of them (sf-land-cover.NOTICE.txt)
    assert_eq!(px, 2162 * 1922);
    let share = trees / px as f64;
    assert!((share - 0.123).abs() < 0.0006, "tree share {share:.4}");
    eprintln!("worldcover: {} cells, tree share {:.2} %", l.cells.len(), 100.0 * share);
}

#[test]
fn veg_cells_park_crowns_keep_every_crown() {
    let p = paths();
    let l = veg_cells::ggp_crowns(&p).unwrap();
    let stems: u32 = l.cells.iter().map(|r| r.stats.stems.unwrap()).sum();
    // golden-gate-park-canopy.NOTICE.txt: 6651 crown candidates
    assert_eq!(stems, 6651);
    assert_eq!(l.inputs.len(), 2, "the crowns and the park's outline");
    let mut observed = 0u64;
    let mut bare = 0usize;
    for r in &l.cells {
        let s = &r.stats;
        observed += s.n_obs as u64;
        assert_eq!(s.observed, Some(s.n_obs as f64 / (CELL_M * CELL_M)));
        if s.n_obs > 0 {
            assert!((0.0..=1.0).contains(&s.cover.unwrap()));
            bare += (s.cover == Some(0.0)) as usize;
        }
    }
    // the outline's 1 m samples: the green's area in sf-lots-parks.json.gz, 4,046,032 m², to
    // within its edge (the polygon's 11.7 km of edge, at most half a sample deep: 0.15 %)
    assert!((observed as f64 - 4_046_032.0).abs() < 0.002 * 4_046_032.0, "{observed} samples inside the outline");
    eprintln!("ggp-crowns: {observed} observed samples, {bare} park cells with no crown");
    // the park lies between about 37.764 and 37.775 N (the NOTICE's query box): about 1.2 km of z
    let (j0, j1) = l.cells.iter().fold((i32::MAX, i32::MIN), |a, r| (a.0.min(r.j), a.1.max(r.j)));
    assert!((j1 - j0 + 1) as f64 * CELL_M <= 1500.0, "rows {j0}..{j1}");
    let busiest = l.cells.iter().max_by(|a, b| a.stats.cover.unwrap().total_cmp(&b.stats.cover.unwrap())).unwrap();
    eprintln!("ggp-crowns: {stems} crowns in {} cells; densest cell ({}, {}) cover {:.2}", l.cells.len(), busiest.i, busiest.j, busiest.stats.cover.unwrap());
    assert!(l.cell(CellKey { i: busiest.i, j: busiest.j }).is_some());
}
