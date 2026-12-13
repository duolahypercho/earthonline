//! (V0) Writes the vegetation cell layers (`eo_data::veg_cells`) and, where the lidar layer is
//! cooked, a table of the cells the lidar saw whole, every layer side by side.
//!
//! ```text
//! cargo run --release -p eo-data --example veg_cells -- --out <dir> [--lidar <file>]
//! ```
//!
//! `--lidar` reads that lidar layer (eo-hills `cook cells --out <file>`) instead of
//! `<cache>/hills/veg-cells-lidar-v1.json` (`EO_VEG_CELLS_LIDAR`). Writes
//! `veg-cells-<layer>-v1.json` for each layer read from the repository, and `veg-cells.md`: the
//! table, then each layer's agreement with the lidar (each side's median, the median gap and the
//! cells within a reporting band), which it also prints.

use anyhow::{Context, Result, bail};
use eo_data::veg_cells::{self, CellKey};
use std::fmt::Write as _;
use std::path::PathBuf;

/// A cell counts as seen whole from this share of its area observed (INFERRED: a working
/// threshold for the comparison, not a measured value; the table lists every such cell).
const WHOLE: f64 = 0.9;

/// The layer's cell, where the layer observed it whole.
fn whole(o: Option<&veg_cells::CellStats>) -> Option<&veg_cells::CellStats> {
    o.filter(|o| o.observed.is_some_and(|x| x >= WHOLE))
}

/// One comparison's line: over the cells with both values (lidar `a`, the other layer `b`), each
/// side's median, the median of `b - a` and how many cells agree within `within` (all times `k`,
/// in `unit`; medians by `veg_cells::quantile`).
fn compare(what: &str, pairs: &[(f64, f64)], k: f64, unit: &str, within: f64) -> String {
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        veg_cells::quantile(&v, 0.5).map_or("-".to_string(), |m| format!("{:.1}", m * k))
    };
    let close = pairs.iter().filter(|(a, b)| ((b - a) * k).abs() <= within).count();
    format!(
        "{what}: {} cells; median lidar {}, other {}, gap (other - lidar) {} {unit}; within {within} {unit} in {close} of {}.",
        pairs.len(),
        med(pairs.iter().map(|p| p.0).collect()),
        med(pairs.iter().map(|p| p.1).collect()),
        med(pairs.iter().map(|p| p.1 - p.0).collect()),
        pairs.len()
    )
}

fn main() -> Result<()> {
    let (mut out, mut lidar) = (None, veg_cells::lidar_path());
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().context("--out needs a folder")?)),
            "--lidar" => lidar = PathBuf::from(it.next().context("--lidar needs a file")?),
            _ => bail!("usage: veg_cells --out <dir> [--lidar <file>]"),
        }
    }
    let out = out.context("--out <dir>")?;
    std::fs::create_dir_all(&out)?;
    let paths = eo_data::DataPaths::discover()?;
    let layers = vec![veg_cells::inventory(&paths)?, veg_cells::worldcover(&paths)?, veg_cells::ggp_crowns(&paths)?, veg_cells::lidar(&lidar)];
    let mut md = String::from("# Vegetation per 100 m cell (V0)\n\n| layer | state | cells | inputs |\n|---|---|---|---|\n");
    for l in &layers {
        let state = match &l.status {
            veg_cells::Status::Ready => "ready".to_string(),
            veg_cells::Status::Pending { reason } => format!("pending: {reason}"),
        };
        writeln!(md, "| {} | {state} | {} | {} |", l.name, l.cells.len(), l.inputs.len())?;
        if l.name != "lidar" {
            std::fs::write(out.join(format!("veg-cells-{}-v1.json", l.name)), l.to_json()?)?;
        }
    }
    let by = |n: &str| layers.iter().find(|l| l.name == n).unwrap();
    let (lid, inv, wc, ggp) = (by("lidar"), by("inventory"), by("worldcover"), by("ggp-crowns"));
    if lid.is_ready() {
        let f = |v: Option<f64>, k: f64| v.map_or("-".into(), |v| format!("{:.0}", v * k));
        let g = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.1}"));
        md += &format!("\nCells the lidar observed at least {:.0} % of, each layer's cover (%), canopy height p50 / p95 (m) and stems a hectare. Lidar stems are segmented crowns (a lower bound); the inventory is the street-tree list. Lidar method: {}\n\n", 100.0 * WHOLE, lid.method);
        md += "| cell (i, j) | centre x, z m | in greens % | lidar cover | lidar h p50 / p95 | lidar stems/ha | WorldCover tree % | GGP crowns cover | GGP h p50 / p95 | GGP stems/ha | inventory stems/ha | inventory h p50 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n";
        let mut n = 0usize;
        // per comparison: (lidar, other) pairs of cover, heights p50 / p95 and stems a hectare
        let (mut wc_cover, mut ggp_cover, mut ggp_p50, mut ggp_p95, mut ggp_stems) = (vec![], vec![], vec![], vec![], vec![]);
        let mut no_list_tree = 0usize;
        for r in lid.cells.iter().filter(|r| r.stats.observed.is_some_and(|o| o >= WHOLE)) {
            let k = CellKey { i: r.i, j: r.j };
            let s = &r.stats;
            let c = k.centre();
            let w = wc.cell(k);
            let p = ggp.cell(k);
            let v = inv.cell(k);
            // WorldCover covers the city (its observed share varies only with how many 10 m
            // pixel centres land in the cell); the crowns are compared where the park's outline
            // holds the cell whole (a cell on the park's edge is left out, not read as open ground)
            if let (Some(a), Some(b)) = (s.cover, w.and_then(|w| w.cover)) {
                wc_cover.push((a, b));
            }
            if let Some(p) = whole(p) {
                if let (Some(a), Some(b)) = (s.cover, p.cover) {
                    ggp_cover.push((a, b));
                }
                if let (Some(a), Some(b)) = (s.h_p50, p.h_p50) {
                    ggp_p50.push((a, b));
                }
                if let (Some(a), Some(b)) = (s.h_p95, p.h_p95) {
                    ggp_p95.push((a, b));
                }
                if let (Some(a), Some(b)) = (s.stems_per_ha(), p.stems_per_ha()) {
                    ggp_stems.push((a, b));
                }
            }
            no_list_tree += v.and_then(|v| v.stems).unwrap_or(0).eq(&0) as usize;
            writeln!(
                md,
                "| ({}, {}) | {:.0}, {:.0} | {} | {} | {} / {} | {} | {} | {} | {} / {} | {} | {} | {} |",
                r.i,
                r.j,
                c[0],
                c[1],
                f(s.inside, 100.0),
                f(s.cover, 100.0),
                g(s.h_p50),
                g(s.h_p95),
                f(s.stems_per_ha(), 1.0),
                f(w.and_then(|w| w.cover), 100.0),
                f(p.and_then(|p| p.cover), 100.0),
                g(p.and_then(|p| p.h_p50)),
                g(p.and_then(|p| p.h_p95)),
                f(p.and_then(|p| p.stems_per_ha()), 1.0),
                f(v.and_then(|v| v.stems_per_ha()), 1.0),
                g(v.and_then(|v| v.h_p50)),
            )?;
            n += 1;
        }
        let summary = [
            format!("{n} cells the lidar observed at least {:.0} % of; {no_list_tree} of them hold no street-tree list record.", 100.0 * WHOLE),
            compare("WorldCover tree share against the lidar cover", &wc_cover, 100.0, "points", 10.0),
            compare("GGP crowns cover against the lidar cover (cells the park's outline holds whole)", &ggp_cover, 100.0, "points", 10.0),
            compare("GGP crowns height p50 against the lidar's", &ggp_p50, 1.0, "m", 2.0),
            compare("GGP crowns height p95 against the lidar's", &ggp_p95, 1.0, "m", 2.0),
            compare("GGP crowns stems a hectare against the lidar's segmented crowns (a lower bound)", &ggp_stems, 1.0, "a ha", 10.0),
        ];
        md += "\n## Agreement\n\nThe bands (10 points of cover, 2 m of height, 10 stems a hectare) are reporting bands, INFERRED, not gates: the plan sets no tolerance for these layers yet.\n\n";
        for line in &summary {
            md += &format!("- {line}\n");
            eprintln!("{line}");
        }
    }
    std::fs::write(out.join("veg-cells.md"), &md)?;
    eprintln!("wrote {} layers and veg-cells.md to {}", layers.iter().filter(|l| l.name != "lidar").count(), out.display());
    Ok(())
}
