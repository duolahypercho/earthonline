//! (`--arbor`, `--arbor2`, `--arbor-fit`) The fit's table and its census.
//!
//!   cargo run --release -p eo-props --example arbor_fit -- --plan native/eo-props/data/arbor-fit-plan.json
//!
//! writes `arbor::fit::FitTable` (and its notice beside it, `.NOTICE.txt` for `.json`) from the
//! play look's list trees: per arbor taxon and size class (by each tree's sizing diameter), their
//! drawn height, sizing diameter and drawn crown at the places 0, 0.05, .., 1 among them
//! (`Furniture::arbor_fit_samples`, `fit::class_places`).
//! About half a minute: the world is loaded, nothing is cooked or walked.
//!
//!   cargo run --release -p eo-props --example arbor_fit -- --startup <dir>
//!
//! times the start-up stages the fit touches, without it and with it: the arbor cook cold (into a
//! new cache folder under `dir`) and warm (from it), and the furniture install (the walk).
//!
//!   cargo run --release -p eo-props --example arbor_fit -- [--no-arbor-fit] [csv]
//!
//! Every placed arbor street tree in the play look's walk: its drawn height, the grown variant it
//! draws and how far that variant is stretched (eo-app `ArborFacts::place`), with and without
//! `--arbor-fit`, then per taxon the fit's measures (`arbor::fit::census`: variants drawn, the
//! three most drawn's share, each maintenance history's share against the pool's, size class
//! against the sizing diameter, drawn trunk against it, the stretch). The play look's tree switches
//! are set as play sets them (`--tree-keep`, `--tree-sizes`, `--tree-species`, `--species-table`,
//! `--allometry-fix`, `--young-trees`, `--arbor`, `--arbor2`). The arbor forms are baked (no cache)
//! and every street entry is walked on 6 threads: 20-30 minutes on a loaded machine.
use std::collections::BTreeMap;

use eo_props::arbor::fit::{self, CensusTree, FitTable};

/// The play look's street-tree switches (`fit::FIT_TABLE_SWITCHES`), the arbor trees on.
fn play_look_trees(fit_on: bool) {
    eo_props::furniture::set_tree_keep(true);
    eo_props::furniture::set_tree_sizes(true);
    eo_props::furniture::set_tree_species(true);
    eo_props::furniture::set_species_table(true);
    eo_props::furniture::set_allometry_fix(true);
    eo_props::furniture::set_young_trees(true);
    eo_props::arbor::set_enabled(true);
    eo_props::arbor::set_arbor2(true);
    eo_props::arbor::set_arbor_fit(fit_on);
}

/// `--plan <json>`: the table and its notice.
fn write_plan(out: &str) {
    let t0 = std::time::Instant::now();
    // (no grown heights: the walk's variants are not needed, only the list trees' sizes)
    play_look_trees(false);
    let paths = eo_data::DataPaths::discover().unwrap();
    let w = std::sync::Arc::new(eo_props::load_world(&paths).unwrap());
    let f = w.furniture().clone();
    let samples = f.arbor_fit_samples(&w);
    eprintln!("world and {} samples {:.1} s", samples.len(), t0.elapsed().as_secs_f64());
    let table = FitTable {
        version: 1,
        about: fit::FIT_TABLE_ABOUT.into(),
        switches: fit::FIT_TABLE_SWITCHES.into(),
        inputs: fit::table_inputs(&paths.repo_root),
        licence: fit::FIT_TABLE_LICENCE.into(),
        taxa: FitTable::rows(&samples),
    };
    let json = serde_json::to_string_pretty(&table).unwrap() + "\n";
    std::fs::write(out, &json).unwrap();
    use sha2::{Digest, Sha256};
    let digest: String = Sha256::digest(json.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let mut notice = format!("{} - the arbor street trees' fitted plan (eo-props --arbor-fit)\n\nInputs (sha256), the list trees sized and drawn under {}:\n", std::path::Path::new(out).file_name().unwrap().to_string_lossy(), table.switches);
    for (p, d) in &table.inputs {
        notice += &format!("  {p} ({d})\n");
    }
    notice += &format!("Licence: {}\nProduced by:   cargo run --release -p eo-props --example arbor_fit -- --plan <this file>\nOutput sha256: {digest}\n\nList trees per taxon and size class (small / medium / large):\n", table.licence);
    for (k, classes) in &table.taxa {
        let n = |c: &str| classes.get(c).map_or(0, |r| r.trees);
        notice += &format!("  {k:<18} {:>5} / {:>5} / {:>5}\n", n("small"), n("medium"), n("large"));
    }
    std::fs::write(out.trim_end_matches(".json").to_string() + ".NOTICE.txt", notice).unwrap();
    for (k, classes) in &table.taxa {
        for (c, r) in classes {
            let (a, m, b) = (r.at(0.0), r.at(0.5), r.at(1.0));
            println!("{k:<18} {c:<6} {:>5} trees  height {:.1} / {:.1} / {:.1} m  dbh {:.1} / {:.1} / {:.1} in  crown {:.1} / {:.1} / {:.1} m (at places 0 / 0.5 / 1)", r.trees, a[0], m[0], b[0], a[1], m[1], b[1], a[2], m[2], b[2]);
        }
    }
    eprintln!("wrote {out} {:.1} s", t0.elapsed().as_secs_f64());
}

/// `--startup <dir>`: the start-up stages the fit touches, without it and with it: the arbor cook
/// into a new cache folder under `dir` (cold), then from it (warm, as a second launch), and the
/// world's furniture install (the walk and its variants).
fn startup(dir: &str) {
    let root = std::path::Path::new(dir).join(format!("arbor-fit-startup-{}", std::process::id()));
    let paths = eo_data::DataPaths::discover().unwrap();
    for fit in [false, true] {
        play_look_trees(fit);
        let cache = root.join(if fit { "fit" } else { "no-fit" });
        let cold = eo_props::arbor::cook_all_with(Some(&cache), 6).expect("arbor cook");
        let warm = eo_props::arbor::cook_all_with(Some(&cache), 6).expect("arbor cook");
        let w = std::sync::Arc::new(eo_props::load_world(&paths).unwrap());
        let t = std::time::Instant::now();
        let _ = w.furniture();
        println!(
            "--arbor-fit {fit:<5}  arbor cook cold {:>6.0} ms (cached {}), warm {:>4.0} ms (cached {})  furniture install {:>5.0} ms",
            cold.millis,
            cold.from_cache,
            warm.millis,
            warm.from_cache,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    eprintln!("cache folders under {}", root.display());
}

fn main() {
    let t0 = std::time::Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = args.iter().position(|a| a == "--plan") {
        write_plan(args.get(i + 1).expect("--plan <json>"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--startup") {
        startup(args.get(i + 1).expect("--startup <dir>"));
        return;
    }
    let fit = !args.iter().any(|a| a == "--no-arbor-fit");
    let csv = args.iter().find(|a| !a.starts_with("--")).cloned();
    play_look_trees(fit);
    let lib = eo_props::arbor::cook_all_with(None, 6).expect("arbor cook");
    eprintln!("arbor cook {:.1} s (fit {fit})", lib.millis / 1e3);
    let paths = eo_data::DataPaths::discover().unwrap();
    let w = std::sync::Arc::new(eo_props::load_world(&paths).unwrap());
    let f = w.furniture().clone();
    eprintln!("world {:.1} s", t0.elapsed().as_secs_f64());
    // each street form's near mesh: its leaves' mean width and its top (eo-app `ArborFacts::new`)
    let n_street = eo_props::eztree::street_tree_species().map(|s| s.len()).unwrap_or(0);
    let street: Vec<[f32; 2]> = (0..n_street)
        .map(|v| {
            let Ok(m) = eo_props::eztree::build_street_tree_geometry(v, false, false, eo_props::eztree::StreetTreeMode::default()) else { return [0.0; 2] };
            let (mut lo, mut hi, mut top) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2], 0.0f32);
            for (q, &p) in m.mesh.positions.iter().zip(&m.mesh.part) {
                top = top.max(q[1]);
                if p != 0 {
                    lo = [lo[0].min(q[0]), lo[1].min(q[2])];
                    hi = [hi[0].max(q[0]), hi[1].max(q[2])];
                }
            }
            [if lo[0] > hi[0] { 0.0 } else { 0.5 * ((hi[0] - lo[0]) + (hi[1] - lo[1])) }, top]
        })
        .collect();
    let grown: Vec<[f32; 2]> = lib.forms.iter().map(|f| [f[0].crown_width_m as f32, f[0].height_m as f32]).collect();
    let n_entries = w.street.plan.entries.len();
    let threads = 6;
    let chunk = n_entries.div_ceil(threads);
    let fates: Vec<eo_props::furniture::TreeFate> = std::thread::scope(|s| {
        (0..threads)
            .map(|k| {
                let (f, w) = (f.clone(), w.clone());
                s.spawn(move || (k * chunk..((k + 1) * chunk).min(n_entries)).flat_map(|ei| f.entry(&w, ei).tree_fates.clone()).filter(|t| t.why == "placed").collect::<Vec<_>>())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    eprintln!("walk {:.1} s, {} trees placed", t0.elapsed().as_secs_f64(), fates.len());
    let sizer = f.tree_join.as_ref().map(|j| j.table.sizer(eo_data::tree_sizes::SizeOptions { overrides: true, young: true }));
    let mut rows = vec![];
    let mut census = vec![];
    let mut kept = 0usize;
    // the far impostor's prop before its tile is walked (`Furniture::tree_estimate`) against the
    // walked one: the slot each draws
    let (mut estimated, mut same_slot) = (0usize, 0usize);
    for t in &fates {
        let r = eo_props::trees::record(&w, t.id);
        if r.form == "palm" {
            continue;
        }
        let Some(taxon) = eo_props::arbor::taxon_for_genus(&r.genus) else { continue };
        let v = f.arbor_variants.get(t.id as usize).copied().unwrap_or(0) as usize;
        let slot = eo_props::arbor::slot(taxon, v);
        let s = street[t.variant as usize % street.len().max(1)];
        let scale = [t.scale[0], t.scale[1], t.scale[0]];
        let drawn = scale[1] * s[1];
        let placed = fit::place(&grown, &street, eo_props::arbor::tag_variant(t.variant as u16, taxon, v), scale, [t.at[0], 0.0, t.at[1]], fit);
        let Some((slot_drawn, sc, _)) = placed else { continue };
        kept += (slot_drawn == slot) as usize;
        if let Some(e) = f.tree_estimate(&w, t.id) {
            estimated += 1;
            same_slot += (fit::place(&grown, &street, e.variant, e.scale, e.pos, fit).map(|p| p.0) == Some(slot_drawn)) as usize;
        }
        let a = grown[slot_drawn];
        let (rec, dbh, young, src) = match (&f.tree_join, &sizer) {
            (Some(j), Some(sz)) => match j.record[t.id as usize] {
                Some(k) => {
                    let row = &j.table.trees[k as usize];
                    let (d, src) = sz.dbh(k as usize);
                    (row.treeid as i64, row.dbh_in, d, format!("{src:?}"))
                }
                None => (-1, None, None, "unjoined".into()),
            },
            _ => (-1, None, None, "nojoin".into()),
        };
        let vd = slot_drawn % eo_props::arbor::VARIANTS;
        let plan = if fit { eo_props::arbor::grow2::plan_fit(taxon, vd) } else { eo_props::arbor::grow2::plan(taxon, vd) };
        census.push(CensusTree { taxon, variant: vd, dbh_in: f.arbor_sizing_dbh(t.id), sx: sc[0], sy: sc[1] });
        rows.push((taxon, t.id, rec, v, vd, t.variant, scale, s, a, drawn, sc, dbh, young, src, plan));
    }
    if let Some(p) = &csv {
        let mut out = String::from("taxon,list_id,treeid,variant_assigned,variant_drawn,street_variant,scale_x,scale_y,street_w,street_h,grown_w,grown_h,drawn_h,sx,sy,sz,dbh_in,sizing_dbh_in,source,regime,variant_dbh_in\n");
        for (taxon, id, rec, v, vd, sv, scale, s, a, h, sc, dbh, young, src, plan) in &rows {
            out += &format!(
                "{},{id},{rec},{v},{vd},{sv},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3},{h:.3},{:.4},{:.4},{:.4},{},{},{src},{},{:.2}\n",
                eo_props::arbor::species(*taxon).key,
                scale[0],
                scale[1],
                s[0],
                s[1],
                a[0],
                a[1],
                sc[0],
                sc[1],
                sc[2],
                dbh.map(|d| format!("{d}")).unwrap_or_default(),
                young.map(|d| format!("{d:.2}")).unwrap_or_default(),
                plan.regime.name(),
                plan.dbh_in
            );
        }
        std::fs::write(p, out).unwrap();
    }
    let q = |v: &mut Vec<f32>, p: f64| -> f32 {
        if v.is_empty() {
            return f32::NAN;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    println!("arbor fit {fit}: {} placed arbor trees, {kept} drawn by the variant the walk tagged; {same_slot} of {estimated} draw the far impostor's slot", rows.len());
    let mut by: BTreeMap<String, Vec<_>> = BTreeMap::new();
    for r in &rows {
        by.entry(eo_props::arbor::species(r.0).key.to_string()).or_default().push(r);
    }
    for (k, rs) in &by {
        let mut h: Vec<f32> = rs.iter().map(|r| r.9).collect();
        let mut sy: Vec<f32> = rs.iter().map(|r| r.10[1]).collect();
        let mut smax: Vec<f32> = rs.iter().map(|r| r.10[0].max(r.10[1]).max(r.10[2])).collect();
        let out = rs.iter().filter(|r| !(0.82..=1.22).contains(&r.10[1])).count();
        let out_any = rs.iter().filter(|r| r.10.iter().any(|s| !(0.82..=1.22).contains(s))).count();
        // drawn more than 5 % off the height the walk placed it at (its own +-5 % in it)
        let off = rs.iter().filter(|r| (r.8[1] * r.10[1] / r.9 - 1.0).abs() > 0.05 + 1e-4).count();
        let ph = rs.iter().filter(|r| r.11.is_some_and(|d| (d - 3.0).abs() < 1e-9)).count();
        println!(
            "{k:<18} n {:>5} | drawn h p0 {:.1} p5 {:.1} p25 {:.1} p50 {:.1} p75 {:.1} p95 {:.1} p100 {:.1} | sy p0 {:.2} p5 {:.2} p50 {:.2} p95 {:.2} p100 {:.2} | max axis p100 {:.2} | sy outside [0.82,1.22] {out} ({:.1} %), any axis {out_any} | drawn more than 5 % off its height {off} | placeholder dbh {ph}",
            rs.len(),
            q(&mut h, 0.0),
            q(&mut h, 0.05),
            q(&mut h, 0.25),
            q(&mut h, 0.5),
            q(&mut h, 0.75),
            q(&mut h, 0.95),
            q(&mut h, 1.0),
            q(&mut sy, 0.0),
            q(&mut sy, 0.05),
            q(&mut sy, 0.5),
            q(&mut sy, 0.95),
            q(&mut sy, 1.0),
            q(&mut smax, 1.0),
            out as f64 * 100.0 / rs.len().max(1) as f64
        );
    }
    println!("\nthe fit's measures (arbor::fit::census):");
    for c in fit::census(&census, fit) {
        println!("{}", c.line());
    }
    eprintln!("done {:.1} s", t0.elapsed().as_secs_f64());
}
