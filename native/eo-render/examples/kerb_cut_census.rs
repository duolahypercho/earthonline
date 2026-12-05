//! (`--street-dress`) The citywide census of the garage kerb cuts: the kit's
//! storey-0 roller doors (eo-render `kerb_cuts`), how many face a kerb with a drawn
//! walk within reach, how many got a cut, and every miss by reason; the table's
//! cold and warm times and the street plan's time off and on. CPU only.
//!
//! `cargo run --release -p eo-render --example kerb_cut_census [--no-cache]`
//! (`--no-cache`: build the table without reading or writing `<cache>/street-dress`).

use eo_street::street_dress::{self, DoorUse, Outcome};
use eo_street::{StreetCity, StreetOptions};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let no_cache = std::env::args().any(|a| a == "--no-cache");
    let paths = eo_data::DataPaths::discover().unwrap();
    let cache = (!no_cache).then(eo_assets::default_cache_dir);
    let t = Instant::now();
    let city = eo_data::City::load(&paths).unwrap();
    println!("city {:.0} ms, {} buildings, ground plan x{}", t.elapsed().as_secs_f64() * 1e3, city.buildings.len(), eo_data::groundscale::scale());
    let (doors, warm, ms) = eo_render::kerb_cuts::load_or_build(&paths.repo_root, cache.as_deref(), Some(&city)).unwrap();
    println!("table: {} doors in {ms:.0} ms ({})", doors.len(), if warm { "warm" } else { "cold" });
    if cache.is_some() {
        let (again, warm2, ms2) = eo_render::kerb_cuts::load_or_build(&paths.repo_root, cache.as_deref(), Some(&city)).unwrap();
        println!("table again: {} doors in {ms2:.1} ms ({})", again.len(), if warm2 { "warm" } else { "cold" });
    }
    let garages = doors.iter().filter(|d| d.use_ == DoorUse::Garage).count();
    println!("  garage doors {garages}, loading doors {}", doors.len() - garages);

    let o = StreetOptions::load().unwrap();
    let sc = StreetCity::load().unwrap();
    let t = Instant::now();
    let off = eo_street::plan::build_plan(&sc, &o);
    let off_ms = t.elapsed().as_secs_f64() * 1e3;
    street_dress::set_street_dress(true);
    street_dress::install(Arc::new(doors.clone()));
    let t = Instant::now();
    let on = eo_street::plan::build_plan(&sc, &o);
    let on_ms = t.elapsed().as_secs_f64() * 1e3;
    println!("street plan: off {off_ms:.0} ms, on {on_ms:.0} ms");
    let r = street_dress::last_report().expect("a report");
    let cut = r.cut();
    println!("cuts: {cut} of {} doors ({:.1} %), {} windows", doors.len(), 100.0 * cut as f64 / doors.len().max(1) as f64, r.windows);
    let mut by_use: BTreeMap<(DoorUse, &str), usize> = BTreeMap::new();
    for (d, oc) in doors.iter().zip(&r.outcomes) {
        let k = match oc {
            Outcome::Cut { .. } => "cut",
            Outcome::Miss(m) => m,
        };
        *by_use.entry((d.use_, k)).or_insert(0) += 1;
    }
    for ((u, k), n) in &by_use {
        println!("  {u:?} {k}: {n}");
    }
    // the share among doors facing a kerb with a drawn walk within reach (the target's base)
    let facing: usize = r.outcomes.iter().filter(|oc| matches!(oc, Outcome::Cut { .. } | Outcome::Miss("outside-drawn-span" | "yielded-span" | "kerb-ramp"))).count();
    println!("doors facing a walked kerb within reach: {facing}; with a cut {:.1} %", 100.0 * cut as f64 / facing.max(1) as f64);
    // windows per run side, off vs on
    let count = |p: &eo_street::Plan| p.entries.iter().map(|e| (0..2).map(|k| street_dress::driveway_cuts(e, k).len()).sum::<usize>()).sum::<usize>();
    println!("driveway windows: off {}, on {}", count(&off), count(&on));
    let g: usize = on.entries.iter().map(|e| (0..2).map(|k| street_dress::garage_cuts(e, k).len()).sum::<usize>()).sum();
    println!("garage windows on: {g}");
}
