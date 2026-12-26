//! What a car lacks, in plain words, from its model and its profile
//! (eo-data data/vehicle-profiles): `check_vehicle <body>...` (none: every profiled car), over
//! the files Play draws. `--out <dir>` writes `check-<body>.txt` there as well.
//! Exit 1 when any car fails.

use anyhow::{Context, Result};
use eo_agents::{automotive::{cages::Cages, masks::kit}, catalog, vehicle_rig};

fn main() -> Result<()> {
    let mut bodies: Vec<String> = std::env::args().skip(1).collect();
    let out = bodies.iter().position(|a| a == "--out").map(|i| {
        let dir = bodies.get(i + 1).cloned();
        bodies.drain(i..(i + 2).min(bodies.len()));
        dir.context("--out takes a folder")
    }).transpose()?;
    if bodies.is_empty() {
        bodies = eo_data::vehicle_profile::all().keys().cloned().collect();
    }
    let mut js = catalog::AgentsJs::load_fleet(true)?;
    js.apply_studio_cars()?;
    js.apply_fleet_v5()?;
    js.apply_city_bus()?;
    js.apply_sf_patrol_sedan()?;
    let root = eo_data::DataPaths::discover()?.repo_root;
    let mut failed = false;
    for body in bodies {
        let report = js.vehicles.get(&body).context("not in the catalogue")
            .and_then(|b| catalog::read_verified(&root, &b.lods[0].asset()).and_then(|bytes| Ok((b.lods[0].url.clone(), vehicle_rig::read(&body, &bytes)?))));
        let text = match report {
            Ok((url, rig)) => {
                failed |= !rig.passes();
                // dents need a cage: a listed one, or the body's kit's (build_kit.py --parts cage)
                let lod = &js.vehicles[&body].lods[0];
                let caged = !Cages::compiled()?.files(&url).is_empty() || kit::of(&lod.sha256)?.is_some_and(|k| k.cage.is_some());
                let dents = if caged { "" } else { "  gap: no dent cage: a crash draws no dents (scripts/assets build_kit.py --parts cage)\n" };
                format!("{url}\n{}{dents}", rig.report())
            }
            Err(e) => {
                failed = true;
                format!("{body}: FAILS: stays out of play\n  MISSING: {e:#}\n")
            }
        };
        println!("{text}");
        if let Some(dir) = &out {
            std::fs::write(format!("{dir}/check-{body}.txt"), &text)?;
        }
    }
    std::process::exit(i32::from(failed));
}
