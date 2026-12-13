//! The street geometry scorecard (eo-street `street_scan`) on the street as
//! `--play` builds it:
//!
//! - play's street switches on (the street survey's tapers, bikeways, survey
//!   parking and midblock crossings, the bike lane's green and Market
//!   Street's brick, as eo-app `play.rs` `PlayGlobals::apply` sets them), and
//!   the High tier's urban curb edges (`play_tier`: `--quality high`;
//!   quality.rs: on in `high` and `hyper`);
//! - the subway's stairwells opened in the street ground (`--subway`, on in
//!   play: eo-net `game::set_subway`, `eo_street::set_ground_openings` with
//!   eo-landmarks `subway_deck::all_opening_rings`);
//! - the street city with Golden Gate Park's surveyed carriageway widths
//!   (play turns `--golden-gate-park` and `--park-widths` on: eo-app
//!   `streets::spawn_plan`, `StreetCity::load_with_park_widths(true)`);
//! - the street world built again with the grade-separated roads' joins and
//!   tunnels (stage A6, `build_joined`; `play_tier` adds `--structures` and
//!   `--tunnels`), the structures' cuts left open in the street ground as
//!   eo-app leaves them.
//!
//! `--streetscape`: the street as `--play --streetscape` builds it (the global
//! street creator's near level, `street_scan::streetscape_switches`; its
//! Phase I topology built with the city and its sections handed to the
//! structures' joins, as eo-app `structures::spawn` does).
//!
//! `cargo run --release -p eo-structures --example street_scan_joined -- [hits.csv] [--streetscape] [--no-tunnels] [--no-park-widths] [--no-subway] [--no-urban-curb-edges] [--one-ground] [--street-relief]`
//! (`EO_SCAN_STEP=N`: about 1 tile in N by key and its junctions, as `street_scan`)

use std::sync::Arc;

use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_structures::StructureOptions;

#[path = "../../eo-street/examples/street_scan.rs"]
mod street_scan;

fn main() -> anyhow::Result<()> {
    let off = |name: &str| std::env::args().any(|a| a == format!("--no-{name}"));
    let on = |name: &str| std::env::args().any(|a| a == format!("--{name}"));
    // the one ground (`--one-ground`, opt-in as in play), before any options are parsed or the
    // subway reads the street's lift
    eo_street::StreetOptions::publish_street_fill()?;
    eo_data::one_ground::set(on("one-ground"));
    // the measured ground behind the walks (`--street-relief`, opt-in as in play; main.rs
    // installs the cooked relief the same way)
    eo_street::ground::set_street_relief(on("street-relief"));
    if let Some((relief, id)) = eo_hills::relief::street_sampler(&eo_hills::cache_dir()) {
        eprintln!("street relief: {id}");
        eo_street::ground::set_measured_relief(relief, id);
    }
    street_scan::streetscape_switches(street_scan::streetscape_arg());
    // play's street switches (play.rs `play_look_defaults_with`: on unless
    // `--no-<switch>`), before any `StreetOptions` is parsed or world built
    eo_street::options::set_tapers(true);
    eo_street::options::set_bikeways(true);
    eo_street::options::set_bike_lane_green(true);
    eo_street::options::set_survey_parking(true);
    eo_street::options::set_midblock(true);
    eo_street::options::set_market_brick(true);
    // the High tier's (`play_tier`), read by `StreetOptions::load`
    eo_street::options::set_urban_curb_edges(!off("urban-curb-edges"));
    // `--subway` (play's default), as eo-net `game::set_subway` sets it: the
    // stations' world switch and the stairwells opened in the street ground
    let subway = !off("subway");
    eo_landmarks::features::set_subway(subway);
    eo_street::set_ground_openings(if subway { eo_landmarks::subway_deck::all_opening_rings()? } else { vec![] });
    let park_widths = !off("park-widths");
    let tunnels = !off("tunnels");
    println!("{}", street_scan::switch_line(park_widths, Some(tunnels)));
    let paths = eo_data::DataPaths::discover()?;
    let city = eo_data::City::load(&paths)?;
    let grid = Arc::new(eo_data::ElevationGrid::load(&paths)?);
    let o = StreetOptions::load()?;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let streets = StreetWorld::build(o, StreetCity::load_with_park_widths(park_widths)?, Terrain { grid, carpet_lift: lift }, BuildingIndex::new(rings));
    street_scan::streetscape_topology(&streets, &city);
    let ca = eo_data::CaStandards::load(&paths)?;
    // eo-app `structures::spawn`: under `--streetscape` the Phase I topology's
    // sections go to the joins before their profiles are solved
    let sections = streets.o.streetscape.then(|| streets.streetscape_topology().map(|(topo, _)| eo_structures::StaticSectionSource::from_city_topology(&topo))).flatten();
    let j = eo_structures::build_joined_with_sections(&streets, &city, &ca, eo_landmarks::LandmarksJs::get(), StructureOptions { tunnels }, sections.as_ref().map(|s| s as &dyn eo_structures::StructureSectionSource))?;
    let w = j.streets.unwrap_or(streets);
    if !j.structures.is_empty() {
        let s = Arc::new(j.structures);
        w.set_ground_cut(Arc::new(move |x, z| s.terrain_cut_at(x, z).map(|c| c.floor)));
    }
    println!("street as --play builds it: with the structures' joins (tunnels {})", if tunnels { "on" } else { "off" });
    street_scan::scan(&w, std::env::args().skip(1).find(|a| !a.starts_with("--")));
    Ok(())
}
