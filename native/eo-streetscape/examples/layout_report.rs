//! Offline SVG/HTML Layout + Traffic Report CLI example binary.
//!
//! Renders real solved S0-S9 geometry (strips, tapers, single-polygon junctions,
//! continuous block sidewalks, drivable lanes, legal parking bays, no-park red
//! zones, crossings, curb ramps, driveways, lots, trees, and validator defects)
//! for all 12 worldwide topologies + real San Francisco Hard Set extracts!
//!
//! Usage:
//!   cargo run --release -p eo-streetscape --example layout_report -- --out /tmp/eo-layout-report

use anyhow::Result;
use eo_streetscape::StreetscapeWorld;
use eo_streetscape::hardset::{SF_HARD_SET, WORLD_HARD_SET};
use eo_streetscape::heights::{AnalyticHillElevation, FlatElevation, GridElevationSampler};
use eo_streetscape::ingest::{SourceNetwork, build_world_hardset_network};
use eo_streetscape::report::write_html_report;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut out_dir = PathBuf::from("/tmp/eo-streetscape-report");
    let mut sf_limit: usize = 32;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out" {
            if let Some(p) = args.next() {
                out_dir = PathBuf::from(p);
            }
        } else if arg == "--sf-limit" {
            if let Some(n) = args.next() {
                sf_limit = n.parse().unwrap_or(32);
            }
        }
    }

    let mut scenes = Vec::new();

    // 1. All 12 worldwide topologies solved through S0-S9!
    let hill = AnalyticHillElevation {
        base_y: 10.0,
        ridge_x: 10.0,
        ridge_height: 16.0,
        ridge_half_width: 45.0,
        cross_slope_z: 0.14,
    };
    for case in WORLD_HARD_SET {
        let src = build_world_hardset_network(case.id)?;
        let world = if case.id == "bridge-hill-ground-tunnel-corridor" {
            StreetscapeWorld::build(&src, &hill)?
        } else {
            StreetscapeWorld::build(&src, &FlatElevation(0.0))?
        };
        scenes.push(world.to_report_scene(
            case.id,
            &format!("World: {}", case.name),
            case.description,
        ));
    }

    // 2. Real San Francisco Hard Set extracts (using real SF SimSource + ElevationGrid when available!).
    if sf_limit > 0 {
        if let Ok(paths) = eo_data::DataPaths::discover() {
            if let (Ok(sim), Ok(elev)) = (
                eo_data::sim_source::SimSource::load(&paths),
                eo_data::ElevationGrid::load(&paths),
            ) {
                let sampler = GridElevationSampler(&elev);
                for site in SF_HARD_SET.iter().take(sf_limit) {
                    let src = SourceNetwork::from_sf_sim_source(
                        site.id,
                        &sim,
                        None,
                        Some((site.game_xz(), site.radius_m)),
                    );
                    if src.ways.is_empty() {
                        continue;
                    }
                    let world = StreetscapeWorld::build(&src, &sampler)?;
                    scenes.push(world.to_report_scene(
                        site.id,
                        &format!("SF: {}", site.name),
                        site.failure_summary,
                    ));
                }
            }
        }
    }

    write_html_report(
        &out_dir,
        "Earth Online — eo-streetscape Worldwide & SF Hard Set Report",
        &scenes,
    )?;
    println!("Wrote {} solved scenes to {}", scenes.len(), out_dir.join("index.html").display());
    Ok(())
}
