use super::{Path, Result, SourceNetwork};
use anyhow::ensure;
use eo_streetscape::ingest::{BarrierKind, SourceBarrier};
use serde::Deserialize;

#[derive(Deserialize)]
struct Site {
    source: serde_json::Value,
    origin_game_xyz: [f64; 3],
    walls: Vec<Observation>,
}

#[derive(Deserialize)]
struct Observation {
    way_id: String,
    node_ids: Vec<String>,
    enu_xy_m: Vec<[f64; 2]>,
    tags: serde_json::Value,
}

/// Retain the mapped obstruction for routing, independently of any
/// engineering fit of its face to the space between two pavements.
pub(super) fn load(obs: Option<&Path>, center: [f64; 2], src: &mut SourceNetwork) -> Result<()> {
    let Some(path) = obs.map(|p| p.with_extension("retaining.json")) else {
        return Ok(());
    };
    if !path.try_exists()? {
        return Ok(());
    }
    let rows: Site = serde_json::from_slice(&std::fs::read(&path)?)?;
    ensure!(
        (rows.origin_game_xyz[0] - center[0]).hypot(rows.origin_game_xyz[2] - center[1]) < 0.001,
        "different retaining survey origin"
    );
    ensure!(
        rows.source["sha256"]
            .as_str()
            .is_some_and(|s| s.len() == 64),
        "missing barrier provenance"
    );
    for row in rows.walls {
        ensure!(
            row.tags["barrier"] == "retaining_wall"
                && row.enu_xy_m.len() == row.node_ids.len()
                && row.node_ids.len() > 1,
            "invalid retaining wall record"
        );
        if src.barriers.iter().any(|b| b.id == row.way_id) {
            continue;
        }
        src.barriers.push(SourceBarrier {
            id: row.way_id,
            kind: BarrierKind::RetainingWall,
            points: row
                .enu_xy_m
                .into_iter()
                .map(|[x, y]| [center[0] + x, center[1] - y])
                .collect(),
            // Zero means absent in the survey. No wall height is asserted.
            height_m: row
                .tags
                .get("height")
                .and_then(|q| q.as_str())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.),
        });
    }
    Ok(())
}
