//! Retain surface evidence on an explicitly linked bicycle route whose
//! public road changes into a pedestrian/cycle path at a shared node.
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    geom2d::{P2, dist},
    ingest::{SourceNetwork, SourceOneway},
};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

type Tags = HashMap<String, String>;

#[derive(Deserialize)]
struct Alignment {
    version: u32,
    osm_sha256: String,
    extract_sha256: String,
    junction_node: u64,
    road: Way,
    cycleway: Way,
}

#[derive(Deserialize)]
struct Way {
    id: String,
    node_ids: Vec<u64>,
    tags: Tags,
    raw_xz: Vec<P2>,
    source_points: Vec<P2>,
    aligned_xz: Vec<P2>,
    anchor_indices: Vec<usize>,
}

fn validate(line: &Way, src: &SourceNetwork, tags: &HashMap<String, Tags>) -> Result<usize> {
    let idx = src
        .ways
        .iter()
        .position(|w| w.id == line.id)
        .with_context(|| format!("missing linked path {}", line.id))?;
    let source = &src.ways[idx];
    let points = &line.aligned_xz;
    ensure!(
        tags.get(&line.id) == Some(&line.tags)
            && source.points == line.source_points
            && points.len() > source.points.len()
            && points.len() == line.node_ids.len()
            && points.len() == line.raw_xz.len()
            && line.anchor_indices.len() == source.points.len()
            && line.anchor_indices.first() == Some(&0)
            && line.anchor_indices.last() == Some(&(points.len() - 1))
            && line.anchor_indices.windows(2).all(|v| v[0] < v[1])
            && line
                .anchor_indices
                .iter()
                .zip(&source.points)
                .all(|(&k, p)| points.get(k) == Some(p))
            && points.windows(2).all(|w| dist(w[0], w[1]) > 0.01)
            && points
                .iter()
                .zip(&line.raw_xz)
                .all(|(&a, &b)| dist(a, b) < 0.072),
        "stale or invalid shared path {}",
        line.id
    );
    Ok(idx)
}

pub(super) fn apply(
    path: Option<&Path>,
    src: &mut SourceNetwork,
    tags: &HashMap<String, Tags>,
) -> Result<()> {
    let mut joined = Vec::new();
    for (i, road) in src.ways.iter().enumerate() {
        if road.highway != "unclassified"
            || road.oneway != SourceOneway::Both
            || road.name.is_empty()
        {
            continue;
        }
        let Some(a) = tags.get(&road.id) else {
            continue;
        };
        let Some(route) = a.get("lcn_ref") else {
            continue;
        };
        if route.is_empty()
            || a.get("cycleway:right").is_none_or(|s| s != "shared_lane")
            || a.get("surface").is_none_or(|s| s != "asphalt")
        {
            continue;
        }
        for (j, path) in src.ways.iter().enumerate() {
            if path.highway != "cycleway"
                || path.oneway != SourceOneway::Both
                || path.name != road.name
                || path.layer != road.layer
                || path.points.len() < 2
                || road.points.len() < 2
                || !(road.points.last() == path.points.first()
                    || path.points.last() == road.points.first())
            {
                continue;
            }
            let Some(b) = tags.get(&path.id) else {
                continue;
            };
            if b.get("surface") == a.get("surface")
                && b.get("lcn_ref") == Some(route)
                && b.get("foot").is_some_and(|s| s == "yes")
                && b.get("segregated").is_some_and(|s| s == "no")
                && [a, b].iter().all(|t| {
                    !t.keys().any(|k| {
                        matches!(
                            k.as_str(),
                            "access" | "bicycle" | "motor_vehicle" | "bridge" | "tunnel"
                        ) || k.ends_with(":conditional")
                    })
                })
            {
                joined.push((i, j));
            }
        }
    }
    for &(i, j) in &joined {
        for index in [i, j] {
            let w = &mut src.ways[index];
            if w.surface.is_none() {
                w.surface = Some("asphalt".to_owned());
            }
        }
    }
    let Some(path) = path else { return Ok(()) };
    let file = path.with_extension("shared_path.json");
    if !file.try_exists()? {
        return Ok(());
    }
    let data: Alignment = serde_json::from_slice(&std::fs::read(&file)?)
        .with_context(|| format!("reading {}", file.display()))?;
    ensure!(
        data.version == 1
            && [&data.osm_sha256, &data.extract_sha256]
                .iter()
                .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
        "missing path provenance"
    );
    let road = validate(&data.road, src, tags)?;
    let cycleway = validate(&data.cycleway, src, tags)?;
    ensure!(
        joined.contains(&(road, cycleway))
            && data.road.node_ids.last() == Some(&data.junction_node)
            && data.cycleway.node_ids.first() == Some(&data.junction_node)
            && data.road.aligned_xz.last() == data.cycleway.aligned_xz.first()
            && data
                .road
                .tags
                .get("lane_markings")
                .is_some_and(|v| v == "no"),
        "invalid cycleway transition"
    );
    src.ways[road].points = data.road.aligned_xz;
    src.ways[cycleway].points = data.cycleway.aligned_xz;
    if !src.unmarked_way_ids.contains(&data.road.id) {
        src.unmarked_way_ids.push(data.road.id);
    }
    Ok(())
}
