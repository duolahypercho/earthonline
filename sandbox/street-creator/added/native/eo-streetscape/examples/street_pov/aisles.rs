//! A mapped parking aisle can connect two public service arms. The lot retains
//! its recorded geometry, while the drawn road and the directed lane graph
//! use the very same aisle centreline.
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    geom2d::{P2, dist},
    ingest::{ProvenanceKind, SourceNetwork, SourceOneway, SourceWay},
};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

type Tags = HashMap<String, String>;

#[derive(Deserialize)]
struct Input {
    version: u32,
    osm_sha256: String,
    extract_sha256: String,
    input_sha256: String,
    aisles: Vec<Aisle>,
}

#[derive(Deserialize)]
struct Aisle {
    way_id: String,
    lot_id: String,
    from_way: String,
    to_way: String,
    from_node: u64,
    to_node: u64,
    node_ids: Vec<u64>,
    tags: Tags,
    from_tags: Tags,
    to_tags: Tags,
    points: Vec<P2>,
    raw_xy: Vec<P2>,
    inferred_lanes: u32,
    reason: String,
}

fn forward_service(tags: &Tags) -> bool {
    tags.get("highway").is_some_and(|v| v == "service")
        && tags.get("oneway").is_some_and(|v| v == "yes")
        && tags.get("surface").is_some_and(|v| v == "asphalt")
        && !tags.keys().any(|k| {
            matches!(
                k.as_str(),
                "access" | "motor_vehicle" | "vehicle" | "lanes" | "bridge" | "tunnel" | "layer"
            ) || k.ends_with(":conditional")
        })
}

pub(super) fn apply(
    path: Option<&Path>,
    src: &mut SourceNetwork,
    tags: &HashMap<String, Tags>,
) -> Result<()> {
    let Some(path) = path else { return Ok(()) };
    let file = path.with_extension("aisles.json");
    if !file.try_exists()? {
        return Ok(());
    }
    let data: Input = serde_json::from_slice(&std::fs::read(&file)?)
        .with_context(|| format!("reading {}", file.display()))?;
    ensure!(
        data.version == 1 && !data.aisles.is_empty(),
        "invalid service-aisle survey"
    );
    for digest in [&data.osm_sha256, &data.extract_sha256, &data.input_sha256] {
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "missing service-aisle source digest"
        );
    }
    let mut seen = BTreeSet::new();
    let mut links = Vec::new();
    for aisle in data.aisles {
        let points = &aisle.points;
        ensure!(
            seen.insert(aisle.way_id.clone()) && !src.ways.iter().any(|w| w.id == aisle.way_id),
            "duplicate service aisle {}",
            aisle.way_id
        );
        ensure!(
            forward_service(&aisle.tags)
                && aisle
                    .tags
                    .get("service")
                    .is_some_and(|v| v == "parking_aisle")
                && aisle.inferred_lanes == 1
                && !aisle.reason.trim().is_empty()
                && points.len() >= 2
                && points.len() == aisle.node_ids.len()
                && points.len() == aisle.raw_xy.len()
                && aisle.node_ids.first() == Some(&aisle.from_node)
                && aisle.node_ids.last() == Some(&aisle.to_node)
                && aisle.from_node != aisle.to_node
                && points.iter().flatten().all(|v| v.is_finite())
                && points.windows(2).all(|p| dist(p[0], p[1]) > 0.01),
            "invalid service aisle {}",
            aisle.way_id
        );
        let mut matching = src
            .lots
            .iter()
            .filter(|lot| lot.id == aisle.lot_id && lot.aisles.iter().any(|line| line == points));
        ensure!(
            matching.next().is_some() && matching.next().is_none(),
            "missing or ambiguous parking-lot alignment {}",
            aisle.way_id
        );
        for (id, expected, head) in [
            (&aisle.from_way, &aisle.from_tags, true),
            (&aisle.to_way, &aisle.to_tags, false),
        ] {
            let w = src
                .ways
                .iter()
                .find(|w| w.id == *id)
                .with_context(|| format!("missing service arm {id}"))?;
            ensure!(
                tags.get(id) == Some(expected)
                    && forward_service(expected)
                    && w.oneway == SourceOneway::Forward
                    && w.highway == "service"
                    && w.layer == 0
                    && !w.bridge
                    && !w.tunnel
                    && if head {
                        w.points.last() == points.first()
                    } else {
                        w.points.first() == points.last()
                    },
                "detached or stale service arm {id}"
            );
        }
        let mut link = SourceWay::simple(&aisle.way_id, "", "service", aisle.points);
        link.oneway = SourceOneway::Forward;
        link.lanes = Some(1);
        link.lanes_forward = Some(1);
        link.lanes_backward = Some(0);
        link.kerb_free = true;
        link.sidewalk_left_m = Some(0.);
        link.sidewalk_right_m = Some(0.);
        link.surface = Some("asphalt".into());
        link.provenance = ProvenanceKind::OsmTag;
        links.push(link);
    }
    src.ways.extend(links);
    Ok(())
}
