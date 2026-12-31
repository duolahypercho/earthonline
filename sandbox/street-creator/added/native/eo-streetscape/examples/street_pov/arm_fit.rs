//! Survey-backed narrow one-way arms. The observed footprint and curb
//! policy are evidence. The count of usable lanes is an explicit inference.
//! Keep the OSM IDs and every shared node, including vertices on the other
//! carriageway, so short links retain their original junction connections.
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    geom2d::{P2, dist},
    ingest::{ParkingSideHint, ProvenanceKind, SourceNetwork, SourceOneway},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
struct Input {
    version: u32,
    osm_sha256: String,
    curb_sha256: String,
    zones_sha256: String,
    measurement_sha256: String,
    arms: Vec<Arm>,
}

#[derive(Deserialize)]
struct Arm {
    id: String,
    name: String,
    source_points: Vec<P2>,
    centerline_xz: Vec<P2>,
    #[serde(default)]
    raw_centerline_xz: Vec<P2>,
    #[serde(default)]
    centering_offsets_m: Vec<f64>,
    osm_nodes: Vec<u64>,
    observed_tags: HashMap<String, String>,
    measured_span_m: f64,
    width_range_m: [f64; 2],
    curb_ids: Vec<u64>,
    island_ids: Vec<u64>,
    sample_count: usize,
    inferred_lanes: u32,
    parking_zones: Vec<Zone>,
    inference: String,
}

#[derive(Deserialize)]
struct Zone {
    id: String,
    policy: String,
    spaces: Option<String>,
    side: String,
}

pub(super) fn apply(
    path: Option<&Path>,
    src: &mut SourceNetwork,
    tags: &HashMap<String, HashMap<String, String>>,
) -> Result<()> {
    let Some(path) = path else {
        return Ok(());
    };
    let input = path.with_extension("armfit.json");
    if !input.try_exists()? {
        return Ok(());
    }
    let data: Input = serde_json::from_slice(&std::fs::read(&input)?)
        .with_context(|| format!("reading {}", input.display()))?;
    ensure!(
        data.version == 1 && !data.arms.is_empty(),
        "invalid arm survey"
    );
    for digest in [
        &data.osm_sha256,
        &data.curb_sha256,
        &data.zones_sha256,
        &data.measurement_sha256,
    ] {
        ensure!(
            digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()),
            "missing survey provenance"
        );
    }
    let mut ids = BTreeSet::new();
    let mut nodes = BTreeMap::<u64, P2>::new();
    let mut changes = Vec::new();
    for arm in data.arms {
        ensure!(
            ids.insert(arm.id.clone()),
            "duplicate surveyed arm {}",
            arm.id
        );
        let idx = src
            .ways
            .iter()
            .position(|w| w.id == arm.id)
            .with_context(|| format!("missing surveyed arm {}", arm.id))?;
        let way = &src.ways[idx];
        ensure!(
            way.name == arm.name
                && way.points == arm.source_points
                && way.highway == "residential"
                && way.oneway == SourceOneway::Forward
                && way.layer == 0
                && !way.tunnel
                && !way.bridge
                && !way.bus_lane
                && !way.bike_left
                && !way.bike_right
                && !way.roundabout
                && way.turn_lanes_forward.is_empty()
                && way.turn_lanes_backward.is_empty(),
            "stale or ineligible arm {}",
            arm.id
        );
        ensure!(
            tags.get(&arm.id) == Some(&arm.observed_tags)
                && arm
                    .observed_tags
                    .get("oneway")
                    .is_some_and(|value| value == "yes")
                && !arm.observed_tags.keys().any(|k| k == "lanes"
                    || k.starts_with("lanes:")
                    || k.starts_with("turn:lanes")),
            "explicit lane assignment overrides inference {}",
            arm.id
        );
        let line = &arm.centerline_xz;
        ensure!(
            line.len() == arm.osm_nodes.len()
                && line.len() > way.points.len()
                && line.first() == way.points.first()
                && line.last() == way.points.last()
                && line.iter().flatten().all(|v| v.is_finite())
                && line.windows(2).all(|p| dist(p[0], p[1]) > 0.01),
            "detached or invalid arm alignment {}",
            arm.id
        );
        if !arm.raw_centerline_xz.is_empty() || !arm.centering_offsets_m.is_empty() {
            ensure!(
                arm.raw_centerline_xz.len() == line.len()
                    && arm.centering_offsets_m.len() == line.len()
                    && arm.raw_centerline_xz.first() == line.first()
                    && arm.raw_centerline_xz.last() == line.last()
                    && arm.raw_centerline_xz.iter().zip(line).zip(&arm.centering_offsets_m)
                        .all(|((&raw, &adjusted), &delta)| delta.abs() <= 1.5
                            && (dist(raw, adjusted) - delta.abs()).abs() < 0.001),
                "inconsistent observed curb centering {}",
                arm.id
            );
        }
        for (&node, &p) in arm.osm_nodes.iter().zip(line) {
            if let Some(old) = nodes.insert(node, p) {
                ensure!(dist(old, p) < 0.001, "inconsistent shared node {node}");
            }
        }
        let [lo, hi] = arm.width_range_m;
        ensure!(
            arm.inferred_lanes == 1
                && arm.sample_count >= 12
                && !arm.curb_ids.is_empty()
                && !arm.island_ids.is_empty()
                && !arm.curb_ids.iter().any(|i| arm.island_ids.contains(i))
                && lo >= 2.65
                && hi <= 6.0
                && (lo..=hi).contains(&arm.measured_span_m)
                && !arm.inference.trim().is_empty(),
            "invalid single-lane inference {}",
            arm.id
        );
        ensure!(
            arm.parking_zones.iter().all(|q| !q.id.is_empty()
                && !q.policy.is_empty()
                && !q.side.is_empty()
                && q.spaces.as_deref().is_none_or(|n| n.parse::<u32>().is_ok())),
            "invalid curb policy {}",
            arm.id
        );
        let mut corrected = way.clone();
        corrected.points = arm.centerline_xz;
        corrected.lanes = Some(1);
        corrected.lanes_forward = Some(1);
        corrected.lanes_backward = Some(0);
        // The surveyed cross-section is the entire span. Parking policy
        // remains in the source records, not two additive parking strips.
        corrected.parking_left = ParkingSideHint::None;
        corrected.parking_right = ParkingSideHint::None;
        corrected.width_m = Some(arm.measured_span_m);
        corrected.sidewalk_left_m = Some(0.);
        corrected.provenance = ProvenanceKind::Survey;
        corrected.measured_single_lane = Some(
            [corrected.points[0], *corrected.points.last().unwrap()]
                .map(|q| [q[0], q[1], arm.measured_span_m]),
        );
        changes.push((idx, corrected));
    }
    for (idx, w) in changes {
        src.ways[idx] = w;
    }
    Ok(())
}
