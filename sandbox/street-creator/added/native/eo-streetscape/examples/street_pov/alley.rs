//! Apply paired curb observations before the network splits junction arms.
use anyhow::{Context, Result, ensure};
use eo_streetscape::{
    geom2d::{
        P2, add, dist, dot, intersect_lines, left_normal, normalize, project_point_to_polyline,
        project_point_to_segment, scale, sub,
    },
    ingest::{ParkingSideHint, SourceNetwork, SourceOneway, SourceWay},
    validate::SEDAN_MIN_LANE_M,
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

const TOLERANCE: f64 = 0.001;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Alley {
    centerline_xz: [P2; 2],
    width_m: f64,
    width_start_m: f64,
    width_end_m: f64,
    minimum_width_m: f64,
    lanes: u32,
    parking_left: ParkingSideHint,
    parking_right: ParkingSideHint,
    sidewalk_left_m: f64,
    sidewalk_right_m: f64,
    evidence: Evidence,
}

#[derive(Deserialize)]
struct Evidence {
    osm_sha256: String,
    source_sha256: String,
    street_cnn: u64,
    direction: SourceOneway,
    endpoints: [Endpoint; 2],
    surveyed_axis_xz: [P2; 2],
    left_curb_id: u64,
    right_curb_id: u64,
    left_curb_xz: [P2; 2],
    right_curb_xz: [P2; 2],
    surveyed_length_m: f64,
    right_of_way_width_m: f64,
    sidewalk_bands_m: Bands,
    parking_census: Parking,
}

#[derive(Deserialize)]
struct Endpoint {
    node: String,
    way_id: String,
    source_xz: P2,
    center_xz: P2,
}

#[derive(Deserialize)]
struct Bands {
    left: [f64; 2],
    right: [f64; 2],
}

#[derive(Deserialize)]
struct Parking {
    spaces: u32,
    centerline_xz: [P2; 2],
}

fn source_index(src: &SourceNetwork, id: &str) -> Result<usize> {
    let mut hits = src.ways.iter().enumerate().filter(|(_, way)| way.id == id);
    let index = hits
        .next()
        .with_context(|| format!("missing surveyed way {id}"))?
        .0;
    ensure!(hits.next().is_none(), "duplicate source way {id}");
    Ok(index)
}

fn check_way(way: &SourceWay, tags: &HashMap<String, String>) -> Result<()> {
    ensure!(
        matches!(
            way.highway.as_str(),
            "residential" | "service" | "unclassified"
        ) && tags.get("highway") == Some(&way.highway)
            && tags.get("name") == Some(&way.name)
            && tags.get("oneway").is_some_and(|v| v == "yes")
            && way.oneway == SourceOneway::Forward
            && !way.bridge
            && !way.tunnel
            && way.layer == 0
            && !way.kerb_free
            && !way.bus_lane
            && !way.bike_left
            && !way.bike_right
            && way.railway.is_none()
            && way.turn_lanes_forward.is_empty()
            && way.turn_lanes_backward.is_empty()
            && way.measured_single_lane.is_none()
            && way.points.len() == 2,
        "incompatible single-lane survey for {}",
        way.id
    );
    ensure!(
        !tags.keys().any(|key| key == "lanes"
            || key.starts_with("lanes:")
            || key == "width"
            || key.starts_with("parking:")),
        "would replace explicit lane or parking evidence on {}",
        way.id
    );
    Ok(())
}

impl Alley {
    fn measured_stations(&self) -> Result<[[f64; 3]; 2]> {
        let survey = &self.evidence;
        let axis = survey.surveyed_axis_xz;
        let length = dist(axis[0], axis[1]);
        let tangent = normalize(sub(axis[1], axis[0]));
        let left = left_normal(tangent);
        let widths = [self.width_start_m, self.width_end_m];
        ensure!(
            survey.direction == SourceOneway::Forward
                && survey.street_cnn > 0
                && survey.left_curb_id > 0
                && survey.right_curb_id > 0
                && survey.left_curb_id != survey.right_curb_id
                && survey.endpoints[0].node != survey.endpoints[1].node
                && survey.endpoints[0].way_id != survey.endpoints[1].way_id
                && survey.parking_census.spaces == 0
                && self.lanes == 1
                && self.parking_left == ParkingSideHint::None
                && self.parking_right == ParkingSideHint::None,
            "incompatible surveyed lane or parking evidence"
        );
        for hash in [&survey.osm_sha256, &survey.source_sha256] {
            ensure!(
                hash.len() == 64 && hash.bytes().all(|v| v.is_ascii_hexdigit()),
                "invalid survey source digest"
            );
        }
        ensure!(
            length > 1.
                && (length - survey.surveyed_length_m).abs() < TOLERANCE
                && (self.width_m - (widths[0] + widths[1]) * 0.5).abs() < TOLERANCE
                && (self.minimum_width_m - widths[0].min(widths[1])).abs() < TOLERANCE
                && widths.iter().all(|w| (SEDAN_MIN_LANE_M..=6.).contains(w)),
            "invalid measured station length or lane span"
        );
        for (band, walk) in [
            (survey.sidewalk_bands_m.left, self.sidewalk_left_m),
            (survey.sidewalk_bands_m.right, self.sidewalk_right_m),
        ] {
            ensure!(
                walk > 0.
                    && (walk - band[0]).abs() < TOLERANCE
                    && band[1] >= band[0]
                    && band[1] < survey.right_of_way_width_m,
                "invalid surveyed curb-to-boundary width"
            );
        }
        ensure!(
            survey.right_of_way_width_m
                >= self.minimum_width_m + self.sidewalk_left_m + self.sidewalk_right_m
                && survey.right_of_way_width_m
                    <= widths[0].max(widths[1])
                        + survey.sidewalk_bands_m.left[1]
                        + survey.sidewalk_bands_m.right[1]
                        + TOLERANCE,
            "inconsistent right-of-way envelope"
        );
        for i in 0..2 {
            let a = survey.left_curb_xz[i];
            let b = survey.right_curb_xz[i];
            let midpoint = scale(add(a, b), 0.5);
            let span = sub(a, b);
            ensure!(
                dist(midpoint, axis[i]) < TOLERANCE
                    && (dot(span, left) - widths[i]).abs() < TOLERANCE
                    && dot(span, tangent).abs() < 0.05,
                "station {i} disagrees with opposing curb faces"
            );
            let endpoint = &survey.endpoints[i];
            ensure!(
                !endpoint.node.is_empty()
                    && !endpoint.way_id.is_empty()
                    && dist(endpoint.center_xz, self.centerline_xz[i]) < TOLERANCE
                    && dist(endpoint.source_xz, endpoint.center_xz) <= 5.
                    && dot(sub(endpoint.center_xz, axis[i]), tangent)
                        * if i == 0 { -1. } else { 1. }
                        >= -TOLERANCE
                    && dot(sub(endpoint.center_xz, axis[i]), left).abs() < TOLERANCE,
                "detached or reversed survey endpoint {i}"
            );
            let (_, _, gap) = project_point_to_segment(
                endpoint.center_xz,
                survey.parking_census.centerline_xz[0],
                survey.parking_census.centerline_xz[1],
            );
            ensure!(gap < 2., "survey does not match parking census alignment");
        }
        Ok([0, 1].map(|i| [axis[i][0], axis[i][1], widths[i]]))
    }
}

// An old endpoint can be close to an adjoining segment without being one
// of its vertices. Split that segment exactly at the new axis intersection.
fn connect(road: &mut SourceWay, end: &Endpoint, axis: [P2; 2]) -> Result<P2> {
    ensure!(
        !road.bridge && !road.tunnel && road.layer == 0,
        "wrong level on {}",
        road.id
    );
    let (_, _, gap, _) = project_point_to_polyline(end.source_xz, &road.points)
        .context("missing adjoining road geometry")?;
    ensure!(
        gap < 0.1,
        "original node {} is detached from {}",
        end.node,
        road.id
    );
    let tangent = normalize(sub(axis[1], axis[0]));
    let mut intersection = None;
    for (i, segment) in road.points.windows(2).enumerate() {
        let Some((point, _, t)) =
            intersect_lines(axis[0], tangent, segment[0], sub(segment[1], segment[0]))
        else {
            continue;
        };
        if !(-1e-8..=1. + 1e-8).contains(&t) || dist(point, end.center_xz) > TOLERANCE {
            continue;
        }
        if let Some((_, prior)) = intersection {
            ensure!(
                dist(point, prior) < TOLERANCE,
                "ambiguous adjoining street {}",
                road.id
            );
        }
        intersection = Some((i, point));
    }
    let (index, point) =
        intersection.with_context(|| format!("no exact intersection at node {}", end.node))?;
    for i in [index, index + 1] {
        if dist(road.points[i], point) < TOLERANCE {
            return Ok(road.points[i]);
        }
    }
    road.points.insert(index + 1, point);
    Ok(point)
}

fn apply_one(
    src: &mut SourceNetwork,
    id: &str,
    row: &Alley,
    ways: &HashMap<String, HashMap<String, String>>,
) -> Result<()> {
    let index = source_index(src, id)?;
    let old = &src.ways[index];
    check_way(old, ways.get(id).context("missing original OSM tags")?)?;
    let stations = row.measured_stations()?;
    let original = [old.points[0], old.points[1]];
    let mut points = row.centerline_xz;
    for (i, end) in row.evidence.endpoints.iter().enumerate() {
        ensure!(
            dist(end.source_xz, original[i]) < TOLERANCE && end.way_id != id,
            "stale source anchor {} for {id}",
            end.node
        );
        let adjacent = source_index(src, &end.way_id)?;
        let tags = ways
            .get(&end.way_id)
            .context("missing adjoining OSM tags")?;
        ensure!(
            tags.get("highway") == Some(&src.ways[adjacent].highway),
            "adjoining road tag mismatch"
        );
        points[i] = connect(&mut src.ways[adjacent], end, row.evidence.surveyed_axis_xz)?;
    }
    ensure!(
        dot(
            normalize(sub(original[1], original[0])),
            normalize(sub(points[1], points[0]))
        ) > 0.99,
        "measured alignment reverses the source way"
    );
    // Only re-anchor a stop recorded exclusively on this lane. Surveyed
    // signal hardware, crossing lines and neighbouring approaches retain their positions.
    for stop in &mut src.stops {
        if stop.way_ids.len() == 1 && stop.way_ids[0] == id {
            let (_, _, gap) = project_point_to_segment(stop.pos, original[0], original[1]);
            if gap < 0.1 {
                stop.pos = project_point_to_segment(stop.pos, points[0], points[1]).0;
            }
        }
    }
    let way = &mut src.ways[index];
    way.points = points.to_vec();
    way.measured_single_lane = Some(stations);
    way.width_m = Some(row.minimum_width_m);
    way.lanes = Some(1);
    way.lanes_forward = Some(1);
    way.lanes_backward = Some(0);
    way.sidewalk_left_m = Some(row.sidewalk_left_m);
    way.sidewalk_right_m = Some(row.sidewalk_right_m);
    way.parking_left = ParkingSideHint::None;
    way.parking_right = ParkingSideHint::None;
    Ok(())
}

pub(crate) fn apply(
    file: &Path,
    src: &mut SourceNetwork,
    ways: &HashMap<String, HashMap<String, String>>,
) -> Result<()> {
    let rows: BTreeMap<String, Alley> = serde_json::from_slice(&std::fs::read(file)?)
        .with_context(|| format!("reading {}", file.display()))?;
    ensure!(!rows.is_empty(), "empty alley survey");
    let mut updated = src.clone();
    for (id, row) in rows {
        apply_one(&mut updated, &id, &row, ways).with_context(|| format!("alley {id}"))?;
    }
    *src = updated;
    Ok(())
}
