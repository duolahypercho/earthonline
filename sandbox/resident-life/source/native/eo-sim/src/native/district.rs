//! Isolated at-grade district source. Both files are required, in the same
//! unscaled map frame. The compact street file corroborates the packed roads.
//! Class widths are planning inputs, not evidence of a physically drawn walk.
use super::{NativeSource, Oneway, SignalTiming, SimRoad, SimSource, StreetDims};
use crate::standards::Standards;
use anyhow::{Context, Result, bail, ensure};
use eo_data::{DataPaths, RawRoad};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Deserialize)]
struct Meta {
    #[serde(rename = "residentMapId")]
    id: String,
    center: eo_data::LatLon,
    projection: eo_data::Projection,
    counts: Option<Counts>,
}

#[derive(Deserialize)]
struct Counts {
    roads: usize,
    signals: usize,
}

#[derive(Deserialize)]
struct City {
    meta: Meta,
    roads: Vec<RawRoad>,
    #[serde(default)]
    signals: Vec<[f64; 2]>,
}

/// Supported subset of eo-street's compact format. Reject extra geometry
/// and lane layouts rather than silently replacing them with class widths.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Street {
    meta: Meta,
    segments: Vec<Segment>,
    intersections: Vec<Intersection>,
    #[serde(default)]
    crossings: Vec<Value>,
    #[serde(default, rename = "crossingNodes")]
    crossing_nodes: Vec<Value>,
    #[serde(default)]
    continental: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Segment {
    id: String,
    hw: String,
    n: Option<String>,
    ow: Value,
    ln: f64,
    ped: u8,
    p: Vec<f64>,
    #[serde(default)]
    sep: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Intersection {
    id: String,
    x: f64,
    z: f64,
    sig: Option<String>,
    k: Option<String>,
}

impl Meta {
    fn validate(&self, expected: &str, roads: usize, signals: usize) -> Result<()> {
        ensure!(
            self.id == expected
                && (1..=64).contains(&expected.len())
                && expected.split('-').all(|part| !part.is_empty()
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())),
            "invalid or mismatched district residentMapId"
        );
        let p = &self.projection;
        ensure!(
            p.axes == "x east, z south, metres"
                && (-90. ..=90.).contains(&self.center.lat)
                && (-180. ..=180.).contains(&self.center.lon)
                && [p.meters_per_degree_lat, p.meters_per_degree_lon]
                    .into_iter()
                    .all(|m| m > 0. && m <= 200_000.),
            "invalid district projection"
        );
        ensure!(
            self.counts
                .as_ref()
                .is_none_or(|c| c.roads == roads && c.signals == signals),
            "district counts disagree with roads or signals"
        );
        Ok(())
    }

    fn same_frame(&self, other: &Self) -> bool {
        self.center.lat == other.center.lat
            && self.center.lon == other.center.lon
            && self.projection.meters_per_degree_lat == other.projection.meters_per_degree_lat
            && self.projection.meters_per_degree_lon == other.projection.meters_per_degree_lon
    }
}

fn direction(value: &Value) -> Result<Oneway> {
    match value {
        Value::Bool(true) => Ok(Oneway::Forward),
        Value::Bool(false) => Ok(Oneway::Both),
        Value::Number(n) if n.as_f64() == Some(1.) => Ok(Oneway::Forward),
        Value::Number(n) if n.as_f64() == Some(-1.) => Ok(Oneway::Reverse),
        Value::Number(n) if n.as_f64() == Some(0.) => Ok(Oneway::Both),
        Value::String(s) => match s.as_str() {
            "yes" | "true" | "1" | "increasing" => Ok(Oneway::Forward),
            "-1" | "decreasing" => Ok(Oneway::Reverse),
            "both" | "no" | "false" | "0" => Ok(Oneway::Both),
            _ => bail!("unsupported district one-way value {s:?}"),
        },
        _ => bail!("missing or invalid district one-way value"),
    }
}

fn road(raw: RawRoad, segment: Segment, scale: f64) -> Result<SimRoad> {
    let id = raw.id.key();
    let at_grade =
        raw.layer.is_null() || raw.layer.as_f64() == Some(0.) || raw.layer.as_str() == Some("0");
    ensure!(
        super::vehicle_way(&raw.highway) && !raw.bridge && !raw.tunnel && at_grade,
        "unsupported district road class or grade for {id}"
    );
    let oneway = direction(&raw.oneway)?;
    let lanes = raw.lanes.context("district road missing lane count")?;
    let minimum = if oneway == Oneway::Both { 2. } else { 1. };
    ensure!(
        (minimum..=32.).contains(&lanes) && lanes.fract() == 0.,
        "invalid district lane count for {id}"
    );
    ensure!(
        matches!(raw.sidewalk.as_str(), "both" | "no")
            && !(raw.sidewalk == "both"
                && matches!(
                    raw.highway.as_str(),
                    "motorway" | "motorway_link" | "trunk" | "trunk_link"
                )),
        "unsupported district sidewalk for {id}"
    );
    ensure!(
        segment.hw == raw.highway
            && segment.n.as_ref().is_none_or(|n| n == &raw.name)
            && direction(&segment.ow)? == oneway
            && segment.ln == lanes
            && segment.ped == u8::from(raw.sidewalk == "both")
            && segment.sep == 0
            && segment.p == raw.points,
        "incompatible street segment {id}"
    );
    ensure!(
        raw.points.len() >= 4
            && raw.points.len() % 2 == 0
            && raw
                .points
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 1_000_000.),
        "invalid district coordinates for {id}"
    );
    let points: Vec<_> = raw
        .points
        .chunks_exact(2)
        .map(|p| [p[0] * scale, p[1] * scale])
        .collect();
    // Native node identity is rounded to a decimetre. Reject collapsed
    // edges and loops rather than publishing a different topology.
    let mut nodes = HashSet::new();
    ensure!(
        points.iter().all(|&p| nodes.insert(super::qkey(p)))
            && points.windows(2).all(|pair| (pair[0][0] - pair[1][0])
                .hypot(pair[0][1] - pair[1][1])
                > super::junctions::MIN_SEGMENT_M),
        "collapsed or repeated district vertex for {id}"
    );
    Ok(SimRoad {
        id,
        name: raw.name,
        highway: raw.highway,
        oneway,
        lanes: Some(lanes as u32),
        maxspeed: raw.maxspeed,
        sidewalk: raw.sidewalk,
        bridge: false,
        tunnel: false,
        layer: 0,
        points,
    })
}

fn decode(city: &[u8], street: &[u8], expected: &str, scale: f64) -> Result<SimSource> {
    let city: City = serde_json::from_slice(city).context("decoding district city")?;
    let street: Street = serde_json::from_slice(street).context("decoding district streets")?;
    let count = city.roads.len();
    city.meta.validate(expected, count, city.signals.len())?;
    street.meta.validate(expected, count, city.signals.len())?;
    ensure!(
        city.meta.same_frame(&street.meta),
        "district projection mismatch"
    );
    ensure!(
        count > 0 && count == street.segments.len(),
        "missing or extra district streets"
    );
    ensure!(
        street.crossings.is_empty()
            && street.crossing_nodes.is_empty()
            && street.continental.is_empty(),
        "unsupported district crossing geometry"
    );
    let mut segments = HashMap::with_capacity(count);
    for segment in street.segments {
        ensure!(
            !segment.id.is_empty() && segment.id.trim() == segment.id,
            "invalid district street ID"
        );
        ensure!(
            segments.insert(segment.id.clone(), segment).is_none(),
            "duplicate district street ID"
        );
    }
    let mut roads = Vec::with_capacity(count);
    let mut vertices = HashMap::new();
    let mut edges = HashSet::new();
    for raw in city.roads {
        let id = raw.id.key();
        let segment = segments
            .remove(&id)
            .with_context(|| format!("missing district street {id}"))?;
        let road = road(raw, segment, scale)?;
        for &point in &road.points {
            let node = vertices
                .entry(super::qkey(point))
                .or_insert((point, 0usize));
            ensure!(
                node.0 == point,
                "district vertices collapse to one native node"
            );
            node.1 += 1;
        }
        for pair in road.points.windows(2) {
            let [mut a, mut b] = [super::qkey(pair[0]), super::qkey(pair[1])];
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            ensure!(edges.insert((a, b)), "duplicate district street edge");
        }
        roads.push(road);
    }
    let mut signals = HashSet::new();
    let mut junctions = HashSet::new();
    let mut ids = HashSet::new();
    for cross in street.intersections {
        let point = [cross.x * scale, cross.z * scale];
        let key = super::qkey(point);
        ensure!(
            !cross.id.is_empty()
                && ids.insert(cross.id)
                && junctions.insert(key)
                && cross.k.is_none_or(|k| !k.is_empty())
                && vertices
                    .get(&key)
                    .is_some_and(|&(node, degree)| node == point && degree >= 2),
            "invalid district intersection"
        );
        if let Some(tag) = cross.sig {
            ensure!(!tag.is_empty(), "empty district signal tag");
            signals.insert(key);
        }
    }
    let signals_world: Vec<_> = city
        .signals
        .into_iter()
        .map(|[x, z]| [x * scale, z * scale])
        .collect();
    ensure!(
        signals_world.iter().all(|&p| {
            let key = super::qkey(p);
            vertices.get(&key).is_some_and(|&(point, _)| point == p) && signals.remove(&key)
        }) && signals.is_empty(),
        "district signal positions disagree"
    );
    Ok(SimSource {
        roads,
        signals: signals_world,
    })
}

/// Load only the explicitly selected files. The legacy city and street
/// loaders inject SF spans even when their OSM override tables are disabled.
/// Keep those loaders and all of their defaults out of this path.
pub fn load(
    paths: &DataPaths,
    city: &Path,
    street: &Path,
    expected_map_id: &str,
) -> Result<NativeSource> {
    ensure!(
        city != street && city.parent() == street.parent(),
        "expected a single district package"
    );
    let city = eo_data::read_maybe_gzip(city)?;
    let street = eo_data::read_maybe_gzip(street)?;
    let scale = eo_data::groundscale::resolve()?;
    make_source(
        paths,
        decode(&city, &street, expected_map_id, scale)?,
        scale,
    )
}

fn make_source(paths: &DataPaths, source: SimSource, scale: f64) -> Result<NativeSource> {
    let standards = Standards::load(paths)?;
    let mut dims = StreetDims::from_standards(&standards)?;
    for width in [
        &mut dims.city_lane_m,
        &mut dims.state_lane_m,
        &mut dims.state_urban_lane_m,
        &mut dims.sidewalk_commercial_m,
        &mut dims.sidewalk_residential_m,
        &mut dims.sidewalk_alley_m,
        &mut dims.sidewalk_industrial_m,
        &mut dims.frontage_zone_m,
        &mut dims.throughway_m,
    ] {
        *width *= scale;
    }
    let mut native = NativeSource::new(source, dims, SignalTiming::from_standards(&standards)?);
    native.district = true;
    Ok(native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MAP: &str = "harbor-east";

    fn fixture() -> (Value, Value) {
        let meta = json!({
            "residentMapId": MAP,
            "center": {"lat": 37.78, "lon": -122.42},
            "projection": {
                "axes": "x east, z south, metres",
                "metersPerDegreeLat": 111000, "metersPerDegreeLon": 88000
            },
            "counts": {"roads": 1, "signals": 0, "detailBuildings": 0, "coarseBuildings": 0}
        });
        let city = json!({
            "meta": meta,
            "roads": [{
                "id": "26770063", "highway": "residential", "name": "Example",
                "oneway": false, "lanes": 2, "sidewalk": "both", "points": [8, 30, 120, 30]
            }],
            "signals": []
        });
        let street = json!({
            "meta": meta,
            "segments": [{
                "id": "26770063", "hw": "residential", "n": "Example",
                "ow": "both", "ln": 2, "ped": 1, "p": [8, 30, 120, 30]
            }],
            "intersections": []
        });
        (city, street)
    }

    fn pair(city: &Value, street: &Value) -> Result<SimSource> {
        decode(
            &serde_json::to_vec(city)?,
            &serde_json::to_vec(street)?,
            MAP,
            1.,
        )
    }

    fn standards_root() -> DataPaths {
        DataPaths {
            repo_root: Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        }
    }

    #[test]
    fn district_uses_local_roads_even_when_sf_ids_and_names_overlap() {
        let (mut city, mut street) = fixture();
        // This way's SF override is forward. Its local survey is reverse.
        city["roads"][0]["oneway"] = json!(-1);
        street["segments"][0]["ow"] = json!("decreasing");
        let reversed = make_source(&standards_root(), pair(&city, &street).unwrap(), 1.).unwrap();
        assert_eq!(reversed.roads[0].oneway, Oneway::Reverse);
        assert_eq!(reversed.roads[0].id, "26770063");
        // The same approach ID would insert an extra movable leaf in SF.
        city["roads"][0]["id"] = json!(28846364);
        street["segments"][0]["id"] = json!("28846364");
        city["roads"][0]["highway"] = json!("primary");
        street["segments"][0]["hw"] = json!("primary");
        city["roads"][0]["name"] = json!("Sloat Boulevard");
        street["segments"][0]["n"] = json!("Sloat Boulevard");
        let source = make_source(&standards_root(), pair(&city, &street).unwrap(), 1.).unwrap();
        assert!(source.district);
        assert_eq!(source.road_count(), 1);
        assert_eq!(source.roads[0].oneway, Oneway::Reverse);
        assert_eq!(source.roads[0].points, [[8., 30.], [120., 30.]]);
        assert!(source.turn_restrictions.is_empty() && source.lane_splits.is_empty());
        assert!(source.signals.is_empty());
        let build = source.build(&source.vehicle_road_tiles());
        assert_eq!(build.footways.len(), 2);
        assert_eq!(build.lanes.len(), 2);
        assert!(build.lanes.iter().all(|l| l.start_node[0] > l.end_node[0]
            && l.width == StreetDims::ceil_to_cm(source.dims.city_lane_m)
            && !matches!(l.control, crate::network::ControlKind::MappedStop { .. })));
    }

    #[test]
    fn district_scales_geometry_once_and_uses_only_its_own_signals() {
        let (mut city, mut street) = fixture();
        city["roads"][0]["points"] = json!([8, 30, 60, 30, 120, 30]);
        street["segments"][0]["p"] = city["roads"][0]["points"].clone();
        city["roads"].as_array_mut().unwrap().push(json!({
            "id": "cross", "highway": "residential", "oneway": false, "lanes": 2,
            "sidewalk": "no", "points": [60, 5, 60, 30, 60, 90]
        }));
        street["segments"].as_array_mut().unwrap().push(json!({
            "id": "cross", "hw": "residential", "ow": "both", "ln": 2,
            "ped": 0, "p": [60, 5, 60, 30, 60, 90]
        }));
        city["signals"] = json!([[60, 30]]);
        city["meta"]["counts"] = json!({"roads": 2, "signals": 1});
        street["meta"] = city["meta"].clone();
        street["intersections"] =
            json!([{"id": "join", "x": 60, "z": 30, "sig": "traffic_signals"}]);
        let decoded = decode(
            &serde_json::to_vec(&city).unwrap(),
            &serde_json::to_vec(&street).unwrap(),
            MAP,
            1.25,
        )
        .unwrap();
        assert_eq!(decoded.signals, [[75., 37.5]]);
        assert_eq!(decoded.roads[0].points[0], [10., 37.5]);
        let source = make_source(&standards_root(), decoded, 1.25).unwrap();
        let build = source.build(&source.vehicle_road_tiles());
        assert!(
            build
                .footways
                .iter()
                .all(|f| f.segment.starts_with("n26770063:"))
        );
        assert!(!build.footways.is_empty());
        city["signals"] = json!([[61, 30]]);
        assert!(pair(&city, &street).is_err());
    }

    #[test]
    fn district_rejects_missing_or_incompatible_street_files() {
        let (city, street) = fixture();
        let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/native");
        let error = load(
            &standards_root(),
            &missing.join("district.rs"),
            &missing.join("missing-district-streets.json.gz"),
            MAP,
        )
        .err()
        .unwrap();
        assert!(format!("{error:#}").contains("missing-district-streets.json.gz"));
        assert!(decode(&serde_json::to_vec(&city).unwrap(), b"{}", MAP, 1.).is_err());
        for (field, invalid) in [
            ("id", json!("different")),
            ("p", json!([8, 31, 120, 30])),
            ("hw", json!("primary")),
            ("ln", json!(4)),
            ("ow", json!("increasing")),
            ("ped", json!(0)),
            ("sep", json!(1)),
            ("w", json!(7.5)),
        ] {
            let mut other = street.clone();
            other["segments"][0][field] = invalid;
            assert!(pair(&city, &other).is_err(), "{field}");
        }
        let mut other = street.clone();
        other["segments"] = json!([]);
        assert!(pair(&city, &other).is_err());
        other = street.clone();
        other["intersections"] = json!([{"id": "floating", "x": 90, "z": 140}]);
        assert!(pair(&city, &other).is_err());
    }

    #[test]
    fn district_rejects_aliases_frame_drift_and_collapsed_streets() {
        let (mut city, mut street) = fixture();
        for bad in ["", "sf ", "../sf", "SF", "a--b", "-east", "east-"] {
            city["meta"]["residentMapId"] = json!(bad);
            street["meta"]["residentMapId"] = json!(bad);
            assert!(
                decode(
                    &serde_json::to_vec(&city).unwrap(),
                    &serde_json::to_vec(&street).unwrap(),
                    bad,
                    1.
                )
                .is_err(),
                "{bad}"
            );
        }
        let (mut city, mut street) = fixture();
        street["meta"]["residentMapId"] = json!("harbor-west");
        assert!(pair(&city, &street).is_err());
        street["meta"] = city["meta"].clone();
        street["meta"]["center"]["lat"] = json!(37.781);
        assert!(pair(&city, &street).is_err());
        street["meta"] = city["meta"].clone();
        street["meta"]["projection"]["metersPerDegreeLon"] = json!(88001);
        assert!(pair(&city, &street).is_err());
        street["meta"] = city["meta"].clone();
        for p in [
            json!([8, 30, 8, 30]),
            json!([8, 30, 120]),
            json!([8, 30, 120, 30, 8, 30]),
        ] {
            city["roads"][0]["points"] = p.clone();
            street["segments"][0]["p"] = p;
            assert!(pair(&city, &street).is_err());
        }
    }
}
