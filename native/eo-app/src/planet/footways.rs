//! Linear footway records from the same pinned OSM input as the local kit.
use super::{Footway, FootwayKind};
use anyhow::{Context, Result, ensure};
use eo_data::{
    osm_buildings::Tags,
    planet::{GeoPos, LocalFrame},
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const MAX_WAYS: usize = 1024;
const MAX_WAY_POINTS: usize = 4096;
const MAX_POINTS: usize = 16384;

#[derive(Deserialize)]
struct Extract {
    elements: Vec<Element>,
}

#[derive(Clone, Copy, Deserialize)]
struct Point {
    lat: f64,
    lon: f64,
}

#[derive(Deserialize)]
struct Element {
    #[serde(rename = "type")]
    kind: String,
    id: u64,
    #[serde(default)]
    tags: Tags,
    lat: Option<f64>,
    lon: Option<f64>,
    #[serde(default)]
    nodes: Vec<u64>,
    geometry: Option<Vec<Point>>,
}

fn tag<'a>(tags: &'a Tags, name: &str) -> Option<&'a str> {
    tags.get(name).map(String::as_str)
}

fn active(tags: &Tags, name: &str) -> bool {
    tag(tags, name).is_some_and(|value| value != "no")
}

// A ground ribbon cannot represent these qualifiers. Keep their records
// and tags available while leaving them out of draped geometry.
fn on_grade(tags: &Tags) -> bool {
    let special_form = [
        "area",
        "bridge",
        "tunnel",
        "covered",
        "indoor",
        "building",
        "building:part",
        "construction",
        "proposed",
        "disused",
        "abandoned",
        "demolished",
        "razed",
        "removed",
        "ford",
        "floating",
        "ramp",
        "steps",
        "conveying",
        "embankment",
        "cutting",
    ];
    !special_form.iter().any(|key| active(tags, key))
        && ["layer", "level"]
            .iter()
            .all(|key| tag(tags, key).is_none_or(|value| value.parse::<f64>().ok() == Some(0.)))
        && tag(tags, "location").is_none_or(|value| matches!(value, "surface" | "outdoor"))
        && tag(tags, "footway").is_none_or(|value| value != "steps")
}

// Accept an explicit width in metres (OSM's default unit), feet, or feet
// and inches. Approximate, conditional, ranged or lane widths stay unknown.
fn width(tags: &Tags) -> Option<f64> {
    let estimated = ["source:width", "width:source"].into_iter().any(|key| {
        let source = tag(tags, key).unwrap_or("").to_ascii_lowercase();
        ["estim", "guess", "assum", "approx"].iter().any(|word| source.contains(word))
    });
    if estimated
        || tag(tags, "width:estimated").is_some_and(|value| value != "no")
        || tag(tags, "width:conditional").is_some()
    {
        return None;
    }
    let raw = tag(tags, "width")?.trim();
    let metres = if let Some((feet, inches)) = raw.split_once('\'') {
        let feet: f64 = feet.trim().parse().ok()?;
        let inches = inches.trim();
        let inches: f64 = if inches.is_empty() {
            0.
        } else {
            inches.strip_suffix('"')?.trim().parse().ok()?
        };
        if feet < 0. || !(0.0..12.0).contains(&inches) {
            return None;
        }
        feet * 0.3048 + inches * 0.0254
    } else if let Some(feet) = raw.strip_suffix("ft") {
        feet.trim().parse::<f64>().ok()? * 0.3048
    } else {
        raw.strip_suffix('m').unwrap_or(raw).trim().parse().ok()?
    };
    // Bound even an explicitly tagged width before it reaches mesh sizing.
    (metres.is_finite() && metres > 0. && metres <= 100.).then_some(metres)
}

fn project(frame: LocalFrame, point: Point) -> Result<[f64; 2]> {
    ensure!(
        (-90.0..=90.).contains(&point.lat) && (-180.0..=180.).contains(&point.lon),
        "invalid footway WGS84 vertex"
    );
    let world = GeoPos::new(point.lat, point.lon, 0.)
        .context("invalid footway coordinate")?
        .ecef();
    // Check the full chord before dropping up; an antipodal vertex can
    // share a small projected x/z with the survey.
    ensure!(
        frame.world([0.; 3]).distance(world) <= 2000.001,
        "footway outside the 2 km package frame"
    );
    let [x, _, z] = frame.local(world);
    ensure!(x.is_finite() && z.is_finite(), "invalid footway projection");
    Ok([x, z])
}

/// The caller already verifies the sibling extract's size and digest.
/// Support both OSM API node references and Overpass inline geometry.
#[cfg(test)]
fn read(bytes: &[u8], frame: LocalFrame) -> Result<Vec<Footway>> {
    Ok(survey(bytes, frame, true, false)?.0)
}

pub(super) fn survey(
    bytes: &[u8], frame: LocalFrame, ways: bool, furniture: bool,
) -> Result<(Vec<Footway>, Vec<super::bench::Bench>)> {
    let mut benches = Vec::new();
    let extract: Extract = serde_json::from_slice(bytes)?;
    let mut nodes = BTreeMap::new();
    for node in extract.elements.iter().filter(|e| e.kind == "node") {
        let point = Point {
            lat: node.lat.context("footway source node latitude")?,
            lon: node.lon.context("footway source node longitude")?,
        };
        ensure!(
            nodes.insert(node.id, point).is_none(),
            "duplicate OSM node {}",
            node.id
        );
        if furniture && tag(&node.tags, "amenity") == Some("bench") && on_grade(&node.tags)
            && let Some(bench) = super::bench::Bench::surveyed(
                node.id, point.lat, point.lon, &node.tags, frame,
            )
        {
            ensure!(benches.len() < super::bench::MAX_SURVEY, "regional bench survey budget exceeded");
            benches.push(bench);
        }
    }
    benches.sort_unstable_by_key(|b| b.key);
    if !ways {
        return Ok((Vec::new(), benches));
    }
    let mut seen = BTreeSet::new();
    let mut paths = Vec::new();
    let mut points_used = 0usize;
    for way in extract.elements.into_iter().filter(|e| e.kind == "way") {
        let kind = match tag(&way.tags, "highway") {
            Some("footway") => FootwayKind::Footway,
            Some("path") => FootwayKind::Path,
            Some("cycleway") => FootwayKind::Cycleway,
            _ => continue,
        };
        ensure!(
            way.id != 0 && seen.insert(way.id),
            "duplicate or invalid footway identity {}",
            way.id
        );
        ensure!(paths.len() < MAX_WAYS, "footway way budget exceeded");
        ensure!(
            way.tags.len() <= 128
                && way
                    .tags
                    .iter()
                    .all(|(k, v)| k.len() <= 1024 && v.len() <= 1024),
            "footway tag budget exceeded"
        );
        let count = way.geometry.as_ref().map_or(way.nodes.len(), Vec::len);
        ensure!(
            (2..=MAX_WAY_POINTS).contains(&count),
            "footway {} has invalid point count",
            way.id
        );
        points_used += count;
        ensure!(points_used <= MAX_POINTS, "footway point budget exceeded");
        let points = if let Some(inline) = way.geometry {
            ensure!(
                way.nodes.is_empty() || way.nodes.len() == inline.len(),
                "footway {} inline geometry and node count differ",
                way.id
            );
            inline
                .into_iter()
                .map(|point| project(frame, point))
                .collect::<Result<Vec<_>>>()?
        } else {
            way.nodes
                .iter()
                .map(|id| {
                    let node = nodes
                        .get(id)
                        .with_context(|| format!("missing footway node {id}"))?;
                    project(frame, *node)
                })
                .collect::<Result<Vec<_>>>()?
        };
        ensure!(
            points
                .windows(2)
                .all(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) > 1e-6),
            "footway {} has a degenerate segment",
            way.id
        );
        paths.push(Footway {
            key: way.id,
            kind,
            points,
            width_m: width(&way.tags),
            surface: tag(&way.tags, "surface")
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            ground: on_grade(&way.tags),
            tags: way.tags,
        });
    }
    paths.sort_unstable_by_key(|path| path.key);
    Ok((paths, benches))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn frame() -> LocalFrame {
        LocalFrame::at(GeoPos::new(-35.278, 149.1186, 0.).unwrap())
    }

    fn parse(elements: &[Value]) -> Result<Vec<Footway>> {
        read(
            &serde_json::to_vec(&json!({"elements": elements}))?,
            frame(),
        )
    }

    fn way(id: u64, tags: Value) -> Value {
        json!({"type":"way", "id":id, "tags":tags,
            "geometry":[{"lat":-35.278,"lon":149.1186},{"lat":-35.2781,"lon":149.1187}]})
    }

    #[test]
    fn planet_footways_preserve_source_order_widths_and_qualifiers() -> Result<()> {
        let nodes = [
            json!({"type":"node","id":2,"lat":-35.2781,"lon":149.1187}),
            json!({"type":"node","id":1,"lat":-35.278,"lon":149.1186}),
        ];
        let ref_way = json!({"type":"way","id":11,"nodes":[1,2],
            "tags":{"highway":"footway","width":"1.2 m","surface":"concrete"}});
        let mut elements = vec![
            way(
                22,
                json!({"highway":"path","surface":"gravel","bridge":"yes","layer":"1"}),
            ),
            way(
                33,
                json!({"highway":"cycleway","width":"6 ft","surface":"asphalt"}),
            ),
            way(
                44,
                json!({"highway":"footway","width":"1.5","width:estimated":"yes",
                "covered":"yes","ramp":"yes","surface":"concrete"}),
            ),
            way(
                55,
                json!({"highway":"path","width":"2;3","surface":"compacted"}),
            ),
            way(
                66,
                json!({"highway":"steps","width":"2","surface":"concrete"}),
            ),
            ref_way,
        ];
        elements.extend(nodes);
        let paths = parse(&elements)?;
        elements.reverse();
        assert_eq!(paths, parse(&elements)?);
        assert_eq!(
            paths.iter().map(|p| p.key).collect::<Vec<_>>(),
            [11, 22, 33, 44, 55]
        );
        let p = &paths[0];
        assert!(p.points[0][0].hypot(p.points[0][1]) < 1e-8);
        assert!(p.points[1][0] > 9. && p.points[1][0] < 10.);
        assert!(p.points[1][1] > 11. && p.points[1][1] < 12.);
        assert_eq!(p.kind, FootwayKind::Footway);
        assert_eq!(p.width_m, Some(1.2));
        assert_eq!(p.surface.as_deref(), Some("concrete"));
        assert!(p.ground);
        assert_eq!(paths[1].kind, FootwayKind::Path);
        assert_eq!(paths[1].points, p.points);
        assert_eq!(paths[1].width_m, None);
        assert!(!paths[1].ground);
        assert_eq!(paths[1].tags["bridge"], "yes");
        assert_eq!(paths[2].kind, FootwayKind::Cycleway);
        assert!((paths[2].width_m.unwrap() - 1.8288).abs() < 1e-8);
        assert_eq!(paths[3].width_m, None);
        assert!(!paths[3].ground);
        assert_eq!(paths[4].width_m, None);
        Ok(())
    }

    #[test]
    fn planet_footways_reject_bad_geometry_identity_and_budgets() -> Result<()> {
        let tags = json!({"highway":"footway","width":"1","surface":"asphalt"});
        let valid = way(1, tags.clone());
        assert!(parse(&[valid.clone(), valid.clone()]).is_err());
        let mut missing = json!({"type":"way","id":1,"nodes":[1,2],"tags":tags});
        assert!(parse(&[missing.clone()]).is_err());
        missing["nodes"] = json!([1, 2, 3]);
        missing["geometry"] = valid["geometry"].clone();
        assert!(parse(&[missing]).is_err());
        let mut invalid = valid.clone();
        invalid["geometry"][1]["lat"] = json!(91.);
        assert!(parse(&[invalid.clone()]).is_err());
        invalid["geometry"][1] = json!({"lat":35.278,"lon":-30.8814});
        assert!(parse(&[invalid.clone()]).is_err());
        invalid["geometry"][1] = invalid["geometry"][0].clone();
        assert!(parse(&[invalid.clone()]).is_err());
        invalid["geometry"] = json!(vec![valid["geometry"][0].clone(); MAX_WAY_POINTS + 1]);
        assert!(parse(&[invalid]).is_err());
        let too_many: Vec<_> = (1..=MAX_WAYS as u64 + 1)
            .map(|id| way(id, json!({"highway":"cycleway"})))
            .collect();
        assert!(parse(&too_many).is_err());
        let mut total = vec![];
        for id in 1..=5 {
            let mut long = way(id, json!({"highway":"footway"}));
            long["geometry"] = json!(
                (0..MAX_WAY_POINTS)
                    .map(|i| json!({"lat":-35.278,"lon":149.1186 + i as f64 * 0.0000001}))
                    .collect::<Vec<_>>()
            );
            total.push(long);
        }
        assert!(parse(&total).is_err());
        Ok(())
    }
}
