//! Linear footways and surveyed road outlines from the same pinned OSM input as the local kit.
use super::{Footway, FootwayKind};
use anyhow::{Context, Result, ensure};
use eo_data::{
    osm_buildings::Tags,
    planet::{GeoPos, LocalFrame},
};
use eo_kit::frame::{P2, polygon_signed_area, signed_distance_to_footprint};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const MAX_WAYS: usize = 1024;
const MAX_WAY_POINTS: usize = 4096;
const MAX_POINTS: usize = 16384;

#[derive(Deserialize)]
struct Extract {
    elements: Vec<Element>,
}

#[derive(Deserialize)]
struct TurfBoundsExtract {
    bounds: SurveyBounds,
}

#[derive(Deserialize)]
struct SurveyBounds {
    minlat: f64,
    maxlat: f64,
    minlon: f64,
    maxlon: f64,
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

// Read compact memberships in a second pass only for a requested cover
// with candidate rings. The ordinary paths/benches reader ignores members.
#[derive(Deserialize)]
struct Memberships {
    elements: Vec<MemberList>,
}
#[derive(Deserialize)]
struct MemberList {
    #[serde(default)]
    members: Vec<Member>,
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum MemberKind {
    Node,
    Way,
    Relation,
}
#[derive(Deserialize)]
struct Member {
    #[serde(rename = "type")]
    kind: MemberKind,
    #[serde(rename = "ref")]
    id: u64,
    #[serde(default)]
    role: String,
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

// Bound the quadratic intersection checks independently of the path budgets.
const MAX_ROAD_POINTS: usize = 2048;
const MAX_RING: usize = 256;
const MAX_AREAS: usize = 32;

fn touches(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    let side = |[x, y]: [f64; 2], [u, v]: [f64; 2], [p, q]: [f64; 2]| {
        (u - x) * (q - y) - (v - y) * (p - x)
    };
    (0..2).all(|k| {
        a[0][k].max(a[1][k]) >= b[0][k].min(b[1][k]) && b[0][k].max(b[1][k]) >= a[0][k].min(a[1][k])
    }) && side(a[0], a[1], b[0]) * side(a[0], a[1], b[1]) <= 0.
        && side(b[0], b[1], a[0]) * side(b[0], b[1], a[1]) <= 0.
}

fn simple(ring: &[[f64; 2]]) -> bool {
    let n = ring.len() - 1;
    ring.windows(2).enumerate().all(|(i, edge)| {
        let [a, b, c] = [ring[i], ring[i + 1], ring[(i + 2) % n]];
        let u = [a[0] - b[0], a[1] - b[1]];
        let v = [c[0] - b[0], c[1] - b[1]];
        // Reject backtracking along the previous segment as well as crossings.
        u[0].hypot(u[1]) >= 0.01
            && (u[0] * v[1] != u[1] * v[0] || u[0] * v[0] + u[1] * v[1] <= 0.)
            && ring
                .windows(2)
                .enumerate()
                .skip(i + 2)
                .all(|(j, other)| (i == 0 && j == n - 1) || !touches(edge, other))
    })
}

struct Outline {
    ring: Vec<[f64; 2]>,
    poly: Vec<P2>,
    area: f64,
    candidate: bool,
    inferred: bool,
}

impl Outline {
    // Check both directions. An entire shared edge is safe only when the
    // polygon interiors lie on opposite sides. Otherwise require an exterior
    // open edge, declining crossings and ambiguous partial contacts.
    fn outside(&self, other: &Self) -> bool {
        'edge: for edge in self.ring.windows(2) {
            let [a, b] = [edge[0], edge[1]];
            for side in other.ring.windows(2) {
                if edge == side || (a == side[1] && b == side[0]) {
                    if (edge == side) == (self.area.signum() == other.area.signum()) {
                        return false;
                    }
                    continue 'edge;
                }
                if !side.contains(&a) && !side.contains(&b) && touches(edge, side) {
                    return false;
                }
            }
            let [x, z] = [0, 1].map(|i| (a[i] + b[i]) * 0.5);
            if signed_distance_to_footprint(x, z, &other.poly) <= 1e-3 {
                return false;
            }
        }
        true
    }
}

fn motor_road(tags: &Tags) -> bool {
    let Some(road) = tag(tags, "highway") else {
        return false;
    };
    matches!(
        road.strip_suffix("_link").unwrap_or(road),
        "motorway"
            | "trunk"
            | "primary"
            | "secondary"
            | "tertiary"
            | "unclassified"
            | "residential"
            | "living_street"
            | "service"
            | "road"
            | "track"
            | "busway"
            | "bus_guideway"
            | "escape"
            | "raceway"
    ) || active(tags, "motor_vehicle")
        || active(tags, "motorcar")
}

fn long_axis(ring: &[[f64; 2]]) -> (usize, f64, f64) {
    let [mut lo, mut hi] = [ring[0]; 2];
    for point in ring {
        for k in 0..2 {
            lo[k] = lo[k].min(point[k]);
            hi[k] = hi[k].max(point[k]);
        }
    }
    let k = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
    (k, (lo[k] + hi[k]) * 0.5, hi[k] - lo[k])
}

// Trace only consecutive interior nodes on the original OSM graph. Stubs
// that happen to cross different stations along a road are not connected.
#[derive(Default)]
struct Evidence {
    links: BTreeMap<u64, Vec<(u64, u64)>>,
    position: BTreeMap<u64, f64>,
}

impl Evidence {
    fn supports(&self, mid: f64, length: f64) -> bool {
        let mut seen = BTreeSet::new();
        for &start in self.links.keys() {
            if !seen.insert(start) {
                continue;
            }
            let mut pending = vec![start];
            let mut spans = BTreeMap::new();
            while let Some(node) = pending.pop() {
                for &(to, way) in &self.links[&node] {
                    let (lo, hi) = spans
                        .entry(way)
                        .or_insert((f64::INFINITY, f64::NEG_INFINITY));
                    *lo = lo.min(self.position[&node]);
                    *hi = hi.max(self.position[&node]);
                    if seen.insert(to) {
                        pending.push(to);
                    }
                }
            }
            // A connected chain spanning opposite sides necessarily passes
            // the middle. Require spatially distinct ways in that chain.
            if spans.values().any(|&(lo, end)| {
                lo < mid
                    && spans
                        .values()
                        .any(|&(start, hi)| end <= start && hi > mid && hi - lo >= length * 0.5)
            }) {
                return true;
            }
        }
        false
    }
}

fn read_outline(
    way: &Element,
    nodes: &BTreeMap<u64, Point>,
    frame: LocalFrame,
    remaining: &mut usize,
) -> Result<Outline> {
    ensure!(
        way.geometry.is_none()
            && (4..=MAX_RING.min(*remaining)).contains(&way.nodes.len())
            && way.nodes.first() == way.nodes.last(),
        "incomplete road outline"
    );
    *remaining -= way.nodes.len();
    let ring = way
        .nodes
        .iter()
        .map(|id| {
            project(
                frame,
                *nodes.get(id).context("missing road outline vertex")?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(simple(&ring), "non-simple road outline");
    let poly = ring[..ring.len() - 1]
        .iter()
        .map(|&[x, z]| P2::new(x, z))
        .collect::<Vec<_>>();
    let area = polygon_signed_area(&poly);
    ensure!(area.abs() > 1e-6, "degenerate road outline");
    Ok(Outline {
        ring,
        poly,
        area,
        candidate: false,
        inferred: false,
    })
}

// Surface parking is a direct survey. In particular it supplies neither a
// centreline nor a road width. Other parking forms and ambiguous grades need
// different geometry. Accept only the small set of understood qualifiers.
#[derive(Default)]
pub(in super::super) struct TurfSurvey {
    pub bounds: [[f64; 2]; 5],
    pub areas: Vec<(u64, Vec<[f64; 2]>)>,
    pub exclusions: Vec<(u64, Vec<[f64; 2]>)>,
    pub uncertain_paths: Vec<(u64, Vec<[f64; 2]>, f64)>,
    pub rejected: Vec<(u64, &'static str)>,
}

// Exact complete grass ways in the two bounded OSM API extracts.
// Decline ambiguous multipolygon members and the Canberra grass way
// crossed by an unresolved motor road. The selective Bay Area extracts
// cannot establish grass. Unmeasured footpaths keep an exclusion-only
// corridor using the existing 32m supported path width envelope.
type TurfPilot = (&'static [(u64, usize)], &'static [u64], &'static [(u64, &'static str)]);

fn turf_pilot(meta: &eo_assets::region::OsmSource) -> Option<TurfPilot> {
    use eo_assets::region::OsmProfile;
    match (meta.sha256.as_str(), meta.profile, [meta.lat, meta.lon]) {
        ("cc3b056e9246c6b49c3b877e234ae4e309d8b9b96f321b40d2f87d18f796c57f",
            OsmProfile::Canberra, origin) if origin == [-35.278, 149.1186] =>
            Some((&[(673882179, 9)], &[763515221], &[
                (545136852, "unresolved_service_road_and_building_overlap"),
                (701074061, "narrow_map_clip_and_unmeasured_footpath"),
            ])),
        ("b3269376308f8469e8f85a8aa146696d5abc80a400fd669ed8ee944d6b631eea",
            OsmProfile::Berlin, origin) if origin == [52.52, 13.4055] =>
            Some((&[(171829341, 10), (1051153674, 28), (1051153675, 35), (1091249698, 28)], &[], &[
                (27530600, "ambiguous_relation_inner"),
                (27530706, "ambiguous_relation_inner"),
                (1051153677, "negligible_map_clip"),
                (1080016705, "scrub_and_unresolved_footpath"),
                (1080016706, "scrub_overlap"),
            ])),
        _ => None,
    }
}

fn positive_turf(tags: &Tags) -> bool {
    (tag(tags, "landuse") == Some("grass") || tag(tags, "landcover") == Some("grass"))
        && tag(tags, "area") != Some("no")
        && tag(tags, "landuse").is_none_or(|v| v == "grass")
        && tag(tags, "landcover").is_none_or(|v| v == "grass")
        && tag(tags, "area:highway").is_none_or(|v| v == "traffic_island")
        && !["building", "building:part", "highway", "waterway", "natural", "amenity", "leisure"]
            .iter().any(|name| active(tags, name))
        && tag(tags, "surface").is_none_or(|v| v == "grass")
        && on_grade(tags)
}

fn turf_exclusion(tags: &Tags) -> bool {
    !positive_turf(tags) && (["building", "building:part", "area:highway", "water", "waterway"]
        .iter().any(|name| active(tags, name))
        || matches!(tag(tags, "natural"), Some("water" | "wetland" | "scrub" | "wood" | "bare_rock" | "sand"))
        || matches!(tag(tags, "leisure"), Some("garden" | "pitch" | "playground"))
        || tag(tags, "amenity") == Some("parking")
        || matches!(tag(tags, "surface"), Some("asphalt" | "concrete" | "paving_stones" | "sett" | "gravel" | "compacted")))
}

pub(super) fn turf_survey(
    bytes: &[u8], meta: &eo_assets::region::OsmSource, frame: LocalFrame,
) -> Result<TurfSurvey> {
    let Some((expected, uncertain, rejected)) = turf_pilot(meta) else { return Ok(Default::default()) };
    ensure!(eo_assets::glb::sha256_hex(bytes) == meta.sha256, "grass source digest");
    let extract: Extract = serde_json::from_slice(bytes)?;
    let TurfBoundsExtract { bounds: b } = serde_json::from_slice(bytes)?;
    ensure!(b.minlat < b.maxlat && b.minlon < b.maxlon, "invalid grass survey bounds");
    let bounds = [
        (b.minlat, b.minlon), (b.minlat, b.maxlon), (b.maxlat, b.maxlon),
        (b.maxlat, b.minlon), (b.minlat, b.minlon),
    ].map(|(lat, lon)| project(frame, Point { lat, lon }));
    let bounds: [[f64; 2]; 5] = bounds.into_iter().collect::<Result<Vec<_>>>()?
        .try_into().map_err(|_| anyhow::anyhow!("grass source bounds"))?;
    ensure!(simple(&bounds), "invalid grass survey rectangle");
    let mut nodes = BTreeMap::new();
    let mut ways = BTreeMap::new();
    for element in &extract.elements {
        if element.kind == "node" {
            let point = Point { lat: element.lat.context("grass latitude")?,
                                lon: element.lon.context("grass longitude")? };
            ensure!(nodes.insert(element.id, point).is_none(), "duplicate grass source node");
        } else if element.kind == "way" {
            ensure!(ways.insert(element.id, element).is_none(), "duplicate grass source way");
        }
    }
    let membership: Memberships = serde_json::from_slice(bytes)?;
    let mut member_budget = 65536usize;
    for relation in &membership.elements {
        member_budget = member_budget.checked_sub(relation.members.len()).context("grass relation member budget")?;
        ensure!(!relation.members.iter().any(|m| matches!(m.kind, MemberKind::Way)
            && expected.iter().any(|(key, _)| *key == m.id)), "ambiguous grass relation membership");
    }
    let mut remaining = MAX_ROAD_POINTS;
    let mut survey = TurfSurvey { bounds, rejected: rejected.to_vec(), ..Default::default() };
    let mut outlines = Vec::new();
    for &(key, count) in expected {
        let w = ways.get(&key).context("missing pinned grass way")?;
        ensure!(w.nodes.len() == count && positive_turf(&w.tags), "pinned grass way tags/count");
        let outline = read_outline(w, &nodes, frame, &mut remaining)?;
        survey.areas.push((key, outline.ring.clone()));
        outlines.push(outline);
    }
    // Only complete conflicting areas need mask rows. Malformed required
    // outlines decline the optional survey, not the existing ground.
    for (&key, w) in &ways {
        if !turf_exclusion(&w.tags) || w.nodes.len() < 4 || w.nodes.first() != w.nodes.last() {
            continue;
        }
        // Avoid imposing polygon simplicity on unrelated areas beyond a
        // candidate. A potentially intersecting outline still fails closed.
        let ring = w.nodes.iter().map(|id| {
            project(frame, *nodes.get(id).context("missing exclusion vertex")?)
        }).collect::<Result<Vec<_>>>()?;
        let bounds = |r: &[[f64; 2]]| {
            r.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(lo, hi), p|
                ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]))
        };
        let (lo, hi) = bounds(&ring);
        if !outlines.iter().any(|g| {
            let (a, b) = bounds(&g.ring);
            (0..2).all(|i| a[i] <= hi[i] && lo[i] <= b[i])
        }) {
            continue;
        }
        let outline = read_outline(w, &nodes, frame, &mut remaining)?;
        if outlines.iter().any(|g| lot_conflict(g, &outline)) {
            survey.exclusions.push((key, outline.ring));
        }
    }
    for &key in uncertain {
        let w = ways.get(&key).context("missing pinned unmeasured path")?;
        ensure!(matches!(tag(&w.tags, "highway"), Some("path" | "footway" | "cycleway"))
            && on_grade(&w.tags) && width(&w.tags).is_none() && w.geometry.is_none()
            && (2..=MAX_WAY_POINTS.min(remaining)).contains(&w.nodes.len()),
            "pinned unresolved path");
        remaining -= w.nodes.len();
        let points = w.nodes.iter().map(|id| {
            project(frame, *nodes.get(id).context("missing unresolved path node")?)
        }).collect::<Result<Vec<_>>>()?;
        // Keep the previous substrate in the uncertainty envelope. No road
        // width, drivable geometry or surface material is created.
        survey.uncertain_paths.push((key, points, 16.));
    }
    Ok(survey)
}

/// Mapped `natural=tree` nodes and `natural=tree_row` ways of the same extract, for
/// `eo_props::veg_region`. A record outside the package frame is left out.
pub(in super::super) fn tree_survey(bytes: &[u8], frame: LocalFrame) -> Result<eo_props::veg_region::TreeSurvey> {
    use eo_props::veg_region::{MapTree, MapTreeRow, TreeSurvey};
    let extract: Extract = serde_json::from_slice(bytes)?;
    let mut nodes = BTreeMap::new();
    let mut survey = TreeSurvey::default();
    for e in extract.elements.iter().filter(|e| e.kind == "node") {
        let point = Point {
            lat: e.lat.context("tree source node latitude")?,
            lon: e.lon.context("tree source node longitude")?,
        };
        ensure!(nodes.insert(e.id, point).is_none(), "duplicate OSM node {}", e.id);
        if tag(&e.tags, "natural") == Some("tree")
            && on_grade(&e.tags)
            && let Ok(pos) = project(frame, point)
        {
            survey.trees.push(MapTree { key: e.id, pos, tags: e.tags.clone() });
        }
    }
    for way in extract.elements.iter().filter(|e| e.kind == "way") {
        if tag(&way.tags, "natural") != Some("tree_row") || !on_grade(&way.tags) {
            continue;
        }
        let points: Option<Vec<Point>> = match &way.geometry {
            Some(inline) => Some(inline.clone()),
            None => way.nodes.iter().map(|id| nodes.get(id).copied()).collect(),
        };
        let line = points
            .filter(|p| (2..=MAX_WAY_POINTS).contains(&p.len()))
            .and_then(|p| p.into_iter().map(|p| project(frame, p).ok()).collect::<Option<Vec<_>>>());
        if let Some(line) = line {
            survey.rows.push(MapTreeRow { key: way.id, line, tags: way.tags.clone() });
        }
    }
    survey.trees.sort_unstable_by_key(|t| t.key);
    survey.rows.sort_unstable_by_key(|r| r.key);
    Ok(survey)
}

/// Where the package's own survey says no trunk stands (`--planet-trees`):
/// buildings, motor carriageways (their mapped outlines, and centrelines with a
/// mapped width) and parking stalls. X/Z metres of the package frame. A road
/// with neither outline nor width has no known edge and excludes nothing.
#[derive(Default)]
pub(in super::super) struct TreeBlocks {
    buildings: Vec<Area>,
    roads: Vec<Area>,
    stalls: Vec<Area>,
    /// Closed `natural=water` and `waterway=riverbank` ways. Water mapped only as a
    /// relation or a coastline excludes nothing.
    water: Vec<Area>,
    /// A centreline segment and half its mapped width.
    strips: Vec<([f64; 2], [f64; 2], f64)>,
}

/// Outer and inner rings, even-odd, with their bounds.
struct Area {
    rings: Vec<Vec<[f64; 2]>>,
    bounds: [f64; 4],
}

impl Area {
    fn new(rings: Vec<Vec<[f64; 2]>>) -> Self {
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for [x, z] in rings.iter().flatten() {
            bounds = [bounds[0].min(*x), bounds[1].min(*z), bounds[2].max(*x), bounds[3].max(*z)];
        }
        Area { rings, bounds }
    }

    fn holds(&self, [x, z]: [f64; 2]) -> bool {
        let [x0, z0, x1, z1] = self.bounds;
        if x < x0 || x > x1 || z < z0 || z > z1 {
            return false;
        }
        let mut inside = false;
        for ring in &self.rings {
            for (i, &a) in ring.iter().enumerate() {
                let b = ring[(i + 1) % ring.len()];
                if (a[1] > z) != (b[1] > z) && x < a[0] + (z - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
                    inside = !inside;
                }
            }
        }
        inside
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Blocked {
    Building,
    Carriageway,
    ParkingStall,
    Water,
}

impl TreeBlocks {
    pub(in super::super) fn at(&self, p: [f64; 2]) -> Option<Blocked> {
        let on_strip = |&(a, b, half): &([f64; 2], [f64; 2], f64)| {
            let (d, v) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
            let t = ((v[0] * d[0] + v[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-12)).clamp(0., 1.);
            (v[0] - d[0] * t).hypot(v[1] - d[1] * t) < half
        };
        if self.buildings.iter().any(|a| a.holds(p)) {
            Some(Blocked::Building)
        } else if self.roads.iter().any(|a| a.holds(p)) || self.strips.iter().any(on_strip) {
            Some(Blocked::Carriageway)
        } else if self.stalls.iter().any(|a| a.holds(p)) {
            Some(Blocked::ParkingStall)
        } else if self.water.iter().any(|a| a.holds(p)) {
            Some(Blocked::Water)
        } else {
            None
        }
    }
}

/// A road class motor traffic drives on.
fn driven(class: &str) -> bool {
    let class = class.strip_suffix("_link").unwrap_or(class);
    matches!(class, "motorway" | "trunk" | "primary" | "secondary" | "tertiary" | "unclassified" | "residential" | "service" | "living_street")
}

/// Fails closed: a survey whose buildings cannot be read plants nothing.
pub(in super::super) fn tree_blocks(bytes: &[u8], frame: LocalFrame) -> Result<TreeBlocks> {
    let ground = |lat: f64, lon: f64| match GeoPos::new(lat, lon, 0.) {
        Some(p) => {
            let [x, _, z] = frame.local(p.ecef());
            [x, z]
        }
        None => [f64::NAN; 2],
    };
    let mut blocks = TreeBlocks::default();
    for f in eo_data::osm_buildings::read_with_parts(bytes, ground, |_| {})? {
        let rings = std::iter::once(&f.outer).chain(&f.holes);
        blocks.buildings.push(Area::new(rings.cloned().collect()));
    }
    let extract: Extract = serde_json::from_slice(bytes)?;
    let nodes: BTreeMap<u64, [f64; 2]> = extract
        .elements
        .iter()
        .filter(|e| e.kind == "node")
        .filter_map(|e| Some((e.id, ground(e.lat?, e.lon?))))
        .collect();
    for way in extract.elements.iter().filter(|e| e.kind == "way") {
        // a bridge or tunnel does not take the ground under or over it.
        if ["bridge", "tunnel", "covered"].iter().any(|k| active(&way.tags, k))
            || tag(&way.tags, "layer").is_some_and(|v| v.parse::<f64>().ok() != Some(0.))
        {
            continue;
        }
        let line: Option<Vec<[f64; 2]>> = match &way.geometry {
            Some(inline) => Some(inline.iter().map(|p| ground(p.lat, p.lon)).collect()),
            None => way.nodes.iter().map(|id| nodes.get(id).copied()).collect(),
        };
        let Some(line) = line.filter(|l| l.len() >= 2 && l.iter().flatten().all(|v| v.is_finite())) else {
            continue;
        };
        let closed = line.len() >= 4 && line.first() == line.last();
        if closed && (tag(&way.tags, "natural") == Some("water") || tag(&way.tags, "waterway") == Some("riverbank")) {
            blocks.water.push(Area::new(vec![line]));
        } else if closed && tag(&way.tags, "amenity") == Some("parking_space") {
            blocks.stalls.push(Area::new(vec![line]));
        } else if closed && tag(&way.tags, "area:highway").is_some_and(driven) {
            blocks.roads.push(Area::new(vec![line]));
        } else if tag(&way.tags, "highway").is_some_and(driven)
            && let Some(w) = width(&way.tags)
        {
            blocks.strips.extend(line.windows(2).map(|s| (s[0], s[1], w * 0.5)));
        }
    }
    Ok(blocks)
}

fn explicit_lot(t: &Tags) -> bool {
    tag(t, "amenity") == Some("parking")
        && tag(t, "parking") == Some("surface")
        && tag(t, "surface") == Some("asphalt")
        && t.iter().all(|(k, v)| match k.as_str() {
            "amenity" | "parking" | "surface" => true,
            "area" => v == "yes",
            "level" | "layer" => matches!(v.as_str(), "0" | "0.0"),
            "location" => matches!(v.as_str(), "surface" | "outdoor"),
            "covered" | "bridge" | "tunnel" | "indoor" => v == "no",
            "name" | "source" | "operator" | "access" | "fee" | "capacity" => v.len() <= 1024,
            _ => false,
        })
}

// Reject contacts too. Unlike adjoining road outlines, two independent
// surveys have no shared-edge contract. Test nesting in either direction.
fn lot_conflict(a: &Outline, b: &Outline) -> bool {
    let near = |s: &Outline, t: &Outline| {
        s.ring.iter().any(|&[x, z]| signed_distance_to_footprint(x, z, &t.poly) <= 0.001)
    };
    near(a, b) || near(b, a)
        || a.ring.windows(2).any(|e| b.ring.windows(2).any(|f| touches(e, f)))
}

fn parking_areas(
    bytes: &[u8],
    elements: &[Element],
    nodes: &BTreeMap<u64, Point>,
    frame: LocalFrame,
    road_count: usize,
) -> Result<Vec<super::ParkingArea>> {
    if !elements.iter().any(|e| e.kind == "way" && explicit_lot(&e.tags)) {
        return Ok(Vec::new());
    }
    // Only Catalog can establish the producer evidence for omitted
    // relations. Validate all supplied context separately. Nested relations
    // cannot be resolved by this simple-ring survey, even with a valid ID.
    let memberships: Memberships = serde_json::from_slice(bytes)?;
    let mut relations = BTreeSet::new();
    let mut members = BTreeSet::new();
    let mut boundaries = BTreeSet::new();
    let mut capacity = MAX_POINTS;
    for (e, list) in elements.iter().zip(&memberships.elements) {
        if e.kind != "relation" {
            ensure!(list.members.is_empty(), "members outside a survey relation");
            continue;
        }
        ensure!(
            e.id != 0 && relations.insert(e.id) && !list.members.is_empty(),
            "duplicate, invalid or empty survey relation"
        );
        capacity = capacity.checked_sub(list.members.len()).context("parking relation budget")?;
        // A route can use open ways. Its membership still vetoes a parking
        // candidate, but does not turn an unrelated line into an area.
        let route = tag(&e.tags, "type") == Some("route")
            && !active(&e.tags, "area")
            && !active(&e.tags, "area:highway")
            && !active(&e.tags, "building")
            && !active(&e.tags, "building:part")
            && tag(&e.tags, "amenity") != Some("parking")
            && !list.members.iter().any(|m| matches!(m.role.as_str(), "outer" | "inner"));
        for member in &list.members {
            ensure!(member.id != 0, "invalid survey relation member");
            match member.kind {
                MemberKind::Way => {
                    members.insert(member.id);
                    if !route {
                        boundaries.insert(member.id);
                    }
                }
                MemberKind::Node if route => {}
                _ => anyhow::bail!("unsupported parking exclusion dependency"),
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut rings = BTreeMap::new();
    let mut remaining = MAX_ROAD_POINTS;
    let mut lots = road_count;
    for way in elements.iter().filter(|e| e.kind == "way") {
        ensure!(way.id != 0 && seen.insert(way.id), "invalid or duplicate survey way");
        ensure!(seen.len() <= MAX_POINTS, "parking context budget");
        let t = &way.tags;
        let parking = tag(t, "amenity") == Some("parking");
        if parking {
            lots += 1;
            ensure!(lots <= MAX_AREAS, "parking area budget");
        }
        // Check neighbouring closed ways too, including buildings, untagged
        // holes and rejected parking rings. No clipping or filling conflicts.
        let inline_ring = way.geometry.as_ref().is_some_and(|g| {
            g.len() >= 3 && g[0].lat == g[g.len() - 1].lat && g[0].lon == g[g.len() - 1].lon
        });
        if !parking && !boundaries.contains(&way.id) && !inline_ring && !active(t, "area:highway")
            && !active(t, "building") && !active(t, "building:part")
            && !active(t, "area") && !active(t, "water") && !active(t, "waterway")
            && !matches!(tag(t, "natural"), Some("water" | "wetland"))
            && !(way.nodes.len() >= 4 && way.nodes.first() == way.nodes.last())
        {
            continue;
        }
        ensure!(!way.nodes.contains(&0), "invalid parking context node");
        let mut ring = read_outline(way, nodes, frame, &mut remaining)?;
        ring.candidate = explicit_lot(t) && !members.contains(&way.id);
        rings.insert(way.id, ring);
    }
    ensure!(boundaries.is_subset(&seen), "incomplete parking context relation");
    Ok(rings.iter().filter_map(|(&key, r)| {
        if !r.candidate || rings.iter().any(|(&id, other)| id != key && lot_conflict(r, other)) {
            return None;
        }
        // The grid stores f32 endpoints. Decline even a valid f64 outline
        // if conversion would collapse an edge or introduce a crossing.
        let packed = r.ring.iter().map(|p| p.map(|v| v as f32 as f64)).collect::<Vec<_>>();
        if !simple(&packed) {
            return None;
        }
        Some(super::ParkingArea { key, ring: r.ring.clone() })
    }).collect())
}

// Road multipolygons can have entirely untagged member ways. Only a
// complete simple outer with disjoint, strictly contained holes is supported.
// A disjoint outer needs no holes, which may lie outside the API extract.
fn exclusions(
    elements: &[Element],
    memberships: &Memberships,
    nodes: &BTreeMap<u64, Point>,
    frame: LocalFrame,
    remaining: &mut usize,
    admitted: &[&Outline],
) -> Result<Vec<super::RoadMask>> {
    let mut masks = Vec::new();
    let mut ids = BTreeSet::new();
    for (rel, list) in elements.iter().zip(&memberships.elements) {
        let t = &rel.tags;
        if rel.kind != "relation"
            || !(active(t, "area:highway")
                || (active(t, "highway")
                    && (active(t, "area") || tag(t, "type") == Some("multipolygon"))))
        {
            continue;
        }
        ensure!(
            tag(t, "type") == Some("multipolygon")
                && rel.id != 0
                && ids.insert(rel.id)
                && ids.len() <= MAX_AREAS,
            "unsupported road relation"
        );
        let mut outers = list.members.iter().filter(|m| m.role == "outer");
        let outer = outers.next().context("missing road outer")?;
        ensure!(
            outers.next().is_none()
                && list
                    .members
                    .iter()
                    .all(|m| matches!(m.role.as_str(), "inner" | "outer")),
            "ambiguous road members"
        );
        let lookup = |m: &Member| -> Result<&Element> {
            ensure!(
                matches!(m.kind, MemberKind::Way) && m.id != 0,
                "invalid road member"
            );
            let mut ways = elements.iter().filter(|e| e.kind == "way" && e.id == m.id);
            let way = ways.next().context("missing road member")?;
            ensure!(ways.next().is_none(), "duplicate road member way");
            Ok(way)
        };
        let boundary = read_outline(lookup(outer)?, nodes, frame, remaining)?;
        if admitted
            .iter()
            .all(|r| r.outside(&boundary) && boundary.outside(r))
        {
            continue;
        }
        ensure!(
            list.members.len() + masks.len() <= MAX_AREAS,
            "road mask budget"
        );
        let mut holes: Vec<(u64, Outline)> = Vec::new();
        for member in list.members.iter().filter(|m| m.role != "outer") {
            let hole = read_outline(lookup(member)?, nodes, frame, remaining)?;
            let [x, z] = hole.ring[0];
            let crosses = |other: &Outline| {
                hole.ring
                    .windows(2)
                    .any(|e| other.ring.windows(2).any(|f| touches(e, f)))
            };
            ensure!(
                !crosses(&boundary)
                    && signed_distance_to_footprint(x, z, &boundary.poly) < -1e-3
                    && holes
                        .iter()
                        .all(|(_, h)| !crosses(h) && h.outside(&hole) && hole.outside(h)),
                "invalid road hole"
            );
            holes.push((member.id, hole));
        }
        masks.push(super::RoadMask {
            relation: rel.id,
            way: outer.id,
            inner: false,
            ring: boundary.ring,
        });
        for (way, hole) in holes {
            masks.push(super::RoadMask {
                relation: rel.id,
                way,
                inner: true,
                ring: hole.ring,
            });
        }
    }
    Ok(masks)
}

// Only accept complete API way references for the road layer. A centreline
// must have a vertex strictly inside the mapped outline. A conflicting or
// untagged motor road crossing it vetoes that finish, even between two vertices.
fn asphalt_areas(
    bytes: &[u8],
    elements: &[Element],
    nodes: &BTreeMap<u64, Point>,
    frame: LocalFrame,
) -> Result<super::RoadCover> {
    let mut rings = BTreeMap::new();
    let mut lines = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut remaining = MAX_ROAD_POINTS;
    for way in elements.iter().filter(|e| e.kind == "way") {
        let t = &way.tags;
        let area = active(t, "area:highway")
            || (active(t, "area") && active(t, "highway"))
            || tag(t, "highway") == Some("traffic_island");
        if !area && !motor_road(t) {
            continue;
        }
        ensure!(
            way.id != 0 && seen.insert(way.id),
            "invalid road way identity"
        );
        let eligible =
            on_grade(t) && !active(t, "man_made") && !t.keys().any(|k| k.starts_with("surface:"));
        if area {
            ensure!(rings.len() < MAX_AREAS, "regional road area budget");
            let mut outline = read_outline(way, nodes, frame, &mut remaining)?;
            outline.candidate = eligible
                && tag(t, "area:highway") == Some("primary")
                && !active(t, "highway")
                && !active(t, "landuse")
                && !active(t, "natural")
                && tag(t, "surface").is_none_or(|s| s == "asphalt");
            outline.inferred = !t.contains_key("surface");
            rings.insert(way.id, outline);
            continue;
        }
        ensure!(
            way.geometry.is_none() && (2..=remaining).contains(&way.nodes.len()),
            "unsupported road geometry or point budget"
        );
        remaining -= way.nodes.len();
        let points = way
            .nodes
            .iter()
            .map(|id| project(frame, *nodes.get(id).context("missing road node")?))
            .collect::<Result<Vec<_>>>()?;
        let asphalt = eligible
            && tag(t, "surface") == Some("asphalt")
            && way.nodes.first() != way.nodes.last()
            && points.windows(2).all(|edge| edge[0] != edge[1]);
        // Other road classes can veto a finish but never establish it.
        if !asphalt || tag(t, "highway") == Some("primary") {
            lines.insert(way.id, (asphalt, points, &way.nodes));
        }
    }
    if !rings.values().any(|r| r.candidate) {
        return Ok(Default::default());
    }
    // A relation can carve holes in a closed way. Keep even disqualified
    // outlines as blockers so a neighbour cannot paint over their interiors.
    let memberships = serde_json::from_slice::<Memberships>(bytes)?;
    for rel in &memberships.elements {
        for member in &rel.members {
            if matches!(member.kind, MemberKind::Way)
                && let Some(r) = rings.get_mut(&member.id)
            {
                r.candidate = false;
            }
        }
    }
    let mut areas = Vec::new();
    'ring: for (&key, r) in &rings {
        if !r.candidate
            || rings
                .iter()
                .any(|(&id, other)| id != key && (!r.outside(other) || !other.outside(r)))
        {
            continue;
        }
        let mut sources = Vec::new();
        let (k, mid, length) = long_axis(&r.ring);
        let mut evidence = Evidence::default();
        for (&id, (asphalt, points, way_nodes)) in &lines {
            let mut inside = false;
            let mut previous = false;
            for (i, &p) in points.iter().enumerate() {
                let distance = signed_distance_to_footprint(p[0], p[1], &r.poly);
                if !*asphalt && distance <= 1e-3 {
                    continue 'ring;
                }
                if distance < -1e-3 {
                    inside = true;
                    let node = way_nodes[i];
                    evidence.position.insert(node, p[k]);
                    if previous
                        && !r
                            .ring
                            .windows(2)
                            .any(|edge| touches(edge, &points[i - 1..=i]))
                    {
                        let from = way_nodes[i - 1];
                        evidence.links.entry(node).or_default().push((from, id));
                        evidence.links.entry(from).or_default().push((node, id));
                    }
                }
                previous = distance < -1e-3;
            }
            if !*asphalt
                && points
                    .windows(2)
                    .any(|s| r.ring.windows(2).any(|e| touches(s, e)))
            {
                continue 'ring;
            }
            if inside {
                sources.push(id);
            }
        }
        if !sources.is_empty() && (!r.inferred || evidence.supports(mid, length)) {
            areas.push(super::AsphaltArea {
                key,
                ring: r.ring.clone(),
                sources,
                inferred: r.inferred,
            });
        }
    }
    let admitted = areas.iter().map(|a| &rings[&a.key]).collect::<Vec<_>>();
    let masks = if admitted.is_empty() {
        Vec::new()
    } else {
        exclusions(
            elements,
            &memberships,
            nodes,
            frame,
            &mut remaining,
            &admitted,
        )?
    };
    Ok(super::RoadCover { areas, masks })
}

/// The caller already verifies the sibling extract's size and digest.
/// Support both OSM API node references and Overpass inline geometry.
#[cfg(test)]
fn read(bytes: &[u8], frame: LocalFrame) -> Result<Vec<Footway>> {
    Ok(survey(bytes, frame, true, false)?.0)
}

#[cfg(test)]
pub(super) fn survey(
    bytes: &[u8],
    frame: LocalFrame,
    ways: bool,
    furniture: bool,
) -> Result<(Vec<Footway>, Vec<super::bench::Bench>)> {
    let (paths, seats, _) = survey_with_cover(bytes, frame, ways, furniture, false)?;
    Ok((paths, seats))
}

pub(super) fn survey_with_cover(
    bytes: &[u8],
    frame: LocalFrame,
    ways: bool,
    furniture: bool,
    cover: bool,
) -> Result<(Vec<Footway>, Vec<super::bench::Bench>, super::RoadCover)> {
    let (paths, seats, areas, _) = survey_with_parking(bytes, frame, ways, furniture, cover, false)?;
    Ok((paths, seats, areas))
}

pub(super) fn survey_with_parking(
    bytes: &[u8],
    frame: LocalFrame,
    ways: bool,
    furniture: bool,
    cover: bool,
    parking: bool,
) -> Result<(Vec<Footway>, Vec<super::bench::Bench>, super::RoadCover, Vec<super::ParkingArea>)> {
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
        return Ok((Vec::new(), benches, Default::default(), Vec::new()));
    }
    let areas = if cover {
        asphalt_areas(bytes, &extract.elements, &nodes, frame).unwrap_or_else(|err| {
            eprintln!("planet: skipping optional road outlines: {err}");
            Default::default()
        })
    } else {
        Default::default()
    };
    let lots = if parking {
        parking_areas(bytes, &extract.elements, &nodes, frame, areas.areas.len()).unwrap_or_else(|err| {
            eprintln!("planet: skipping optional parking survey: {err}");
            Vec::new()
        })
    } else {
        Vec::new()
    };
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
    Ok((paths, benches, areas, lots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn lot_fixture() -> Vec<Value> {
        let mut e = vec![
            json!({"type":"way","id":70,"nodes":[1,2,3,4,1],
                "tags":{"amenity":"parking","parking":"surface","surface":"asphalt",
                        "covered":"no","area":"yes","layer":"0","level":"0"}}),
            json!({"type":"way","id":71,"nodes":[5,6],
                "tags":{"highway":"footway","surface":"concrete","width":"1.5"}}),
            json!({"type":"way","id":72,"nodes":[11,12,13,14,11],
                "tags":{"area:highway":"primary","surface":"asphalt"}}),
            json!({"type":"way","id":73,"nodes":[15,16],
                "tags":{"highway":"primary","surface":"asphalt"}}),
        ];
        for (i, (x, y)) in [
            (0,0), (4,0), (4,4), (0,4), (-1,-2), (3,-2), (1,1), (3,1), (3,3), (1,3),
            (6,0), (10,0), (10,4), (6,4), (7,2), (9,2),
        ].into_iter().enumerate() {
            e.push(json!({"type":"node","id":i+1,"lat":-35.278 + y as f64*1e-4,"lon":149.1186 + x as f64*1e-4}));
        }
        e
    }

    #[test]
    fn planet_parking_requires_a_separate_ground_asphalt_survey() -> Result<()> {
        let input = lot_fixture();
        let bytes = serde_json::to_vec(&json!({"elements":input}))?;
        let (base, _, roads, off) = survey_with_parking(&bytes, frame(), true, false, true, false)?;
        assert!(off.is_empty());
        assert_eq!(roads.areas[0].sources, [73]);
        assert!(survey_with_parking(&bytes, frame(), false, false, true, true)?.3.is_empty());
        for cover in [false, true] {
            let (paths, _, roads, lots) = survey_with_parking(&bytes, frame(), true, false, cover, true)?;
            assert_eq!(paths, base);
            assert_eq!(roads.areas.len(), usize::from(cover));
            assert_eq!(lots.len(), 1);
            let lot = &lots[0];
            assert_eq!(lot.key, 70);
            assert_eq!(lot.ring.len(), 5);
            assert_eq!(lot.ring.first(), lot.ring.last());
            // Local metres at the package origin, east positive, north negative.
            assert!(lot.ring[0][0].hypot(lot.ring[0][1]) < 0.001);
            assert!((36.0..37.0).contains(&lot.ring[1][0]));
            assert!((-45.0..-44.0).contains(&lot.ring[3][1]));
        }
        let reject = |e: &[Value]| -> Result<()> {
            let b = serde_json::to_vec(&json!({"elements":e}))?;
            let (paths, _, roads, lots) = survey_with_parking(&b, frame(), true, false, true, true)?;
            assert!(lots.is_empty());
            assert_eq!(paths, base);
            assert_eq!(roads.areas.len(), 1);
            assert_eq!(roads.areas[0].key, 72);
            assert_eq!(roads.areas[0].sources, [73]);
            Ok(())
        };
        for (key, value) in [
            ("surface", "paved"), ("parking", "multi-storey"), ("parking", "underground"),
            ("bridge", "yes"), ("layer", "-1"), ("level", "0;1"), ("covered", "yes"),
            ("highway", "residential"), ("surface:conditional", "gravel"), ("area", "no"),
        ] {
            let mut e = input.clone();
            e[0]["tags"][key] = json!(value);
            // A contradictory road tag also affects the road importer, so
            // check that isolated case without a separate road survey.
            if key == "highway" {
                let b = serde_json::to_vec(&json!({"elements":e}))?;
                assert!(survey_with_parking(&b, frame(), true, false, false, true)?.3.is_empty());
            } else {
                reject(&e)?;
            }
        }
        for key in ["amenity", "surface", "parking"] {
            let mut e = input.clone();
            e[0]["tags"].as_object_mut().unwrap().remove(key);
            reject(&e)?;
        }
        for ids in [json!([]), json!([1,2,3,4]), json!([1,2,3,999,1]),
                    json!([1,3,2,4,1]), json!([1,2,2,3,1]), json!(vec![1; MAX_RING + 1])] {
            let mut e = input.clone();
            e[0]["nodes"] = ids;
            reject(&e)?;
        }
        let mut far = input.clone();
        far[4]["lat"] = json!(-35.1);
        reject(&far)?;
        for member in ["inner", "outer", ""] {
            let mut e = input.clone();
            e.push(json!({"type":"relation","id":90,"tags":{"type":"multipolygon"},
                "members":[{"type":"way","ref":70,"role":member}]}));
            reject(&e)?;
        }
        for ids in [json!([7,8,9,10,7]), json!([3,4,7,3]), json!([7,11,14,10,7])] {
            let mut e = input.clone();
            e.push(json!({"type":"way","id":80,"nodes":ids,"tags":{"building":"yes"}}));
            reject(&e)?;
        }
        let mut e = input.clone();
        e.push(input[0].clone());
        reject(&e)?;
        Ok(())
    }

    #[test]
    fn planet_parking_separates_route_lines_and_requires_complete_boundaries() -> Result<()> {
        let read = |extra: Vec<Value>| -> Result<Vec<u64>> {
            let mut input = lot_fixture();
            input.extend(extra);
            let bytes = serde_json::to_vec(&json!({"elements":input}))?;
            let (paths, _, roads, lots) = survey_with_parking(&bytes, frame(), true, false, true, true)?;
            assert_eq!(paths.iter().map(|p| p.key).collect::<Vec<_>>(), [71]);
            assert_eq!(roads.areas.len(), 1);
            assert_eq!(roads.areas[0].sources, [73]);
            Ok(lots.iter().map(|p| p.key).collect())
        };
        let route = json!({"type":"relation","id":90,"tags":{"type":"route","route":"foot"},
            "members":[{"type":"way","ref":71,"role":""}]});
        assert_eq!(read(vec![route.clone()])?, [70]);
        assert!(read(vec![route.clone(), route.clone()])?.is_empty());
        let mut linked = route.clone();
        linked["members"][0]["ref"] = json!(70);
        assert!(read(vec![linked])?.is_empty());
        let mut boundary = route;
        boundary["members"][0]["role"] = json!("outer");
        assert!(read(vec![boundary])?.is_empty());
        for kind in ["relation", "way"] {
            let incomplete = json!({"type":"relation","id":90,"tags":{"type":"multipolygon"},
                "members":[{"type":kind,"ref":999,"role":"outer"}]});
            assert!(read(vec![incomplete])?.is_empty());
        }
        // A closed untagged inline hole must be seen even without node IDs.
        let inline = json!({"type":"way","id":80,"geometry":[
            {"lat":-35.2779,"lon":149.1187},{"lat":-35.2779,"lon":149.1188},
            {"lat":-35.2778,"lon":149.1188},{"lat":-35.2779,"lon":149.1187}]});
        assert!(read(vec![inline])?.is_empty());
        Ok(())
    }

    #[test]
    fn planet_parking_budget_never_truncates_the_source() -> Result<()> {
        let mut e = Vec::new();
        for lot in 0..=MAX_AREAS {
            let id = 1 + 4 * lot;
            for (j, (x, y)) in [(0,0), (1,0), (1,1), (0,1)].into_iter().enumerate() {
                e.push(json!({"type":"node","id":id+j,"lat":-35.278 + y as f64*1e-4,
                              "lon":149.1186 + (2*lot+x) as f64*1e-4}));
            }
            e.push(json!({"type":"way","id":300-lot,"nodes":[id,id+1,id+2,id+3,id],
                "tags":{"amenity":"parking","parking":"surface","surface":"asphalt"}}));
            if lot + 1 >= MAX_AREAS {
                let b = serde_json::to_vec(&json!({"elements":e}))?;
                let lots = survey_with_parking(&b, frame(), true, false, false, true)?.3;
                if lot + 1 == MAX_AREAS {
                    assert_eq!(lots.len(), MAX_AREAS);
                    assert!(lots.windows(2).all(|w| w[0].key < w[1].key));
                } else {
                    assert!(lots.is_empty());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn planet_parking_verified_bay_package() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_BAY_PARKING").map(std::path::PathBuf::from) else {
            eprintln!("SKIP optional Bay parking OSM package absent");
            return Ok(());
        };
        let pkg = eo_assets::region::Package::open(&eo_data::DataPaths::discover()?.repo_root, &path)?;
        let meta = pkg.osm.as_ref().context("missing Bay OSM survey")?;
        let (origin, count, expected): (_, usize, &[(u64, usize)]) = match meta.sha256.as_str() {
            "111fff17db9f0dc9335d039b5349509005732ee116f896493d5f072baabad237" =>
                ([37.6261, -122.4118], 90, &[(43676145, 5), (1257062590, 10), (1330449916, 7)]),
            "aac9e6cc8d7282aaddfe420458defa3b4245c1967f18083228994fcd9df509cd" =>
                ([37.6549, -122.4122], 87, &[(366411792, 26)]),
            _ => anyhow::bail!("unexpected Bay parking source"),
        };
        assert_eq!([meta.lat, meta.lon], origin);
        let off = super::super::Catalog::open_for(&path, meta, true, true)?;
        // The pilot must never substitute its own pin for the package's
        // native digest check, even when the requested feature is active.
        let mut wrong = serde_json::from_value::<eo_assets::region::OsmSource>(serde_json::to_value(meta)?)?;
        wrong.sha256 = "0".repeat(64);
        let error = super::super::Catalog::open_for_surveys(&path, &wrong, true, true, true)
            .err().context("accepted wrong native survey digest")?;
        assert!(error.to_string().contains("OSM source size or digest mismatch"));
        let on = super::super::Catalog::open_for_surveys(&path, meta, true, true, true)?;
        assert!(off.parking_areas().is_empty());
        assert_eq!(on.keys().count(), count);
        assert_eq!(off.keys().collect::<BTreeSet<_>>(), on.keys().collect::<BTreeSet<_>>());
        assert_eq!(on.footways(), off.footways());
        assert!(on.asphalt_areas().is_empty());
        assert_eq!(on.parking_areas().iter().map(|p| (p.key, p.ring.len())).collect::<Vec<_>>(), expected);
        Ok(())
    }

    #[test]
    fn planet_cover_requires_closed_survey_and_unambiguous_interior() -> Result<()> {
        let mut features = vec![
            json!({"type":"way","id":45,"tags":{"area:highway":"primary"},"nodes":[1,2,3,4,1]}),
            json!({"type":"way","id":19,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[5,6]}),
        ];
        for (i, (x, y)) in [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (6, 2), (-2, 2)]
            .into_iter()
            .enumerate()
        {
            features.push(json!({"type":"node","id":i+1,"lat":-35.278+y as f64*1e-4,"lon":149.1186+x as f64*1e-4}));
        }
        let read = |v: &[Value], cover| -> Result<_> {
            let bytes = serde_json::to_vec(&json!({"elements":v}))?;
            Ok(survey_with_cover(&bytes, frame(), true, false, cover)?
                .2
                .areas)
        };
        assert!(read(&features, false)?.is_empty());
        // A transverse segment through the exact middle used to admit a
        // long outline, even with no evidence towards either end.
        let mut cross = features.clone();
        for index in [2, 3] {
            cross[index]["lat"] = json!(-35.2798);
        }
        for index in [4, 5] {
            cross[index]["lat"] = json!(-35.2758);
        }
        assert!(read(&cross, true)?.is_empty());
        cross.push(json!({"type":"way","id":21,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[7,5]}));
        assert!(read(&cross, true)?.is_empty());

        // Three disconnected transverse ways at 10%, 50% and 90% cannot
        // establish one long run, even though their projected span is wide.
        cross.pop();
        for (id, lat) in [(8, -35.2794), (10, -35.2762)] {
            cross.push(json!({"type":"node","id":id,"lat":lat,"lon":149.1188}));
            cross.push(json!({"type":"node","id":id+1,"lat":lat,"lon":149.1192}));
            cross.push(json!({"type":"way","id":id+20,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[id,id+1]}));
        }
        assert!(read(&cross, true)?.is_empty());

        // Two consecutive mapped ways with separated interior observations.
        features.push(json!({"type":"node","id":8,"lat":-35.27795,"lon":149.1188}));
        features.push(json!({"type":"node","id":9,"lat":-35.27765,"lon":149.1188}));
        features[1]["nodes"] = json!([8, 5]);
        features.push(json!({"type":"way","id":22,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[5,9]}));
        let areas = read(&features, true)?;
        assert_eq!(areas.len(), 1);
        assert_eq!(areas[0].key, 45);
        assert_eq!(areas[0].sources, [19, 22]);
        assert_eq!(areas[0].ring.len(), 5);
        assert!(areas[0].inferred);
        let mut short = features.clone();
        // Extend the supplied outline while retaining the same centreline.
        // The inference must decline the entire ring, never clip it.
        for index in [4, 5] {
            short[index]["lat"] = json!(-35.275);
        }
        assert!(read(&short, true)?.is_empty());
        short[0]["tags"]["surface"] = json!("asphalt");
        let explicit = read(&short, true)?;
        assert_eq!(explicit.len(), 1);
        assert!(!explicit[0].inferred);
        assert_eq!(explicit[0].ring.len(), 5);
        assert!(explicit[0].ring[2][1] < -300.);
        for tags in [
            json!({"highway":"primary","surface":"asphalt","layer":"1"}),
            json!({"highway":"primary","surface":"asphalt","tunnel":"yes"}),
            json!({"highway":"primary","surface":"asphalt","surface:lanes":"gravel|asphalt"}),
            json!({"highway":"primary"}),
            json!({"highway":"secondary","surface":"gravel"}),
            json!({"highway":"tertiary"}),
            json!({"highway":"secondary_link","surface":"asphalt","surface:lanes":"gravel"}),
            json!({"highway":"service"}),
        ] {
            let mut mixed = features.clone();
            mixed.push(json!({"type":"way","id":20,"tags":tags,"nodes":[6,7]}));
            assert!(read(&mixed, true)?.is_empty());
        }
        let mut secondary = features.clone();
        secondary.push(json!({"type":"way","id":20,"tags":{"highway":"secondary","surface":"asphalt"},"nodes":[8,9]}));
        assert_eq!(read(&secondary, true)?[0].sources, [19, 22]);
        secondary.last_mut().unwrap()["tags"] = json!({"highway":"secondary"});
        assert!(read(&secondary, true)?.is_empty());

        for nodes in [
            json!([1, 2, 3, 4]),
            json!([1, 3, 2, 4, 1]),
            json!([1, 2, 1, 4, 1]),
        ] {
            let mut invalid = features.clone();
            invalid[0]["nodes"] = nodes;
            assert!(read(&invalid, true)?.is_empty());
        }
        for (k, v) in [
            ("surface", "gravel"),
            ("bridge", "yes"),
            ("layer", "1"),
            ("tunnel", "yes"),
        ] {
            let mut invalid = features.clone();
            invalid[1]["tags"][k] = json!(v);
            assert!(read(&invalid, true)?.is_empty());
        }
        let mut boundary = features.clone();
        boundary.pop();
        boundary[0]["tags"]["surface"] = json!("asphalt");
        boundary[1]["nodes"] = json!([1, 2]);
        assert!(read(&boundary, true)?.is_empty());
        features.push(json!({"type":"way","id":20,"tags":{"highway":"primary","surface":"gravel"},"nodes":[6,7]}));
        assert!(read(&features, true)?.is_empty());
        features.pop();
        features.push(
            json!({"type":"relation","id":21,"members":[{"type":"way","ref":45,"role":"outer"}]}),
        );
        assert!(read(&features, true)?.is_empty());
        Ok(())
    }

    #[test]
    fn planet_cover_respects_excluded_surveys_and_shared_borders() -> Result<()> {
        let mut features = vec![
            json!({"type":"way","id":45,"tags":{"area:highway":"primary","surface":"asphalt"},"nodes":[1,2,3,4,1]}),
            json!({"type":"way","id":19,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[5,6]}),
        ];
        for (i, (x, y)) in [
            (0, 0),
            (4, 0),
            (4, 4),
            (0, 4),
            (1, 1),
            (2, 1),
            (2, 2),
            (6, 0),
            (6, 4),
            (-1, 1),
            (5, 1),
            (5, 3),
            (-1, 3),
        ]
        .into_iter()
        .enumerate()
        {
            features.push(json!({"type":"node","id":i+1,"lat":-35.278+y as f64*1e-4,"lon":149.1186+x as f64*1e-4}));
        }
        for tags in [
            json!({"area:highway":"primary","surface":"gravel"}),
            json!({"area:highway":"traffic_island"}),
        ] {
            let count = |ids: &[u64]| -> Result<usize> {
                let mut v = features.clone();
                v.push(json!({"type":"way","id":46,"tags":tags,"nodes":ids}));
                let bytes = serde_json::to_vec(&json!({"elements":v}))?;
                Ok(survey_with_cover(&bytes, frame(), true, false, true)?
                    .2
                    .areas
                    .len())
            };
            assert_eq!(count(&[5, 6, 7, 5])?, 0); // containment
            assert_eq!(count(&[10, 11, 12, 13, 10])?, 0); // exterior endpoints
            assert_eq!(count(&[1, 2, 3, 1])?, 0); // shared vertices and chord
            assert_eq!(count(&[1, 4, 3, 2, 1])?, 0); // coincident, reversed
            assert_eq!(count(&[2, 8, 9, 3, 2])?, 1); // adjacent
            assert_eq!(count(&[2, 3, 9, 8, 2])?, 1); // adjacent, reversed
        }
        Ok(())
    }

    #[test]
    fn planet_cover_multipolygon_holes_and_bad_members_keep_linear_paths() -> Result<()> {
        let mut features = vec![
            json!({"type":"way","id":45,"tags":{"area:highway":"primary","surface":"asphalt"},"nodes":[1,2,3,4,1]}),
            json!({"type":"way","id":19,"tags":{"highway":"primary","surface":"asphalt"},"nodes":[5,6]}),
            json!({"type":"way","id":20,"tags":{"highway":"footway","surface":"gravel","width":"2"},"nodes":[5,6]}),
            json!({"type":"way","id":21,"nodes":[7,8,9,10,7]}),
            json!({"type":"way","id":22,"nodes":[11,12,13,11]}),
            json!({"type":"relation","id":23,"tags":{"type":"multipolygon","area:highway":"cycleway"},"members":[
                {"type":"way","ref":21,"role":"outer"},{"type":"way","ref":22,"role":"inner"}]}),
        ];
        for (i, (x, y)) in [
            (0, 0),
            (8, 0),
            (8, 8),
            (0, 8),
            (1, 1),
            (2, 1),
            (2, 2),
            (6, 2),
            (6, 6),
            (2, 6),
            (3, 3),
            (4, 4),
            (4, 3),
        ]
        .into_iter()
        .enumerate()
        {
            features.push(json!({"type":"node","id":i+1,"lat":-35.278+y as f64*1e-4,"lon":149.1186+x as f64*1e-4}));
        }
        let read = |v: &[Value]| -> Result<_> {
            let bytes = serde_json::to_vec(&json!({"elements":v}))?;
            let (paths, _, cover) = survey_with_cover(&bytes, frame(), true, false, true)?;
            assert_eq!(paths, survey(&bytes, frame(), true, false)?.0);
            assert_eq!(paths.len(), 1);
            Ok(cover)
        };
        let cover = read(&features)?;
        assert_eq!(cover.areas.len(), 1);
        assert_eq!(cover.masks.len(), 2);
        assert!(!cover.masks[0].inner && cover.masks[1].inner);
        for (where_, value) in [
            ("/5/members/1/ref", json!(999)),
            ("/5/members/0/role", json!("unknown")),
            ("/4/nodes", json!([11, 12, 13])),
            ("/4/nodes", json!([11, 12, 5, 11])),
            ("/3/nodes", json!([7, 9, 8, 10, 7])),
        ] {
            let mut broken = Value::Array(features.clone());
            *broken.pointer_mut(where_).unwrap() = value;
            assert!(read(broken.as_array().unwrap())?.areas.is_empty());
        }
        Ok(())
    }

    #[test]
    fn planet_cover_berlin_primary_witnesses() -> Result<()> {
        let Some(path) = std::env::var_os("EO_PLANET_BERLIN").map(std::path::PathBuf::from) else {
            eprintln!("SKIP optional Berlin OSM package absent");
            return Ok(());
        };
        let pkg =
            eo_assets::region::Package::open(&eo_data::DataPaths::discover()?.repo_root, &path)?;
        let meta = pkg.osm.as_ref().context("missing Berlin OSM source")?;
        use std::io::Read;
        let mut bytes = Vec::new();
        super::super::source_file(&path)?
            .take(super::super::LIMIT + 1)
            .read_to_end(&mut bytes)?;
        assert_eq!(eo_assets::glb::sha256_hex(&bytes), meta.sha256);
        let (paths, _, cover) = survey_with_cover(&bytes, meta.frame()?, true, false, true)?;
        assert_eq!(paths, survey(&bytes, meta.frame()?, true, false)?.0);
        assert_eq!(
            cover
                .masks
                .iter()
                .map(|m| (m.relation, m.way, m.inner))
                .collect::<Vec<_>>(),
            [
                (5597954, 375901778, false),
                (5597954, 375901773, true),
                (5597954, 375901785, true)
            ]
        );
        let areas = cover.areas;
        assert_eq!(areas.len(), 1);
        assert_eq!(areas[0].key, 375901772);
        assert!(areas[0].inferred);
        assert_eq!(
            areas[0].sources,
            [4790828, 24913523, 72157174, 171826985, 202156994]
        );
        assert!(!areas.iter().any(|a| a.key == 375901781));
        Ok(())
    }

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
    fn planet_tree_survey_reads_mapped_trees_and_rows() -> Result<()> {
        let node = |id: u64, lat: f64, tags: Value| json!({"type":"node","id":id,"lat":lat,"lon":149.1186,"tags":tags});
        let tree = json!({"natural":"tree","leaf_type":"broadleaved"});
        let bytes = serde_json::to_vec(&json!({"elements": [
            node(2, -35.2781, tree.clone()),
            node(1, -35.278, tree.clone()),
            node(3, -35.2782, json!({"amenity":"bench"})),
            node(4, -35.4, tree),
            node(5, -35.2785, json!({})),
            {"type":"way","id":9,"nodes":[3,5],"tags":{"natural":"tree_row"}},
        ]}))?;
        let survey = tree_survey(&bytes, frame())?;
        // node 4 is 13 km off, outside the frame.
        assert_eq!(survey.trees.iter().map(|t| t.key).collect::<Vec<_>>(), [1, 2]);
        assert!(survey.trees[0].pos[0].hypot(survey.trees[0].pos[1]) < 1e-3);
        // 0.0001 degree of latitude south is +z, about 11.09 m.
        assert!((survey.trees[1].pos[1] - 11.09).abs() < 0.02 && survey.trees[1].pos[0].abs() < 1e-3);
        assert_eq!(survey.rows.len(), 1);
        assert_eq!(survey.rows[0].line.len(), 2);
        let catalog = eo_props::veg_region::Catalog::get();
        assert!(catalog.plant_trees(&survey, "australia").len() > 2);
        Ok(())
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


#[cfg(test)]
#[test]
fn derived_canberra_footprints_do_not_claim_grass_source() {
    use eo_assets::region::{OsmProfile, OsmSource};
    let bytes = include_bytes!("../../tests/osm-derived/v1/canberra.json");
    let mut meta = OsmSource {
        lat: -35.278, lon: 149.1186, sha256: eo_assets::glb::sha256_hex(bytes),
        profile: OsmProfile::Canberra, neighborhood: false, graded_roofs: None,
        footways: true, furniture_sha256: None,
    };
    assert!(turf_survey(bytes, &meta, meta.frame().unwrap()).unwrap().areas.is_empty());
    meta.sha256 = "cc3b056e9246c6b49c3b877e234ae4e309d8b9b96f321b40d2f87d18f796c57f".into();
    assert!(turf_survey(bytes, &meta, meta.frame().unwrap()).is_err());
}

#[cfg(test)]
#[test]
fn pinned_regional_grass_source_ids_bounds_and_uncertainty() -> Result<()> {
    use eo_assets::region::Package;
    let fixtures: [(&str, &str, &[u64], &[u64], &[u64]); 2] = [
        ("EO_PLANET_CANBERRA",
         "2ee9e536937aa65b2747466864701f06652ce3da8f5f93f5a126fd882bbb5a81",
         &[673882179], &[763515221], &[545136852, 701074061]),
        ("EO_PLANET_BERLIN",
         "5d42c9c27fe59b2f3d7ac6b798ea1ec3627396b9ed59740d7d947739c69cdb2a",
         &[171829341, 1051153674, 1051153675, 1091249698], &[],
         &[27530600, 27530706, 1051153677, 1080016705, 1080016706]),
    ];
    let packet_path = std::env::var_os("EO_PLANET_TURF_CPU_PACKET").map(std::path::PathBuf::from);
    let mut packets = Vec::new();
    for (var, revision, areas, uncertain, rejected) in fixtures {
        let Some(path) = std::env::var_os(var).map(std::path::PathBuf::from) else {
            eprintln!("SKIP optional pinned grass source {var}");
            continue;
        };
        let root = eo_data::DataPaths::discover()?.repo_root;
        let package = Package::open(&root, &path)?;
        let digest: String = package.revision.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, revision, "{var} must reference the v16 package");
        let source = package.osm.as_ref().context("missing pinned grass source")?;
        let bytes = std::fs::read(path.with_extension("json"))?;
        let survey = turf_survey(&bytes, source, source.frame()?)?;
        assert_eq!(survey.areas.iter().map(|(key, _)| *key).collect::<Vec<_>>(), areas);
        assert_eq!(survey.uncertain_paths.iter().map(|(key, _, _)| *key).collect::<Vec<_>>(), uncertain);
        assert_eq!(survey.rejected.iter().map(|(key, _)| *key).collect::<Vec<_>>(), rejected);
        assert!(survey.uncertain_paths.iter().all(|(_, points, limit)| points.len() >= 2 && *limit == 16.));
        assert_eq!(survey.bounds.first(), survey.bounds.last());
        assert!(simple(&survey.bounds));
        assert!(turf_survey(b"{}", source, source.frame()?).is_err());
        eprintln!("{var}: source {}, bounds {:?}, areas {:?}, rejected {:?}, uncertainty {:?}",
            source.sha256, survey.bounds, areas, survey.rejected, uncertain);
        if packet_path.is_some() {
            // The same authenticated package, native Catalog and physical
            // finish selection that feed Cook::cook_for. The neutral
            // packet contains only the already decoded survey records.
            let catalog = super::Catalog::open_for_surveys_with_turf(
                &path, source, true, true, true, true,
            )?;
            let native_turf = catalog.turf();
            assert_eq!(native_turf.bounds, survey.bounds);
            assert_eq!(native_turf.areas, survey.areas);
            assert_eq!(native_turf.exclusions, survey.exclusions);
            assert_eq!(native_turf.uncertain_paths, survey.uncertain_paths);
            assert_eq!(native_turf.rejected, survey.rejected);
            let paths = catalog.footways().iter().filter_map(super::super::regional_path)
                .map(|p| (p.key, p.points, p.width_m, p.finish as u32)).collect::<Vec<_>>();
            let roads = catalog.asphalt_areas().iter()
                .map(|a| (a.key, a.ring.as_slice(), a.sources.as_slice(), a.inferred))
                .collect::<Vec<_>>();
            let masks = catalog.road_masks().iter()
                .map(|m| (m.relation, m.way, m.inner, m.ring.as_slice())).collect::<Vec<_>>();
            let parking = catalog.parking_areas().iter()
                .map(|a| (a.key, a.ring.as_slice())).collect::<Vec<_>>();
            packets.push(serde_json::json!({
                "env": var, "package_sha256": revision, "source_sha256": source.sha256,
                "origin_ll": [source.lat, source.lon], "profile":source.profile,
                "paths":paths, "roads":roads,"masks":masks,"parking":parking,
                "bounds":native_turf.bounds,"turf":native_turf.areas,
                "exclusions":native_turf.exclusions,"unknown":native_turf.uncertain_paths,
                "rejected":native_turf.rejected
            }));
        }
    }
    if let Some(path) = packet_path {
        ensure!(packets.len() == fixtures.len(), "combined grass CPU packet requires both v16 fixtures");
        ensure!(path.is_absolute(), "combined grass CPU packet needs an absolute scratch path");
        let root = eo_data::DataPaths::discover()?.repo_root.canonicalize()?;
        let parent = path.parent().context("combined grass CPU packet parent")?.canonicalize()?;
        ensure!(!parent.starts_with(&root), "combined grass CPU packet belongs outside the repository");
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        serde_json::to_writer(file, &serde_json::json!({"schema":1,"fixtures":packets}))?;
        eprintln!("Combined regional grass CPU packet written to {}", path.display());
    }
    Ok(())
}
