//! The street contract (`city.segments`, `city.intersections` of
//! src/citygen/sf-data.js `loadSfData`), as exported for the whole city by
//! the earlier browser version's exporter into `data/street-city.json.gz`.

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use serde::Deserialize;
use serde_json::Value;
use std::io::Read;
use std::path::Path;

/// One lane of a segment's `laneLayout.lanes`.
#[derive(Clone, Debug)]
pub struct Lane {
    /// +1 increasing, -1 decreasing, 0 both/none.
    pub dir: i8,
    pub role: String,
    pub width: f64,
    pub lateral: f64,
    pub motor: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct RawSegment {
    k: Option<String>,
    id: String,
    #[serde(default)]
    n: String,
    sid: Option<String>,
    #[serde(default)]
    hw: String,
    w: Option<f64>,
    ln: Option<f64>,
    ow: Option<Value>,
    sw: Option<f64>,
    sl: Option<f64>,
    sr: Option<f64>,
    p: Vec<f64>,
    #[serde(default)]
    sep: u8,
    ll: Option<Vec<(i8, String, Option<f64>, Option<f64>, u8)>>,
    pl: Option<f64>,
    pr: Option<f64>,
    cl: Option<f64>,
    cr: Option<f64>,
    #[serde(default)]
    ckl: u8,
    #[serde(default)]
    ckr: u8,
    cbl: Option<f64>,
    cbr: Option<f64>,
    shl: Option<f64>,
    shr: Option<f64>,
    med: Option<f64>,
    st: Option<String>,
    kmh: Option<f64>,
    #[serde(default)]
    ms: String,
    row: Option<f64>,
    #[serde(default = "one")]
    ped: u8,
}

fn one() -> u8 {
    1
}

/// A loader segment, with the fields the street surface reads.
#[derive(Clone, Debug)]
pub struct Segment {
    pub key: Option<String>,
    pub id: String,
    pub street_name: String,
    pub street_id: Option<String>,
    pub highway: String,
    pub width: f64,
    pub lanes: Option<f64>,
    /// `oneway` as the loader writes it: "increasing", "decreasing", "both", true, ...
    pub oneway: String,
    pub sidewalk_w: Option<f64>,
    pub sidewalk_left: Option<f64>,
    pub sidewalk_right: Option<f64>,
    pub points: Vec<[f64; 2]>,
    /// Bridge, tunnel or non-zero layer (grade-separation.js `isSeparated`).
    pub separated: bool,
    pub lane_layout: Option<Vec<Lane>>,
    pub parking: [f64; 2],
    pub cycle: [f64; 2],
    pub cycle_kerbside: [bool; 2],
    pub cycle_buffer: [f64; 2],
    pub shoulder: [f64; 2],
    pub median: f64,
    pub street_type: Option<String>,
    pub maxspeed_kmh: Option<f64>,
    pub maxspeed: String,
    pub right_of_way: Option<f64>,
    pub pedestrian_eligible: bool,
}

impl Segment {
    /// `isOneway` (street-surface-v2.js).
    pub fn is_oneway(&self) -> bool {
        matches!(self.oneway.as_str(), "true" | "yes" | "1" | "increasing" | "decreasing")
    }
    /// `segSeed`: the stable key, else the window id.
    pub fn seed(&self) -> &str {
        self.key.as_deref().unwrap_or(&self.id)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Intersection {
    pub id: String,
    pub k: Option<String>,
    pub x: f64,
    pub z: f64,
    pub sig: Option<String>,
}

#[derive(Deserialize)]
struct RawCrossing {
    p: Vec<f64>,
    #[serde(default)]
    c: String,
}

#[derive(Deserialize)]
struct RawCity {
    segments: Vec<RawSegment>,
    intersections: Vec<Intersection>,
    #[serde(default)]
    crossings: Vec<RawCrossing>,
    #[serde(default, rename = "crossingNodes")]
    crossing_nodes: Vec<(f64, f64, String)>,
    #[serde(default)]
    continental: Vec<f64>,
}

#[derive(Default)]
pub struct StreetCity {
    pub segments: Vec<Segment>,
    pub intersections: Vec<Intersection>,
    /// OSM crossing ways (points, crossing tag), for crossing evidence.
    pub crossings: Vec<(Vec<[f64; 2]>, String)>,
    /// streetPoints crossing nodes (position, attr code).
    pub crossing_nodes: Vec<([f64; 2], String)>,
    /// DataSF continental-crosswalk junction points.
    pub continental: Vec<[f64; 2]>,
}

fn crossings_of(c: Vec<RawCrossing>) -> Vec<(Vec<[f64; 2]>, String)> {
    c.into_iter().map(|w| (w.p.chunks_exact(2).map(|q| [q[0], q[1]]).collect(), w.c)).collect()
}

fn oneway_string(v: &Option<Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

fn convert(r: RawSegment) -> Segment {
    let points = r.p.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let z = |v: Option<f64>| v.unwrap_or(0.0);
    Segment {
        key: r.k,
        id: r.id,
        street_name: r.n,
        street_id: r.sid,
        highway: r.hw.to_ascii_lowercase(),
        width: r.w.unwrap_or(f64::NAN),
        lanes: r.ln,
        oneway: oneway_string(&r.ow),
        sidewalk_w: r.sw,
        sidewalk_left: r.sl,
        sidewalk_right: r.sr,
        points,
        separated: r.sep != 0,
        lane_layout: r.ll.map(|l| {
            l.into_iter()
                .map(|(dir, role, w, lat, m)| Lane { dir, role, width: w.unwrap_or(0.0), lateral: lat.unwrap_or(0.0), motor: m != 0 })
                .collect()
        }),
        parking: [z(r.pl), z(r.pr)],
        cycle: [z(r.cl), z(r.cr)],
        cycle_kerbside: [r.ckl != 0, r.ckr != 0],
        cycle_buffer: [z(r.cbl), z(r.cbr)],
        shoulder: [z(r.shl), z(r.shr)],
        median: z(r.med),
        street_type: r.st,
        maxspeed_kmh: r.kmh,
        maxspeed: r.ms,
        right_of_way: r.row,
        pedestrian_eligible: r.ped != 0,
    }
}

#[derive(Deserialize)]
struct ObservedWidth {
    axis: Option<Vec<[f64; 2]>>,
    w: f64,
    base: f64,
}

#[derive(Deserialize)]
struct ParkWidths {
    version: u32,
    motor: std::collections::HashMap<String, ObservedWidth>,
}

fn apply_park_widths(city: &mut StreetCity, path: &Path) -> Result<()> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut survey: ParkWidths = serde_json::from_reader(GzDecoder::new(file).take(16 * 1024 * 1024))?;
    anyhow::ensure!(survey.version == 1 && !survey.motor.is_empty(), "invalid park width survey");
    for street in &mut city.segments {
        if let Some(observed) = survey.motor.remove(street.seed()) {
            anyhow::ensure!(observed.w.is_finite() && observed.w > 0.0 &&
                (observed.base - street.width).abs() < 0.001, "park width disagrees with street plan at {}", street.seed());
            if let Some(axis) = observed.axis {
                anyhow::ensure!(
                    axis.len() >= 2 && axis.iter().flatten().all(|q| q.is_finite())
                        && axis.first() == street.points.first() && axis.last() == street.points.last(),
                    "invalid surveyed axis at {}", street.seed()
                );
                street.points = axis;
            }
            street.width = observed.w;
        }
    }
    anyhow::ensure!(survey.motor.is_empty(), "park survey refers to unknown street segments");
    Ok(())
}

#[test]
fn chinatown_grant_bend_preserves_the_street_contract() -> Result<()> {
    use eo_data::street_survey::{GRANT_GATE, GRANT_NORTH};
    let mut c = StreetCity::load_gz(&eo_data::native_dir().join("eo-street/data/street-city.json.gz"))?;
    let i = c.segments.iter().position(|s| s.key.as_deref() == Some("sf-street-1041351160:0")).unwrap();
    let before = c.segments[i].clone();
    c.restore_grant_bend();
    c.restore_grant_bend();
    let after = &c.segments[i];
    assert_eq!(after.points, [before.points[0], GRANT_GATE, GRANT_NORTH]);
    assert_eq!(before.points.last(), after.points.last());
    assert_eq!((after.width, after.sidewalk_left, after.sidewalk_right), (before.width, before.sidewalk_left, before.sidewalk_right));
    Ok(())
}

impl StreetCity {
    // Keep the junction's snapped endpoints, its lanes and all widths.
    // A straight chord here drops the gate's west column into the road.
    fn restore_grant_bend(&mut self) {
        use eo_data::street_survey::{GRANT_GATE, GRANT_NORTH};
        if let Some(seg) = self.segments.iter_mut().find(|s| s.key.as_deref() == Some("sf-street-1041351160:0"))
            && seg.points.len() == 2 && seg.points[1] == GRANT_NORTH
        {
            seg.points.insert(1, GRANT_GATE);
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let raw: RawCity = serde_json::from_slice(bytes)?;
        Ok(Self {
            segments: raw.segments.into_iter().map(convert).collect(),
            intersections: raw.intersections,
            crossings: crossings_of(raw.crossings),
            crossing_nodes: raw.crossing_nodes.into_iter().map(|(x, z, a)| ([x, z], a)).collect(),
            continental: raw.continental.chunks_exact(2).map(|q| [q[0], q[1]]).collect(),
        })
    }

    pub fn load_gz(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut out = Vec::with_capacity(raw.len() * 8);
        GzDecoder::new(&raw[..]).read_to_end(&mut out).with_context(|| format!("gunzip {}", path.display()))?;
        Self::from_json(&out)
    }

    /// The exported whole-city contract shipped beside this crate, with the
    /// road directions the OSM table corrects (`apply_way_traffic`) unless
    /// `--no-osm-way-tags` turned it off.
    pub fn load() -> Result<Self> {
        Self::load_with(eo_data::way_traffic::WayTraffic::active())
    }

    /// `load` with the way table given (None: the exporter's own directions),
    /// for a caller that must not read or set the process-wide switch.
    pub fn load_with(table: Option<&eo_data::way_traffic::WayTraffic>) -> Result<Self> {
        Self::load_with_options(table, false)
    }

    /// `load`, installing the optional observed carriageway totals before the common plan scale.
    /// Lane, parking and sidewalk designations remain those of the street contract.
    pub fn load_with_park_widths(surveyed: bool) -> Result<Self> {
        Self::load_with_options(eo_data::way_traffic::WayTraffic::active(), surveyed)
    }

    /// The way table (None: the exporter's own directions) and, if `surveyed`,
    /// the park's observed carriageway totals.
    fn load_with_options(table: Option<&eo_data::way_traffic::WayTraffic>, surveyed: bool) -> Result<Self> {
        let mut c = Self::load_gz(&eo_data::native_dir().join("eo-street/data/street-city.json.gz"))?;
        if !std::env::args_os().any(|arg| arg == "--no-chinatown") {
            c.restore_grant_bend();
        }
        if let Some(table) = table {
            c.apply_way_traffic(table);
        }
        // A leaf shares the fixed approach's cross-section and lane layout.
        // Its own way and centreline preserve the actual hinge-to-hinge run.
        for span in eo_data::movable_spans::spans() {
            let way = span.road.id.key();
            let sid = format!("sf-street-{way}");
            if c.segments.iter().any(|r| r.street_id.as_deref() == Some(&sid)) { continue; }
            let reference = format!("sf-street-{}", span.approach);
            let Some(source) = c.segments.iter().find(|r| r.street_id.as_deref() == Some(&reference)) else { continue };
            let mut leaf = source.clone();
            leaf.id = format!("movable-span-{way}");
            leaf.key = Some(format!("span-{way}:0"));
            leaf.street_id = Some(sid);
            leaf.points = span.road.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            c.segments.push(leaf);
        }
        if surveyed {
            let path = eo_data::DataPaths::discover()?.repo_root.join("public/data/sf/golden-gate-park-widths.json.gz");
            apply_park_widths(&mut c, &path)?;
        }
        c.apply_ground_scale();
        if crate::options::survey_parking() {
            let n = c.apply_parking_survey();
            eprintln!("survey parking: {n} kerbside bike lane sides given the parking lane the city's regulations and meters show");
        }
        Ok(c)
    }

    /// (eo-data `way_traffic`) The segments of the ways whose direction the
    /// OSM table changes take its direction (`ow`, in the segment's own point
    /// order) and each layout lane's direction and role. The exporter drew
    /// 292 ways the wrong way round, as the packed city has them; the drawn
    /// arrows, centre lines and paved traffic lanes follow `oneway` and the
    /// lane directions. A row whose layout length differs from the segment's
    /// is skipped and reported. Returns the segments changed.
    pub fn apply_way_traffic(&mut self, table: &eo_data::way_traffic::WayTraffic) -> usize {
        let (mut changed, mut skipped) = (0, 0);
        for seg in &mut self.segments {
            let Some(row) = seg.key.as_deref().and_then(|k| table.segment(k)) else { continue };
            if seg.lane_layout.as_ref().map_or(0, Vec::len) != row.ll.len() {
                skipped += 1;
                continue;
            }
            seg.oneway = row.ow.clone();
            for (lane, (dir, role)) in seg.lane_layout.iter_mut().flatten().zip(&row.ll) {
                lane.dir = *dir;
                lane.role = role.clone();
            }
            changed += 1;
        }
        if skipped > 0 {
            eprintln!("way traffic: {skipped} drawn segment rows skipped (lane layout length differs)");
        }
        changed
    }

    /// (`--survey-parking`) Each kerbside bike lane's side drawn with no
    /// parking lane where the city's survey (eo-data `street_survey`: parking
    /// regulations and meters, DataSF / SFMTA) shows cars park along it: at
    /// least `SURVEY_PARKING_ALLOWED` of the kerb under regulations that allow
    /// parking, or meters for `SURVEY_PARKING_METERED` of its stalls
    /// (`caMetric('parking-stall-desirable-size')`), and no more than half of
    /// it under a ban. The lane given is the other side's parking lane, else
    /// `caMetric('parking-space-marking-layout').laneWidth`; the carriageway
    /// widens by it, the travel lanes move off that side by half of it and
    /// each footway narrows by half of it (the building line held), never
    /// under `caMetric('sidewalk-throughway-zone-sf').default`. The segments
    /// are already on the scaled plan; the survey is not. Returns the sides given one.
    pub fn apply_parking_survey(&mut self) -> usize {
        let Ok(paths) = eo_data::DataPaths::discover() else { return 0 };
        let (survey, ca) = match (eo_data::street_survey::StreetSurvey::load(&paths), eo_data::CaStandards::load(&paths)) {
            (Ok(s), Ok(c)) => (s, c),
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("survey parking: {e:#}; parking as before");
                return 0;
            }
        };
        let (Ok(lane_w), Ok(stall), Ok(through)) = (
            ca.metric_key("parking-space-marking-layout", "laneWidth"),
            ca.metric_key("parking-stall-desirable-size", "length"),
            ca.metric_key("sidewalk-throughway-zone-sf", "default"),
        ) else {
            eprintln!("survey parking: a parking or sidewalk standard is missing; parking as before");
            return 0;
        };
        let s = eo_data::groundscale::scale();
        let mut n = 0;
        for g in &mut self.segments {
            for k in 0..2 {
                if !(g.cycle_kerbside[k] && g.cycle[k] > 0.0 && g.parking[k] <= 0.0) {
                    continue;
                }
                let line: Vec<[f64; 2]> = g.points.iter().map(|p| [p[0] / s, p[1] / s]).collect();
                let len: f64 = line.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
                if len < 2.0 * stall {
                    continue;
                }
                let half = g.width / 2.0 / s;
                let side = if k == 0 { 1.0 } else { -1.0 };
                let (ok, banned, meters) = survey.parking_along(&line, side, SURVEY_PARKING_LAT_MIN * half, half + SURVEY_PARKING_REACH_M);
                let parks = (ok >= SURVEY_PARKING_ALLOWED * len || meters as f64 >= SURVEY_PARKING_METERED * len / stall) && banned <= 0.5 * len;
                if !parks {
                    continue;
                }
                let p = if g.parking[1 - k] > 0.0 { g.parking[1 - k] } else { lane_w * s };
                let walk = |w: Option<f64>| w.or(g.sidewalk_w);
                let (wl, wr) = (walk(g.sidewalk_left), walk(g.sidewalk_right));
                if [wl, wr].iter().any(|w| w.is_some_and(|w| w - p / 2.0 < through * s)) {
                    continue;
                }
                g.width += p;
                g.parking[k] = p;
                g.sidewalk_left = wl.map(|w| w - p / 2.0);
                g.sidewalk_right = wr.map(|w| w - p / 2.0);
                g.sidewalk_w = g.sidewalk_w.map(|w| w - p / 2.0);
                if let Some(l) = g.lane_layout.as_mut() {
                    // lateral = -u; the parking takes the +u side for k = 0
                    for lane in l {
                        lane.lateral += side * p / 2.0;
                    }
                }
                n += 1;
            }
        }
        n
    }

    /// groundscale (the street size, 1.25 by default): the street plan scaled
    /// horizontally about the map origin: centrelines, nodes, crossing evidence
    /// and every cross-section width (carriageway, lanes, parking, cycle,
    /// buffers, shoulders, median, footways, right of way). The standards'
    /// own values (kerb height, paint widths, ramp slopes) are not touched.
    pub fn apply_ground_scale(&mut self) {
        let s = eo_data::groundscale::scale();
        if s == 1.0 {
            return;
        }
        let m = |v: &mut Option<f64>| {
            if let Some(x) = v.as_mut() {
                *x *= s;
            }
        };
        for g in &mut self.segments {
            eo_data::groundscale::scale_points(&mut g.points);
            g.width *= s;
            m(&mut g.sidewalk_w);
            m(&mut g.sidewalk_left);
            m(&mut g.sidewalk_right);
            m(&mut g.right_of_way);
            if let Some(l) = g.lane_layout.as_mut() {
                for lane in l {
                    lane.width *= s;
                    lane.lateral *= s;
                }
            }
            for k in 0..2 {
                g.parking[k] *= s;
                g.cycle[k] *= s;
                g.cycle_buffer[k] *= s;
                g.shoulder[k] *= s;
            }
            g.median *= s;
        }
        for i in &mut self.intersections {
            i.x *= s;
            i.z *= s;
        }
        for (pts, _) in &mut self.crossings {
            eo_data::groundscale::scale_points(pts);
        }
        for (p, _) in &mut self.crossing_nodes {
            p[0] *= s;
            p[1] *= s;
        }
        eo_data::groundscale::scale_points(&mut self.continental);
    }

    /// Build from already-parsed compact records (the oracle windows carry the same shape).
    pub fn from_values(segments: &Value, intersections: &Value) -> Result<Self> {
        let segs: Vec<RawSegment> = serde_json::from_value(segments.clone())?;
        let ints: Vec<Intersection> = serde_json::from_value(intersections.clone())?;
        Ok(Self { segments: segs.into_iter().map(convert).collect(), intersections: ints, crossings: vec![], crossing_nodes: vec![], continental: vec![] })
    }

    /// An oracle window (its crossings and crossing nodes) with the city-wide continental list.
    pub fn from_window(w: &Value, continental: &[[f64; 2]]) -> Result<Self> {
        let mut c = Self::from_values(&w["segments"], &w["intersections"])?;
        let ways: Vec<RawCrossing> = serde_json::from_value(w["crossings"].clone()).unwrap_or_default();
        c.crossings = crossings_of(ways);
        let nodes: Vec<(f64, f64, String)> = serde_json::from_value(w["crossingNodes"].clone()).unwrap_or_default();
        c.crossing_nodes = nodes.into_iter().map(|(x, z, a)| ([x, z], a)).collect();
        c.continental = continental.to_vec();
        Ok(c)
    }
}

/// (`--survey-parking`) A kerb side parks where at least this share of it is
/// under regulations that allow parking, or where meters stand for this share
/// of its stalls; the survey's points are read this far in from the kerb (a
/// share of the half width) to this far past it (m, the footway where meters
/// stand). INFERRED.
pub const SURVEY_PARKING_ALLOWED: f64 = 0.35;
pub const SURVEY_PARKING_METERED: f64 = 0.4;
pub const SURVEY_PARKING_LAT_MIN: f64 = 0.4;
pub const SURVEY_PARKING_REACH_M: f64 = 8.0;

#[cfg(test)]
mod park_width_tests {
    use super::*;

    #[test]
    fn surveyed_mlk_carriageway_scales_with_the_shared_street_plan() {
        let scale = eo_data::groundscale::scale();
        let mut baseline = None;
        for corrected in [false, true] {
            let city = StreetCity::load_with_park_widths(corrected).unwrap();
            let street = city.segments.iter().find(|s| s.seed() == "sf-street-137812985:1").unwrap();
            let width = street.width / scale;
            assert!((width - if corrected { 12.45 } else { 10.98 }).abs() < 0.10, "{width}");
            if corrected {
                let normal = [-0.18555070, 0.98263469];
                let offset = ((street.points[1][0] - street.points[0][0]) * normal[0]
                    + (street.points[1][1] - street.points[0][1]) * normal[1]) / scale;
                assert!((offset + 0.805).abs() < 0.15, "{offset}");
            }
            let allocation = (street.parking, street.cycle, street.sidewalk_left, street.sidewalk_right,
                street.lane_layout.as_ref().unwrap().iter().map(|l| (l.width, l.lateral, l.motor)).collect::<Vec<_>>());
            if let Some(original) = &baseline {
                assert_eq!(original, &allocation);
            } else {
                baseline = Some(allocation);
            }
        }
    }
}
