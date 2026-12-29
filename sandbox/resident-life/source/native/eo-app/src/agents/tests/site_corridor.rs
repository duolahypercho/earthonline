//! Installed street survey. The only route is the network's original A*.
//! Chords between banks, corners and address anchors are measured separately.
#[path = "site_corridor/links.rs"]
mod links;
use anyhow::{Result, ensure};
use eo_sim::{
    Network,
    geom::at_arc,
    routing::{FootStep, FootTransition, crossing_legal, find_footway_route, nearest_footway},
};
use eo_street::{Layer, StreetWorld};
pub(super) use links::links;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

type Point = [f64; 2];
type Band = [Point; 4];
const STRIDE: f64 = 0.12;
const WIDTH: f64 = 0.30;
const BUILDING: u16 = 1;
const BARRIER: u16 = 2;
const SUPPORT: u16 = 4;
const HEIGHT: u16 = 8;
const ROAD: u16 = 16;
const STEP: u16 = 32;
const WIDTH_FAIL: u16 = 64;
const WALK_MAP: u16 = 128;

fn distance(a: Point, b: Point) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

fn at(net: &Network, step: &FootStep, arc: f64) -> Point {
    let way = &net.footways[step.footway as usize];
    let (x, z, ..) = at_arc(&way.pts, &way.cum, arc);
    [x, z]
}

/// Include every original bend in the traversed arc, even on reversed ways.
fn polyline(net: &Network, step: &FootStep) -> Vec<Point> {
    let way = &net.footways[step.footway as usize];
    let (a, b) = (step.enter_arc, step.exit_arc);
    let mut points = vec![at(net, step, a.min(b))];
    points.extend(
        way.cum
            .iter()
            .zip(&way.pts)
            .filter(|(s, _)| a.min(b) < **s && **s < a.max(b))
            .map(|(_, &p)| p),
    );
    points.push(at(net, step, a.max(b)));
    if a > b {
        points.reverse();
    }
    points
}

fn painted_bands(street: &StreetWorld, include: impl Fn(Point) -> bool) -> Vec<Band> {
    let mut bands = Vec::new();
    for node in &street.plan.nodes {
        if !include(node.position) {
            continue;
        }
        for app in &node.approaches {
            let entry = &street.plan.entries[app.entry];
            if entry.structure_leg.is_some() {
                continue;
            }
            let Some([lo, hi]) = street.painted_crossing_band(node, app) else {
                continue;
            };
            let frame = |s| entry.frame(if app.at_start { s } else { entry.length - s }, false);
            let (a, b) = (frame(lo), frame(hi));
            bands.push([
                a.at(-app.half),
                a.at(app.half),
                b.at(app.half),
                b.at(-app.half),
            ]);
        }
    }
    bands
}

// A paint centre nearby is not enough. Require the sample to be inside
// the actual approach's planned band, on either orientation of its quad.
fn inside(band: &Band, p: Point) -> bool {
    let side = |i: usize| {
        let (a, b) = (band[i], band[(i + 1) % 4]);
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    (0..4).all(|i| side(i) >= 0.) || (0..4).all(|i| side(i) <= 0.)
}

// One row per longitudinal sample. Only centre XYZ is emitted. The flags
// include both edges and internal width probes; failed probes are retained.
type Row = (f64, Option<f64>, f64, u8, u16, u8);
struct Survey<'a> {
    net: &'a Network,
    street: &'a StreetWorld,
    bands: &'a [Band],
    track: Vec<Row>,
    spans: Vec<Value>,
    failures: [usize; 8],
    metres: f64,
    max_step: f64,
    max_grade: f64,
    crossings: usize,
    painted: usize,
}

impl Survey<'_> {
    fn probe(&self, p: Point, previous: Point, crossing: Option<&Band>) -> (Option<f64>, u8, u16) {
        let [x, z] = p;
        let street = self.street;
        let layer = street.paved_layer_at(x, z);
        let y = street.walker_surface_at(x, z);
        let mut flags = 0;
        if street.buildings.contains(x, z) {
            flags |= BUILDING;
        }
        if let Some(map) = self.net.walk_map.as_ref() {
            if !map.clear(previous, p) || map.blocked.as_ref().is_some_and(|f| f(p)) {
                flags |= BARRIER;
            }
            if layer != Some(Layer::Carriageway)
                && (map.pavement.as_ref().is_none_or(|f| !f(p))
                    || map.sidewalk.as_ref().is_some_and(|f| !f(p)))
            {
                flags |= WALK_MAP;
            }
        } else {
            flags |= WALK_MAP;
        }
        match layer {
            Some(Layer::Sidewalk | Layer::Ramp) => {}
            Some(Layer::Carriageway)
                if crossing.is_some_and(|band| inside(band, p))
                    && street.only_carriageway_at(x, z) => {}
            Some(Layer::Carriageway) => flags |= ROAD,
            _ => flags |= SUPPORT,
        }
        if !y.is_finite()
            || street
                .paved_hard_at(x, z)
                .is_none_or(|h| (h - y).abs() > 0.015)
            || street
                .cached_paving_sample(x, z)
                .is_none_or(|(k, h)| Some(k) != layer || !h.is_finite() || (h - y).abs() > 0.015)
        {
            flags |= HEIGHT;
        }
        (
            y.is_finite().then_some(y),
            layer.map_or(8, |k| k as u8),
            flags,
        )
    }

    fn segment(&mut self, a: Point, b: Point, crossing: Option<&Band>) {
        let length = distance(a, b);
        if length <= 1e-8 {
            return;
        }
        let n = (length / STRIDE).ceil() as usize;
        let normal = [(a[1] - b[1]) / length, (b[0] - a[0]) / length];
        let mut prior: [Option<f64>; 7] = [None; 7];
        let mut previous = a;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            let mut flags = 0;
            let mut width_mask = 0;
            let mut center = (None, 8);
            for (j, last) in prior.iter_mut().enumerate() {
                let offset = (j as f64 - 3.) * WIDTH / 3.;
                let shift = |q: Point| [q[0] + offset * normal[0], q[1] + offset * normal[1]];
                let (y, layer, mut failure) = self.probe(shift(p), shift(previous), crossing);
                if let (Some(h), Some(old)) = (y, *last) {
                    let step = (h - old).abs();
                    let grade = step / (length / n as f64);
                    self.max_step = self.max_step.max(step);
                    self.max_grade = self.max_grade.max(grade);
                    if step > 0.04 || grade > 0.35 {
                        failure |= STEP;
                    }
                }
                *last = y;
                if j == 3 {
                    center = (y, layer);
                    if self
                        .street
                        .buildings
                        .push_outside(p[0], p[1], WIDTH)
                        .is_some()
                    {
                        failure |= BUILDING;
                    }
                }
                if failure != 0 {
                    width_mask |= 1 << j;
                    if j != 3 {
                        flags |= WIDTH_FAIL;
                    }
                    flags |= failure;
                }
            }
            for (i, count) in self.failures.iter_mut().enumerate() {
                *count += usize::from(flags & (1 << i) != 0);
            }
            self.track
                .push((p[0], center.0, p[1], center.1, flags, width_mask));
            previous = p;
        }
        self.metres += length;
    }

    fn connection(&mut self, a: Point, b: Point, prev: &FootStep, next: &FootStep) {
        let cross = next.transition == FootTransition::Cross;
        let legal = cross
            && prev.exit_end < 2
            && crossing_legal(self.net, prev.footway, prev.exit_end) == Some(next.footway);
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let band = legal
            .then(|| self.bands.iter().find(|q| inside(q, mid)))
            .flatten()
            .copied();
        let start = self.track.len();
        self.segment(a, b, band.as_ref());
        let samples = &self.track[start..];
        let road = samples.iter().any(|r| r.3 == Layer::Carriageway as u8);
        let painted = band.is_some() && road && samples.iter().all(|r| r.4 & ROAD == 0);
        self.crossings += usize::from(cross);
        self.painted += usize::from(painted);
        self.spans.push(json!({
            "kind":if cross {"cross"} else {"corner"}, "from":prev.footway, "to":next.footway,
            "start":start, "end":self.track.len(), "metres":distance(a,b),
            "legal_cross":legal, "painted_band":band, "road_seen":road, "painted":painted
        }));
    }
}

fn route(
    net: &Network,
    street: &StreetWorld,
    bands: &[Band],
    origin: Point,
    dest: Point,
) -> Result<Value> {
    let start = nearest_footway(net, origin, 16.);
    let goal = nearest_footway(net, dest, 6.);
    let Some((start, goal)) = start.zip(goal) else {
        return Ok(
            json!({"origin":origin,"dest":dest,"connected":false,"reason":"missing anchor"}),
        );
    };
    let Some(path) =
        find_footway_route(net, start.footway, start.arc, goal.footway, goal.arc, 64000)
    else {
        return Ok(
            json!({"origin":origin,"dest":dest,"connected":false,"reason":"no route",
            "from":start.pos,"to":goal.pos,"from_gap":start.dist,"to_gap":goal.dist}),
        );
    };
    ensure!(!path.steps.is_empty(), "empty footway route");
    let mut survey = Survey {
        net,
        street,
        bands,
        track: Vec::new(),
        spans: Vec::new(),
        failures: [0; 8],
        metres: 0.,
        max_step: 0.,
        max_grade: 0.,
        crossings: 0,
        painted: 0,
    };
    let mut previous: Option<&FootStep> = None;
    for step in &path.steps {
        let points = polyline(net, step);
        ensure!(
            points.iter().flatten().all(|v| v.is_finite()),
            "nonfinite footway"
        );
        if let Some(prev) = previous {
            survey.connection(at(net, prev, prev.exit_arc), points[0], prev, step);
        }
        let start = survey.track.len();
        for pair in points.windows(2) {
            survey.segment(pair[0], pair[1], None);
        }
        survey.spans.push(json!({
            "kind":"footway","way":step.footway,"enter":step.enter_arc,"exit":step.exit_arc,
            "start":start,"end":survey.track.len(),"metres":(step.exit_arc-step.enter_arc).abs()
        }));
        previous = Some(step);
    }
    let first = &path.steps[0];
    let last = path.steps.last().unwrap();
    let from = at(net, first, first.enter_arc);
    let to = at(net, last, last.exit_arc);
    let gaps = [distance(origin, from), distance(to, dest)];
    let mut first_bad = None;
    let mut invalid = 0;
    let mut center_invalid = 0;
    for (i, row) in survey.track.iter().enumerate() {
        if row.4 != 0 {
            first_bad.get_or_insert(i);
            invalid += 1;
            center_invalid += usize::from(row.5 & 8 != 0);
        }
    }
    let supported = !survey.track.is_empty() && invalid == 0 && survey.painted == survey.crossings;
    Ok(json!({
        "origin":origin,"dest":dest,"connected":true,
        "from":from,"to":to,"from_gap":gaps[0],"to_gap":gaps[1],
        "network_cost_m":path.total_length_m,"measured_m":survey.metres,
        "steps":path.steps.len(),"crossings":survey.crossings,"painted_crossings":survey.painted,
        "samples":survey.track.len(),"invalid":invalid,"center_invalid":center_invalid,
        "first_bad":first_bad,"failures":survey.failures,
        "max_step_m":survey.max_step,"max_grade":survey.max_grade,
        "supported":supported,"endpoints_match":gaps.iter().all(|&d| d < 0.001),
        "spans":survey.spans,"track":survey.track
    }))
}

pub(super) fn export(
    dir: &Path,
    net: &Network,
    street: &StreetWorld,
    home: Point,
    work: Point,
    outside: Point,
) -> Result<()> {
    let bands = painted_bands(street, |_| true);
    let home = route(net, street, &bands, home, outside)?;
    let work = route(net, street, &bands, work, outside)?;
    let mut out = BufWriter::new(File::create_new(dir.join("corridor.json"))?);
    serde_json::to_writer(
        &mut out,
        &json!({
            "home":home,"work":work,"step_m":STRIDE,"half_width_m":WIDTH,
            "layout":"[x,y,z,layer,flags,width_mask], null Y if nonfinite. Layer 8 missing. Width mask bits 0..6 at offsets -0.30 to +0.30 m; bit 3 center. Span indices half-open.",
            "flags":["building","barrier","no hard walk support","height mismatch or stacked",
                "road outside painted crossing","step >4cm or slope >35%","off-center failure","walk map"],
            "scope":"Static graph survey. Anchor gaps are not walked. Corner and crossing chords are probes only. No prop, traffic, signal or actual path-following clearance."
        }),
    )?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_band_requires_containment_in_either_orientation() {
        let mut band = [[0., 0.], [0., 4.], [3., 4.], [3., 0.]];
        for _ in 0..2 {
            assert!(inside(&band, [1., 2.]));
            assert!(!inside(&band, [3.01, 2.]));
            assert!(!inside(&band, [1., 4.01]));
            band.reverse();
        }
    }
}
