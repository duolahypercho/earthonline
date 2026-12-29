//! Offline diagnostic after the last live-network check. The original
//! corridor export and its raw A* control are read-only.
use super::{
    Band, FootTransition, Layer, Network, Point, STRIDE, StreetWorld, Survey, WIDTH, at,
    crossing_legal, distance, find_footway_route, nearest_footway, painted_bands, polyline,
};
use anyhow::{Context, Result};
use eo_sim::{
    TileKey,
    geom::{at_arc, project_arc},
    network::{NONE, TILE_M},
    routing::FootwayPoint,
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

const BUDGET: usize = 64_000;
const MAX_ANCHORS: usize = 4;
const MAX_METRES: f64 = 2_500.;
const MAX_SEARCHES: usize = 8;
const MAX_WAYS: usize = 12_000;
const MAX_TILES: usize = 128;

fn sample<'a>(net: &'a Network, street: &'a StreetWorld, bands: &'a [Band]) -> Survey<'a> {
    Survey {
        net,
        street,
        bands,
        track: vec![],
        spans: vec![],
        failures: [0; 8],
        metres: 0.,
        max_step: 0.,
        max_grade: 0.,
        crossings: 0,
        painted: 0,
    }
}

fn summary(probe: &Survey<'_>) -> Value {
    let first = probe.track.iter().position(|x| x.4 != 0);
    json!({"samples":probe.track.len(),"metres":probe.metres,
        "first_bad": first,"first_failure":first.map(|i|probe.track[i]),
        "failures":probe.failures,"max_step_m":probe.max_step,"max_grade":probe.max_grade,
        "painted":probe.painted,"crossings":probe.crossings})
}

fn valid(probe: &Survey<'_>) -> bool {
    !probe.track.is_empty() && probe.failures == [0; 8] && probe.crossings == probe.painted
}

// A strip alone misses the end caps of a standing body. Check spokes on
// the pavement at the actual address, its anchor and each corner.
fn stance(probe: &mut Survey<'_>, p: Point) {
    for i in 0..8 {
        let angle = std::f64::consts::TAU * (i as f64) / 8.;
        let q = [p[0] + WIDTH * angle.cos(), p[1] + WIDTH * angle.sin()];
        let (y, layer, flags) = probe.probe(q, p, None);
        for (k, count) in probe.failures.iter_mut().enumerate() {
            *count += usize::from(flags & (1 << k) != 0);
        }
        probe
            .track
            .push((q[0], y, q[1], layer, flags, if flags == 0 { 0 } else { 8 }));
    }
    let (y, layer, mut flags) = probe.probe(p, p, None);
    if probe
        .street
        .buildings
        .push_outside(p[0], p[1], WIDTH)
        .is_some()
    {
        flags |= super::BUILDING;
    }
    for (k, count) in probe.failures.iter_mut().enumerate() {
        *count += usize::from(flags & (1 << k) != 0);
    }
    probe
        .track
        .push((p[0], y, p[1], layer, flags, if flags == 0 { 0 } else { 8 }));
}

fn link(
    net: &Network,
    street: &StreetWorld,
    address: Point,
    anchor: FootwayPoint,
) -> (bool, Value) {
    let mut probe = sample(net, street, &[]);
    stance(&mut probe, address);
    probe.segment(address, anchor.pos, None);
    stance(&mut probe, anchor.pos);
    let ok = valid(&probe);
    let mut report = summary(&probe);
    report["way"] = json!(anchor.footway);
    report["arc"] = json!(anchor.arc);
    report["point"] = json!(anchor.pos);
    report["gap_m"] = json!(distance(address, anchor.pos));
    report["supported"] = json!(ok);
    report["cap_rows"] = json!(9);
    report["track"] = json!(probe.track);
    (ok, report)
}

fn raw(net: &Network, street: &StreetWorld, address: Point, radius: f64) -> Value {
    let mut report = json!({"address":address,"radius_m":radius,
        "tile_loaded":net.tiles.contains_key(&TileKey::of(address[0],address[1]))});
    if let Some(anchor) = nearest_footway(net, address, radius) {
        report["nearest"] = link(net, street, address, anchor).1;
    }
    report
}

fn projection(net: &Network, id: u32, p: Point, radius: f64) -> Option<FootwayPoint> {
    let way = &net.footways[id as usize];
    if !way.routable || way.pts.len() < 2 || way.length <= 0.1 || way.activity.deck_height_m > 0.05
    {
        return None;
    }
    let (arc, _) = project_arc(&way.pts, &way.cum, p);
    let lo = way.ends[0].kerb_trim.max(0.);
    let hi = way.length - way.ends[1].kerb_trim.max(0.);
    if lo >= hi || arc < lo || arc > hi {
        return None;
    }
    let (x, z, ..) = at_arc(&way.pts, &way.cum, arc);
    let dist = distance(p, [x, z]);
    (dist <= radius).then_some(FootwayPoint {
        footway: id,
        arc,
        pos: [x, z],
        dist,
    })
}

fn anchors(
    net: &Network,
    street: &StreetWorld,
    p: Point,
    radius: f64,
) -> (Vec<FootwayPoint>, Value) {
    let nearest = nearest_footway(net, p, radius)
        .filter(|n| net.footways[n.footway as usize].activity.deck_height_m <= 0.05);
    let mut options = net
        .alive_footways()
        .filter_map(|id| projection(net, id, p, radius))
        .filter(|a| nearest.is_none_or(|n| n.footway != a.footway))
        .collect::<Vec<_>>();
    options.sort_by(|a, b| a.dist.total_cmp(&b.dist).then(a.footway.cmp(&b.footway)));
    let offered = options.len() + usize::from(nearest.is_some());
    let mut supported = Vec::new();
    let mut tried = Vec::new();
    for a in nearest.into_iter().chain(options).take(MAX_ANCHORS) {
        let (ok, mut report) = link(net, street, p, a);
        report["ends"] = json!([0, 1].map(|end| bank(net, street, a, end)));
        tried.push(report);
        if ok {
            supported.push(a);
        }
    }
    (
        supported,
        json!({"address":p,"offered":offered,"tested":tried}),
    )
}

fn bank(net: &Network, street: &StreetWorld, a: FootwayPoint, end: usize) -> Value {
    let way = &net.footways[a.footway as usize];
    let edge = &way.ends[end];
    let trim = if end == 0 {
        edge.kerb_trim
    } else {
        way.length - edge.kerb_trim
    };
    let (x, z, ..) = at_arc(&way.pts, &way.cum, trim);
    let step = eo_sim::routing::FootStep {
        footway: a.footway,
        enter_arc: a.arc,
        exit_arc: trim,
        dir: if trim >= a.arc { 1 } else { -1 },
        transition: FootTransition::Start,
        enter_end: 2,
        exit_end: end as u8,
    };
    let mut probe = sample(net, street, &[]);
    for pair in polyline(net, &step).windows(2) {
        probe.segment(pair[0], pair[1], None);
    }
    stance(&mut probe, [x, z]);
    let node = net.foot_nodes.get(edge.node as usize);
    let far = way.cross[end];
    let legal = crossing_legal(net, a.footway, end as u8);
    json!({"end":end,"nominal_trim_arc":trim,"nominal_trim_point":[x,z],
        "node":node.map(|n|&n.key),"node_pos":node.map(|n|n.pos),
        "incident_ends":node.map(|n|&n.ends),"signal":node.and_then(|n|(n.signal!=NONE).then_some(n.signal)),
        "opposite":(far!=NONE).then_some(far),"no_crossing":edge.no_crossing,"zebra_only":edge.zebra_only,
        "legal_crossing":legal,"nominal_approach":summary(&probe)})
}

fn band_frame(q: &Band) -> Option<(Point, Point)> {
    let mid = [0, 1].map(|i| q.iter().map(|p| p[i]).sum::<f64>() / 4.);
    let len = distance(q[0], q[1]);
    (len > 0.01).then(|| (mid, [0, 1].map(|i| (q[1][i] - q[0][i]) / len)))
}

fn prepare(net: &mut Network, street: &Arc<StreetWorld>, bands: &[Band]) -> Result<Value> {
    let map = Arc::make_mut(net.walk_map.as_mut().context("no walk map")?);
    let surface = Arc::clone(street);
    let sidewalk = move |[x, z]: Point| {
        matches!(
            surface.paved_layer_at(x, z),
            Some(Layer::Sidewalk | Layer::Ramp)
        )
    };
    map.sidewalk = Some(Arc::new(sidewalk.clone()));
    let seams = net.survey_sidewalk_seams(sidewalk);
    let narrow = net.survey_narrow_walks();
    let frames = bands.iter().filter_map(band_frame).collect::<Vec<_>>();
    let painted =
        net.survey_painted_crossings(&frames, |[x, z]| match street.paved_layer_at(x, z) {
            Some(Layer::Ramp) => Some(true),
            Some(Layer::Sidewalk) => Some(false),
            Some(Layer::Carriageway) if street.only_carriageway_at(x, z) => Some(false),
            _ => None,
        });
    net.begin_stationary_walks(false);
    Ok(
        json!({"sidewalk_seams":seams,"narrow_stops":narrow,"painted_crossings":painted,
        "local_bands":bands.len()}),
    )
}

fn trace(
    net: &Network,
    street: &StreetWorld,
    bands: &[Band],
    from: FootwayPoint,
    to: FootwayPoint,
) -> Value {
    let before = net.stationary_walk_counts()[3];
    let path = find_footway_route(net, from.footway, from.arc, to.footway, to.arc, BUDGET);
    let expanded = net.stationary_walk_counts()[3] - before;
    let mut result = json!({"from_way":from.footway,"from_arc":from.arc,
        "to_way":to.footway,"to_arc":to.arc,"expanded":expanded});
    let Some(path) = path else {
        result["status"] = json!(if expanded > BUDGET as u64 {
            "budget"
        } else {
            "exhausted"
        });
        return result;
    };
    let Some(first) = path.steps.first() else {
        result["status"] = json!("empty");
        return result;
    };
    let last = path.steps.last().unwrap();
    if distance(at(net, first, first.enter_arc), from.pos) > 0.001
        || distance(at(net, last, last.exit_arc), to.pos) > 0.001
    {
        result["status"] = json!("anchor_clamped");
        return result;
    }
    let length = path
        .steps
        .iter()
        .map(|s| (s.exit_arc - s.enter_arc).abs())
        .sum::<f64>()
        + path
            .steps
            .windows(2)
            .map(|pair| {
                distance(
                    at(net, &pair[0], pair[0].exit_arc),
                    at(net, &pair[1], pair[1].enter_arc),
                )
            })
            .sum::<f64>();
    result["graph_metres"] = json!(length);
    if length > MAX_METRES || !length.is_finite() {
        result["status"] = json!("length_limit");
        return result;
    }
    let mut probe = sample(net, street, bands);
    let mut previous: Option<&eo_sim::routing::FootStep> = None;
    for step in &path.steps {
        let points = polyline(net, step);
        if let Some(prev) = previous {
            if step.transition == FootTransition::Corner {
                let begin = probe.track.len();
                stance(&mut probe, at(net, prev, prev.exit_arc));
                stance(&mut probe, points[0]);
                probe
                    .spans
                    .push(json!({"kind":"corner_caps","from":prev.footway,
                    "to":step.footway,"start":begin,"end":probe.track.len()}));
            }
            probe.connection(at(net, prev, prev.exit_arc), points[0], prev, step);
        }
        let begin = probe.track.len();
        for pair in points.windows(2) {
            probe.segment(pair[0], pair[1], None);
        }
        probe.spans.push(
            json!({"kind":"footway","way":step.footway,"enter":step.enter_arc,"exit":step.exit_arc,
            "start":begin,"end":probe.track.len()}),
        );
        if points.len() > 2 {
            let begin = probe.track.len();
            for &point in &points[1..points.len() - 1] {
                stance(&mut probe, point);
            }
            probe
                .spans
                .push(json!({"kind":"bend_caps","way":step.footway,
                "start":begin,"end":probe.track.len()}));
        }
        previous = Some(step);
    }
    let supported = valid(&probe);
    let failure = probe.spans.iter().find(|span| {
        let start = span["start"].as_u64().unwrap() as usize;
        let end = span["end"].as_u64().unwrap() as usize;
        probe.track[start..end].iter().any(|r| r.4 != 0)
            || (span["kind"] == "cross" && span["painted"] != true)
    });
    result["status"] = json!(if supported {
        "supported_chords"
    } else {
        "failed_geometry"
    });
    result["summary"] = summary(&probe);
    result["first_bad_span"] = json!(failure);
    result["spans"] = json!(probe.spans);
    if supported {
        result["track"] = json!(probe.track);
    }
    result
}

fn routes(
    net: &Network,
    street: &StreetWorld,
    bands: &[Band],
    origins: &[FootwayPoint],
    dest: &[FootwayPoint],
) -> Value {
    let mut attempts = Vec::new();
    for (a, b) in origins
        .iter()
        .flat_map(|a| dest.iter().map(move |b| (*a, *b)))
        .take(MAX_SEARCHES)
    {
        let result = trace(net, street, bands, a, b);
        let ok = result["status"] == "supported_chords";
        attempts.push(result);
        if ok {
            break;
        }
    }
    json!({"pairs":origins.len()*dest.len(),"attempts":attempts})
}

pub(in super::super) fn links(
    dir: &Path,
    net: &mut Network,
    street: &Arc<StreetWorld>,
    home: Point,
    work: Point,
    outside: Point,
) -> Result<()> {
    let mut tiles = net.tiles.keys().map(|k| [k.x, k.z]).collect::<Vec<_>>();
    tiles.sort_unstable();
    let mut report = json!({"raw":{"home":raw(net,street,home,16.),"work":raw(net,street,work,16.),
        "cafe":raw(net,street,outside,6.)},"tiles":tiles,"tile_m":TILE_M,
        "ways":net.footways.len(),"stride_m":STRIDE,"half_width_m":WIDTH,
        "limits":{"anchors":MAX_ANCHORS,"searches_per_origin":MAX_SEARCHES,"expansions":BUDGET,
            "max_m":MAX_METRES,"tiles":MAX_TILES,"ways":MAX_WAYS},
        "scope":"Additional stationary survey. See corridor.json for row and flag layout. Cap spans contain eight perimeter probes and a center per stance; these are not route points. Address links and nominal bank probes are independent. Chords are sampled, not replayed; no claim about signals, moving traffic, props or resident arrival."});
    if net.tiles.len() > MAX_TILES || net.footways.len() > MAX_WAYS {
        report["status"] = json!("district_limit");
    } else {
        let bands = painted_bands(street, |[x, z]| net.tiles_near(x, z, 36.).next().is_some())
            .into_iter()
            .filter(|q| {
                band_frame(q).is_some_and(|([x, z], _)| net.tiles.contains_key(&TileKey::of(x, z)))
            })
            .collect::<Vec<_>>();
        report["survey"] = prepare(net, street, &bands)?;
        let (a, h) = anchors(net, street, home, 16.);
        let (b, w) = anchors(net, street, work, 16.);
        let (c, d) = anchors(net, street, outside, 6.);
        report["strict"] = json!({"home":h,"work":w,"cafe":d});
        report["home"] = routes(net, street, &bands, &a, &c);
        report["work"] = routes(net, street, &bands, &b, &c);
        net.end_stationary_walks();
    }
    let mut out = BufWriter::new(File::create_new(dir.join("links.json"))?);
    serde_json::to_writer(&mut out, &report)?;
    out.flush()?;
    Ok(())
}
