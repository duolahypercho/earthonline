//! (`--far-car-lights`) The far city's lanes (far_cars.rs): every road of the street network
//! at its class's traffic, on the surface that is drawn: its own deck where `--structures`
//! built one, else the ground out of the water, and the two suspension bridges on their own
//! decks. eo-app hands in the world; the test below holds every lane to the real data.

use crate::far_cars::{FarLane, along_any};

/// How far apart along a road its height is asked, metres.
pub const STEP_M: f64 = 2.5;
/// A mapped road this near a bridge's own lanes is that bridge's road, drawn there already.
pub const BRIDGE_REACH_M: f64 = 30.0;
/// Ground this little over the sea is water: no road is drawn there without a deck.
pub const DRY_M: f64 = 0.5;

/// A road class: vehicles an hour one way in the peak hour, speed m/s, lanes
/// each way when the map gives none. Model values by class, set against the
/// counts the corridor layer uses (agents/corridor.rs: CA-1 5,900 and Marina
/// Boulevard 1,180 vehicles in their peak hours).
fn class(highway: &str) -> Option<(f32, f32, u32)> {
    Some(match highway {
        "motorway" => (6000.0, 22.0, 4),
        "motorway_link" | "trunk_link" => (900.0, 14.0, 1),
        "trunk" => (2400.0, 14.0, 3),
        "primary" => (900.0, 11.0, 2),
        "secondary" => (600.0, 10.0, 2),
        "tertiary" => (350.0, 9.0, 1),
        "primary_link" | "secondary_link" | "tertiary_link" => (250.0, 8.0, 1),
        "residential" | "unclassified" => (90.0, 7.0, 1),
        "living_street" => (20.0, 4.0, 1),
        _ => return None,
    })
}

const LANE_M: f64 = 3.3;
/// The bridges are laid from their decks, not from their map lines.
const BRIDGES: [&str; 3] = ["Golden Gate Bridge", "Bay Bridge", "San Francisco–Oakland Bay Bridge"];
/// US-101 on the Golden Gate: a peak hour of 7,500 over six lanes (Caltrans,
/// agents/corridor.rs `US101_GGB_PEAK_HOUR`).
const GOLDEN_GATE_LANE_VPH: f32 = 1250.0;
/// I-80 on the Bay Bridge, a lane of ten in the peak hour. A model value.
const BAY_BRIDGE_LANE_VPH: f32 = 1500.0;
const BRIDGE_MPS: f32 = 20.0;

/// The lanes of one road line (`points` in map order), at `y` (None: not
/// drawn there, the line is cut).
fn road_lanes(points: &[[f64; 2]], oneway: &str, lanes: Option<f64>, highway: &str, y: &dyn Fn(f64, f64) -> Option<f64>, deck: bool, step_m: f64, out: &mut Vec<FarLane>) {
    let Some((vph, speed, per_way)) = class(highway) else { return };
    if points.len() < 2 {
        return;
    }
    let one = matches!(oneway, "true" | "yes" | "1" | "increasing" | "decreasing");
    let n = lanes.map(|l| if one { l } else { l / 2.0 }).map_or(per_way, |l| (l.round() as u32).clamp(1, 5));
    let directions: &[bool] = if !one { &[false, true] } else if oneway == "decreasing" { &[true] } else { &[false] };
    for &reverse in directions {
        // the height is asked every `STEP_M` along the line, not only at its corners: a long
        // straight way over a hill or a deck's curve ran its chord through or over them
        let mut line: Vec<[f64; 2]> = points.first().copied().into_iter().collect();
        for w in points.windows(2) {
            let n = if step_m > 0.0 { ((w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) / step_m).ceil().max(1.0) as usize } else { 1 };
            line.extend((1..=n).map(|i| [0, 1].map(|k| w[0][k] + (w[1][k] - w[0][k]) * i as f64 / n as f64)));
        }
        if reverse {
            line.reverse();
        }
        for k in 0..n {
            // right-hand traffic: right of a two-way line, spread about a one-way one.
            let off = if one { (f64::from(k) - f64::from(n - 1) / 2.0) * LANE_M } else { (f64::from(k) + 0.5) * LANE_M };
            let mut run: Vec<[f64; 3]> = vec![];
            for i in 0..line.len() {
                let (a, b) = (line[i.saturating_sub(1)], line[(i + 1).min(line.len() - 1)]);
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let l = dx.hypot(dz).max(1e-9);
                let p = [line[i][0] - dz / l * off, line[i][1] + dx / l * off];
                match y(p[0], p[1]) {
                    Some(h) => run.push([p[0], h, p[1]]),
                    None => flush(&mut run, speed, vph / n as f32, deck, out),
                }
            }
            flush(&mut run, speed, vph / n as f32, deck, out);
        }
    }
}

fn flush(run: &mut Vec<[f64; 3]>, speed_mps: f32, peak_vph: f32, deck: bool, out: &mut Vec<FarLane>) {
    if run.len() >= 2 {
        out.push(FarLane { points: std::mem::take(run), speed_mps, peak_vph, deck });
    }
    run.clear();
}

/// Points along a bridge deck from chainage `from` to `to` (travel order).
fn deck_line(from: f64, to: f64, at: impl Fn(f64) -> [f64; 3]) -> Vec<[f64; 3]> {
    let n = ((to - from).abs() / 20.0).ceil().max(1.0) as usize;
    (0..=n).map(|i| at(from + (to - from) * i as f64 / n as f64)).collect()
}

pub fn bridge_lanes(ground: &dyn Fn(f64, f64) -> f64, out: &mut Vec<FarLane>) {
    use eo_landmarks::data::num;
    use eo_landmarks::{bay_bridge, golden_gate};
    let js = eo_landmarks::LandmarksJs::get();
    {
        let g = golden_gate::data(js);
        let site = golden_gate::Site::new(&g);
        let plan = golden_gate::plan(js, &site, &ground);
        let width = num(&g.dimensions, "roadwayM") / 2.0 / 3.0;
        for k in 0..3 {
            // northbound on the east side (+s), southbound on the west.
            for side in [1.0, -1.0] {
                let s = side * (f64::from(k) + 0.5) * width;
                let at = |c: f64| {
                    let [x, z] = plan.site.deck_point(c, s);
                    [x, plan.deck_top(c), z]
                };
                let (from, to) = if side > 0.0 { (plan.c_south, plan.c_north) } else { (plan.c_north, plan.c_south) };
                out.push(FarLane { points: deck_line(from, to, at), speed_mps: BRIDGE_MPS, peak_vph: GOLDEN_GATE_LANE_VPH, deck: true });
            }
        }
    }
    {
        let b = bay_bridge::data(js);
        let plan = bay_bridge::plan(js, &ground);
        let frame = bay_bridge::frame(&b);
        let width = num(&b.dimensions, "roadwayM") / 5.0;
        for k in 0..5 {
            let s = (f64::from(k) - 2.0) * width;
            // upper deck into the city (chainage falling), lower deck out.
            let upper = |c: f64| {
                let [x, z] = frame.point(c, s);
                [x, plan.deck_top(c), z]
            };
            let lower = |c: f64| {
                let [x, z] = frame.point(c, s);
                [x, plan.lower_top(c), z]
            };
            out.push(FarLane { points: deck_line(plan.c_b, plan.c_a, upper), speed_mps: BRIDGE_MPS, peak_vph: BAY_BRIDGE_LANE_VPH, deck: true });
            out.push(FarLane { points: deck_line(plan.c_a, plan.c_b, lower), speed_mps: BRIDGE_MPS, peak_vph: BAY_BRIDGE_LANE_VPH, deck: true });
        }
    }
}

/// The world's roads as the lanes read them.
pub struct Roads<'a> {
    pub segments: &'a [eo_street::city::Segment],
    /// The ground (no lift) and the sea's level, game metres.
    pub ground: &'a dyn Fn(f64, f64) -> f64,
    pub sea: f64,
    /// The road surface's lift over the ground.
    pub lift: f64,
    /// The top of the deck way `id` was built with, at (x, z).
    pub deck: &'a dyn Fn(&str, f64, f64) -> Option<f64>,
}

/// Every far lane of the city.
pub fn lanes(r: &Roads) -> Vec<FarLane> {
    let mut out = vec![];
    // the bridges first: a mapped road over one (I-80) is left out where the bridge's own
    // decks carry the lanes
    bridge_lanes(r.ground, &mut out);
    let bridges = out.len();
    for g in r.segments {
        if BRIDGES.contains(&g.street_name.as_str()) {
            continue;
        }
        let height = |x: f64, z: f64, over: &[FarLane]| {
            if along_any([x, z], over, BRIDGE_REACH_M) {
                None
            } else if g.separated {
                // on its own way's deck; a tunnel or a bridge not built carries nothing
                (r.deck)(&g.id, x, z)
            } else {
                Some((r.ground)(x, z)).filter(|h| *h > r.sea + DRY_M).map(|h| h + r.lift)
            }
        };
        let mut found = vec![];
        road_lanes(&g.points, &g.oneway, g.lanes, &g.highway, &|x, z| height(x, z, &out[..bridges]), g.separated, STEP_M, &mut found);
        out.append(&mut found);
    }
    out
}

#[cfg(test)]
mod tests;
