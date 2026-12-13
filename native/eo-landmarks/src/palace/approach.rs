//! The eastern lagoon walk and the Baker Street spur. © OpenStreetMap
//! contributors, ODbL 1.0 (sf-city.NOTICE.txt, sf-lots-parks.NOTICE.txt).
//! Small site extract to avoid opening the two city graphs during a launch.
//! public/data/sf/sf-city.json.gz detailRoads 32774728 and 69020318,
//! surface=asphalt, in map order. SHA-256
//! f1f41c398c24f6636c593a1aefb14e8e4d016b0a800d8f81d0fe7ad522639f1d.
//! The caller supplies the common full width of the two ways from the
//! loaded eo-street plan. Work in map coordinates until seating the mesh.

use crate::{
    geometry::{MeshArrays, V3, srgb_hex},
    park::PAVEMENT_LIFT_M,
    plaza::{SKIRT_DROP_M, nearest_on_segment},
    set::{Structure, plain_material},
};
use eo_data::groundscale;

type P = [f64; 2];
type Row = [P; 5];
const T: usize = 19;
const WALK: [P; 34] = [
    [-2541.3, -2624.9],
    [-2534.3, -2623.3],
    [-2531.5, -2624.6],
    [-2527.1, -2635.1],
    [-2522.9, -2637.8],
    [-2502.6, -2641.1],
    [-2491.8, -2646.0],
    [-2470.5, -2645.5],
    [-2448.5, -2648.5],
    [-2445.6, -2652.4],
    [-2443.0, -2668.3],
    [-2439.5, -2672.9],
    [-2437.2, -2684.5],
    [-2430.8, -2692.5],
    [-2436.1, -2707.9],
    [-2435.7, -2711.7],
    [-2429.7, -2720.0],
    [-2436.8, -2734.7],
    [-2438.7, -2764.6],
    [-2445.0, -2812.8],
    [-2450.0, -2821.5],
    [-2456.1, -2826.0],
    [-2459.6, -2831.8],
    [-2454.7, -2852.3],
    [-2463.8, -2864.0],
    [-2469.7, -2878.4],
    [-2491.0, -2891.3],
    [-2503.9, -2890.3],
    [-2511.6, -2891.9],
    [-2514.8, -2890.4],
    [-2523.8, -2877.4],
    [-2530.5, -2875.1],
    [-2545.9, -2877.5],
    [-2548.8, -2871.5],
];
const BAKER: P = [-2434.1, -2816.0];

// Only the north turn is closer than a half-width to water. Clip the
// lake side to sf-lots-parks.json.gz r7471537, SHA-256
// c790343c892594a51f0e426dcd45d6fc27826251abb923e9b41ddb31fd4b5d69.
const BANK: [P; 15] = [
    [-2515.1, -2882.7],
    [-2516., -2886.3],
    [-2512.6, -2890.1],
    [-2510.6, -2888.6],
    [-2508.4, -2888.2],
    [-2505.9, -2888.1],
    [-2501., -2889.1],
    [-2495.6, -2890.3],
    [-2492.1, -2890.],
    [-2488.5, -2888.7],
    [-2484.2, -2886.],
    [-2479.1, -2882.3],
    [-2473.7, -2878.7],
    [-2471.3, -2876.3],
    [-2469.8, -2873.4],
];

fn delta(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn along(a: P, d: P, t: f64) -> P {
    [a[0] + t * d[0], a[1] + t * d[1]]
}
fn lerp(a: P, b: P, t: f64) -> P {
    along(a, delta(b, a), t)
}
fn unit(a: P, b: P) -> P {
    let [x, z] = delta(b, a);
    let len = x.hypot(z);
    [x / len, z / len]
}
fn perpendicular([x, z]: P) -> P {
    [-z, x]
}
fn span(a: P, b: P) -> f64 {
    let [x, z] = delta(a, b);
    x.hypot(z)
}
fn distance([x, z]: P, a: P, b: P) -> f64 {
    nearest_on_segment(x, z, [a[0], a[1], b[0], b[1]]).0
}

pub(super) fn paved(x: f64, z: f64, width_m: f64) -> bool {
    let s = groundscale::scale();
    let [x, z] = [x / s, z / s];
    if !(-2551.0..=-2427.0).contains(&x) || !(-2895.0..=-2620.0).contains(&z) {
        return false;
    }
    if !width_m.is_finite() || width_m <= 0.0 {
        return false;
    }
    let half = width_m / (2.0 * s);
    if super::verge()
        && let Some(on_apron) = in_lookout([x, z], half)
    {
        return on_apron;
    }
    distance([x, z], WALK[T], BAKER) <= half
        || WALK
            .windows(2)
            .any(|w| z >= w[0][1].min(w[1][1]) - half && z <= w[0][1].max(w[1][1]) + half && distance([x, z], w[0], w[1]) <= half)
}

// Intersect offset edges at each bend. A common row prevents cracks and
// preserves the plan width normal to each straight run.
fn cross_section(i: usize, half: f64) -> Row {
    let p = WALK[i];
    let normal = |j| perpendicular(unit(WALK[j], WALK[j + 1]));
    let a = normal(i.saturating_sub(1));
    let b = normal(i.min(WALK.len() - 2));
    let sum = along(a, b, 1.);
    [-1., -0.5, 0., 0.5, 1.].map(|k| along(p, sum, k * half / dot(a, sum)))
}

fn blend(a: Row, b: Row, t: f64) -> Row {
    std::array::from_fn(|j| lerp(a[j], b[j], t))
}

fn junction(half: f64) -> (Row, Row, Row) {
    let mid = cross_section(T, half);
    let n = perpendicular(unit(WALK[T], BAKER));
    let lip = |i, side: f64| {
        let d = unit(WALK[T], WALK[i]);
        let t = (side * half - dot(n, delta(mid[4], WALK[T]))) / dot(n, d);
        mid.map(|p| along(p, d, t))
    };
    let south = lip(T - 1, 1.);
    let north = lip(T + 1, -1.);
    // The branch's five first vertices are the four exposed edges on
    // the east of the main walk, reversed for the eastbound tangent.
    let mouth = [north[4], lerp(mid[4], north[4], 0.5), mid[4], lerp(south[4], mid[4], 0.5), south[4]];
    (south, north, mouth)
}

fn narrow(row: &mut Row) {
    let p = row[2];
    if p[1] > -2874. || p[0] < -2520. {
        return;
    }
    let d = BANK.windows(2).map(|w| distance(p, w[0], w[1])).fold(f64::INFINITY, f64::min);
    let [x, z] = delta(row[0], p);
    // Leave half a sampling step to account for a shoreline bend
    // between two successive cross sections.
    row[0] = lerp(p, row[0], ((d - 0.20) / x.hypot(z)).clamp(0., 1.));
    row[1] = lerp(p, row[0], 0.5);
}

// RHAA's restoration photographs, SF Recreation and Park p. 177:
// https://sfrecpark.org/DocumentCenter/View/16352/TMG-public_publish#page=177
// The viewing apron sits against the stone wall. Register USGS NAIP
// rgb/r005_c012.jpg (external/aerial/tiles.json, public domain, SHA-256
// 8bb00fb497e24a0c6b95d499b785a017898399581bab9c1229f86342df13c682)
// to the surveyed water edge r7471537. The inland offsets are visual
// estimates at ~0.3 m pixel pitch. Keep the route on the existing axis.
const WALL: [P; 4] = [[-2443.4, -2768.], [-2445.5, -2779.], [-2446.8, -2791.2], [-2447.4, -2804.2]];
const LOOKOUT_SPANS: usize = 9;
const BEND_STEPS: usize = 5;

fn lookout(half: f64) -> [Row; LOOKOUT_SPANS * BEND_STEPS + 1] {
    let d = unit(WALK[T - 1], WALK[T]);
    let n = perpendicular(d);
    let station = |a: P| dot(delta(a, WALK[T - 1]), d);
    let row = |water: P, land: f64| {
        let axis = along(WALK[T - 1], d, station(water));
        let lawn = along(axis, n, land);
        [water, lerp(water, axis, 0.5), axis, lerp(axis, lawn, 0.5), lawn]
    };
    let wall = |i: usize, t: f64| lerp(WALL[i], WALL[i + 1], t);
    let transition = |at: f64, left: f64| row(along(along(WALK[T - 1], d, at), n, -left), half);
    let measured = [
        cross_section(T - 1, half),
        transition(2., half),
        row(WALL[0], half),
        row(wall(0, 0.28), 1.89),
        row(WALL[1], half),
        row(wall(1, 0.23), 1.59),
        row(wall(1, 0.44), 0.69),
        row(WALL[2], 0.46),
        row(wall(2, 0.58), 1.25),
        transition(37., half),
    ];
    // Keep the surveyed coping straight between its control points.
    // Shape-preserving Hermite interpolation rounds the opposite edge
    // without crossing the measured extrema. Share it with the grass mask.
    let offset = |r: Row| dot(delta(r[4], r[2]), n);
    let slope = |i: usize| (offset(measured[i + 1]) - offset(measured[i])) / (station(measured[i + 1][2]) - station(measured[i][2]));
    let tangent = |i: usize| {
        if i == 0 || i == LOOKOUT_SPANS {
            return 0.;
        }
        let (a, b) = (slope(i - 1), slope(i));
        if a * b <= 0. { 0. } else { 2. * a * b / (a + b) }
    };
    std::array::from_fn(|k| {
        let i = k / BEND_STEPS;
        if k % BEND_STEPS == 0 {
            return measured[i];
        }
        let t = (k % BEND_STEPS) as f64 / BEND_STEPS as f64;
        let (a, b) = (measured[i], measured[i + 1]);
        let mut r = blend(a, b, t);
        let len = station(b[2]) - station(a[2]);
        let shift = t * (1. - t) * len * ((1. - t) * (tangent(i) - slope(i)) - t * (tangent(i + 1) - slope(i)));
        r[4] = along(r[4], n, shift);
        r[3] = lerp(r[2], r[4], 0.5);
        r
    })
}

fn in_lookout(p: P, half: f64) -> Option<bool> {
    if !(WALK[T][1]..=WALK[T - 1][1]).contains(&p[1]) || (p[0] - WALK[T][0]).abs() > 14. {
        return None;
    }
    let d = unit(WALK[T - 1], WALK[T]);
    let n = perpendicular(d);
    // The walk has one map width per world. Keep alternate widths
    // independent when probing the mask in a different world.
    static ROWS: std::sync::OnceLock<(f64, [Row; LOOKOUT_SPANS * BEND_STEPS + 1])> = std::sync::OnceLock::new();
    let (cached, rows) = ROWS.get_or_init(|| (half, lookout(half)));
    let other;
    let rows = if half == *cached {
        rows
    } else {
        other = lookout(half);
        &other
    };
    let i = rows.partition_point(|row| dot(delta(p, row[2]), d) > 0.);
    let start = i.saturating_sub(1).min(rows.len() - 2);
    let (a, b) = (rows[start], rows[start + 1]);
    let t = dot(delta(p, a[2]), d) / dot(delta(b[2], a[2]), d);
    if !(-1e-8..=1.00000001).contains(&t) {
        return None;
    }
    let row = blend(a, b, t);
    Some(dot(delta(p, row[0]), n) >= 0. && dot(delta(p, row[4]), n) <= 0.)
}

// Both the planting stage and the paving use the same outer edges.
// Omit the branch opening and the edge against the water.
pub fn verge_edges(width_m: f64, mut emit: impl FnMut(P, P)) {
    if !width_m.is_finite() || width_m <= 0. {
        return;
    }
    let half = width_m / (2. * groundscale::scale());
    let (south, north, mouth) = junction(half);
    let mut edge = |a: P, b: P| emit(groundscale::plan(a), groundscale::plan(b));
    for i in 1..WALK.len() {
        let a = cross_section(i - 1, half);
        let b = cross_section(i, half);
        if i == T {
            let rows = lookout(half);
            for pair in rows.windows(2) {
                edge(pair[0][4], pair[1][4]);
            }
            edge(rows[rows.len() - 1][4], south[4]);
        } else if i == T + 1 {
            edge(north[4], b[4]);
            edge(b[0], a[0]);
        } else {
            edge(a[4], b[4]);
            edge(b[0], a[0]);
        }
    }
    let t = unit(WALK[T], BAKER);
    let tip = |p| along(p, t, dot(delta(BAKER, p), t));
    edge(tip(mouth[0]), mouth[0]);
    edge(mouth[4], tip(mouth[4]));
}

// Negative normal.w distinguishes the path from the street's kerb
// distances and its -127 sentinel. Widths are in game metres.
fn distance_tag(m: f64) -> i8 {
    -2 - (m * 40.).round().clamp(0., 119.) as i8
}

pub(crate) fn approach(
    ground: &dyn Fn(f64, f64) -> f64,
    paved_at: &dyn Fn(f64, f64) -> Option<f64>,
    width_m: f64,
    verge: bool,
    water: Option<f64>,
) -> Option<Structure> {
    if !width_m.is_finite() || width_m <= 0.0 {
        return None;
    }
    let half = width_m / (2.0 * groundscale::scale());
    let mut mesh = MeshArrays::new(super::APPROACH_NAME);
    let tint = srgb_hex(0x7b776e); // park::Park::pave_rows
    let (south, north, mouth) = junction(half);
    let mut tags = Vec::new();
    let coord = |row: Row| {
        let across = |i: usize| {
            let p = row[i];
            let mut inset = span(p, row[0]).min(span(p, row[4]));
            if i == 4 && distance(p, south[4], mouth[2]).min(distance(p, mouth[2], north[4])) < 1e-5 {
                inset = span(p, south[4]).min(span(p, north[4]));
            }
            inset * groundscale::scale()
        };
        std::array::from_fn::<_, 5, _>(across)
    };
    let point = |p: P| {
        let [x, z] = groundscale::plan(p);
        [x, ground(x, z) + PAVEMENT_LIFT_M, z]
    };
    let cap = |p| {
        let [x, z] = groundscale::plan(p);
        let y = ground(x, z) + 0.08;
        water.map_or(y, |h| y.max(h + 0.32))
    };
    let last_wall = lerp(WALL[2], WALL[3], 0.58);
    let wall_y = if verge { cap(WALL[2]) * 0.42 + cap(WALL[3]) * 0.58 } else { 0. };
    let axis = unit(WALK[T - 1], WALK[T]);
    let landing = |row: Row| verge && (WALK[T - 1][1] - row[2][1] >= 0.) && (WALK[T - 1][1] - row[2][1] <= 38.);
    // Feather the render clearance into the grass. The asphalt centre
    // retains park clearance. At the lookout, follow the same linear
    // interpolation as bank::coping instead of following the bed.
    let surface = |row: Row, inset: [f64; 5]| {
        let mut v = row.map(point);
        if !verge {
            return v;
        }
        for (vertex, d) in v.iter_mut().zip(inset) {
            vertex[1] -= PAVEMENT_LIFT_M * 0.81 * (1. - (d / (half * groundscale::scale())).min(1.));
        }
        if !landing(row) {
            return v;
        }
        // The water half spans the steep bank. The cap runs out into
        // the bed at the last station. Carry its grade back gradually
        // to keep the terrain from breaking through the paving.
        let along_walk = dot(delta(row[2], WALK[T - 1]), axis);
        let end = dot(delta(last_wall, WALK[T - 1]), axis);
        if along_walk > end {
            let t = ((37. - along_walk) / (37. - end)).clamp(0., 1.);
            let [x, y, z] = point(row[0]);
            v[0] = [x, (wall_y * t + y * (1. - t)).max(y), z];
            v[1][1] = point(row[1])[1].max((v[0][1] + v[2][1]) * 0.5);
            return v;
        }
        for pair in WALL.windows(2) {
            if distance(row[0], pair[0], pair[1]) > 1e-5 {
                continue;
            }
            let t = (row[0][1] - pair[0][1]) / (pair[1][1] - pair[0][1]);
            v[0][1] = cap(pair[0]) * (1. - t) + cap(pair[1]) * t;
            v[1][1] = v[1][1].max((v[0][1] + v[2][1]) * 0.5);
            break;
        }
        v
    };
    let mut strip = |a: Row, b: Row, seam: bool, last: Option<[V3; 5]>| {
        let [dx, dz] = delta(a[2], b[2]);
        let step = if landing(a) || a[2][1].min(b[2][1]) < -2874. { 0.34 } else { 0.65 };
        let count = if seam { 2 } else { (dx.hypot(dz) / step).ceil() as usize };
        let mut prev = a;
        narrow(&mut prev);
        let distances = coord(prev);
        let refine = |row: Row, v: [V3; 5], inset: [f64; 5]| {
            std::array::from_fn::<_, 7, _>(|i| {
                if i >= 4 || i % 2 == 0 {
                    let k = if i >= 4 { i - 2 } else { i / 2 };
                    return (v[k], inset[k]);
                }
                let j = i / 2;
                let mut p = std::array::from_fn(|k| (v[j][k] + v[j + 1][k]) * 0.5);
                if landing(row) && (row[2][1] - WALK[T - 1][1]).abs() > 0.01 && dot(delta(row[2], WALK[T - 1]), axis) < 37. {
                    p[1] = p[1].max(point(lerp(row[j], row[j + 1], 0.5))[1]);
                    // A ridge of the triangulated bank can cross between
                    // the samples. Bound the midpoint to clear both
                    // quarter points without lifting the coping itself.
                    for (u, side) in [(0.25, j), (0.75, j + 1)] {
                        let [x, z] = groundscale::plan(lerp(row[j], row[j + 1], u));
                        p[1] = p[1].max(2. * (ground(x, z) + 0.02) - v[side][1]);
                    }
                }
                (p, (inset[j] + inset[j + 1]) * 0.5)
            })
        };
        let mut previous = refine(prev, surface(prev, distances), distances);
        for i in 1..=count {
            let mut row = blend(a, b, i as f64 / count as f64);
            narrow(&mut row);
            let next_distances = coord(row);
            let next = last.filter(|_| i == count).unwrap_or_else(|| surface(row, next_distances));
            let current = refine(row, next, next_distances);
            let cuts: &[usize] = if landing(row) || landing(a) { &[0, 1, 2, 3, 4, 5, 6] } else { &[0, 2, 4, 5, 6] };
            for pair in cuts.windows(2) {
                let (l, r) = (pair[0], pair[1]);
                let quad = [previous[l], previous[r], current[r], current[l]];
                let [p, q, r, s] = quad.map(|v| v.0);
                mesh.quad(p, q, r, s, tint);
                if verge {
                    tags.extend(quad.map(|v| distance_tag(v.1)));
                }
            }
            let prev = [previous[0].0, previous[2].0, previous[4].0, previous[5].0, previous[6].0];
            let down = |[x, y, z]: V3| [x, y - SKIRT_DROP_M, z];
            mesh.quad(prev[0], next[0], down(next[0]), down(prev[0]), tint);
            if !seam {
                mesh.quad(next[4], prev[4], down(prev[4]), down(next[4]), tint);
            }
            if verge {
                tags.resize(mesh.vertex_count() as usize, distance_tag(0.));
            }
            previous = current;
        }
    };
    for i in 1..WALK.len() {
        let a = cross_section(i - 1, half);
        let b = cross_section(i, half);
        if i == T {
            if verge {
                let rows = lookout(half);
                for pair in rows.windows(2) {
                    strip(pair[0], pair[1], false, None);
                }
                strip(rows[rows.len() - 1], south, false, None);
            } else {
                strip(a, south, false, None);
            }
            strip(south, b, true, None);
        } else if i == T + 1 {
            strip(a, north, true, None);
            strip(north, b, false, None);
        } else {
            strip(a, b, false, None);
        }
    }
    // End each longitudinal line precisely at the first paved Baker
    // sidewalk triangle. The solved walk can differ from its mapped axis.
    let tangent = unit(WALK[T], BAKER);
    let target = mouth.map(|start| along(start, tangent, dot(delta(BAKER, start), tangent)));
    let mut end = target;
    let mut finish = target.map(point);
    for i in 0..5 {
        let mut lo = mouth[i];
        let mut hi = target[i];
        let height = |p| {
            let [x, z] = groundscale::plan(p);
            paved_at(x, z)
        };
        if let Some(mut y) = height(hi) {
            for _ in 0..16 {
                let mid = lerp(lo, hi, 0.5);
                if let Some(h) = height(mid) {
                    hi = mid;
                    y = h;
                } else {
                    lo = mid;
                }
            }
            end[i] = hi;
            let [x, z] = groundscale::plan(hi);
            finish[i] = [x, y, z];
        }
    }
    strip(mouth, end, false, Some(finish));
    let mut material = plain_material(0.92, 0.0, "sidewalk");
    material.surface = Some("park-path".into());
    let mut frozen = mesh.freeze();
    if verge {
        frozen.tags = Some(tags);
    }
    Some(Structure { name: mesh.name.clone(), cast: false, kit: None, footway: true, material, mesh: frozen })
}

#[test]
fn palace_approach_matches_the_junction_and_stops_at_a_paved_edge() {
    let scale = groundscale::scale();
    let width_m = 3.05 * scale;
    let half = width_m / (2.0 * scale);
    let edge = -2437.0 * scale;
    let path = approach(&|_, _| 0.0, &|x, _| (x >= edge).then_some(0.14), width_m, false, None).unwrap();
    assert!(path.footway);
    let (south, north, mouth) = junction(half);
    assert_eq!([north[4], cross_section(T, half)[4], south[4]], [mouth[0], mouth[2], mouth[4]]);
    let n = perpendicular(unit(WALK[T], BAKER));
    assert!((dot(n, delta(mouth[4], mouth[0])) * scale - width_m).abs() < 1e-8);
    let [x, z] = groundscale::plan(lerp(WALK[18], WALK[19], 0.5));
    assert!(paved(x, z, width_m));
    assert!(!paved(x - width_m, z, width_m));
    assert!(paved(-2440. * scale, -2814.3 * scale, width_m));
    assert!(paved(x - 0.4 * width_m, z, width_m));
    assert!(!paved(x - 0.4 * width_m, z, width_m * 0.5));
    let mut contacts = std::collections::HashSet::new();
    for p in path.mesh.positions.chunks_exact(3) {
        let [x, y, z] = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        if z / scale < -2810. && z / scale > -2820. && y > 0.0 {
            assert!(x < edge + 0.001);
            if (x - edge).abs() < 0.001 {
                assert!((y - 0.14).abs() < 1e-6);
                contacts.insert(p[2].to_bits());
            }
        }
    }
    assert_eq!(contacts.len(), 5);
    assert!(path.mesh.normals.chunks_exact(3).all(|n| n[1] >= 0.));
}

#[test]
fn palace_verge_retains_route_and_places_the_lookout_against_the_wall() {
    let scale = groundscale::scale();
    let width = 3.05 * scale;
    let build = |enabled| approach(&|_, _| 0., &|_, _| None, width, enabled, Some(0.)).unwrap().mesh;
    let old = build(false);
    assert!(old.tags.is_none());
    let path = build(true);
    let tags = path.tags.as_ref().unwrap();
    assert_eq!(tags.len(), path.vertices());
    assert!(tags.iter().all(|tag| (-121..=-2).contains(tag)));
    assert!(path.normals.chunks_exact(3).all(|n| n[1] >= 0.));
    for p in &WALL[..3] {
        let [x, z] = groundscale::plan(*p);
        assert!(path.positions.chunks_exact(3).any(|v| (v[0] as f64 - x).hypot(v[2] as f64 - z) < 0.001 && (v[1] - 0.32).abs() < 0.001));
    }
    for row in lookout(width / (2. * scale)) {
        assert_eq!(in_lookout(row[2], width / (2. * scale)), Some(true));
    }
    assert!(tags.contains(&distance_tag(0.)));
}
