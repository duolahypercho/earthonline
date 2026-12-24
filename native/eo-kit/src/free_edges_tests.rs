use super::*;
use crate::city::KitCity;
use crate::frame::Basis;
use crate::mesh::{edge_bevel_cache_tag, edge_bevel_enabled, set_edge_bevel};
use crate::pipeline::{Planned, RungMesh, build_rung_with, plan_building};
use std::collections::HashMap;

const U: [f64; 2] = [1.0, 0.0];
const N: [f64; 2] = [0.0, 1.0];

/// Puts the two switches back, also when a check fails.
struct Before(bool, bool);
impl Before {
    fn new() -> Self {
        Self(edge_bevel_enabled(), enabled())
    }
}
impl Drop for Before {
    fn drop(&mut self) {
        set_edge_bevel(self.0);
        set(self.1);
    }
}

fn cut_box(faces: u32, edges: u16) -> Sink {
    let mut sink = Sink::default();
    emit_box(&mut sink, U, N, (0.0, 2.0), (0.0, 3.0), (0.0, 1.0), faces, edges, 0.03, |s, y, w| [s, y, w]);
    sink
}

fn key(p: [f64; 3]) -> [i64; 3] {
    p.map(|v| (v * 1e6).round() as i64)
}

/// Whichever edges are cut, the box stays closed: each side of a triangle is run once the other way.
#[test]
fn every_choice_of_edges_leaves_a_closed_box() {
    for edges in 0..=ALL {
        let sink = cut_box(63, edges);
        let mut sides: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        let mut volume = 0.0;
        for t in sink.indices.chunks_exact(3) {
            let q = [0, 1, 2].map(|i| sink.positions[t[i] as usize]);
            for i in 0..3 {
                let (a, b) = (key(q[i]), key(q[(i + 1) % 3]));
                *sides.entry((a, b)).or_default() += 1;
                *sides.entry((b, a)).or_default() -= 1;
            }
            let cross = [0, 1, 2].map(|k| q[1][(k + 1) % 3] * q[2][(k + 2) % 3] - q[1][(k + 2) % 3] * q[2][(k + 1) % 3]);
            volume += (0..3).map(|k| q[0][k] * cross[k]).sum::<f64>() / 6.0;
            let e = [1, 2].map(|j| [0, 1, 2].map(|k| q[j][k] - q[0][k]));
            let face = [0, 1, 2].map(|k| e[0][(k + 1) % 3] * e[1][(k + 2) % 3] - e[0][(k + 2) % 3] * e[1][(k + 1) % 3]);
            for &i in t {
                let n = sink.normals[i as usize];
                assert!((0..3).map(|k| face[k] * n[k] as f64).sum::<f64>() > 0.0, "edges {edges:#x}: a triangle looks inwards");
            }
        }
        assert!(sides.values().all(|&v| v == 0), "edges {edges:#x}: the box is open");
        assert!((5.98..=6.000001).contains(&volume), "edges {edges:#x}: volume {volume}");
    }
    assert_eq!(cut_box(63, 0).triangles(), 12);
}

/// With every edge free the box is the one `--edge-bevel` draws today: same corners, same shading.
#[test]
fn a_box_that_stands_free_is_drawn_as_before() {
    let mut today = Sink::default();
    crate::mesh::emit_box_beveled_geom(&mut today, U, N, (0.0, 2.0), (0.0, 3.0), (0.0, 1.0), 63, 0.03, |s, y, w| [s, y, w]);
    let ours = cut_box(63, ALL);
    assert_eq!(ours.triangles(), today.triangles());
    let points = |s: &Sink| {
        let mut v: Vec<_> = s.positions.iter().zip(&s.normals).map(|(p, n)| (key(*p), n.map(|c| (c * 1e3).round() as i64))).collect();
        v.sort();
        v
    };
    assert_eq!(points(&ours), points(&today));
}

/// Beside a face that is not drawn the wall runs on to its end.
#[test]
fn a_face_that_is_left_out_leaves_no_gap_beside_it() {
    let sink = cut_box(63 & !(1 << 3), ALL);
    let front: Vec<f64> = sink.positions.iter().zip(&sink.normals).filter(|(p, n)| n[2] > 0.99 && p[2] > 0.999).map(|(p, _)| p[0]).collect();
    assert!(front.iter().any(|s| s.abs() < 1e-9), "the front reaches the open end: {front:?}");
    assert!(!sink.normals.iter().any(|n| n[0] < -0.99), "the left-out face is not drawn");
}

fn part(shape: Shape, s: (f64, f64), y: (f64, f64), w: (f64, f64)) -> Part {
    Part {
        id: String::new(),
        kind: "wall".into(),
        slot: "wall".into(),
        shape,
        basis: Basis { origin: [10.0, -4.0], u: [0.6, 0.8], n: [-0.8, 0.6] },
        s0: s.0,
        s1: s.1,
        y0: y.0,
        y1: y.1,
        w0: w.0,
        w1: w.1,
        edge: None,
        storey: None,
        bay: None,
        fitting: false,
        cast_shadow: true,
        receive_shadow: true,
        meta: serde_json::Value::Null,
        side_faces: true,
        top_cap: true,
        bottom_cap: true,
        fenestration: None,
    }
}

fn is_free(edges: u16, a: usize, b: usize) -> bool {
    let k = EDGES.iter().position(|e| *e == (a, b) || *e == (b, a)).expect("two faces that meet");
    edges & (1 << k) != 0
}

#[test]
fn an_edge_is_free_where_nothing_touches_it() {
    let wall = || part(Shape::Box, (0.0, 3.0), (0.0, 3.0), (-0.3, 0.0));
    let free = |others: Vec<Part>| {
        let parts: Vec<Part> = std::iter::once(wall()).chain(others).collect();
        Neighbours::new(parts.iter()).free(&parts[0])
    };
    assert_eq!(free(vec![]), ALL, "alone");
    // the wall goes on beside it, 2 mm away: that end is whole, the other is cut
    let beside = free(vec![part(Shape::Box, (3.002, 6.0), (0.0, 3.0), (-0.3, 0.0))]);
    assert!(!is_free(beside, 0, 2) && !is_free(beside, 1, 2));
    assert!(is_free(beside, 0, 3) && is_free(beside, 0, 4) && is_free(beside, 0, 5));
    // the next storey
    let above = free(vec![part(Shape::Box, (0.0, 3.0), (3.0, 6.0), (-0.3, 0.0))]);
    assert!(!is_free(above, 0, 4) && !is_free(above, 1, 4) && is_free(above, 0, 2) && is_free(above, 0, 5));
    // a wall set back by 5 cm does not go on in the same face
    let back = free(vec![part(Shape::Box, (3.0, 6.0), (0.0, 3.0), (-0.3, -0.05))]);
    assert!(is_free(back, 0, 2) && !is_free(back, 1, 2));
    // a gable over it, drawn from an outline
    let gable = free(vec![part(Shape::Plate(vec![[0.0, 3.0], [3.0, 3.0], [1.5, 4.0]]), (0.0, 3.0), (3.0, 4.0), (-0.3, 0.0))]);
    assert!(!is_free(gable, 0, 4) && is_free(gable, 0, 2));
    // a course with a drawn section over it
    let section = vec![[-0.3, 3.0], [0.1, 3.0], [0.1, 3.2], [-0.3, 3.2]];
    let course = free(vec![part(Shape::Profile(section), (0.0, 3.0), (3.0, 3.2), (-0.3, 0.1))]);
    assert!(!is_free(course, 0, 4));
    // panes do not count
    let mut pane = part(Shape::Box, (3.0, 6.0), (0.0, 3.0), (-0.3, 0.0));
    pane.kind = "glass".into();
    assert_eq!(free(vec![pane]), ALL);
}

/// The grooves a front shows, as its face is seen from straight ahead: the area (m2) of narrow slits
/// 1 to 5 cm deep whose two sides, 8 cm apart from them, lie in one flat face.
fn grooves(house: &Planned, mesh: &RungMesh) -> f64 {
    const CELL: f64 = 0.01;
    let front = &house.frame.edges[house.frame.front_edge_index];
    let height = house.plan.envelope.roof_top.min(24.0);
    let (nx, ny) = ((front.length / CELL) as usize, (height / CELL) as usize);
    let mut depth = vec![f64::MIN; nx * ny];
    for (_, _, sink) in &mesh.groups {
        for t in sink.indices.chunks_exact(3) {
            let q = [0, 1, 2].map(|i| {
                let p = sink.positions[t[i] as usize];
                let (x, z) = (p[0] - front.basis.origin[0], p[2] - front.basis.origin[1]);
                [x * front.basis.u[0] + z * front.basis.u[1], p[1] - house.plan.base_y, x * front.basis.n[0] + z * front.basis.n[1]]
            });
            let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            if area <= 1e-9 {
                continue; // edge on, or its back
            }
            let range = |k: usize, n: usize| {
                let (a, b) = q.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p[k]), m.1.max(p[k])));
                ((a / CELL).floor().max(0.0) as usize, ((b / CELL).ceil().max(0.0) as usize).min(n))
            };
            let ((i0, i1), (j0, j1)) = (range(0, nx), range(1, ny));
            for j in j0..j1 {
                for i in i0..i1 {
                    let (s, y) = ((i as f64 + 0.5) * CELL, (j as f64 + 0.5) * CELL);
                    let side = |a: [f64; 3], b: [f64; 3]| ((b[0] - a[0]) * (y - a[1]) - (s - a[0]) * (b[1] - a[1])) / area;
                    let k = [side(q[1], q[2]), side(q[2], q[0]), side(q[0], q[1])];
                    if k.iter().all(|v| *v >= -1e-9) {
                        let w = (0..3).map(|c| k[c] * q[c][2]).sum::<f64>();
                        let d = &mut depth[j * nx + i];
                        *d = d.max(w);
                    }
                }
            }
        }
    }
    let at = |i: usize, j: usize| depth[j * nx + i];
    let slit = |a: f64, m: f64, b: f64| (a - b).abs() < 0.003 && (0.01..0.05).contains(&(a - m));
    let mut cells = 0usize;
    for j in 8..ny.saturating_sub(8) {
        for i in 8..nx.saturating_sub(8) {
            let m = at(i, j);
            if slit(at(i - 8, j), m, at(i + 8, j)) || slit(at(i, j - 8), m, at(i, j + 8)) {
                cells += 1;
            }
        }
    }
    cells as f64 * CELL * CELL
}

/// Real fronts of three streets: the grooves between a wall's boxes go (a front also has slits of its
/// own, seen with no edge cut at all), no triangle is added, and with the switch off nothing changes.
#[test]
fn real_fronts_keep_no_groove_where_two_boxes_meet() {
    let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _before = Before::new();
    assert!(!enabled(), "off by default");
    set_edge_bevel(false);
    assert_eq!(edge_bevel_cache_tag(), "");
    set(true);
    assert_eq!(edge_bevel_cache_tag(), "", "no effect without --edge-bevel");
    set_edge_bevel(true);
    assert_eq!(edge_bevel_cache_tag(), "edge-bevel-v2-free-v1");
    set(false);
    assert_eq!(edge_bevel_cache_tag(), "edge-bevel-v2");
    let root = crate::repo_root().expect("repo root");
    let (city, kc) = KitCity::load(&root).expect("city");
    let frame = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    for (place, lon, lat) in [("the Sunset, 37th Avenue", -122.495155, 37.741850), ("SoMa, 7th and Harrison", -122.4056, 37.7753), ("the Castro", -122.4350, 37.7609)] {
        let (cx, cz) = frame.to_plan(lon, lat);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let away = |i: usize| kc.records[i].polygon.iter().map(|p| (p.x - cx).hypot(p.z - cz)).fold(f64::MAX, f64::min);
        let mut near: Vec<usize> = (0..kc.records.len()).filter(|i| !kc.excluded.contains(i) && away(*i) < 150.0).collect();
        near.sort_by(|a, b| away(*a).total_cmp(&away(*b)));
        let houses: Vec<Planned> = near.iter().filter_map(|&i| plan_building(&kc.records[i], &kc.world, i as u32, 0.0)).take(12).collect();
        assert_eq!(houses.len(), 12, "{place}");
        let (mut slits, mut triangles, mut seconds) = ([0.0f64; 2], [0usize; 2], [0.0f64; 2]);
        let mut own = 0.0f64;
        for house in &houses {
            set_edge_bevel(false);
            own += grooves(house, &build_rung_with(house, 0, 0));
            set_edge_bevel(true);
            for on in [false, true] {
                set(on);
                let start = std::time::Instant::now();
                let mesh = build_rung_with(house, 0, 0);
                seconds[on as usize] += start.elapsed().as_secs_f64();
                slits[on as usize] += grooves(house, &mesh);
                triangles[on as usize] += mesh.triangles();
            }
            set(false);
        }
        println!(
            "free edges, {place}: grooves {:.0} -> {:.0} cm2 a front ({:.0} with no edge cut), triangles {} -> {}, {:.1} -> {:.1} ms a building",
            slits[0] / 12.0 * 1e4, slits[1] / 12.0 * 1e4, own / 12.0 * 1e4, triangles[0], triangles[1], seconds[0] / 12.0 * 1e3, seconds[1] / 12.0 * 1e3
        );
        assert!(triangles[1] <= triangles[0], "{place}");
        assert!(slits[0] > own, "{place}: today's walls show grooves");
        assert!(slits[1] - own < (slits[0] - own) * 0.2, "{place}: grooves left {slits:?} m2, {own} of its own");
    }
}
