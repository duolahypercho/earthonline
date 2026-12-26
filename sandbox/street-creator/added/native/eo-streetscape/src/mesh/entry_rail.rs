//! Straight private stairs use the same handrails, clipping and materials
//! as the engine's street stairways. Their tread elevations are already
//! constrained by the actual entry and the public landing.
use super::*;
use crate::stairway::{
    HandrailRun, StairFlight, StairLanding, StairStep, StairwayRun, build_handrails,
};
use anyhow::{Result, ensure};
use eo_data::standards::StairStandards;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntryFlight {
    pub building: String,
    pub origin: P2,
    pub direction: P2,
    pub half_width_m: f64,
    pub edges: Vec<f64>,
    pub heights: Vec<f64>,
    pub flight_bands: Vec<[usize; 2]>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shared_center: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_ways: Vec<String>,
}

/// A private flight has no continuous concrete coping. Seat each
/// post on a single tread and keep its head on the original rail.
fn seat_posts(run: &StairwayRun, rail: &mut HandrailRun) -> Result<()> {
    let axis = normalize(sub(run.spine_2d[1], run.spine_2d[0]));
    let station = |p: [f64; 3]| {
        let d = sub([p[0], p[2]], run.spine_2d[0]);
        d[0] * axis[0] + d[1] * axis[1]
    };
    let margin = 2.0 * rail.post_radius_m;
    for (base, floor, head) in &mut rail.posts {
        let mut s = station(*base);
        let mut tread = run.landings[0].elevation_y;
        for step in run.flights.iter().flat_map(|f| &f.steps) {
            if (step.s_riser - s).abs() < margin {
                s = step.s_riser + margin;
            }
            if step.s_riser <= s {
                tread = step.y_top;
            }
        }
        let mut seated = false;
        for w in rail.top_rail_pts.windows(2) {
            let (a, b) = (station(w[0]), station(w[1]));
            if a <= s + 1e-8 && s <= b + 1e-8 && b > a {
                let t = ((s - a) / (b - a)).clamp(0.0, 1.0);
                *head = std::array::from_fn(|i| w[0][i] + t * (w[1][i] - w[0][i]));
                *floor = tread;
                *base = [head[0], tread - 0.04, head[2]];
                seated = true;
                break;
            }
        }
        ensure!(seated, "stair post fell outside the rail");
    }
    Ok(())
}

impl EntryFlight {
    /// The source line is oriented away from the door. The stair engine
    /// takes an ascending frame and computes a continuous grippable rail.
    fn run(&self, origin: [f64; 3], st: &StairStandards) -> Result<StairwayRun> {
        let n = self.edges.len();
        ensure!(
            n >= 2 && n < 4096 && self.heights.len() == n + 1 && !self.flight_bands.is_empty(),
            "invalid approach staircase"
        );
        ensure!(
            (self.direction[0].hypot(self.direction[1]) - 1.).abs() < 1e-6
                && self.half_width_m > 0.3,
            "invalid stair frame"
        );
        let rev = self.heights[n] < self.heights[0];
        let dir = if rev { -1. } else { 1. };
        let zero = if rev {
            self.edges[n - 1]
        } else {
            self.edges[0]
        };
        let s = |i: usize| {
            st.landing_depth_m + dir * (self.edges[if rev { n - 1 - i } else { i }] - zero)
        };
        let y = |i: usize| origin[1] + self.heights[if rev { n - i } else { i }];
        let len = s(n - 1) + st.landing_depth_m;
        let point = |u: f64| {
            let station = zero + dir * (u - st.landing_depth_m);
            [
                origin[0] + self.origin[0] + self.direction[0] * station,
                origin[2] - self.origin[1] - self.direction[1] * station,
            ]
        };
        let mut flights = Vec::new();
        let mut landings = Vec::new();
        let mut last = 0;
        let mut previous = 0.;
        for j in 0..self.flight_bands.len() {
            let [lo, hi] = self.flight_bands[if rev {
                self.flight_bands.len() - 1 - j
            } else {
                j
            }];
            ensure!(lo < hi && hi <= n && hi - lo >= 2, "bad stair band");
            let (a, b) = if rev { (n - hi, n - lo) } else { (lo, hi) };
            let tread = (s(b - 1) - s(a)) / (b - a - 1) as f64;
            let rise = (y(b) - y(a)) / (b - a) as f64;
            const TOL: f64 = 0.0005;
            ensure!(
                a == last && s(a) - previous + TOL >= st.landing_depth_m,
                "short stair landing"
            );
            ensure!(
                rise + TOL >= st.riser_min_m
                    && rise <= st.riser_max_m + TOL
                    && tread + TOL >= st.tread_min_m
                    && y(b) - y(a) <= st.flight_rise_max_m + TOL,
                "stair flight outside the active rulebook"
            );
            landings.push(StairLanding {
                s_start: previous,
                s_end: s(a),
                elevation_y: y(a),
                role: if a == 0 { 0 } else { 1 },
            });
            let mut steps = Vec::new();
            for i in a..b {
                ensure!(
                    (y(i + 1) - y(i) - rise).abs() < TOL
                        && (i + 1 == b || (s(i + 1) - s(i) - tread).abs() < TOL),
                    "uneven stair flight"
                );
                steps.push(StairStep {
                    s_riser: s(i),
                    s_tread_end: if i + 1 == b { s(i) } else { s(i + 1) },
                    y_bottom: y(i),
                    y_top: y(i + 1),
                    riser_h: rise,
                    tread_d: tread,
                });
            }
            flights.push(StairFlight {
                s_start: s(a),
                s_end: s(b - 1),
                y_start: y(a),
                y_end: y(b),
                riser_h: rise,
                tread_d: tread,
                steps,
            });
            last = b;
            previous = s(b - 1);
        }
        ensure!(last == n, "missing last stair");
        landings.push(StairLanding {
            s_start: previous,
            s_end: len,
            elevation_y: y(n),
            role: 2,
        });
        let width = 2. * self.half_width_m;
        // Keep the full tube circumference inside the poured edge.
        // The rail centerline bisects this strip.
        let cheek = st.handrail_diameter_m() + 0.014;
        let id = crate::stable_id(
            "entry-flight",
            &format!(
                "{}:{:.3}:{:.3}",
                self.building, self.origin[0], self.origin[1]
            ),
        );
        Ok(StairwayRun {
            id,
            switchback_corridor_idx: None,
            standalone_corridor_idx: None,
            paving_corridor_idx: 0,
            flank_side: 1,
            spine_2d: vec![point(0.), point(len)],
            spine_s: vec![0., len],
            spine_total_w: vec![width; 2],
            total_length_m: len,
            total_rise_m: y(n) - y(0),
            clear_width_m: width - 2. * cheek,
            cheek_width_m: cheek,
            cheek_proud_m: 0.,
            landings,
            flights,
            step_count: n,
            handrails: Vec::new(),
            footprint_polygon: Vec::new(),
            clear_polygon: Vec::new(),
            flank_clip_polygon: Vec::new(),
            centerline_3d: Vec::new(),
        })
    }

    pub(super) fn emit(
        &self,
        out: &mut BTreeMap<(i32, i32), TileBuilder>,
        origin: [f64; 3],
        st: &StairStandards,
    ) -> Result<()> {
        let run = self.run(origin, st)?;
        let seed = run.id as u32;
        let axis = normalize(sub(run.spine_2d[1], run.spine_2d[0]));
        let rails = if self.shared_center {
            ensure!(
                self.source_ways.len() == 2 && self.source_ways[0] != self.source_ways[1],
                "shared rail requires a verified pair of stair paths"
            );
            crate::stairway::rail_lines(&run, st, true)
        } else {
            build_handrails(&run, st)
        };
        for mut hr in rails {
            seat_posts(&run, &mut hr)?;
            ensure!(
                hr.bottom_extension_m + 0.001 >= st.handrail_extension_min_m
                    && hr.top_extension_m + 0.001 >= st.handrail_extension_min_m,
                "rail extension too short"
            );
            tube::emit::<10>(
                out,
                &hr.top_rail_pts,
                &hr.rail_normals_xz,
                hr.top_radius_m,
                1,
                seed,
                None,
            );
            tube::emit::<10>(
                out,
                &hr.mid_rail_pts,
                &hr.rail_normals_xz,
                hr.mid_radius_m,
                4,
                seed,
                None,
            );
            for (base, _, top) in hr.posts {
                tube::emit::<10>(
                    out,
                    &[base, top],
                    &[right_normal(axis); 2],
                    hr.post_radius_m,
                    2,
                    seed,
                    None,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_routes_use_a_single_seated_middle_rail() {
        let st = eo_data::standards::Rulebook::bundled("us-ca-sf")
            .unwrap()
            .stair_standards()
            .unwrap();
        let flight = EntryFlight {
            building: "shared".into(),
            origin: [0., 0.],
            direction: [0., 1.],
            half_width_m: 1.49,
            edges: vec![1.3, 1.62],
            heights: vec![0., 0.15, 0.30],
            flight_bands: vec![[0, 2]],
            shared_center: true,
            source_ways: vec!["first".into(), "other".into()],
        };
        let run = flight.run([10., 2., 30.], &st).unwrap();
        let mut rails = crate::stairway::rail_lines(&run, &st, true);
        assert_eq!(rails.iter().map(|r| r.side).collect::<Vec<_>>(), [-1, 0, 1]);
        let center = &mut rails[1];
        seat_posts(&run, center).unwrap();
        assert!(center.posts.len() >= 2);
        for (base, tread, top) in &center.posts {
            assert!((base[0] - 10.).abs() < 1e-6 && base[1] < *tread && top[1] > *tread);
        }
        for n in &center.rail_normals_xz {
            assert!((n[0].hypot(n[1]) - 1.).abs() < 1e-6);
        }
        let mut mesh = BTreeMap::new();
        flight.emit(&mut mesh, [10., 2., 30.], &st).unwrap();
        assert!(!mesh.is_empty());
    }

    #[test]
    fn climbs_either_direction_and_rejects_uneven_risers() {
        let st = eo_data::standards::Rulebook::bundled("us-ca-sf")
            .unwrap()
            .stair_standards()
            .unwrap();
        let mut a = EntryFlight {
            building: "house".into(),
            origin: [0., 0.],
            direction: [0., 1.],
            half_width_m: 0.65,
            edges: vec![1.5, 1.9, 2.3],
            heights: vec![0.45, 0.30, 0.15, 0.],
            flight_bands: vec![[0, 3]],
            shared_center: false,
            source_ways: Vec::new(),
        };
        for _ in 0..2 {
            let run = a.run([20., 5., 40.], &st).unwrap();
            let mut rails = build_handrails(&run, &st);
            assert_eq!(rails.len(), 2);
            for q in &run.flights[0].steps {
                assert!((run.nosing_y_at(q.s_riser) - q.y_top).abs() < 1.0e-6);
            }
            for rail in &mut rails {
                seat_posts(&run, rail).unwrap();
                assert!(rail.posts.len() >= 2);
                for &(base, tread, top) in &rail.posts {
                    let s = (base[2] - run.spine_2d[0][1]).abs();
                    let side = (base[0] - run.spine_2d[0][0]).abs();
                    assert!(side + rail.top_radius_m < a.half_width_m);
                    assert!(side - rail.top_radius_m > 0.60);
                    let mut expected = run.landings[0].elevation_y;
                    for step in &run.flights[0].steps {
                        assert!((s - step.s_riser).abs() > rail.post_radius_m);
                        if step.s_riser <= s {
                            expected = step.y_top;
                        }
                    }
                    assert!((expected - tread).abs() < 1e-6);
                    assert!((base[1] + 0.04 - tread).abs() < 1e-6);
                    assert!((top[1] - run.nosing_y_at(s) - st.handrail_height_m()).abs() < 1e-6);
                    assert_eq!([base[0], base[2]], [top[0], top[2]]);
                }
            }
            let mut builders = BTreeMap::new();
            a.emit(&mut builders, [20., 5., 40.], &st).unwrap();
            assert!(!builders.is_empty());
            a.heights.reverse();
        }
        a.heights[2] = 0.02;
        assert!(a.run([0.; 3], &st).is_err());
    }
}
