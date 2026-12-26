//! Limit hillside crossfall on an unpaved pedestrian trail while keeping
//! its longitudinal alignment and preserving every paved connection.
#[path = "trail_fit.rs"]
mod trail_fit;
use crate::blocks::BlockLayout;
use crate::geom2d::{
    P2, add, distance_to_ring_boundary, project_point_to_polyline, right_normal, sample_polyline,
    scale,
};
use crate::heights::ElevationSampler;
use crate::junction::TrimmedCorridor;
use crate::network::Corridor;
use crate::paving_material::{PavingMaterial, parse_osm_surface};
use crate::section::CorridorSection;

const DRAINAGE_GRADE: f64 = 0.03;

fn fade(start: f64, end: f64, x: f64) -> f64 {
    let t = ((x - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Detached trail ribbons can meet halfway along a bend, with no junction
/// polygon between them. Match edge stations in both triangulations and
/// use the same unmodified ground at each common vertex. The other trail
/// is a grade constraint only, never a cutter.
pub(super) fn join_peer(own: &[P2], peer: &[P2], pins: &mut Vec<P2>, locked: &mut Vec<Vec<P2>>) {
    if own.len() < 3 || peer.len() < 3 {
        return;
    }
    const EDGE: f64 = 0.001;
    let before = pins.len();
    pins.extend(
        peer.iter()
            .copied()
            .filter(|&p| distance_to_ring_boundary(p, own) <= EDGE),
    );
    if before != pins.len()
        || own
            .iter()
            .any(|&p| distance_to_ring_boundary(p, peer) <= EDGE)
    {
        locked.push(peer.to_vec());
    }
}

pub(super) struct Trail<'a> {
    line: &'a [P2],
    stations: &'a [f64],
    terrain: &'a dyn ElevationSampler,
    half_width: f64,
    curb_edges: Vec<&'a [P2]>,
}

impl<'a> Trail<'a> {
    pub(super) fn new(
        c: &Corridor,
        tc: &'a TrimmedCorridor,
        sec: &CorridorSection,
        stations: &'a [f64],
        terrain: &'a dyn ElevationSampler,
        blocks: &'a BlockLayout,
    ) -> Option<Self> {
        if !c.is_pedestrian_only()
            || c.level_id != 0
            || c.stairway
            || c.is_switchback
            || !matches!(
                c.surface
                    .as_deref()
                    .and_then(|tag| parse_osm_surface(tag, None)),
                Some(PavingMaterial::Compacted | PavingMaterial::Gravel)
            )
        {
            return None;
        }
        let half_width =
            0.5 * (sec.carriage_left_m * tc.left_scale + sec.carriage_right_m * tc.right_scale);
        if half_width <= 0.05 || stations.last().copied().unwrap_or(0.0) < 4.0 * half_width {
            return None;
        }
        // Block and exterior curb caps are emitted separately from the
        // trail. Their shared vertices must retain the original grade.
        let bounds = crate::geom2d::bbox(&tc.carriageway_polygon);
        let curb_edges = blocks
            .blocks
            .iter()
            .filter(|b| b.kerb_inner_loop.is_some())
            .map(|b| b.kerb_loop.as_slice())
            .chain(
                blocks
                    .exterior_strips
                    .iter()
                    .filter(|e| e.kind == crate::section::StripKind::SidewalkThroughway)
                    .map(|e| e.polygon.as_slice()),
            )
            .filter(|ring| {
                ring.len() >= 3
                    && crate::geom2d::bboxes_overlap(bounds, crate::geom2d::bbox(ring), half_width)
            })
            .collect();
        Some(Self {
            line: &tc.centerline,
            stations,
            terrain,
            half_width,
            curb_edges,
        })
    }

    fn curb_weight(&self, p: P2) -> f64 {
        self.curb_edges
            .iter()
            .map(|ring| 1.0 - fade(0.06, 0.3, distance_to_ring_boundary(p, ring)))
            .fold(0.0, f64::max)
    }

    fn cut_fade(&self, p: P2, cuts: &[Vec<P2>]) -> f64 {
        cuts.iter()
            .map(|ring| {
                fade(
                    0.05,
                    2.0 * self.half_width,
                    distance_to_ring_boundary(p, ring),
                )
            })
            .fold(1.0, f64::min)
    }

    fn freedom(&self, p: P2, cuts: &[Vec<P2>]) -> f64 {
        let Some((s, _, _, _)) = project_point_to_polyline(p, self.line) else {
            return 0.0;
        };
        let end = self.stations.last().unwrap() - s;
        fade(0.05, 3.0 * self.half_width, s.min(end))
            * self.cut_fade(p, cuts)
            * (1.0 - self.curb_weight(p))
    }

    /// Preserve the sampled datum at a street mouth and fade the cut/fill
    /// out before a ramp, street polygon, or shared edge.
    pub(super) fn datum(&self, p: P2, ground: f64, cuts: &[Vec<P2>]) -> f64 {
        let Some((s, u, _, center)) = project_point_to_polyline(p, self.line) else {
            return ground;
        };
        let end = self.stations.last().unwrap() - s;
        let half = self.half_width;
        let mut weight = fade(0.05, 3.0 * half, s.min(end));
        if weight == 0.0 {
            return ground;
        }
        let (_, tangent) = sample_polyline(self.line, self.stations, s);
        let normal = right_normal(tangent);
        let sample = |point: P2| self.terrain.sample_street_datum(point[0], point[1]);
        let a = add(center, scale(normal, -half));
        let b = add(center, scale(normal, half));
        let left = sample(a);
        let right = sample(b);
        let slope = (right - left) / (2.0 * half);
        // Gentle trails already follow the ground. Only bench a sustained
        // sidehill, retaining a small outward grade for runoff.
        weight *= fade(0.06, 0.12, slope.abs());
        if weight == 0.0 {
            return ground;
        }
        weight *= self.cut_fade(p, cuts);
        // End a bench at a hairpin instead of borrowing an elevation
        // from a different leg of the path.
        for (i, triple) in self.line.windows(3).enumerate() {
            let a = crate::geom2d::normalize(crate::geom2d::sub(triple[1], triple[0]));
            let b = crate::geom2d::normalize(crate::geom2d::sub(triple[2], triple[1]));
            if crate::geom2d::dot(a, b) < 0.5 {
                weight *= fade(half, 3.0 * half, (s - self.stations[i + 1]).abs());
            }
        }
        let drain = DRAINAGE_GRADE.copysign(slope);
        let target = sample(center) + u * drain;
        // When a curb fixes one side, slope away from that side instead
        // of shifting the seam. Two fixed sides keep the surveyed section.
        let anchor_a = self.curb_weight(a);
        let anchor_b = self.curb_weight(b);
        let pinned = anchor_a.min(anchor_b);
        let anchored = target
            + anchor_a * (left + (u + half) * drain - target)
            + anchor_b * (right + (u - half) * drain - target);
        weight *= (1.0 - pinned) * (1.0 - self.curb_weight(p));
        ground + (anchored - ground).clamp(-0.32, 0.32) * weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom2d::{cross, sub};
    use crate::heights::AnalyticHillElevation;
    use crate::ingest::{GlobalFrame, SourceNetwork, SourceWay};
    use crate::{StreetscapeWorld, SurfaceKind};
    use eo_data::standards::Rulebook;

    fn pavement(surface: &str, cross_slope: f64, points: Vec<P2>) -> StreetscapeWorld {
        let mut source = SourceNetwork::empty(
            "trail",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0),
        );
        let mut path = SourceWay::simple("path", "Trail", "path", points);
        path.surface = Some(surface.into());
        source.ways.push(path);
        let terrain = AnalyticHillElevation {
            base_y: 10.0,
            ridge_x: 50.0,
            ridge_height: 0.0,
            ridge_half_width: 10.0,
            cross_slope_z: cross_slope,
        };
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        StreetscapeWorld::build_with_rulebook(&source, &rb, &terrain).unwrap()
    }

    fn height(world: &StreetscapeWorld, p: P2) -> f64 {
        for tile in world.meshes.tiles.values() {
            for (tri, kind) in tile.indices.chunks_exact(3).zip(&tile.surface_kinds) {
                if *kind != SurfaceKind::Sidewalk {
                    continue;
                }
                let v = [tri[0], tri[1], tri[2]].map(|i| tile.positions[i as usize].map(f64::from));
                let [a, b, c] = v.map(|q| [q[0], q[2]]);
                let det = cross(sub(b, a), sub(c, a));
                if det.abs() < 1e-9 {
                    continue;
                }
                let u = cross(sub(p, a), sub(c, a)) / det;
                let t = cross(sub(b, a), sub(p, a)) / det;
                if u >= -1e-6 && t >= -1e-6 && u + t <= 1.0 + 1e-6 {
                    return v[0][1] + u * (v[1][1] - v[0][1]) + t * (v[2][1] - v[0][1]);
                }
            }
        }
        panic!("no trail surface at {p:?}");
    }

    #[test]
    fn curb_edge_is_fixed_while_a_free_shoulder_can_be_graded() {
        let mut world = pavement("dirt", 0.18, vec![[20., 40.], [86., 40.]]);
        let tc = &world.junctions.trimmed_corridors[0];
        let sec = &world.sections[0];
        let edge = 40.0 + sec.carriage_right_m;
        world
            .blocks
            .exterior_strips
            .push(crate::blocks::ExteriorWalkStrip {
                id: 1,
                corridor_idx: 0,
                side: 1,
                kind: crate::section::StripKind::SidewalkThroughway,
                polygon: vec![
                    [32., edge],
                    [65., edge],
                    [65., edge + 1.0],
                    [32., edge + 1.0],
                ],
                holes: Vec::new(),
            });
        let terrain = AnalyticHillElevation {
            base_y: 10.0,
            ridge_x: 50.0,
            ridge_height: 0.0,
            ridge_half_width: 10.0,
            cross_slope_z: 0.18,
        };
        let cum = crate::geom2d::arc_lengths(&tc.centerline);
        let trail = Trail::new(
            &world.network.corridors[0],
            tc,
            sec,
            &cum,
            &terrain,
            &world.blocks,
        )
        .unwrap();
        let y = |p: P2| trail.datum(p, terrain.sample_ground(p[0], p[1]), &[]);
        let cap = [50., edge];
        assert_eq!(y(cap), terrain.sample_ground(cap[0], cap[1]));
        assert_eq!(trail.freedom(cap, &[]), 0.0);
        let free = [50., 40.0 - sec.carriage_left_m];
        assert!((y(cap) - y(free)) / (edge - free[1]) < 0.06);
        assert!((y([72., edge]) - terrain.sample_ground(72., edge)).abs() > 0.05);
    }

    #[test]
    fn side_trail_inserts_a_shared_station_and_meets_the_benched_slope() {
        struct Hill;
        impl ElevationSampler for Hill {
            fn sample_ground(&self, _x: f64, z: f64) -> f64 {
                z * 0.18
            }
        }
        let terrain = Hill;
        let line = [[0., 0.], [12., 0.]];
        let trail = Trail {
            line: &line,
            stations: &[0., 12.],
            terrain: &terrain,
            half_width: 0.9,
            curb_edges: Vec::new(),
        };
        let main = [[0., -0.9], [12., -0.9], [12., 0.9], [0., 0.9]];
        let spur = [[4.6, 0.9], [6.4, 0.9], [6.4, 6.], [4.6, 6.]];
        let mut pins = Vec::new();
        let mut locked = Vec::new();
        join_peer(&main, &spur, &mut pins, &mut locked);
        let ring = super::super::subdivide_ring_with_pins(&main, 2., &pins);
        for &p in &spur[..2] {
            assert!(ring.iter().any(|q| crate::geom2d::dist(p, *q) < 1e-6));
            let ground = terrain.sample_ground(p[0], p[1]);
            assert!((trail.datum(p, ground, &locked) - ground).abs() < 1e-8);
            assert_eq!(trail.freedom(p, &locked), 0.);
        }
        // It is still a graded trail away from the shared stations.
        assert!(trail.datum([9., 0.9], 0.162, &locked) < 0.05);
        let mut separate = Vec::new();
        let gap = spur.map(|[x, z]| [x, z + 0.3]);
        join_peer(&main, &gap, &mut pins, &mut separate);
        assert!(separate.is_empty());
    }

    #[test]
    fn resolved_grade_spike_preserves_natural_climb_and_fixed_nodes() {
        struct Hill;
        impl ElevationSampler for Hill {
            fn sample_ground(&self, x: f64, _z: f64) -> f64 {
                0.18 * x.min(4.0) + 0.33 * (x - 4.0).max(0.0)
            }
        }
        let terrain = Hill;
        let line = [[0., 0.], [4., 0.], [8., 0.]];
        let stations = [0., 4., 8.];
        let trail = Trail {
            line: &line,
            stations: &stations,
            terrain: &terrain,
            half_width: 0.9,
            curb_edges: Vec::new(),
        };
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for i in 0..=16 {
            let x = i as f64 * 0.5;
            verts.extend([[x, -0.9], [x, 0.9]]);
            if i > 0 {
                let k = 2 * i;
                tris.extend([[k - 2, k - 1, k], [k - 1, k + 1, k]]);
            }
        }
        let mut ys = verts
            .iter()
            .map(|[x, z]| terrain.sample_ground(*x, *z))
            .collect::<Vec<_>>();
        ys[8] += 0.075;
        ys[9] += 0.075;
        let original = ys.clone();
        trail.smooth(&verts, &tris, &mut ys, &[]);
        assert!(ys[8] - ys[6] < 0.125);
        assert_eq!(&ys[16..], &original[16..]);
        assert_eq!(&ys[..2], &original[..2]);
    }

    #[test]
    fn steep_trail_turn_avoids_an_abrupt_side_slope() {
        let points = vec![[20., 40.], [60., 40.], [46., 65.]];
        let world = pavement("dirt", 0.26, points);
        let tc = &world.junctions.trimmed_corridors[0];
        let cum = crate::geom2d::arc_lengths(&tc.centerline);
        let turn = cum[1];
        let mut max_cross = 0.0_f64;
        let mut max_long = 0.0_f64;
        let mut last = None;
        for k in -8..=8 {
            let s = turn + k as f64 * 0.5;
            let (p, d) = sample_polyline(&tc.centerline, &cum, s);
            let n = scale(right_normal(d), 0.65);
            let center = height(&world, p);
            let cross =
                (height(&world, add(p, n)) - height(&world, crate::geom2d::sub(p, n))).abs() / 1.3;
            max_cross = max_cross.max(cross);
            if let Some(y) = last {
                max_long = max_long.max(f64::abs(center - y) / 0.5);
            }
            last = Some(center);
        }
        assert!(
            max_cross < 0.13 && max_long < 0.28,
            "cross={max_cross} along={max_long}"
        );
    }

    #[test]
    fn steep_unpaved_path_has_drainage_grade_and_preserves_mouths() {
        let line = vec![[20., 40.], [86., 40.]];
        let dirt = pavement("dirt", 0.26, line.clone());
        let paved = pavement("asphalt", 0.26, line.clone());
        let gentle = pavement("dirt", 0.04, line);
        let slope = |world: &StreetscapeWorld| {
            (height(world, [50., 40.7]) - height(world, [50., 39.3])) / 1.4
        };
        assert!((slope(&dirt) - DRAINAGE_GRADE).abs() < 1e-4);
        assert!((slope(&paved) - 0.26).abs() < 1e-4);
        assert!((slope(&gentle) - 0.04).abs() < 1e-4);
        assert!((height(&dirt, [50., 40.]) - height(&paved, [50., 40.])).abs() < 1e-4);
        let tc = &dirt.junctions.trimmed_corridors[0];
        for [a, b] in [tc.start_mouth, tc.end_mouth] {
            for p in [a, b] {
                assert!((height(&dirt, p) - height(&paved, p)).abs() < 1e-4);
            }
        }
    }
}
