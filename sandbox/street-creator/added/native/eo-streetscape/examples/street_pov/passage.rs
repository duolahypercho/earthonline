//! At-grade passages are mapped on the original ways, not on merged corridors.
//! A pair can share one overhead structure only with facing building walls.
use super::{ExportBuilding, GlbMeshBucket, RawOsmWay, SpatialTriGrid, SurfaceTag, WalkTri};
use eo_streetscape::{
    StreetscapeWorld,
    geom2d::{P2, add, dist, dot, normalize, scale, sub},
    mesh::passage::{BuildingPassage, Triangle},
};
use std::collections::BTreeMap;
#[path = "passage_caps.rs"]
mod caps;

pub(super) struct Leg {
    id: String,
    ends: [P2; 2],
}

impl Leg {
    pub(super) fn from_way(way: &RawOsmWay) -> Option<Self> {
        let tag = |key: &str| way.tags.get(key).map(String::as_str);
        if tag("tunnel") != Some("building_passage")
            || tag("highway") != Some("service")
            || !matches!(tag("layer"), None | Some("0"))
            || way.pts.len() < 2
        {
            return None;
        }
        let ends = [way.pts[0], *way.pts.last()?];
        if dist(ends[0], ends[1]) < 2.
            || way.pts.iter().any(|&p| {
                eo_streetscape::geom2d::project_point_to_segment(p, ends[0], ends[1]).2 > 0.03
            })
        {
            return None;
        }
        Some(Self {
            id: way.id.clone(),
            ends,
        })
    }
}

fn mean(a: P2, b: P2) -> P2 {
    scale(add(a, b), 0.5)
}

struct Axis {
    ends: [P2; 2],
    tangent: P2,
    transverse: P2,
    length: f64,
    width: f64,
}

impl Axis {
    fn between(a: &Leg, b: &Leg, origin: [f64; 3]) -> Option<Self> {
        let [p0, p1] = a.ends.map(|p| super::game_xz_to_blender_xy(p, origin));
        let [mut q0, mut q1] = b.ends.map(|p| super::game_xz_to_blender_xy(p, origin));
        if dist(p0, q1) < dist(p0, q0) {
            std::mem::swap(&mut q0, &mut q1);
        }
        let ends = [mean(p0, q0), mean(p1, q1)];
        let tangent = normalize(sub(ends[1], ends[0]));
        let transverse = [tangent[1], -tangent[0]];
        let width = dot(sub(q0, p0), transverse).abs();
        if !(2.0..=5.0).contains(&width)
            || dot(sub(q0, p0), tangent).abs() > 0.4
            || dot(sub(q1, p1), tangent).abs() > 0.4
            || (dot(sub(q1, p1), transverse).abs() - width).abs() > 0.3
        {
            return None;
        }
        Some(Self {
            ends,
            tangent,
            transverse,
            length: dist(ends[0], ends[1]),
            width,
        })
    }

    fn project(&self, p: P2) -> P2 {
        let delta = sub(p, self.ends[0]);
        [dot(delta, self.tangent), dot(delta, self.transverse)]
    }

    fn at(&self, s: f64, u: f64) -> P2 {
        add(
            self.ends[0],
            add(scale(self.tangent, s), scale(self.transverse, u)),
        )
    }
}

struct Wall<'a> {
    building: &'a ExportBuilding,
    ends: [P2; 2],
}

fn support<'a>(
    axis: &Axis,
    buildings: &'a [ExportBuilding],
    origin: [f64; 3],
    sign: f64,
) -> Option<Wall<'a>> {
    let mut best = None;
    let mut nearest = f64::INFINITY;
    for building in buildings {
        let mut ring = building
            .ring_game
            .iter()
            .map(|&p| axis.project(super::game_xz_to_blender_xy(p, origin)))
            .collect::<Vec<_>>();
        if ring.is_empty() {
            continue;
        }
        ring.push(ring[0]);
        let at = |s: f64| -> Option<f64> {
            ring.windows(2)
                .filter_map(|edge| {
                    let a = edge[0];
                    let b = edge[1];
                    let delta = b[0] - a[0];
                    if delta.abs() < 1e-6 || s < a[0].min(b[0]) || s > a[0].max(b[0]) {
                        return None;
                    }
                    let u = a[1] + (b[1] - a[1]) * (s - a[0]) / delta;
                    (sign * u > 0.).then_some(sign * u)
                })
                .min_by(f64::total_cmp)
        };
        // Measure the wall at several interior sections. The mapped entrance
        // may project a short way beyond the trimmed building at the portals.
        let s0 = 0.10 * axis.length;
        let s1 = 0.90 * axis.length;
        let Some(a) = at(s0) else {
            continue;
        };
        let Some(b) = at(s1) else {
            continue;
        };
        if a >= nearest || a < axis.width * 0.75 || a > axis.width * 1.6 || (a - b).abs() > 0.25 {
            continue;
        }
        let slope = (b - a) / (s1 - s0);
        let lateral = |s: f64| a + slope * (s - s0);
        if (1..=9).any(|i| {
            let s = i as f64 * 0.1 * axis.length;
            at(s).is_none_or(|u| (u - lateral(s)).abs() > 0.01)
        }) {
            continue;
        }
        // A straight soffit must remain on the open side of every clipped
        // facade segment, including the short runs between the samples.
        let inset = ring
            .iter()
            .filter(|p| p[0] >= 0. && p[0] <= axis.length && p[1] * sign > 0.)
            .map(|p| lateral(p[0]) - sign * p[1])
            .fold(0., f64::max);
        if inset > 0.01 {
            continue;
        }
        let ends = [0., axis.length].map(|s| axis.at(s, sign * (lateral(s) - inset - 0.00001)));
        nearest = a;
        best = Some(Wall { building, ends });
    }
    best
}

fn road(tag: SurfaceTag) -> bool {
    matches!(
        tag,
        SurfaceTag::Asphalt | SurfaceTag::Gutter | SurfaceTag::JunctionPad | SurfaceTag::BikeLane
    )
}

fn headroom(world: &StreetscapeWorld, leg: &Leg) -> Option<f64> {
    let corridor = world
        .network
        .corridors
        .iter()
        .find(|c| c.level_id == 0 && c.source_way_ids.contains(&leg.id))?;
    world
        .handoff
        .corridors
        .iter()
        .find(|c| c.corridor_id == corridor.id)?
        .stations
        .iter()
        .map(|s| s.min_headroom_m)
        .max_by(f64::total_cmp)
}

fn ground_height(footprint: &[P2; 4], faces: &[&WalkTri]) -> Option<f64> {
    let mut high = f64::NEG_INFINITY;
    for tri in faces {
        // A grade extremum inside the span is either a mesh vertex or a
        // clipped edge intersection, including an approach walk at a portal.
        let plan = tri.v.map(|v| [v[0], v[1]]);
        for clipped in eo_streetscape::geom2d::poly_intersection(footprint, &plan) {
            for [x, y] in clipped.outer {
                if let Some(z) = super::tri_z_at_xy(&tri.v, x, y) {
                    high = high.max(z);
                }
            }
        }
    }
    high.is_finite().then_some(high)
}

fn shell(ring: [P2; 4], lower: f64, upper: f64) -> Vec<Triangle> {
    let lo = ring.map(|[x, y]| [x, y, lower]);
    let hi = ring.map(|[x, y]| [x, y, upper]);
    let mut result = vec![
        [lo[0], lo[2], lo[1]],
        [lo[0], lo[3], lo[2]],
        [hi[0], hi[1], hi[2]],
        [hi[0], hi[2], hi[3]],
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        result.extend([[lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]]);
    }
    result
}

#[cfg(test)]
fn pavement(axis: &Axis, faces: &[&WalkTri]) -> Vec<Triangle> {
    caps::finish(axis, &[], faces, &[], [0.; 3]).0
}

fn plan(
    axis: &Axis,
    legs: [&Leg; 2],
    world: &StreetscapeWorld,
    buildings: &[ExportBuilding],
    height: impl Fn(&ExportBuilding) -> f64,
    origin: [f64; 3],
    grid: &[&SpatialTriGrid; 2],
    curb_edges: &[[[f64; 3]; 2]],
) -> Option<BuildingPassage> {
    let left = support(axis, buildings, origin, -1.)?;
    let right = support(axis, buildings, origin, 1.)?;
    if left.building.id == right.building.id {
        return None;
    }
    let footprint = [left.ends[0], right.ends[0], right.ends[1], left.ends[1]];
    let bounds = eo_streetscape::geom2d::bbox(&footprint);
    let faces = grid
        .iter()
        .flat_map(|grid| grid.tris.iter())
        .filter(|tri| eo_streetscape::geom2d::bboxes_overlap(bounds, (tri.min_xy, tri.max_xy), 1.5))
        .collect::<Vec<_>>();
    let required = headroom(world, legs[0])?.max(headroom(world, legs[1])?);
    let ground = ground_height(&footprint, &faces)?;
    // OSM records the passage, not its measured height. Use the structure
    // contract's minimum headroom and a 50 mm construction allowance.
    let soffit = ground + required + 0.05;
    let roof = height(left.building).min(height(right.building));
    if !soffit.is_finite() || !roof.is_finite() || roof - soffit < 0.2 {
        return None;
    }
    let (roadway, curb_caps) = caps::finish(axis, curb_edges, &faces, buildings, origin);
    Some(BuildingPassage {
        source_way_ids: legs.map(|leg| leg.id.clone()),
        supports: [left.building.id.clone(), right.building.id.clone()],
        axis_xy: axis.ends,
        footprint_xy: footprint,
        clearance_m: soffit - ground,
        soffit_y: soffit,
        roof_y: roof,
        roadway,
        curb_caps,
        shell: shell(footprint, soffit, roof),
    })
}

pub(super) fn build(
    legs: &[Leg],
    world: &StreetscapeWorld,
    buildings: &[ExportBuilding],
    height: impl Fn(&ExportBuilding) -> f64,
    origin: [f64; 3],
    grid: [&SpatialTriGrid; 2],
    street: &BTreeMap<SurfaceTag, GlbMeshBucket>,
    halo: &BTreeMap<SurfaceTag, GlbMeshBucket>,
) -> Vec<BuildingPassage> {
    let mut passages = Vec::new();
    let curb_edges = caps::edges(street, halo);
    let mut used = vec![false; legs.len()];
    for (i, a) in legs.iter().enumerate() {
        if used[i] {
            continue;
        }
        for (j, b) in legs.iter().enumerate().skip(i + 1) {
            if used[j] {
                continue;
            }
            let Some(axis) = Axis::between(a, b, origin) else {
                continue;
            };
            if let Some(passage) = plan(
                &axis,
                [a, b],
                world,
                buildings,
                &height,
                origin,
                &grid,
                &curb_edges,
            ) {
                passages.push(passage);
                used[i] = true;
                used[j] = true;
                break;
            }
        }
    }
    passages
}

pub(super) fn emit(
    passages: &[BuildingPassage],
    radius: f64,
    street: &mut BTreeMap<SurfaceTag, GlbMeshBucket>,
    halo: &mut BTreeMap<SurfaceTag, GlbMeshBucket>,
) {
    for face in passages.iter().flat_map(BuildingPassage::faces) {
        let tag = match face.kind {
            eo_streetscape::SurfaceKind::Asphalt => SurfaceTag::Asphalt,
            eo_streetscape::SurfaceKind::CurbTop => SurfaceTag::CurbTop,
            _ => SurfaceTag::RetainingWall,
        };
        let buckets = if face.positions.iter().any(|p| p[0].hypot(p[2]) <= radius) {
            &mut *street
        } else {
            &mut *halo
        };
        let rgb = tag.srgb();
        buckets.get_mut(&tag).unwrap().push_tri(
            face.positions.map(|p| p.map(|v| v as f32)),
            [face.normal; 3],
            face.uv,
            [[rgb[0], rgb[1], rgb[2], 255]; 3],
            Some([[-2., -1., -1., 0.]; 3]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn leg(id: &str, x: f64) -> Leg {
        Leg {
            id: id.into(),
            ends: [[x, 0.], [x, -10.]],
        }
    }
    #[test]
    fn short_service_pair_forms_one_open_span() {
        let a = leg("a", -1.5);
        let b = leg("b", 1.5);
        let axis = Axis::between(&a, &b, [0.; 3]).unwrap();
        assert_eq!(axis.ends, [[0., 0.], [0., 10.]]);
        assert_eq!(axis.width, 3.);
        assert!(Axis::between(&a, &leg("c", 9.), [0.; 3]).is_none());
        let roof = shell([[-3., 0.], [3., 0.], [3., 10.], [-3., 10.]], 4.572, 6.);
        assert_eq!(roof.len(), 12);
        assert!(roof.iter().flatten().all(|p| p[2] >= 4.572));
        let z = |tri: Triangle| {
            let [a, b, c] = tri.map(|p| [p[0], p[1]]);
            eo_streetscape::geom2d::cross(sub(b, a), sub(c, a))
        };
        assert!(z(roof[0]) < 0. && z(roof[2]) > 0.);
    }

    #[test]
    fn raised_edge_joins_the_walk_without_extending_the_lane() {
        let axis = Axis::between(&leg("a", -1.5), &leg("b", 1.5), [0.; 3]).unwrap();
        let face = |tag, v: Triangle| {
            let (min_xy, max_xy) = eo_streetscape::geom2d::bbox(&v.map(|p| [p[0], p[1]]));
            WalkTri {
                tag,
                v,
                min_xy,
                max_xy,
            }
        };
        let road = face(
            SurfaceTag::Asphalt,
            [[0., 0., 0.], [3., 0., 0.], [3., 10., -0.2]],
        );
        let walk = face(
            SurfaceTag::Sidewalk,
            [[3.3, 0., 0.152], [4., 0., 0.152], [3.3, 10., -0.048]],
        );
        let curb = [[[3., 0., 0.152], [3., 10., -0.048]]];
        let (paved, caps) = caps::finish(&axis, &curb, &[&road, &walk], &[], [0.; 3]);
        assert!(paved.is_empty());
        let area = caps
            .iter()
            .map(|tri| eo_streetscape::geom2d::polygon_area(&tri.map(|p| [p[0], p[1]])))
            .sum::<f64>();
        assert!((area - 3.).abs() < 1e-6);
        assert!(
            caps.iter()
                .flatten()
                .all(|p| (p[2] - 0.152 + 0.02 * p[1]).abs() < 1e-6)
        );
        let (_, unsupported) = caps::finish(&axis, &[], &[&road, &walk], &[], [0.; 3]);
        assert!(unsupported.is_empty());
    }

    #[test]
    fn seam_fills_between_real_edges_without_covering_a_median() {
        let axis = Axis::between(&leg("a", -1.5), &leg("b", 1.5), [0.; 3]).unwrap();
        let triangle = |tag: SurfaceTag, v: Triangle| {
            let (min_xy, max_xy) = eo_streetscape::geom2d::bbox(&v.map(|p| [p[0], p[1]]));
            WalkTri {
                tag,
                v,
                min_xy,
                max_xy,
            }
        };
        let left = triangle(
            SurfaceTag::Asphalt,
            [[-0.03, 0., 1.], [-0.08, 10., 1.2], [-2., 5., 1.]],
        );
        let right = triangle(
            SurfaceTag::Asphalt,
            [[0.03, 0., 1.], [0.08, 10., 1.2], [2., 5., 1.]],
        );
        let fill = pavement(&axis, &[&left, &right]);
        let area = fill
            .iter()
            .map(|tri| eo_streetscape::geom2d::polygon_area(&tri.map(|p| [p[0], p[1]])))
            .sum::<f64>();
        assert!((area - 1.10).abs() < 1e-6);
        assert!(
            fill.iter()
                .flatten()
                .all(|v| (v[2] - 1. - 0.02 * v[1]).abs() < 1e-6)
        );
        let median = triangle(
            SurfaceTag::Median,
            [[-0.03, 0., 1.], [0.03, 0., 1.], [-0.08, 10., 1.2]],
        );
        assert!(pavement(&axis, &[&left, &right, &median]).is_empty());
    }
}
