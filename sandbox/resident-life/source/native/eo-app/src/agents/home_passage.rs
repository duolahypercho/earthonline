//! Registration geometry only. The current residential receipt proves tenancy;
//! the live leaf and obstruction checks still authorize each crossing.
use crate::house_items::HouseItems;
use eo_player::tuning::capsule;
use eo_render::enterable::{KitEntry, Tri};
use eo_sim::life::residence::LoadedResidence;
use eo_sim::venues::{InteriorNavNode, VenueKind, VenueLayout};

const R: f64 = capsule::RADIUS_M + capsule::CONTROLLER_OFFSET_M;
const HEIGHT: f64 = 2.0 * capsule::CENTER_FROM_FEET_M + capsule::CONTROLLER_OFFSET_M;
const EPS: f64 = 1e-6;

// Cross sections of the loaded floor strip. Between projected vertices and
// edge crossings, the order of all section endpoints is fixed. Checking the
// boundaries and one section between each pair catches gaps between samples.
fn supported(strip: &[[[f64; 2]; 3]], start: f64, end: f64) -> bool {
    let edges: Vec<_> = strip
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .collect();
    let mut cuts = vec![start, end];
    for (i, &(a, b)) in edges.iter().enumerate() {
        if a[0] > start && a[0] < end {
            cuts.push(a[0]);
        }
        let dx = b[0] - a[0];
        if dx == 0.0 {
            continue;
        }
        let slope = (b[1] - a[1]) / dx;
        for &(c, d) in &edges[..i] {
            let span = d[0] - c[0];
            if span == 0.0 {
                continue;
            }
            let other = (d[1] - c[1]) / span;
            if slope == other {
                continue;
            }
            let x = (c[1] - a[1] + slope * a[0] - other * c[0]) / (slope - other);
            if x > start
                && x < end
                && x > a[0].min(b[0])
                && x < a[0].max(b[0])
                && x > c[0].min(d[0])
                && x < c[0].max(d[0])
            {
                cuts.push(x);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut ranges = Vec::with_capacity(strip.len());
    let mut full = |x: f64| {
        ranges.clear();
        for triangle in strip {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for i in 0..3 {
                let a = triangle[i];
                let b = triangle[(i + 1) % 3];
                if x < a[0].min(b[0]) - EPS || x > a[0].max(b[0]) + EPS {
                    continue;
                }
                if a[0] == b[0] {
                    lo = lo.min(a[1]).min(b[1]);
                    hi = hi.max(a[1]).max(b[1]);
                } else {
                    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
                    let y = a[1] + (b[1] - a[1]) * t;
                    lo = lo.min(y);
                    hi = hi.max(y);
                }
            }
            if hi > lo {
                ranges.push((lo, hi));
            }
        }
        ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut reach = -R;
        for &(lo, hi) in &ranges {
            if lo > reach + EPS {
                return false;
            }
            reach = reach.max(hi);
            if reach >= R - EPS {
                return true;
            }
        }
        false
    };
    full(start)
        && cuts
            .windows(2)
            .all(|p| full((p[0] + p[1]) * 0.5) && full(p[1]))
}

struct Route {
    mouth: [f64; 2],
    normal: [f64; 2],
    floor: f64,
    start: f64,
    end: f64,
}

impl Route {
    fn local(&self, point: [f64; 2]) -> [f64; 2] {
        let x = point[0] - self.mouth[0];
        let z = point[1] - self.mouth[1];
        let [nx, nz] = self.normal;
        [-x * nx - z * nz, x * nz - z * nx]
    }

    fn point(&self, depth: f64) -> [f64; 3] {
        [
            self.mouth[0] - depth * self.normal[0],
            self.floor,
            self.mouth[1] - depth * self.normal[1],
        ]
    }

    // Conservative bounds in the door frame. Do not discard vertical faces
    // whose XZ projection has zero area, or overhead faces below head height.
    fn blocked(&self, points: &[[f64; 3]]) -> bool {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &[x, y, z] in points {
            if ![x, y, z].iter().all(|v| v.is_finite()) {
                return true;
            }
            let [depth, side] = self.local([x, z]);
            for (i, value) in [depth, side, y].into_iter().enumerate() {
                min[i] = min[i].min(value);
                max[i] = max[i].max(value);
            }
        }
        max[0] >= self.start - R
            && min[0] <= self.end + R
            && max[1] >= -R
            && min[1] <= R
            && max[2] > self.floor + EPS
            && min[2] <= self.floor + HEIGHT
    }

    fn floor_supported(&self, walk: &[Tri]) -> bool {
        let mut strip = Vec::new();
        for triangle in walk {
            if !triangle.iter().flatten().all(|v| v.is_finite()) {
                return false;
            }
            let t = triangle.map(|[x, _, z]| self.local([x, z]));
            if t.iter().all(|p| p[0] < self.start - EPS)
                || t.iter().all(|p| p[0] > self.end + R + EPS)
                || t.iter().all(|p| p[1] < -R - EPS)
                || t.iter().all(|p| p[1] > R + EPS)
            {
                continue;
            }
            if triangle.iter().any(|p| (p[1] - self.floor).abs() > EPS) {
                return false;
            }
            strip.push(t);
            if strip.len() > 48 {
                return false;
            }
        }
        supported(&strip, self.start, self.end + R)
    }
}

// Verify the whole swept strip including the end caps of an interior leg.
// The same proof covers the return walk along that segment.
fn inside_leg(
    entry: &KitEntry,
    from: [f64; 3],
    to: [f64; 3],
    items: Option<&HouseItems>,
) -> Option<()> {
    let dx = from[0] - to[0];
    let dz = from[2] - to[2];
    let length = dx.hypot(dz);
    if length <= EPS {
        return None;
    }
    let route = Route {
        mouth: [from[0], from[2]],
        normal: [dx / length, dz / length],
        floor: from[1],
        start: -R,
        end: length,
    };
    if !route.floor_supported(&entry.walk) {
        return None;
    }
    clear(entry, &route, items)
}

fn clear(entry: &KitEntry, route: &Route, items: Option<&HouseItems>) -> Option<()> {
    let inner = &entry.interior;
    if entry.barrier.iter().any(|t| route.blocked(t)) {
        return None;
    }
    for wall in inner.walls.iter().chain(&inner.leaves) {
        let (x0, z0) = wall.basis.at(wall.s0, wall.w0);
        let (x1, z1) = wall.basis.at(wall.s1, wall.w1);
        let (x2, z2) = wall.basis.at(wall.s0, wall.w1);
        let (x3, z3) = wall.basis.at(wall.s1, wall.w0);
        if route.blocked(&[
            [x0, wall.y0, z0],
            [x1, wall.y1, z1],
            [x2, wall.y0, z2],
            [x3, wall.y1, z3],
        ]) {
            return None;
        }
    }
    let boxes = if let Some(id) = inner.template {
        let items = items?;
        let plan = items.plan(id)?;
        // The collider API can omit unresolved or movable placements. A
        // partial list cannot prove that an entrance is free of furniture.
        if plan.archetype != "house" || plan.storeys != 1 || !plan.placements.is_empty() {
            return None;
        }
        items.colliders(plan, &entry.id, inner.plan_pose.as_ref()?)
    } else {
        if inner.plan_pose.is_some() || !inner.rooms.is_empty() {
            return None;
        }
        crate::yards::plan_solids(&entry.id)
    };
    for solid in boxes {
        let [x, y, z] = solid.center;
        let [dx, dy, dz] = solid.half;
        let (sin, cos) = solid.yaw.sin_cos();
        let bounds: [[f64; 3]; 8] = std::array::from_fn(|k| {
            let u = if k & 1 == 0 { -dx } else { dx };
            let v = if k & 2 == 0 { -dz } else { dz };
            [
                x + cos * u + sin * v,
                y + if k & 4 == 0 { -dy } else { dy },
                z - sin * u + cos * v,
            ]
        });
        if route.blocked(&bounds) {
            return None;
        }
    }
    Some(())
}

pub(super) fn passage(
    entry: &KitEntry,
    receipt: &LoadedResidence,
    items: Option<&HouseItems>,
) -> Option<VenueLayout> {
    let inner = &entry.interior;
    let door = &entry.door;
    let [(floor, polygons)] = inner.floors.as_slice() else {
        return None;
    };
    let [nx, nz] = entry.normal;
    let [ux, uz] = door.basis.u;
    if receipt.revision == 0
        || receipt.units != 1
        || receipt.level != 0
        || entry.id.trim().is_empty()
        || entry.id != receipt.building_id
        || receipt.door != entry.mouth
        || receipt.normal != entry.normal
        || receipt.floor_y != *floor
        || entry.normal != door.basis.n
        || ![
            nx,
            nz,
            ux,
            uz,
            *floor,
            entry.floor,
            entry.sill,
            entry.swing,
            entry.leaf_yaw,
            door.s0,
            door.s1,
            door.y0,
            door.y1,
            door.recess_s0,
            door.recess_s1,
        ]
        .iter()
        .all(|v| v.is_finite())
        || !entry
            .leaf_half
            .iter()
            .chain(&entry.leaf_centre)
            .chain(&entry.hinge)
            .chain(&entry.leaf_mid)
            .chain(&entry.mouth)
            .chain(&receipt.outside)
            .all(|v| v.is_finite())
        || (nx.hypot(nz) - 1.0).abs() > EPS
        || (ux.hypot(uz) - 1.0).abs() > EPS
        || (nx * ux + nz * uz).abs() > EPS
        || (entry.floor - floor).abs() > EPS
        || (entry.sill - floor).abs() > EPS
        || (door.y0 - entry.sill - 0.02).abs() > EPS
        || door.aperture.trim().is_empty()
        || !door.steps.is_empty()
        || entry.entry_gate.is_some()
        || !inner.steps.is_empty()
        || !inner.exits.is_empty()
        || !inner.flights.is_empty()
        || inner
            .ceilings
            .iter()
            .any(|(y, _, _)| !y.is_finite() || *y < floor + HEIGHT)
        || !inner.interactive_doors.is_empty()
        || inner.garage_opening.is_some()
        || inner
            .rooms
            .iter()
            .any(|r| matches!(r.kind.as_str(), "shop" | "office" | "restaurant" | "cafe"))
        || crate::shops::is_shop(entry)
        || entry.ring.len() < 3
        || !entry.ring.iter().flatten().all(|v| v.is_finite())
        || polygons.is_empty()
        || polygons
            .iter()
            .any(|p| p.len() < 3 || !p.iter().flatten().all(|v| v.is_finite()))
    {
        return None;
    }
    let mut route = Route {
        mouth: entry.mouth,
        normal: entry.normal,
        floor: *floor,
        start: 0.,
        end: 0.,
    };
    let [start, outside_side] = route.local(receipt.outside);
    let [depth, side] = route.local(entry.leaf_mid);
    let [hinge_depth, hinge_side] = route.local([entry.hinge[0], entry.hinge[2]]);
    let (lx, lz) = door.leaf_centre_xz();
    let (hx, hz) = door.hinge_xz();
    let width = door.s1 - door.s0;
    let thickness = entry.leaf_half[2];
    let tip = [lx - hx, lz - hz];
    if ![lx, lz, hx, hz].iter().all(|v| v.is_finite())
        || !(-2.0..=(-0.3 + EPS)).contains(&start)
        || outside_side.abs() > EPS
        || !(0.0..=0.30).contains(&depth)
        || side.abs() > EPS
        || (lx - entry.leaf_mid[0]).hypot(lz - entry.leaf_mid[1]) > EPS
        || (hx - entry.hinge[0]).hypot(hz - entry.hinge[2]) > EPS
        || (entry.hinge[1] - entry.sill).abs() > EPS
        || (entry.leaf_centre[0] - lx).hypot(entry.leaf_centre[2] - lz) > EPS
        || (entry.leaf_centre[1] - (door.y1 + door.y0) * 0.5).abs() > EPS
        || (entry.leaf_half[0] * 2.0 - width).abs() > EPS
        || (entry.leaf_half[1] * 2.0 - (door.y1 - door.y0)).abs() > EPS
        || (entry.leaf_yaw.cos() * uz + entry.leaf_yaw.sin() * ux).abs() > EPS
        || door.y1 - floor < HEIGHT
        || thickness <= 0.0
        || width * 0.5 <= R + thickness
        || door.recess_s1 - door.recess_s0 < 2.0 * R
        || (hinge_depth - depth).abs() > EPS
        || (hinge_side.abs() - width * 0.5).abs() > EPS
        || entry.swing.abs() != 1.0
        || entry.swing * (tip[1] * nx - tip[0] * nz) >= 0.0
    {
        return None;
    }
    route.start = start;
    // The standing capsule must clear the entire swept leaf, even as it closes.
    route.end = depth + width.hypot(thickness) + R;
    // LifeSim's owner vestibule must still be within two metres of the mouth.
    if route.end > 2.0 {
        return None;
    }
    let mark = route.point(route.end);
    // KitDoors::leaf_pose uses 1.85 times the closed hinge-to-centre
    // arm, not the physical tip of the leaf. Match that exact latch.
    let latch = [hx + tip[0] * 1.85, hz + tip[1] * 1.85];
    let [latch_depth, latch_side] = route.local(latch);
    let push_depth = latch_depth - 0.43;
    if push_depth < start - EPS
        || push_depth > 0.0
        || latch_depth.hypot(latch_side) > 1.1
        || thickness + R >= 0.43
        || latch_side.abs() <= EPS
    {
        return None;
    }
    let push = route.point(push_depth);
    // Match interaction::waiting_mark on the pull side. The straight
    // diagonal from the inside mark would cross the door's swept sector.
    let lateral = 0.38 * latch_side.signum();
    let pull = [
        latch[0] - nx * 0.38 + nz * lateral,
        *floor,
        latch[1] - nz * 0.38 - nx * lateral,
    ];
    let [pull_depth, pull_side] = route.local([pull[0], pull[2]]);
    let corner = [mark[0] + nz * pull_side, *floor, mark[2] - nx * pull_side];
    // Beyond the tip's circular envelope, including the capsule margin.
    // Moving from the pull point towards the corner only increases this
    // distance. The return across the width stays behind the full arc.
    if (pull[0] - hx).hypot(pull[2] - hz) <= width.hypot(thickness) + R
        || pull_depth <= depth
        || pull_depth >= route.end
    {
        return None;
    }
    let inside = |ring: &[[f64; 2]], p: [f64; 2]| crate::kit_doors::inside(ring, p[0], p[1]);
    if inside(&entry.ring, receipt.outside)
        || [mark, corner, pull].iter().any(|&[x, _, z]| {
            !inside(&entry.ring, [x, z]) || !polygons.iter().any(|p| inside(p, [x, z]))
        })
        || !route.floor_supported(&entry.walk)
    {
        return None;
    }
    clear(entry, &route, items)?;
    inside_leg(entry, mark, corner, items)?;
    inside_leg(entry, corner, pull, items)?;
    let outside = [receipt.outside[0], *floor, receipt.outside[1]];
    let mouth = [receipt.door[0], *floor, receipt.door[1]];
    Some(VenueLayout {
        building_id: entry.id.clone(),
        name: String::new(),
        kind: VenueKind::House,
        floor_y: *floor,
        entrance_outside: outside,
        entrance_inside: mark,
        door_center: mouth,
        door_normal: receipt.normal,
        radius_m: route.end.hypot(pull_side) + R,
        slots: Vec::new(),
        cafe: None,
        nav_nodes: [outside, mouth, mark, push, corner, pull]
            .into_iter()
            .map(|pos| InteriorNavNode { pos })
            .collect(),
        nav_edges: vec![(0, 1), (1, 2), (0, 3), (2, 4), (4, 5)],
    })
}

/// Use the caller's measured entry, never a generated replacement. The
/// installed search may inspect many valid addresses before finding a passage.
#[cfg(test)]
pub(super) fn check_installed(
    entry: &KitEntry,
    receipt: &LoadedResidence,
    items: Option<&HouseItems>,
) -> Option<VenueLayout> {
    let layout = passage(entry, receipt, items)?;
    assert_eq!(layout.kind, VenueKind::House);
    assert_eq!(layout.building_id, receipt.building_id);
    assert_eq!(
        layout.door_center,
        [receipt.door[0], receipt.floor_y, receipt.door[1]]
    );
    assert_eq!(layout.door_normal, receipt.normal);
    assert_eq!(
        layout.entrance_outside,
        [receipt.outside[0], receipt.floor_y, receipt.outside[1]]
    );
    assert!(layout.slots.is_empty() && layout.cafe.is_none());
    assert_eq!(layout.nav_nodes.len(), 6);
    assert_eq!(layout.nav_nodes[0].pos, layout.entrance_outside);
    assert_eq!(layout.nav_nodes[1].pos, layout.door_center);
    assert_eq!(layout.nav_nodes[2].pos, layout.entrance_inside);
    assert_eq!(
        layout.nav_edges,
        vec![(0, 1), (1, 2), (0, 3), (2, 4), (4, 5)]
    );
    let [x, y, z] = layout.entrance_inside;
    assert_eq!(y, receipt.floor_y);
    assert!(crate::kit_doors::inside(&entry.ring, x, z));
    let [hx, _, hz] = entry.hinge;
    let reach = (2.0 * entry.leaf_half[0]).hypot(entry.leaf_half[2]);
    assert!((x - hx).hypot(z - hz) > reach + R);
    let [nx, nz] = receipt.normal;
    let latch = [
        hx + 1.85 * (entry.leaf_mid[0] - hx),
        hz + 1.85 * (entry.leaf_mid[1] - hz),
    ];
    let [px, py, pz] = layout.nav_nodes[3].pos;
    assert_eq!(py, y);
    assert!(((px - latch[0]) * nx + (pz - latch[1]) * nz - 0.43).abs() < EPS);
    assert!(((px - receipt.door[0]) * nz - (pz - receipt.door[1]) * nx).abs() < EPS);
    let [cx, cy, cz] = layout.nav_nodes[4].pos;
    let [wx, wy, wz] = layout.nav_nodes[5].pos;
    assert_eq!([cy, wy], [y, y]);
    assert!(((cx - x) * nx + (cz - z) * nz).abs() < EPS);
    assert!(((cx - wx) * nz - (cz - wz) * nx).abs() < EPS);
    assert!(((wx - latch[0]) * nx + (wz - latch[1]) * nz + 0.38).abs() < EPS);
    assert!(((wx - latch[0]) * nz - (wz - latch[1]) * nx).abs() > 0.38 - EPS);
    assert!((wx - hx).hypot(wz - hz) > reach + R);
    assert!(entry.walk.iter().any(|t| {
        let signs = std::array::from_fn::<_, 3, _>(|i| {
            let a = t[i];
            let b = t[(i + 1) % 3];
            (b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0])
        });
        t.iter().all(|p| (p[1] - y).abs() < EPS)
            && (signs.iter().all(|&v| v >= -EPS) || signs.iter().all(|&v| v <= EPS))
    }));
    Some(layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_kit::{doors::FrontDoor, frame::Basis};
    use eo_render::enterable::{BasisBox, Interior};

    fn floor_band(x0: f64, x1: f64, z0: f64, z1: f64) -> [Tri; 2] {
        let p = |x, z| [x, 12., z];
        [
            [p(x0, z0), p(x1, z0), p(x1, z1)],
            [p(x0, z0), p(x1, z1), p(x0, z1)],
        ]
    }

    fn house() -> (KitEntry, LoadedResidence) {
        let ring = vec![[0., 0.], [6., 0.], [6., 4.], [0., 4.]];
        let basis = Basis {
            origin: [6., 4.],
            u: [-1., 0.],
            n: [0., 1.],
        };
        let mut walk = floor_band(0., 6., 0., 4.).to_vec();
        walk.extend(floor_band(1.4, 2.6, 3.8, 4.3));
        let entry = KitEntry {
            building: 7,
            id: "7".into(),
            floor: 12.,
            sill: 12.,
            walk,
            barrier: vec![],
            door: FrontDoor {
                aperture: "front".into(),
                edge: Some(2),
                basis,
                s0: 3.55,
                s1: 4.45,
                y0: 12.02,
                y1: 14.1,
                w0: -0.2,
                w1: -0.2,
                hinge_s: 3.55,
                hinge_w: -0.2,
                recess_s0: 3.4,
                recess_s1: 4.6,
                steps: vec![],
            },
            leaf_centre: [2., 13.06, 3.8],
            leaf_half: [0.45, 1.04, 0.03],
            leaf_yaw: std::f64::consts::PI,
            hinge: [2.45, 12., 3.8],
            swing: -1.,
            mouth: [2., 4.],
            leaf_mid: [2., 3.8],
            normal: basis.n,
            ring: ring.clone(),
            interior: Interior {
                floors: vec![(12., vec![ring])],
                ..Default::default()
            },
            entry_gate: None,
        };
        let receipt = LoadedResidence {
            building_id: entry.id.clone(),
            units: 1,
            level: 0,
            revision: 3,
            floor_y: 12.,
            door: entry.mouth,
            normal: entry.normal,
            outside: [2., 4.3],
        };
        (entry, receipt)
    }

    #[test]
    fn exact_frontage_and_supported_stance_without_slots() {
        let (entry, receipt) = house();
        let layout = check_installed(&entry, &receipt, None).unwrap();
        assert_eq!(layout.entrance_inside[0], 2.);
        assert!(layout.entrance_inside[2] < 2.54);
        assert_eq!(entry.swing, -1.);
    }

    #[test]
    fn handing_follows_the_real_latch_and_the_return_avoids_the_swing() {
        let (mut entry, receipt) = house();
        let left = check_installed(&entry, &receipt, None).unwrap();
        entry.door.hinge_s = entry.door.s1;
        entry.hinge[0] = 1.55;
        entry.swing = 1.;
        let right = check_installed(&entry, &receipt, None).unwrap();
        assert_eq!(left.nav_nodes[3].pos, right.nav_nodes[3].pos);
        for i in [4, 5] {
            assert!(left.nav_nodes[i].pos[0] < 2.);
            assert!(right.nav_nodes[i].pos[0] > 2.);
            assert!((left.nav_nodes[i].pos[0] + right.nav_nodes[i].pos[0] - 4.).abs() < EPS);
        }
        entry
            .barrier
            .push([[2.8, 12., 3.1], [2.8, 14., 3.1], [2.8, 12., 3.2]]);
        assert!(passage(&entry, &receipt, None).is_none());
    }

    #[test]
    fn refuses_a_pull_mark_inside_the_swept_leaf_and_a_push_outside_the_apron() {
        let (mut entry, receipt) = house();
        entry.door.s0 = 3.5;
        entry.door.s1 = 4.5;
        entry.door.hinge_s = 3.5;
        entry.hinge[0] = 2.5;
        entry.leaf_half[0] = 0.5;
        assert!(passage(&entry, &receipt, None).is_none());
        let (mut entry, receipt) = house();
        entry.door.w0 = -0.1;
        entry.door.w1 = -0.1;
        entry.door.hinge_w = -0.1;
        entry.hinge[2] = 3.9;
        entry.leaf_mid[1] = 3.9;
        entry.leaf_centre[2] = 3.9;
        assert!(passage(&entry, &receipt, None).is_none());
    }

    #[test]
    fn refuses_missing_apron_and_off_center_gap_between_supported_endpoints() {
        let (mut entry, receipt) = house();
        entry.walk.truncate(2);
        assert!(passage(&entry, &receipt, None).is_none());
        entry.walk = floor_band(0., 6., 0., 3.).to_vec();
        entry.walk.extend(floor_band(0., 6., 3.01, 4.3));
        entry.walk.extend(floor_band(0., 2.1, 3., 3.01));
        entry.walk.extend(floor_band(2.2, 2.6, 3., 3.01));
        assert!(passage(&entry, &receipt, None).is_none());
        entry.walk.extend(floor_band(2.1, 2.2, 3., 3.01));
        assert!(passage(&entry, &receipt, None).is_some());
    }

    #[test]
    fn refuses_partition_overhead_obstacle_and_unresolved_items() {
        let (mut entry, receipt) = house();
        entry.interior.walls.push(BasisBox {
            basis: entry.door.basis,
            s0: 3.8,
            s1: 4.2,
            w0: -1.,
            w1: -0.95,
            y0: 12.,
            y1: 14.,
        });
        assert!(passage(&entry, &receipt, None).is_none());
        entry.interior.walls.clear();
        entry
            .barrier
            .push([[1.8, 13.79, 3.2], [2.2, 13.79, 3.2], [2., 13.79, 3.3]]);
        assert!(passage(&entry, &receipt, None).is_none());
        entry.barrier.clear();
        entry.interior.template = Some("missing-plan");
        assert!(passage(&entry, &receipt, None).is_none());
    }

    #[test]
    fn refuses_wrong_receipt_multiple_levels_and_outward_or_narrow_leaf() {
        let (mut entry, mut receipt) = house();
        receipt.normal = [0., -1.];
        assert!(passage(&entry, &receipt, None).is_none());
        receipt.normal = entry.normal;
        receipt.units = 2;
        assert!(passage(&entry, &receipt, None).is_none());
        receipt.units = 1;
        entry.interior.floors.push((15., vec![entry.ring.clone()]));
        assert!(passage(&entry, &receipt, None).is_none());
        entry.interior.floors.pop();
        entry.swing = 1.;
        assert!(passage(&entry, &receipt, None).is_none());
        entry.swing = -1.;
        entry.door.s0 = 3.65;
        entry.door.s1 = 4.35;
        entry.door.hinge_s = 3.65;
        entry.hinge[0] = 2.35;
        entry.leaf_half[0] = 0.35;
        assert!(passage(&entry, &receipt, None).is_none());
    }
}
