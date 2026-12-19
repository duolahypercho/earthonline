//! Walk both sides of the single island at each Mission station. The
//! southbound line places the furniture for both directions of service.
use super::{Line, Network, PlatformFit, geo, rail};
use glam::DVec3;

// Dimensions in rail_geometry/mission.rs before the island's transverse
// squeeze. Apply the passenger's radius *after* transforming the geometry.
const BODY: f64 = 0.22;
const CORE: f32 = 1.695;
const GRIP: f32 = CORE - 0.255 - 0.152;
const FIRST: f64 = -3.22;
const RUN: f64 = 0.299;
const RISE: f64 = 0.17;
const LANDING: f64 = FIRST + 9. * RUN + 0.62;

fn height(fit: PlatformFit, x: f64, z: f64) -> Option<f64> {
    // The boards have 24 m centres. Only markers 0, +/-2 and +/-3 have
    // anything below head height. The remaining space connects both faces.
    let marker = (z / 24.).round();
    let t = z - 24. * marker;
    if t.abs() > 4. + BODY {
        return Some(0.);
    }
    let [edge, _, width] = geo::platform(true, false);
    let core = edge + width + 0.434;
    let at = |u: f32| f64::from(fit.position(core + u));
    let inside = |half: f32| x > at(-half) - BODY && x < at(half) + BODY;
    if !inside(CORE) {
        return Some(0.);
    }
    match marker.abs() as i32 {
        0 | 3 => {
            // Projecting phones, lift doors and the cantilevered bench.
            let cabinet = t > -1.142 - 0.31 - BODY && t < 1.142 + 0.186 + BODY;
            let bench = inside(0.944) && (t + 2.98).abs() < 0.885 + BODY;
            (!cabinet && !bench).then_some(0.)
        }
        2 => {
            let up = t * marker.signum();
            if up < FIRST - 0.331 - BODY || up > 3.747 + 0.14 + BODY {
                return Some(0.);
            }
            // The continuous mezzanine soffit leaves 1.87 m clear at the
            // intermediate landing. There is no opening to the street.
            if x < at(-GRIP) + BODY || x > at(GRIP) - BODY || up > LANDING - BODY {
                return None;
            }
            // Match the elevation at each tread centre without jolting the
            // eye by 17 cm at once. The ninth tread extends across the landing.
            Some(((up - FIRST) / RUN + 0.5).clamp(0., 9.) * RISE)
        }
        _ => Some(0.),
    }
}

/// The two independently surveyed track centres diverge slightly along
/// the platform. Measure both edges at the player's longitudinal position.
fn offset(line: &Line, at: f64, origin: DVec3, side: DVec3) -> f64 {
    let [x, z] = line.path.xz_at(at);
    (x - origin.x) * side.x + (z - origin.z) * side.z
}

pub(super) fn step(
    net: &Network,
    route: usize,
    stop: usize,
    feet: DVec3,
    delta: DVec3,
) -> Option<DVec3> {
    let line = net.lines.get(route)?;
    let name = &line.r.stops.get(stop)?.name;
    rail::mission_index(name)?;
    if line.r.line != "BART" || line.models.station_board(name, 0) == line.models.board {
        return None;
    }
    let other = net
        .lines
        .iter()
        .find(|l| l.r.line == "BART" && l.r.direction != line.r.direction)?;
    let index = other.r.stops.iter().position(|s| s.name == *name)?;
    let [(out, i), (back, j)] = if line.r.direction == 0 {
        [(line, stop), (other, index)]
    } else {
        [(other, index), (line, stop)]
    };
    let mid = out.service.calls[i].distance;
    let opposite = back.service.calls[j].distance;
    let origin = out.point(mid);
    // Marker zero belongs to the outgoing section. Averaging the two
    // bearings at the surveyed node induces a slow sideways slide when
    // walking normally into a platform edge or a stair stop.
    let axis = (out.point(mid + 1.) - origin).with_y(0.).normalize();
    let side = DVec3::Y.cross(axis);
    let fit = out.platform_fits[i];
    let half = out.span(i).min(back.span(j)) - 0.45;
    let [edge, floor, _] = geo::platform(true, false);
    let clearance = f64::from(edge) + 0.30;
    let across = |x: f64, z: f64| {
        let left = offset(out, mid + z, origin, side) + clearance;
        let right = offset(back, opposite - z, origin, side) - clearance;
        x.clamp(left, right.max(left))
    };
    let support = |x: f64, z: f64| {
        let mark = mid + 24. * (z / 24.).round();
        height(fit, x - offset(out, mark, origin, side), z)
    };
    let mut z = (feet - origin).dot(axis).clamp(-half, half);
    let mut x = across((feet - origin).dot(side), z);
    let mut y = feet.y - origin.y - f64::from(floor);
    // Slide along the edges, including the handrails. A long frame cannot
    // carry the player across the walls or approach the stairs from behind.
    let steps = (delta.length() / 0.05).ceil().max(1.) as usize;
    let dx = delta.dot(side) / steps as f64;
    let dz = delta.dot(axis) / steps as f64;
    for _ in 0..steps {
        let u = across(x + dx, z);
        if let Some(h) = support(u, z) {
            x = u;
            y = h;
        }
        let v = (z + dz).clamp(-half, half);
        let u = across(x, v);
        if let Some(h) = support(u, v) {
            z = v;
            x = u;
            y = h;
        }
    }
    Some(origin + side * x + axis * z + DVec3::Y * (f64::from(floor) + y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trains::passenger::tests::network;

    #[test]
    fn train_mission_walk_crosses_both_islands_and_returns_down_each_flight() {
        let net = network();
        let (route, out) = net
            .lines
            .iter()
            .enumerate()
            .find(|(_, l)| l.r.line == "BART" && l.r.direction == 0)
            .unwrap();
        let (reverse, back) = net
            .lines
            .iter()
            .enumerate()
            .find(|(_, l)| l.r.line == "BART" && l.r.direction == 1)
            .unwrap();
        assert!(step(&net, route, 0, DVec3::ZERO, DVec3::ZERO).is_none());
        for name in ["16th Street Mission", "24th Street Mission"] {
            let i = out.r.stops.iter().position(|s| s.name == name).unwrap();
            let j = back.r.stops.iter().position(|s| s.name == name).unwrap();
            let mid = out.service.calls[i].distance;
            let [edge, floor, width] = geo::platform(true, false);
            let p = out.point(mid) + DVec3::Y * f64::from(floor);
            let along = (out.point(mid + 1.) - out.point(mid)).normalize();
            let side = DVec3::Y.cross(along);
            let centre = f64::from(out.platform_fits[i].position(edge + width + 0.434));
            let at = |x, z| p + side * x + along * z;
            let walk = |a, d| step(&net, route, i, a, d).unwrap();
            let other = |a, d| step(&net, reverse, j, a, d).unwrap();
            // Walk from one boarding zone to the other. Both route IDs must
            // use the same furniture even though the ways face opposite ends.
            let near = at(f64::from(edge) + 0.30, 24.);
            let far = walk(near, side * 15.);
            assert!((far - p).dot(side) > centre + 1.);
            assert!(other(far, -side * 15.).distance(near) < 0.005);
            assert!(other(far, side).distance(far) < 1e-6);
            for z in [0., -2.98, -72., 72.] {
                let hit = walk(at(2., z), side * 15.);
                assert!((hit - p).dot(side) < centre - BODY);
            }
            for sign in [-1., 1.] {
                let up = along * sign;
                let foot = at(centre, 44. * sign);
                let mut a = foot;
                for _ in 0..120 {
                    let b = other(a, up * 0.04);
                    assert!((0.0..0.024).contains(&(b.y - a.y)));
                    a = b;
                }
                assert!((a.y - p.y - 1.53).abs() < 1e-6, "{name} landing {a:?}");
                assert!(walk(a, up * 12.).distance(a) < 1e-6);
                let rail = walk(a, side * 6.);
                assert!((rail.y - a.y).abs() < 1e-6 && rail.distance(a) < 1.);
                let down = walk(a, -up * 4.);
                assert!((down.y - p.y).abs() < 1e-6 && down.distance(foot) < 0.3);
                let behind = at(centre, sign * 53.);
                let blocked = other(behind, -up * 10.);
                assert!(blocked.distance(behind) < 1.2 && (blocked.y - p.y).abs() < 1e-6);
            }
            let end = walk(near, along * 130.);
            assert!((end - p).dot(along) <= out.span(i) - 0.4);
        }
    }
}
