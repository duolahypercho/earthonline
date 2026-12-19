//! Central Subway islands consist of two independently fitted hall meshes.
//! Evaluate the two track edges, floor leaves and obstacles in their own
//! local coordinates. Switching sides preserves the passenger's world XZ.
use super::{Line, Network, Platform, geo};
use crate::trains::PlatformFit;
use glam::DVec3;

// Mission capsule plus 10 mm for the change of bearing across a board.
// Keep 300 mm from either track and 500 mm from each station end.
const BODY: f64 = 0.23;

struct Face<'a> {
    line: &'a Line,
    route: usize,
    stop: usize,
    mid: f64,
    center: DVec3,
    axis: DVec3,
    side: DVec3,
    fit: PlatformFit,
    lip: f64,
}

impl<'a> Face<'a> {
    fn new(net: &'a Network, route: usize, stop: usize) -> Option<Self> {
        let line = net.lines.get(route)?;
        if line.r.line != "T" {
            return None;
        }
        let mid = line.service.calls.get(stop)?.distance;
        let name = &line.r.stops[stop].name;
        let mut fit = line.platform_fits[stop];
        // Only the fitted, co-level T halls have the pitched joint and
        // a lift at marker zero with two staircase boards at +/-24 m.
        if line.boarding(stop) != 1.
            || !(24.0..48.0).contains(&line.span(stop))
            || !line.path.underground(mid)
            || fit.hinge == 0.
            || line.models.station_board(name, 0) == line.models.board
        {
            return None;
        }
        // Decode the same pivot and fixed-point squeeze as ag_pose.
        let bits = fit.bits();
        if bits != 0 {
            fit.hinge = ((bits >> 9) & 4095) as f32 * 0.001;
            fit.scale = (bits >> 21) as f32 / 2047.;
        }
        let [edge, _, width] = geo::platform(false, false);
        let lip = f64::from(fit.position(edge + width + 0.49));
        let center = line.point(mid);
        let axis = (line.point(mid + 0.1) - center).with_y(0.).normalize();
        Some(Self {
            line,
            route,
            stop,
            mid,
            center,
            axis,
            side: DVec3::Y.cross(axis),
            fit,
            lip,
        })
    }

    fn local(&self, p: DVec3) -> (f64, f64) {
        let z = (p - self.center).dot(self.axis);
        let [u, v] = self.line.path.xz_at(self.mid + z);
        ((p.x - u) * self.side.x + (p.z - v) * self.side.z, z)
    }

    // Horizontal clearance and height above rail in rail_geometry/central.rs.
    // Expand the lift, bench and stair/guard extents only after the squeeze.
    fn sample(&self, x: f64, z: f64) -> (f64, f64) {
        let [edge, floor, width] = geo::platform(false, false);
        let at = |dx: f32| f64::from(self.fit.position(edge + width + dx));
        let gap = |lo, hi, end: f64| (at(lo) - x).max(x - at(hi)).max(end);
        let room = (x - f64::from(edge) - (0.30 - BODY))
            .min(self.line.span(self.stop) - z.abs() - (0.50 - BODY))
            .min(gap(-1.421, 0.072, z.abs() - 1.305))
            .min(gap(-1.245, -0.7515, (z - 2.759).abs() - 1.12))
            .min(gap(-1.415, 0.087, (20.5925 - z.abs()).max(z.abs() - 27.95)));
        // The 490 mm trim leaf falls 16 mm. Where the leaves overlap,
        // the higher face supports the feet. Never span an uncovered gap.
        let t = (x - at(0.)) / (self.lip - at(0.));
        let height = f64::from(floor) - t.max(0.) * 0.016;
        (room, height)
    }
}

pub(super) fn step(net: &Network, p: &mut Platform, feet: DVec3, delta: DVec3) -> Option<DVec3> {
    let a = Face::new(net, p.route, p.stop)?;
    let (route, line) = net
        .lines
        .iter()
        .enumerate()
        .find(|(_, l)| l.r.line == "T" && l.r.direction != a.line.r.direction)?;
    let stop = line
        .r
        .stops
        .iter()
        .position(|s| s.name == a.line.r.stops[a.stop].name)?;
    let b = Face::new(net, route, stop)?;
    if (a.center.y - b.center.y).abs() > 0.005 || a.axis.dot(b.axis) > -0.99 {
        return None;
    }
    let sample = |at| {
        let (ax, az) = a.local(at);
        let (bx, bz) = b.local(at);
        // Reject a missing joint even if a single substep could skip it.
        if (a.lip - ax) + (b.lip - bx) < 0.01 {
            return None;
        }
        let (ar, ah) = a.sample(ax, az);
        let (br, bh) = b.sample(bx, bz);
        let y = (a.center.y + ah).max(b.center.y + bh);
        Some((ar.min(br), y))
    };
    let mut at = feet;
    let (mut room, mut y) = sample(at)?;
    // Keep the slide axes stable when the nearer service changes. Small
    // substeps stop a long frame from carrying a walker through a guard.
    let basis = if a.line.r.direction == 0 { &a } else { &b };
    let steps = (delta.length() / 0.04).ceil() as usize;
    for _ in 0..steps {
        for axis in [basis.side, basis.axis] {
            let d = delta.dot(axis) / steps as f64;
            if d.abs() < 1e-10 {
                continue;
            }
            let next = at + axis * d;
            if let Some((gap, h)) = sample(next)
                && gap >= BODY
            {
                at = next;
                room = gap;
                y = h;
            }
        }
    }
    let (ax, az) = a.local(at);
    let (bx, bz) = b.local(at);
    let (face, x, z) = if bx + 0.05 < ax {
        (&b, bx, bz)
    } else {
        (&a, ax, az)
    };
    p.route = face.route;
    p.stop = face.stop;
    p.along = face.mid + z;
    p.across = x;
    // A radial limit also covers free look between movement ticks.
    p.camera_back = (room - 0.12).clamp(0., 1.6);
    Some(at.with_y(y))
}
