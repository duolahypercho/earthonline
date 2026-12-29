//! A known doorway and a passable leaf are different facts. Geometry comes
//! from a fitted entry. Each new movement tick consumes the current latch
//! sample from the existing shop / residential interaction feed.
use super::{mesh::Point, perception::Occluder, solid::Solids};
use crate::interaction::DoorLeaf;
use anyhow::{Result, ensure};
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy, Debug)]
pub struct Door {
    pub id: u64,
    pub hinge: Point,
    pub centre: Point,
    pub half: Point,
    pub yaw: f64,
    pub swing: f64,
    pub sill: f64,
    pub outward: [f64; 2],
}

impl Door {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.id > 0
                && self.id != u64::MAX
                && self
                    .hinge
                    .iter()
                    .chain(&self.centre)
                    .chain(&self.half)
                    .chain(&self.outward)
                    .chain([&self.sill, &self.yaw, &self.swing])
                    .all(|x| x.is_finite() && x.abs() < 1e9)
                && self.half.iter().all(|&x| x > 0.)
                && self.half[0] < 4.
                && self.half[1] < 5.
                && self.half[2] < self.half[0]
                && (self.swing.abs() - 1.).abs() < 1e-5
                && (self.outward[0].hypot(self.outward[1]) - 1.).abs() < 0.001,
            "invalid fitted entrance"
        );
        let d = (self.hinge[0] - self.centre[0]).hypot(self.hinge[2] - self.centre[2]);
        ensure!(d > 0.05 && d < 4., "invalid hinge arm");
        Ok(())
    }

    fn arm(&self, angle: f64) -> (f64, f64) {
        let (s, c) = (self.swing * angle).sin_cos();
        let [x, _, z] = self.centre;
        let (dx, dz) = (x - self.hinge[0], z - self.hinge[2]);
        (dx * c + dz * s, dz * c - dx * s)
    }
    fn handle(&self, angle: f64) -> Point {
        let (x, z) = self.arm(angle);
        [
            self.hinge[0] + 1.85 * x,
            self.sill + 1.,
            self.hinge[2] + 1.85 * z,
        ]
    }
    /// Reproduce the authored leaf sample for headless collision tests and
    /// native replay. The application owns its real opening progress.
    pub fn sample(&self, angle: f64, locked: bool, blocked: bool) -> DoorLeaf {
        let (s, c) = (self.yaw + self.swing * angle).sin_cos();
        let rest = self.handle(0.);
        let open = self.handle(FRAC_PI_2);
        DoorLeaf {
            latch: self.handle(angle),
            closed_latch: rest,
            normal: [s, 0., c],
            clearance: (2. * self.half[0] * (1. - angle.cos()) - self.half[2]).max(0.),
            pulls_out: (open[0] - rest[0]) * self.outward[0]
                + (open[2] - rest[2]) * self.outward[1]
                > 0.,
            locked,
            blocked,
        }
    }
    /// Do not accept an equally wide open leaf from a neighbouring door.
    pub fn observed_angle(&self, leaf: DoorLeaf) -> Option<f64> {
        let delta = crate::geom::normalize_angle(leaf.normal[0].atan2(leaf.normal[2]) - self.yaw);
        let angle = delta * self.swing;
        if !(-1e-6..=FRAC_PI_2 + 1e-6).contains(&angle) {
            return None;
        }
        let angle = angle.clamp(0., FRAC_PI_2);
        let expected = self.sample(angle, leaf.locked, leaf.blocked);
        let near = |a: Point, b: Point| a.into_iter().zip(b).all(|(x, y)| (x - y).abs() < 0.002);
        (near(expected.latch, leaf.latch)
            && near(expected.closed_latch, leaf.closed_latch)
            && near(expected.normal, leaf.normal)
            && (expected.clearance - leaf.clearance).abs() < 0.002
            && leaf.pulls_out == expected.pulls_out)
            .then_some(angle)
    }
    pub fn shape(&self, angle: f64) -> Occluder {
        let (s, c) = (self.yaw + angle * self.swing).sin_cos();
        let (dx, dz) = self.arm(angle);
        let [hx, _, hz] = self.hinge;
        let (x, y, z) = (hx + dx, self.centre[1], hz + dz);
        let [a, b, d] = self.half;
        Occluder {
            id: self.id,
            y: [y - b, y + b],
            ring: [[-a, -d], [a, -d], [a, d], [-a, d]]
                .map(|[u, v]| [x + c * u + s * v, z - s * u + c * v])
                .to_vec(),
        }
    }
}

/// A shop closer only drives its leaf, never the visitor. The replay begins
/// with the panel held open by the venue. Release it once the visitor has
/// stepped indoors beyond the tip's entire swept arc. A closing leaf must
/// stop before it would reach a returning person.
#[derive(Clone, Copy, Debug)]
pub struct Closer {
    fraction: f64,
    released: bool,
    traversing: bool,
}
impl Closer {
    pub fn opened() -> Self {
        Self {
            fraction: 1.,
            released: false,
            traversing: false,
        }
    }
    pub fn step(
        &mut self,
        door: Door,
        point: Point,
        radius: f64,
        height: f64,
        dt: f64,
    ) -> Result<f64> {
        door.validate()?;
        ensure!(
            point.into_iter().all(f64::is_finite)
                && (0.15..=0.65).contains(&radius)
                && (1.0..=2.5).contains(&height)
                && dt.is_finite()
                && (0.0..=0.10).contains(&dt),
            "bad closer sample"
        );
        let angle = |t: f64| t * t * (3. - 2. * t) * FRAC_PI_2;
        let u = (point[0] - door.centre[0]) * door.outward[1]
            - (point[2] - door.centre[2]) * door.outward[0];
        let near = door.depth(point).abs() <= radius
            && u.abs() + radius <= door.half[0]
            && (point[1] - door.sill).abs() < 0.3;
        if near {
            self.traversing = true;
        }
        if !self.released
            && self.traversing
            && door.depth(point) > radius
            && door.beyond_swing(point, radius)
        {
            self.released = true;
        }
        if self.released && self.fraction > 0. {
            let next = (self.fraction - dt / 0.45).max(0.);
            let a = angle(self.fraction);
            let b = angle(next);
            let half = (a - b).abs() * door.reach() * 0.5;
            // Conservative mid-angle envelope bounds every point traversed
            // by the rigid panel, including both ends of this physics step.
            let leaf = Solids::new(vec![door.shape(0.5 * (a + b))])?;
            if leaf.clear(point, point, radius + half, height) {
                self.fraction = next;
            }
        }
        Ok(angle(self.fraction))
    }
}
impl Door {
    fn reach(self) -> f64 {
        super::diff(self.hinge, self.centre) + self.half[0].hypot(self.half[2])
    }
    fn depth(self, p: Point) -> f64 {
        (self.centre[0] - p[0]) * self.outward[0] + (self.centre[2] - p[2]) * self.outward[1]
    }
    fn beyond_swing(self, p: Point, radius: f64) -> bool {
        super::diff(self.hinge, p) > self.reach() + radius + 0.04
    }
    /// The far side of a push door may contain an aisle behind the open
    /// leaf. Look for a supported spot in the receiving room, clear of the
    /// *whole* sweep. This is derived from the measured hinge, not a route
    /// marker authored for a particular resident, building or chair.
    pub(super) fn receiving_point(
        self,
        site: &super::Survey,
        allowed: &[bool],
        known: &std::collections::BTreeSet<u64>,
    ) -> Option<u32> {
        if self.sample(FRAC_PI_2, false, false).pulls_out {
            return None;
        }
        let distance = self.reach() + site.radius + 0.10;
        let aim = [
            self.centre[0] - distance * self.outward[0],
            self.sill,
            self.centre[2] - distance * self.outward[1],
        ];
        site.mesh.nearest(aim, 1.12, |i| {
            let p = site.mesh.point(i);
            let z = site.mesh.zone(i);
            z > 0
                && allowed[z as usize]
                && (p[1] - self.sill).abs() < 0.28
                && self.depth(p) > site.radius
                && self.beyond_swing(p, site.radius)
                && site
                    .solids
                    .hits(p, p, site.radius, site.standing)
                    .iter()
                    .all(|id| !known.contains(id))
        })
    }
}

/// Sampled motion with a conservative expansion between substeps. The closed
/// plane remains solid until the live opening actually admits this body.
pub(super) struct LeafFrame {
    pub angle: f64,
    pub sight: Occluder,
    pub solid: Solids,
    pub passable: bool,
    padding: f64,
    previous: f64,
}
impl LeafFrame {
    pub fn update(
        frame: &mut Option<Self>,
        door: Door,
        live: Option<DoorLeaf>,
        radius: f64,
    ) -> Result<()> {
        let angle = live.and_then(|l| door.observed_angle(l));
        let passable = angle.is_some()
            && live.is_some_and(|l| l.passable() && !l.locked && l.clearance >= radius * 2.);
        let angle = angle.unwrap_or(0.);
        let previous = frame.as_ref().map_or(angle, |f| f.angle);
        if frame
            .as_ref()
            .is_some_and(|f| f.angle == angle && f.passable == passable && f.previous == previous)
        {
            return Ok(());
        }
        let length = (door.centre[0] - door.hinge[0]).hypot(door.centre[2] - door.hinge[2])
            + door.half[0].hypot(door.half[2]);
        let travel = (previous - angle).abs() * length;
        let n = (travel / 0.025).ceil().max(1.) as usize;
        let mut shapes = Vec::with_capacity(n + 2);
        if previous != angle {
            for i in 0..n {
                shapes.push(door.shape(previous + (angle - previous) * (i as f64 / n as f64)))
            }
        }
        let sight = door.shape(angle);
        shapes.push(sight.clone());
        if !passable && angle != 0. {
            shapes.push(door.shape(0.))
        }
        *frame = Some(Self {
            angle,
            previous,
            sight,
            solid: Solids::new(shapes)?,
            passable,
            padding: travel / (2. * n as f64),
        });
        Ok(())
    }
    pub fn clear(&self, a: Point, b: Point, r: f64, h: f64) -> bool {
        self.solid.clear(a, b, r + self.padding, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hinge() -> Door {
        Door {
            id: 12,
            hinge: [-0.55, 0., 0.],
            centre: [0., 1.05, 0.],
            half: [0.55, 1.05, 0.02],
            yaw: 0.,
            swing: -1.,
            sill: 0.,
            outward: [0., -1.],
        }
    }
    #[test]
    fn closer_waits_for_the_actual_crossing_and_stops_for_returning_bodies() {
        let d = hinge();
        let mut closer = Closer::opened();
        let step = |s: &mut Closer, p| s.step(d, p, 0.34, 1.84, 1. / 60.).unwrap();
        // Being on the inside of a projection of the wall does not mean
        // someone has crossed this entrance. This includes the next street.
        for p in [
            [8., 0., 5.],
            [8., 0., 0.],
            [0., 3., 0.],
            [0., 3., 5.],
            [0., 0., -0.4],
            [0., 0., 0.],
            [0., 0., 0.51],
        ] {
            assert_eq!(step(&mut closer, p), FRAC_PI_2);
        }
        let clear = [0., 0., 2.0];
        let previous = step(&mut closer, clear);
        assert!(previous > 0. && previous < FRAC_PI_2);
        // A visitor doubles back to the open panel. Do not sweep through.
        assert_eq!(step(&mut closer, [-0.55, 0., 0.61]), previous);
        let mut v = previous;
        for _ in 0..27 {
            let angle = step(&mut closer, clear);
            assert!((0.0..=v).contains(&angle));
            v = angle;
        }
        assert!(v < 1e-8);
        assert!(closer.step(d, clear, 0.34, 1.84, f64::NAN).is_err());
    }
    #[test]
    fn only_the_matching_clear_live_panel_can_pass() {
        let d = hinge();
        d.validate().unwrap();
        for a in [0., 0.12, 0.7, 1.5, FRAC_PI_2] {
            assert!((d.observed_angle(d.sample(a, false, false)).unwrap() - a).abs() < 1e-7);
        }
        let mut frame = None;
        let clear = |f: &Option<LeafFrame>| {
            f.as_ref()
                .unwrap()
                .clear([0., 0., -0.4], [0., 0., 0.4], 0.3, 1.85)
        };
        LeafFrame::update(&mut frame, d, None, 0.3).unwrap();
        assert!(!clear(&frame));
        let open = d.sample(FRAC_PI_2, false, false);
        LeafFrame::update(&mut frame, d, Some(open), 0.3).unwrap();
        assert!(!clear(&frame));
        LeafFrame::update(&mut frame, d, Some(open), 0.3).unwrap();
        assert!(clear(&frame));
        for state in [
            Some(DoorLeaf {
                locked: true,
                ..open
            }),
            Some(DoorLeaf {
                blocked: true,
                ..open
            }),
            Some(DoorLeaf {
                closed_latch: [3., 1., 4.],
                ..open
            }),
            Some(d.sample(0., false, false)),
            None,
        ] {
            LeafFrame::update(&mut frame, d, state, 0.3).unwrap();
            assert!(!clear(&frame));
        }
    }
}
