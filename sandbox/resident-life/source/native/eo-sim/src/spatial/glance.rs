//! Look along the current public façade while traversing a verified route.
//! The glance is a viewing direction, never a new route edge or an entrance.
use super::{
    Attention, Cue, Kind, Navigator, Phase, Point, angle, diff, frontage::Face, length,
    normalize_angle, pair, perception::Reason,
};

const LIMIT: f64 = std::f64::consts::FRAC_PI_4;
const TURN_RATE: f64 = 2.;
const DWELL: f64 = 0.28;
const REACH: f64 = 3.;

pub(super) struct Glance {
    enabled: bool,
    offset: f64,
    subject: Option<Cue>,
    credit: f64,
    face: Option<u32>,
}

impl Default for Glance {
    fn default() -> Self {
        Self {
            enabled: true,
            offset: 0.,
            subject: None,
            credit: 0.,
            face: None,
        }
    }
}

impl Glance {
    pub(super) fn reset_scan(&mut self) {
        self.credit = 0.;
        self.face = None;
    }

    pub(super) fn completed(&self) -> bool {
        self.credit >= DWELL
    }

    fn steer(&mut self, desired: f64, dt: f64) {
        let step = TURN_RATE * dt;
        self.offset += (desired.clamp(-LIMIT, LIMIT) - self.offset).clamp(-step, step);
    }

    fn sample(&mut self, face: u32, aligned: bool, dt: f64) {
        if !aligned || dt > 0.1 {
            self.reset_scan();
        } else if self.face == Some(face) {
            self.credit += dt;
        } else {
            // No credit for the interval before the first confirmed ray.
            self.reset_scan();
            self.face = Some(face);
        }
    }
}

impl Face {
    fn probe(self) -> Cue {
        // End just outside the wall. A solid at the endpoint must not count
        // as a blocker, but a separate intervening object still must.
        let mut at = self.wall;
        at[0] += 0.08 * self.outward[0];
        at[2] += 0.08 * self.outward[1];
        Cue {
            id: self.probe_id,
            at,
            kind: Kind::Target,
        }
    }

    fn along_street(self, next: Self, pos: Point, heading: f64) -> bool {
        if self.edge != next.edge || diff(pos, self.wall) > REACH {
            return false;
        }
        let forward = [heading.sin(), heading.cos()];
        let out = self.outward;
        let side = (pos[0] - self.wall[0]) * out[0] + (pos[2] - self.wall[2]) * out[1];
        let tangent = forward[0] * out[0] + forward[1] * out[1];
        let toward_next =
            (next.wall[0] - self.wall[0]) * forward[0] + (next.wall[2] - self.wall[2]) * forward[1];
        side > 0.25 && tangent.abs() < 0.6 && toward_next > 0.
    }
}

impl Navigator {
    /// Compare with the original stationary search on the same public survey.
    pub fn set_passing_glances(&mut self, enabled: bool) {
        self.glance = Glance {
            enabled,
            ..Glance::default()
        };
    }

    fn indexed_glance(&self) -> bool {
        self.glance.enabled && !self.site.public_faces(self.target.entrance).is_empty()
    }

    pub(super) fn view_yaw(&self) -> f64 {
        if self.glance.offset == 0. {
            self.pose.yaw
        } else {
            normalize_angle(self.pose.yaw + self.glance.offset)
        }
    }

    fn approaching_face(&self) -> Option<Face> {
        if self.located
            || self.zone() != 0
            || self.phase != Phase::Approaching
            || self.pose.speed < 0.2
            || self.hold
            || self.via.is_some()
            || self.remaining().last() != Some(&self.focus)
        {
            return None;
        }
        let faces = self.site.public_faces(self.target.entrance);
        let face = *faces.get(self.face_index)?;
        let next = *faces.get(self.face_index + 1)?;
        if face.node != self.focus || diff(self.pose.pos, self.site.mesh.point(face.node)) > REACH {
            return None;
        }
        let ahead = self.site.mesh.point(*self.remaining().first()?);
        let heading = angle(self.pose.pos, ahead);
        if normalize_angle(heading - self.pose.yaw).abs() > 0.35
            || !face.along_street(next, self.pose.pos, heading)
        {
            return None;
        }
        Some(face)
    }

    fn urgent(&self, cue: Cue) -> bool {
        if cue.kind != Kind::Obstacle {
            return false;
        }
        let mut eye = self.pose.pos;
        eye[1] += self.site.standing - 0.12;
        let range = length(eye, cue.at);
        if range <= 1.2 {
            return true;
        }
        if range > 2. {
            return false;
        }
        let mut prev = self.current;
        self.remaining().iter().take(6).any(|&next| {
            let edge = pair(prev, next);
            prev = next;
            self.site
                .affected
                .get(&edge)
                .is_some_and(|ids| ids.contains(&cue.id))
        })
    }

    pub(super) fn advance_glance(&mut self, dt: f64) {
        if !self.indexed_glance() {
            return;
        }
        let desired = self
            .glance
            .subject
            .filter(|cue| cue.kind != Kind::Target || self.approaching_face().is_some())
            .map_or(0., |cue| {
                normalize_angle(angle(self.pose.pos, cue.at) - self.pose.yaw)
            });
        self.glance.steer(desired, dt);
    }

    pub(super) fn sample_glance(&mut self, dt: f64) {
        if !self.indexed_glance() {
            return;
        }
        // A genuine obstruction can interrupt an inspection. A visible
        // entrance wins over casual salience, even during the dwell hold.
        let visible = self.vision.visible();
        let urgent = visible.iter().copied().find(|&cue| self.urgent(cue));
        let entry = visible
            .iter()
            .copied()
            .find(|c| c.kind == Kind::Entrance && c.id == self.target.entrance && self.zone() == 0);
        let face = self.approaching_face();
        let wall = face.map(Face::probe).filter(|&cue| self.sees_now(cue));
        self.glance.subject = urgent.or(entry).or(wall);
        if let Some(face) = face
            && urgent.is_none()
            && entry.is_none()
            && wall.is_some()
        {
            let bearing = normalize_angle(angle(self.pose.pos, face.wall) - self.pose.yaw);
            let aligned = (bearing.clamp(-LIMIT, LIMIT) - self.glance.offset).abs() < 0.12;
            self.glance.sample(face.node, aligned, dt);
        } else {
            self.glance.reset_scan();
        }
    }

    pub(super) fn present_attention(&self) -> Option<Attention> {
        if !self.indexed_glance() {
            return self.attention;
        }
        if let Some(mut cue) = self.glance.subject {
            let yaw = self.view_yaw();
            let error = normalize_angle(angle(self.pose.pos, cue.at) - yaw);
            if error.abs() > 0.01 {
                // Present the actual intermediate direction. Never move a
                // real cue in memory or claim a synthetic ray is an entrance.
                let distance = diff(self.pose.pos, cue.at);
                cue.at[0] = self.pose.pos[0] + distance * yaw.sin();
                cue.at[2] = self.pose.pos[2] + distance * yaw.cos();
                cue.kind = Kind::Target;
                cue.id = self.site.public_faces(self.target.entrance)[0].probe_id;
            }
            return Some(Attention {
                cue,
                weight: 1.,
                reason: Reason::Tracking,
            });
        }
        if self.glance.offset.abs() > 0.01 {
            // Follow the same angular return used by the next perception ray.
            let yaw = self.view_yaw();
            let at = [
                self.pose.pos[0] + 2. * yaw.sin(),
                self.pose.pos[1] + self.site.standing - 0.12,
                self.pose.pos[2] + 2. * yaw.cos(),
            ];
            let cue = Cue {
                id: self.site.public_faces(self.target.entrance)[0].probe_id,
                kind: Kind::Target,
                at,
            };
            return Some(Attention {
                cue,
                weight: 1.,
                reason: Reason::Releasing,
            });
        }
        let mut attention = self.attention?;
        let offset = normalize_angle(angle(self.pose.pos, attention.cue.at) - self.pose.yaw).abs();
        // Do not pull the head back toward a stale point during a body turn.
        attention.weight *= ((LIMIT - offset) / 0.20).clamp(0., 1.) as f32;
        (attention.weight > 0.).then_some(attention)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::property::{Document, Node, SCHEMA};
    use crate::spatial::{
        Action, Actor, Address, Change, Destination, Locomotion, Mesh, Occluder, Registry, Scope,
        Solids, Space, Survey,
    };
    use std::sync::Arc;

    #[test]
    fn credit_requires_consecutive_sight_on_one_face() {
        let mut scan = Glance::default();
        for _ in 0..5 {
            scan.sample(11, true, 1. / 15.);
        }
        assert!(!scan.completed());
        scan.sample(11, false, 1. / 15.);
        for _ in 0..5 {
            scan.sample(11, true, 1. / 15.);
        }
        scan.sample(12, true, 1. / 15.);
        assert!(!scan.completed());
        for _ in 0..5 {
            scan.sample(12, true, 1. / 15.);
        }
        assert!(scan.completed());
        scan.reset_scan();
        assert!(!scan.completed());
    }

    #[test]
    fn no_credit_across_a_corner_or_from_behind_the_wall() {
        let face = Face {
            node: 1,
            wall: [0., 1.4, 0.],
            outward: [0., -1.],
            edge: 1,
            probe_id: 77,
        };
        let mut next = Face {
            wall: [5., 1.4, 0.],
            ..face
        };
        let heading = std::f64::consts::FRAC_PI_2;
        assert!(face.along_street(next, [-1., 0., -1.6], heading));
        assert!(!face.along_street(next, [-1., 0., 1.6], heading));
        assert!(!face.along_street(next, [-1., 0., -1.6], heading + std::f64::consts::PI));
        next.edge = 2;
        assert!(!face.along_street(next, [-1., 0., -1.6], heading));
    }

    fn street(screen: bool) -> (Registry, Navigator) {
        let scope = Scope {
            map: "street".into(),
            world: 3,
            seed: 99,
        };
        let actor = Actor {
            resident: 7,
            household: 4,
        };
        let building = Address::building("public");
        let floor = Address {
            level: Some(0),
            ..building.clone()
        };
        let room = Address {
            room: Some("main".into()),
            ..floor.clone()
        };
        let nodes: Vec<_> = [building, floor, room]
            .into_iter()
            .map(|at| Node {
                at,
                name: "observed".into(),
                kind: "space".into(),
                asset: None,
                plan: Some("measured".into()),
                possible: vec![Action::Enter],
            })
            .collect();
        let space = Space {
            address: nodes[2].at.clone(),
            source: nodes[2].witness(),
        };
        let document = Document {
            version: SCHEMA,
            scope: scope.clone(),
            tags: vec![],
        };
        let registry = Registry::compile(document, &scope, nodes, &[actor]).unwrap();
        let mut points: Vec<_> = (-4..=18).map(|x| [x as f64, 0., -1.6]).collect();
        points.push([18., 0., -0.6]);
        let last = points.len() as u32 - 1;
        let zones = (0..=last).map(|i| u32::from(i == last)).collect();
        let arcs = (0..last).flat_map(|i| [[i, i + 1], [i + 1, i]]).collect();
        let mesh = Mesh::new(points, zones, arcs).unwrap();
        let wall = |id, z| Occluder {
            id,
            ring: vec![[-8., z], [20., z]],
            y: [0., 3.],
        };
        let mut solids = vec![wall(99, 0.)];
        if screen {
            solids.push(wall(u64::MAX, -0.5));
        }
        let door = Cue {
            id: 81,
            at: [18., 1.6, 4.],
            kind: Kind::Entrance,
        };
        let mut site = Survey::new(
            scope,
            11,
            mesh,
            vec![space.clone()],
            vec![door],
            solids.clone(),
            Solids::new(solids).unwrap(),
            vec![],
            0.36,
            1.72,
        )
        .unwrap();
        site.bind_entrance(door.id, "public").unwrap();
        let ring = [[0., 0.], [18., 0.], [18., 10.], [0., 10.]];
        let frontage = site.index_frontage(door.id, &ring, [2., 0.]).unwrap();
        let goal = Destination {
            target: space,
            action: Action::Enter,
            entrance: door.id,
            landing: last,
            frontage,
            face: site.mesh.point(last),
        };
        let pose = Locomotion {
            pos: site.mesh.point(0),
            yaw: std::f64::consts::FRAC_PI_2,
            speed: 0.,
            gait: 0.,
        };
        let nav = Navigator::begin(Arc::new(site), &registry, actor, goal, 0, pose).unwrap();
        (registry, nav)
    }

    #[test]
    fn passing_inspection_needs_a_clear_ray_and_never_discovers_a_hidden_door() {
        for (screen, enabled, moving) in [
            (false, true, true),
            (true, true, false),
            (false, false, false),
        ] {
            let (registry, mut nav) = street(screen);
            nav.set_passing_glances(enabled);
            let mut inspected = false;
            let mut looked = false;
            for _ in 0..600 {
                let before = nav.glance.offset;
                let pose = nav
                    .tick(&registry, 11, 1. / 60., 1.3, 64, |_, _, _| true)
                    .unwrap();
                assert!((nav.glance.offset - before).abs() <= TURN_RATE / 60. + 1e-9);
                assert!(nav.glance.offset.abs() <= LIMIT + 1e-9);
                assert!(!nav.located());
                assert!(nav.seen().is_empty());
                if let Some(a) = nav.attention()
                    && a.cue.kind == Kind::Target
                {
                    looked = true;
                    assert!(
                        normalize_angle(angle(pose.pos, a.cue.at) - nav.view_yaw()).abs() < 0.011
                    );
                }
                if nav
                    .events()
                    .iter()
                    .any(|event| matches!(event, Change::Inspect(_)))
                {
                    assert_eq!(pose.speed > 0.2, moving);
                    inspected = true;
                    break;
                }
            }
            assert!(inspected);
            assert_eq!(looked, moving);
        }
    }
}
