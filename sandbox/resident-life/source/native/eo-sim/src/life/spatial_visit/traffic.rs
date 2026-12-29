//! One fixed-step observation of vehicle footprints near measured walks.
//! The existing fleet grid belongs to the driving solver and may predate
//! its latest pose update. Read the authoritative pose arrays once instead.
use super::{LifeSim, Point};
use crate::{
    bikes::BICYCLE_PROFILE,
    geom::disc_sweep_hit,
    network::Network,
    vehicles::{Fleet, TrafficObstacle},
};

type Xz = [f64; 2];

struct Body {
    shape: TrafficObstacle,
    velocity: Xz,
    height: f64,
}

impl Body {
    fn moving(shape: TrafficObstacle, speed: f64, height: f64) -> Self {
        let (sin, cos) = shape.yaw.sin_cos();
        Self {
            shape,
            velocity: [speed * sin, speed * cos],
            height,
        }
    }

    fn blocks(&self, a: Point, b: Point, radius: f64, dt: f64, clearance: Option<f64>) -> bool {
        let s = self.shape;
        if let Some(gap) = clearance.filter(|_| self.height.is_finite()) {
            // The walked segment can itself be on a slope. Reject a different
            // deck only when the whole segment stays on one side of it.
            if a[1].min(b[1]) >= self.height + gap || a[1].max(b[1]) <= self.height - gap {
                return false;
            }
        } else if s.level != 0 {
            // Legacy lanes and player obstacles may carry only a level.
            return false;
        }
        let start = [a[0], a[2]];
        let end = [b[0] - self.velocity[0] * dt, b[2] - self.velocity[1] * dt];
        disc_sweep_hit(
            start,
            end,
            radius,
            (s.pos[0], s.pos[1], s.yaw, s.length, s.width),
            false,
        )
        .is_some()
    }
}

/// A short-lived snapshot, owned independently of the mutable life step.
pub(in crate::life) struct Traffic {
    bodies: Vec<Body>,
    clearance: Option<f64>,
    dt: f64,
}

impl Traffic {
    pub(in crate::life) fn new(
        net: &Network,
        fleet: &Fleet,
        life: &LifeSim,
        player: Option<TrafficObstacle>,
        dt: f64,
    ) -> Self {
        let mut traffic = Self {
            bodies: Vec::new(),
            clearance: net.surface_clearance_m,
            dt,
        };
        // The navigator advances at most (current speed + 2.35 * dt) * dt.
        // Allow a full extra metre for the accelerating stride. Cull against
        // individual visitors so distant districts do not span the whole map.
        let walks: Vec<_> = life
            .spatial_visits
            .active
            .values()
            .filter(|v| v.controls && !v.terminal())
            .map(|v| {
                let p = v.nav.state();
                (p.pos, v.nav.site().radius + p.speed * dt + 1.)
            })
            .collect();
        if walks.is_empty() {
            return traffic;
        }
        let mut add = |body: Body| {
            let s = body.shape;
            let span =
                0.5 * s.length.hypot(s.width) + body.velocity[0].hypot(body.velocity[1]) * dt;
            if walks.iter().any(|(p, reach)| {
                (s.pos[0] - p[0]).abs() <= span + reach && (s.pos[1] - p[2]).abs() <= span + reach
            }) {
                traffic.bodies.push(body);
            }
        };
        for (i, car) in fleet.cars.iter().enumerate() {
            let (level, height) = fleet.surface(i);
            let shape = TrafficObstacle {
                pos: [fleet.x[i], fleet.z[i]],
                yaw: fleet.yaw[i],
                length: car.len,
                width: car.wid,
                level,
            };
            add(Body::moving(
                shape,
                if car.parked { 0. } else { car.speed },
                height,
            ));
        }
        // The ordinary other_cars tuple omits width, parked cars and the
        // sampled road height. Capture those directly before residents move.
        for c in &life.citizens {
            let Some(car) = c.owned_car.as_ref().filter(|_| c.materialized) else {
                continue;
            };
            let lane = net.lanes.get(car.lane as usize).filter(|lane| lane.alive);
            let height = life
                .resident_motion(car)
                .and_then(|pose| pose.y)
                .or_else(|| lane.and_then(|lane| lane.surface_at_position(car.arc, car.pos)))
                .unwrap_or(f64::NAN);
            let shape = TrafficObstacle {
                pos: car.pos,
                yaw: car.heading,
                length: car.len,
                width: car.wid,
                level: lane.map_or(0, |lane| lane.level),
            };
            add(Body::moving(
                shape,
                if car.parked { 0. } else { car.speed },
                height,
            ));
        }
        if let Some(bike) = life.cycle_report() {
            let [x, height, z] = bike.position;
            let shape = TrafficObstacle {
                pos: [x, z],
                yaw: bike.yaw,
                length: BICYCLE_PROFILE.length_m,
                width: BICYCLE_PROFILE.width_m,
                level: 0,
            };
            add(Body::moving(
                shape,
                if bike.riding { bike.speed } else { 0. },
                height,
            ));
        }
        if let Some(shape) = player {
            // TrafficObstacle has no velocity. Only use the player kinematics
            // when the player is actually at the vehicle, not walking nearby.
            let driver = life
                .player_pos
                .filter(|p| (p[0] - shape.pos[0]).hypot(p[2] - shape.pos[1]) <= 0.5 * shape.length);
            add(Body {
                shape,
                velocity: driver.map_or([0.; 2], |_| life.behavior.player_vel_xz()),
                height: driver.map_or(f64::NAN, |p| p[1]),
            });
        }
        traffic
    }

    pub(in crate::life) fn clear(&self, a: Point, b: Point, radius: f64, dt: f64) -> bool {
        dt > 0.
            && dt <= self.dt
            && radius.is_finite()
            && radius > 0.
            && a.into_iter().chain(b).all(f64::is_finite)
            && !self
                .bodies
                .iter()
                .any(|body| body.blocks(a, b, radius, dt, self.clearance))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vehicle(yaw: f64, speed: f64, level: i8, height: f64) -> Traffic {
        let shape = TrafficObstacle {
            pos: [0., 0.],
            yaw,
            length: 4.,
            width: 2.,
            level,
        };
        Traffic {
            bodies: vec![Body::moving(shape, speed, height)],
            clearance: Some(3.),
            dt: 0.1,
        }
    }

    #[test]
    fn catches_relative_sweep_even_when_both_endpoints_are_clear() {
        let mut traffic = vehicle(std::f64::consts::FRAC_PI_2, 50., 0, 2.);
        traffic.bodies[0].shape.pos = [-2.5, 0.];
        let feet = [0., 2., 0.];
        assert!(!traffic.clear(feet, feet, 0.36, 0.1));
        assert!(traffic.clear(feet, feet, 0.36, 0.001));
        assert!(traffic.clear([0., 2., 1.4], [0., 2., 1.4], 0.36, 0.1));
    }

    #[test]
    fn parked_rotated_body_uses_width_and_rounded_corners() {
        let traffic = vehicle(std::f64::consts::FRAC_PI_2, 0., 0, 0.);
        assert!(!traffic.clear([1.9, 0., 1.5], [1.9, 0., 1.2], 0.36, 0.1));
        assert!(traffic.clear([2.3, 0., 1.3], [2.4, 0., 1.4], 0.36, 0.1));
        assert!(!traffic.clear([2.2, 0., 1.2], [2.2, 0., 1.2], 0.36, 0.1));
    }

    #[test]
    fn measured_decks_and_legacy_levels_do_not_create_phantom_obstacles() {
        let feet = [0., 1., 0.];
        assert!(vehicle(0., 0., 0, 6.).clear(feet, feet, 0.36, 0.1));
        assert!(!vehicle(0., 0., 1, 1.2).clear(feet, feet, 0.36, 0.1));
        assert!(vehicle(0., 0., 1, f64::NAN).clear(feet, feet, 0.36, 0.1));
        assert!(!vehicle(0., 0., 0, f64::NAN).clear(feet, feet, 0.36, 0.1));
        assert!(!vehicle(0., 0., 0, 4.1).clear(feet, [0., 1.2, 0.], 0.36, 0.1));
    }
}
