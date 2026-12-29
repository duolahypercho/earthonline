//! Mapped interior walking. Budget only the distance the current stride
//! can spend before a required stop. The caller still owns clearance,
//! occupancy, turns, service and arrival.
use crate::geom::P2;

const BRAKE_M_S2: f64 = 1.7;
const CREEP_M_S: f64 = 0.07;

/// Subtract half a tick of braking from the continuous stopping envelope.
/// This accounts for the stride spent this tick before the next speed update.
/// A late change in stopping distance must not erase existing momentum.
pub(crate) fn approach_speed(distance: f64, speed: f64, dt: f64) -> f64 {
    let half_step = 0.5 * BRAKE_M_S2 * dt;
    let brake = (2. * BRAKE_M_S2 * distance.max(0.) + half_step * half_step).sqrt() - half_step;
    brake.max(speed - BRAKE_M_S2 * dt).max(CREEP_M_S)
}

/// A clear aisle can span several nodes. A bend ends that run. If a
/// busy mark has its own stopping tolerance, halt before the first node
/// instead of spending the distance on the far side of the obstruction.
pub(crate) fn room_speed(
    from: P2,
    path: &[[f64; 3]],
    stop_radius: f64,
    speed: f64,
    dt: f64,
) -> f64 {
    let Some(first) = path.first() else { return 0. };
    let mut dx = first[0] - from[0];
    let mut dz = first[2] - from[1];
    let mut length = dx.hypot(dz);
    let mut distance = length;
    if stop_radius > 0. {
        return approach_speed(distance - stop_radius, speed, dt);
    }
    for edge in path.windows(2) {
        let x = edge[1][0] - edge[0][0];
        let z = edge[1][2] - edge[0][2];
        let next = x.hypot(z);
        if next <= 1e-9 { continue; }
        if dx * x + dz * z < 0.999 * length * next { break; }
        distance += next;
        (dx, dz, length) = (x, z, next);
    }
    approach_speed(distance, speed, dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brake_for_the_first_bend_after_a_straight_aisle() {
        let dt = 1. / 60.;
        let route = [[0., 0., 0.15], [0., 0., 0.3], [1., 0., 0.3]];
        let speed = room_speed([0.; 2], &route, 0., 1., dt);
        assert_eq!(speed, approach_speed(0.3, 1., dt));
        assert!(speed < 1.);
        let straight = [[0., 0., 0.15], [0., 0., 1.3]];
        assert!(room_speed([0.; 2], &straight, 0., 1., dt) > 1.);
    }

    #[test]
    fn brake_to_actual_mark_without_spending_a_later_stride() {
        let dt = 1. / 60.;
        for (radius, start_speed) in [(1.25, 1.25614), (1.05, 1.09944), (1.05, 0.80245),
            (0.22, 1.1), (0.04, 1.1), (0., 1.1)]
        {
            let mut speed = start_speed;
            let mut remaining = radius + 0.8;
            let route = [[0., 0., 0.], [1., 0., 0.]];
            let mut reached = false;
            for _ in 0..180 {
                let next = room_speed([0., -remaining], &route, radius, speed, dt).min(start_speed);
                if remaining <= radius.max(next * dt) {
                    assert!(speed <= 0.12, "{radius} m stop at {speed} m/s");
                    reached = true;
                    break;
                }
                assert!(speed - next <= BRAKE_M_S2 * dt + 1e-9);
                speed = next;
                remaining -= speed * dt;
            }
            assert!(reached);
        }
    }

    #[test]
    fn a_late_obstruction_preserves_momentum_until_the_walker_brakes() {
        let dt = 1. / 60.;
        let next = room_speed([0., -1.03], &[[0.; 3]], 1.25, 1.25614, dt);
        assert!((next - (1.25614 - BRAKE_M_S2 * dt)).abs() < 1e-9);
    }
}
