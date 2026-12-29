//! A short moving queue can form at an ordinary room's exit. Keep a gap
//! before the local avoidance solver has to push a follower sideways.
use super::{P2, PedObstacle};
use crate::venues::braking::approach_speed;

pub(super) fn limit(
    from: P2,
    goal: P2,
    own_id: u32,
    speed: f64,
    budget: f64,
    dt: f64,
    traffic: &[PedObstacle],
) -> f64 {
    let (x, z) = (goal[0] - from[0], goal[1] - from[1]);
    let length = x.hypot(z);
    if length <= 1e-6 {
        return budget;
    }
    let (x, z) = (x / length, z / length);
    let mut cap = budget;
    for peer in traffic {
        if peer.id == own_id || peer.is_player || peer.radius > 0.36 {
            continue;
        }
        let (dx, dz) = (peer.pos[0] - from[0], peer.pos[1] - from[1]);
        let ahead = dx * x + dz * z;
        if ahead <= 0. || ahead > (length + 0.25).min(2.) || (dx * z - dz * x).abs() > 0.5 {
            continue;
        }
        // A stationary seat occupant, a crossing pedestrian or a resident
        // turning away at the door still goes through normal local steering.
        let forward = peer.vel[0] * x + peer.vel[1] * z;
        let lateral = peer.vel[0] * z - peer.vel[1] * x;
        if forward <= 0. || lateral.abs() > 0.55 * forward {
            continue;
        }
        // Match the leader at the solver's predictive distance (the two
        // body radii, personal space and the anticipatory margin). Spend a
        // surplus or recover a deficit over one second. A newly observed
        // leader cannot instantly erase momentum or increase the budget.
        let headway = 0.34 + peer.radius + 0.16 + 0.14;
        let target = forward + (ahead - headway);
        cap = cap.min(target.max(approach_speed(0., speed, dt)));
    }
    cap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::{CitizenLeg, HeldPropKind, VenueStage};

    const DT: f64 = 1. / 60.;

    fn peer(pos: P2, vel: P2) -> PedObstacle {
        PedObstacle { id: 2, pos, vel, radius: 0.36, is_player: false }
    }

    #[test]
    fn only_same_direction_traffic_in_the_exit_corridor_sets_the_pace() {
        let ahead = peer([0., 1.1], [0., 0.4]);
        let run = |p| limit([0.; 2], [0., 1.45], 1, 0.5, 0.9, DT, &[p]);
        assert!((run(ahead) - 0.5).abs() < 1e-9);
        assert!((run(peer([0., 0.87], [0., 0.2])) - (0.5 - 1.7 * DT)).abs() < 1e-9);
        for other in [
            peer([0., 1.1], [0.; 2]),
            peer([0., 1.1], [1., 0.1]),
            peer([0., 1.1], [0., -0.4]),
            peer([0.6, 1.1], [0., 0.4]),
            peer([0., -0.9], [0., 0.4]),
            peer([0., 1.8], [0., 0.4]),
            PedObstacle { id: 1, ..ahead },
            PedObstacle { is_player: true, ..ahead },
        ] {
            assert_eq!(run(other), 0.9);
        }
        assert_eq!(limit([0.; 2], [0., 1.45], 1, 0.5, 0.2, DT, &[ahead]), 0.2);
    }

    fn walk_exit(follow: bool) {
        let (net, mut life, _, _) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        life.enable_behavior = false;
        let vid = life.venues.register(crate::venues::house_layout(
            "home0", "Home", [0., 1.45], [0., 1.], 0.,
        ));
        let c = &mut life.citizens[0];
        c.pos = if follow { [0.384, -0.094] } else { [0., -2.45] };
        c.yaw = if follow { -0.113 } else { 0. };
        c.speed = if follow { 0.933 } else { 1.2 };
        c.cruise_speed = 1.2 / 0.85;
        c.held_prop = HeldPropKind::None;
        let mut leader = if follow {
            peer([0.013, 0.797], [-0.016, 0.848])
        } else {
            peer([-1.2, -0.1], [1.2, 0.])
        };
        leader.id = c.walker_id ^ 1;
        let mut chair = peer([1.2, -1.75], [0.; 2]);
        chair.id = c.walker_id ^ 2;
        // The outside path turns at the door, so a straight-aisle shortcut
        // cannot skip the mark this fixture is measuring.
        let path = vec![[0., 0., 1.45], [0.4, 0., 2.65]];
        let mut followed = false;
        for tick in 0..300 {
            let c = &life.citizens[0];
            let (from, speed, gait) = (c.pos, c.speed, c.gait);
            if follow && tick < 40 {
                leader.vel[1] = (0.848 - 1.7 * DT * tick as f64).max(0.28);
                followed |= c.speed < 0.55;
            } else if follow {
                let turn = ((tick - 40) as f64 * DT * 2.6).min(std::f64::consts::FRAC_PI_2);
                let pace = (0.28 + 3.5 * DT * (tick - 40) as f64).min(1.2);
                leader.vel = [-pace * turn.sin(), pace * turn.cos()];
            }
            let traffic = [leader, chair];
            let peers = if follow { &traffic[..1] } else { &traffic[..] };
            life.step_in_venue(&net, peers, 0, DT, vid, 1, VenueStage::ExitVenue,
                path.clone(), 0, None, 0., 0, None);
            let c = &life.citizens[0];
            let dx = c.pos[0] - from[0];
            let dz = c.pos[1] - from[1];
            let travel = dx.hypot(dz);
            assert!((c.speed - travel / DT).abs() < 1e-8, "tick {tick}");
            assert!(speed - c.speed <= 0.25, "tick {tick}: {speed} to {}", c.speed);
            if travel > 0. {
                let phase = std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * DT;
                assert!((c.gait - gait - phase).abs() < 1e-8, "tick {tick}");
            }
            if travel > 0.001 {
                let error = crate::geom::normalize_angle(dx.atan2(dz) - c.yaw).abs();
                assert!(error < std::f64::consts::FRAC_PI_3, "tick {tick}: {error}");
            }
            for i in 0..2 {
                leader.pos[i] += leader.vel[i] * DT;
            }
            for other in [leader, chair] {
                let gap = (c.pos[0] - other.pos[0]).hypot(c.pos[1] - other.pos[1]);
                assert!(gap >= 0.86, "tick {tick} gap {gap}");
            }
            if matches!(c.leg, CitizenLeg::InVenue { nav_idx: 1, .. }) {
                let distance = c.pos[0].hypot(c.pos[1] - 1.45);
                if follow {
                    // The moving leader still occupies the doorway. Keep
                    // the existing occupied arrival without snapping there.
                    assert!(followed && speed <= 0.12);
                    assert!((distance - 1.05).abs() < 0.01);
                } else {
                    assert!(distance < 1e-8);
                    assert!(leader.pos[0] > 0.);
                }
                return;
            }
        }
        panic!("follower never reached the exit");
    }

    #[test]
    fn a_braking_leader_turns_away_and_the_follower_advances() {
        walk_exit(true);
    }

    #[test]
    fn a_side_crossing_and_occupied_chair_leave_the_exit_reachable() {
        walk_exit(false);
    }
}
