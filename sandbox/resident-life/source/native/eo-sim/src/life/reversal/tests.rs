use super::*;
use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};
use std::f64::consts::FRAC_PI_2;

const DT: f64 = 1. / 60.;
const START: f64 = 69363.58333333333;

fn walker(offset: P2, yaw: f64, speed: f64) -> (Network, LifeSim, PlaceId) {
    let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(19.25, 5);
    life.citizens
        .retain(|c| c.home_place > 0 && c.home_place <= 10);
    life.citizens.truncate(1);
    life.enable_behavior = true;
    life.enable_cafe_life = true;
    life.set_route_encounters(false);
    let id = life.citizens[0].id;
    life.set_daily_residents(&[id]).unwrap();
    let home = life.citizens[0].home_place;
    let door = life.places.get(home).unwrap().door.pos;
    let office = life.places.get(41).unwrap().door.pos;
    let mut map = WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.sidewalk = Some(Arc::new(|p| (14. ..=18.).contains(&p[1])));
    map.pavement = map.sidewalk.clone();
    net.walk_map = Some(Arc::new(map));
    let end = FootEndBuild {
        kerb_trim: 0.,
        crossing_arc: 0.,
        no_crossing: true,
        zebra_only: true,
    };
    net.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[-70., 15.45], [70., 15.45]],
            highway: "residential".into(),
            segment: "district".into(),
            road_side: 1,
            node_keys: Some(["west".into(), "east".into()]),
            normal: [0., 1.],
            cross_index: [None; 2],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }],
        ..Default::default()
    });
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.dog = None;
    c.speed = speed;
    c.yaw = yaw;
    c.cruise_speed = 1.43;
    c.pos = [door[0] + offset[0], door[1] + offset[1]];
    c.last_social = SocialDirective::default();
    c.active_block = 0;
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.,
        place_id: home,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    life.walk_searches_left = 2;
    life.service_clock = (START / 3600., START);
    life.last_time = START;
    life.start_walk_leg(&net, 0, office, WalkPurpose::ToPlace(41));
    assert!(matches!(
        life.citizens[0].leg,
        CitizenLeg::Walking { route: Some(_), .. }
    ));
    assert!(life.defer_reversal(&net, 0, home, door, START / 3600., START, true));
    (net, life, home)
}

fn replay(offset: P2, yaw: f64, speed: f64, short: bool) {
    let (net, mut life, home) = walker(offset, yaw, speed);
    let fleet = Fleet::default();
    let mut pivot = 0;
    let mut returned = 0;
    let mut prior = life.citizens[0].pos;
    let mut prev_speed = speed;
    let mut prev_yaw = yaw;
    let mut prior_turn = 0.;
    for tick in 0..220 {
        let now = START + f64::from(tick) * DT;
        life.last_time = now;
        life.service_clock = (now / 3600., now);
        life.walk_searches_left = 2;
        life.step_citizen(&net, &fleet, &[], &[], None, 0, now, DT);
        let c = &life.citizens[0];
        let stride = (c.pos[0] - prior[0]).hypot(c.pos[1] - prior[1]);
        assert!(
            net.walk_map
                .as_ref()
                .unwrap()
                .street_stride(prior, c.pos, false)
        );
        assert!(
            (stride / DT - c.speed).abs() < 1e-5,
            "unpaid stride at {tick}"
        );
        assert!((c.speed - prev_speed).abs() < 0.1, "speed jump at {tick}");
        let turn = normalize_angle(c.yaw - prev_yaw);
        assert!(turn.abs() <= PEDESTRIAN_TURN_RATE * DT + 1e-6);
        if let CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(dest),
            ..
        } = c.leg
        {
            if dest == home {
                if c.speed == 0. {
                    assert_eq!(c.pos, prior);
                    assert!(prev_speed <= STOP);
                    assert!(prior_turn * turn >= -1e-8, "alternating pivot at {tick}");
                    prior_turn = turn;
                    pivot += 1;
                } else {
                    assert!(pivot > 0);
                    assert!(if short {
                        c.pos[1] < prior[1]
                    } else {
                        c.pos[0] < prior[0]
                    });
                    returned += 1;
                    if returned >= 8 {
                        return;
                    }
                }
            } else {
                assert_eq!(dest, 41);
                assert!(c.speed <= prev_speed + 1e-6);
            }
        }
        prior = c.pos;
        prev_speed = c.speed;
        prev_yaw = c.yaw;
    }
    panic!("missing return: pivot={pivot}, returned={returned}");
}

#[test]
fn near_door_reversal_brakes_before_turning() {
    replay([0.0499271177, 1.553846971], 0.64999999445, 0.875, true);
}

#[test]
fn a_long_return_does_not_alternate_or_walk_away_from_home() {
    replay([47.550139385, 1.45], FRAC_PI_2, 1.054880064, false);
}

#[test]
fn changed_schedule_or_surface_revokes_the_unspent_request() {
    for schedule in [true, false] {
        let (mut net, mut life, _) = walker([0.05, 1.55], 0.65, 0.875);
        let id = life.citizens[0].id;
        if schedule {
            life.citizens[0].schedule[0].start_hour = 1.;
        } else {
            net.walk_map = Some(Arc::new(WalkMap::default()));
        }
        assert!(!life.step_reversal(&net, 0, &[], START, DT));
        assert!(life.reversals.0.is_empty());
        assert_eq!(life.reversal_speed(id, 1.5), 1.5);
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(41),
                ..
            }
        ));
    }
}

#[test]
fn urgent_retreat_and_forward_choices_are_never_held() {
    let mut dir = BehaviorDirective::default();
    dir.retreat_from = Some([0.; 2]);
    assert!(!safe(dir));
    dir.retreat_from = None;
    dir.replan = ReplanAction::AvoidWaypoint {
        threat_pos: [0.; 2],
    };
    assert!(!safe(dir));
    let (net, mut life, home) = walker([0.05, 1.55], 0.65, 0.875);
    life.reversals.0.clear();
    life.citizens[0].yaw = std::f64::consts::PI;
    let door = life.places.get(home).unwrap().door.pos;
    assert!(!life.defer_reversal(&net, 0, home, door, START / 3600., START, true));
    assert!(life.reversals.0.is_empty());
}
