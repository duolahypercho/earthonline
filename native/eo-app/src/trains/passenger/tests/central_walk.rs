use super::*;

fn paired(net: &Network, direction: u8, name: &str) -> (usize, usize) {
    let route = net
        .lines
        .iter()
        .position(|l| l.r.line == "T" && l.r.direction == direction)
        .unwrap();
    let stop = net.lines[route]
        .r
        .stops
        .iter()
        .position(|s| s.name == name)
        .unwrap();
    (route, stop)
}

const SITES: [&str; 3] = [
    "Chinatown-Rose Pak",
    "Union Square/Market Street",
    "Yerba Buena/Moscone",
];

#[test]
fn train_central_walk_respects_track_edges_both_lifts_benches_guards_and_end_walls() {
    let net = network();
    let [edge, floor, width] = geo::platform(false, false);
    for name in SITES {
        for dir in [0, 1] {
            let (r, i) = paired(&net, dir, name);
            let (s, j) = paired(&net, 1 - dir, name);
            let l = &net.lines[r];
            let mid = l.service.calls[i].distance;
            let origin = l.point(mid);
            let axis = (l.point(mid + 0.1) - origin).with_y(0.).normalize();
            let side = DVec3::Y.cross(axis);
            let start = Platform::start(&net, r, i).unwrap().0.unwrap();
            let from = |z| l.point(mid + z) + side * 2.35 + DVec3::Y * f64::from(floor);
            for (z, front) in [(0., -1.421), (2.759, -1.245), (-24., -1.415), (24., -1.415)] {
                let mut p = start;
                let at = central::step(&net, &mut p, from(z), side * 16.).unwrap();
                let x = (at - l.point(mid + z)).dot(side);
                let wall = f64::from(l.platform_fits[i].position(edge + width + front));
                assert!(
                    (0.22..0.29).contains(&(wall - x)),
                    "{name} {dir} {z} {x} {wall}"
                );
                assert_eq!((p.route, p.stop), (r, i));
                let mut journey = Journey::new(None, true);
                journey.platform = Some(p);
                let player = Player::new(at, yaw(-side));
                let mut view = CameraView {
                    eye: DVec3::ZERO,
                    forward: DVec3::Z,
                    fov_deg: 0.,
                    roll: 0.,
                    body_visible: true,
                };
                journey.lens(&player, false, &mut view);
                assert!(!view.body_visible);
                assert!((view.eye - at).dot(side) < wall - x - 0.1);
            }
            for sign in [-1., 1.] {
                let mut p = start;
                let at = central::step(&net, &mut p, from(0.), axis * (sign * 60.)).unwrap();
                let margin = l.span(i) - (at - origin).dot(axis).abs();
                assert!((0.49..0.85).contains(&margin), "{name} end {margin}");
                let at = central::step(&net, &mut p, from(sign * 12.), side * 18.).unwrap();
                assert_eq!((p.route, p.stop), (s, j));
                assert!((1.694..1.738).contains(&p.across));
                let _ = central::step(&net, &mut p, at, -side * 18.).unwrap();
                assert_eq!((p.route, p.stop), (r, i));
                assert!((1.694..1.738).contains(&p.across));
            }
        }
    }
}

fn walk_to(a: &mut Walk, goal: DVec3, floor: f64) -> f64 {
    let mut deepest = 0.0_f64;
    for _ in 0..1200 {
        let before = a.player.character.feet();
        let delta = (goal - before).with_y(0.);
        if delta.length() < 0.001 {
            return deepest;
        }
        a.player.yaw = yaw(delta);
        let input = StepInput {
            move_y: (delta.length() / (1.58 * FIXED_STEP_S)).min(1.),
            ..Default::default()
        };
        assert!(a.passenger.advance(
            &mut a.net,
            a.time,
            &mut a.player,
            &mut a.world,
            &input,
            FIXED_STEP_S
        ));
        a.time += FIXED_STEP_S;
        let feet = a.player.character.feet();
        assert!(a.player.character.grounded && !a.passenger.cabin());
        assert!(feet.distance(before) < 0.027 && (feet.y - before.y).abs() < 0.0014);
        assert!((floor - feet.y).abs() <= 0.0161);
        deepest = deepest.max(floor - feet.y);
    }
    panic!(
        "stuck at {:?} walking to {goal:?}",
        a.player.character.feet()
    );
}

#[test]
fn train_central_walk_boards_the_opposite_service_at_all_three_stations() {
    let mut a = Walk::new();
    for name in SITES {
        for dir in [0, 1] {
            let (r, i) = paired(&a.net, dir, name);
            let (s, j) = paired(&a.net, 1 - dir, name);
            a.passenger.detach();
            assert!(a.passenger.start_platform(&a.net, r, i, &mut a.player));
            let l = &a.net.lines[s];
            let (arrival, _) = l.service.call_times(0, j).unwrap();
            a.time = arrival - 36.;
            let mid = l.service.calls[j].distance;
            let center = l.point(mid);
            let axis = (l.point(mid + 0.1) - center).with_y(0.).normalize();
            let floor = center.y + f64::from(geo::platform(false, false)[1]);
            let cross = center + axis * 12. + DVec3::Y.cross(axis) * 2.35;
            let near = a.player.character.feet();
            let approach = near + axis * (cross - near).dot(axis);
            let door = Platform::start(&a.net, s, j).unwrap().1;
            walk_to(&mut a, approach, floor);
            let drop = walk_to(&mut a, cross, floor);
            assert!((0.004..0.0161).contains(&drop), "{name} joint {drop}");
            walk_to(&mut a, door, floor);
            assert_eq!(a.passenger.platform_stop(), Some((s, j)));
            assert!(a.time < arrival);
            while a.time < arrival + 4. {
                a.run(1, DVec3::ZERO, false);
            }
            assert!(a.passenger.ticket().is_none());
            a.run(40, DVec3::ZERO, true);
            let ticket = a.passenger.ticket().unwrap();
            assert_eq!((ticket.route, ticket.trip), (s, 0), "{name} {dir}");
        }
    }
}

#[test]
fn train_central_walk_requires_both_rendered_island_halves() {
    let mut net = network();
    let (r, i) = paired(&net, 0, SITES[1]);
    let (s, j) = paired(&net, 1, SITES[1]);
    let (p, feet, _) = Platform::start(&net, r, i).unwrap();
    let mut p = p.unwrap();
    let original = net.lines[s].platform_fits[j];
    net.lines[s].platform_fits[j].scale *= 0.75;
    assert!(central::step(&net, &mut p, feet, DVec3::X).is_none());
    net.lines[s].platform_fits[j] = original;
    let generic = net.lines.iter().find(|l| l.r.line == "N").unwrap().models;
    net.lines[s].models = generic;
    assert!(central::step(&net, &mut p, feet, DVec3::X).is_none());
}
