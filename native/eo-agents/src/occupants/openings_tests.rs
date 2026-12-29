use super::*;

fn run(state: &mut State, motion: Motion, seconds: f32) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..(seconds * 60.0) as usize {
        state.step(motion, 1.0 / 60.0, &mut events);
    }
    events
}

fn door(node: &str, x: f32, hinge_z: f32) -> Opening {
    Opening {
        id: node.into(),
        kind: OpeningKind::Door,
        side: if x > 0.0 { Side::Left } else { Side::Right },
        node: node.into(),
        pivot: Vec3::new(x, 0.6, hinge_z),
        hinge: Some((Vec3::Y, x.signum() * -1.1)),
        slide: vec![],
        handle: Some(Vec3::new(x, 0.86, hinge_z - 0.9)),
        inner_handle: None,
        sill: None,
        window: None,
        seat: None,
        bounds: None,
    }
}

const SIZE: (Vec3, Vec3) = (Vec3::new(-0.95, 0.0, -2.4), Vec3::new(0.95, 1.5, 2.4));

#[test]
fn nothing_moves_before_the_hand_has_the_handle() {
    let motion = Motion::Swing { mass_kg: 25.0 };
    let mut s = State::default();
    s.command(true, HAND_S);
    assert!(run(&mut s, motion, HAND_S - 0.05).is_empty());
    assert_eq!(s.t, 0.0);
    let events = run(&mut s, motion, 1.5);
    assert_eq!(events[0], Event::Unlatched);
    assert!(events.iter().any(|e| matches!(e, Event::Stopped(_))), "{events:?}");
    assert_eq!((s.phase, s.t), (Phase::Open, 1.0));
}

#[test]
fn a_swung_door_latches_and_a_soft_one_does_not() {
    let motion = Motion::Swing { mass_kg: 25.0 };
    let mut s = State { t: 1.0, phase: Phase::Open, ..Default::default() };
    s.command(false, 0.0);
    let events = run(&mut s, motion, 2.0);
    assert!(matches!(events[..], [Event::Latched(v)] if v > LATCH_SPEED), "{events:?}");
    assert_eq!((s.phase, s.t), (Phase::Latched, 0.0));
    // let go just off the seal: the spring alone is too slow to catch
    let mut soft = State { t: 0.001, phase: Phase::Open, ..Default::default() };
    soft.command(false, 0.0);
    assert!(run(&mut soft, motion, 1.0).is_empty());
    assert_eq!(soft.phase, Phase::Closed);
}

#[test]
fn a_heavier_door_takes_longer() {
    let time = |mass_kg| {
        let mut s = State::default();
        s.command(true, 0.0);
        let mut n = 0;
        while s.t < 0.9 && n < 600 {
            s.step(Motion::Swing { mass_kg }, 1.0 / 60.0, &mut Vec::new());
            n += 1;
        }
        n
    };
    assert!(time(50.0) > time(20.0) + 5);
}

#[test]
fn a_lid_rises_on_its_struts_and_falls_shut() {
    let mut s = State::default();
    s.command(true, 0.0);
    run(&mut s, Motion::Strut, 2.5);
    assert_eq!((s.phase, s.t), (Phase::Open, 1.0));
    s.command(false, 0.0);
    let events = run(&mut s, Motion::Strut, 2.5);
    assert!(matches!(events.last(), Some(Event::Latched(v)) if *v > 0.8), "{events:?}");
}

#[test]
fn the_same_at_thirty_and_a_hundred_and_twenty_frames() {
    let at = |fps: f32| {
        let mut s = State::default();
        s.command(true, HAND_S);
        for _ in 0..(fps * 0.8) as usize {
            s.step(Motion::Swing { mass_kg: 25.0 }, 1.0 / fps, &mut Vec::new());
        }
        s.t
    };
    assert!((at(30.0) - at(120.0)).abs() < 0.03, "{} {}", at(30.0), at(120.0));
}

#[test]
fn an_open_door_sweeps_out_of_the_body() {
    let part = Part::new(&door("Door_FR", -0.88, 0.96), SIZE).unwrap();
    let shut = part.open_box(0.0);
    let open = part.open_box(1.0);
    assert!(shut.0.x > -1.0, "{shut:?}");
    assert!(open.0.x < -1.5, "swings to the right side's outside: {open:?}");
}

#[test]
fn f_shuts_an_open_passenger_door_and_leaves_shut_front_doors() {
    let car = Car { parts: [door("Door_FL", 0.88, 0.96), door("Door_FR", -0.88, 0.96)].iter()
        .filter_map(|o| Some((Part::new(o, SIZE)?, State::default()))).collect() };
    let mut car = car;
    assert_eq!(car.pick(Vec3::new(-1.4, 0.0, 0.06)), None, "a shut front door is for getting in");
    car.set(1, 0.4);
    assert_eq!(car.pick(Vec3::new(-1.4, 0.0, 0.06)), Some((1, false)));
    assert_eq!(car.pick(Vec3::new(1.4, 0.0, 0.06)), None, "the driver's door is for getting in");
    assert_eq!(car.pick(Vec3::new(-2.6, 0.0, 0.06)), None);
}

#[test]
fn rows_go_only_to_cars_with_something_open() {
    let mut store = Store::default();
    let mut car = Car { parts: vec![(Part::new(&door("Door_FR", -0.88, 0.96), SIZE).unwrap(), State::default())] };
    store.cars.insert(0, car.clone());
    assert!(store.rows(&[(0, 7)], None).1.is_empty());
    car.parts[0].1 = State { t: 1.0, phase: Phase::Open, ..Default::default() };
    store.cars.insert(0, car);
    let (rows, places) = store.rows(&[(0, 7)], None);
    assert_eq!(places, [(7, 1)]);
    // the shut driver's door stays put, the passenger's is turned
    assert_eq!(rows[0], [1.0, 0.0, 0.0, 0.0]);
    assert!(rows[3][0] < 0.9);
}

#[test]
fn the_nodes_keep_their_parts() {
    assert_eq!(part_of("Door_FL"), None);
    assert_eq!(part_of("Door_FR"), Some(200));
    assert_eq!(part_of("Hood"), Some(207));
    assert_eq!(part_of("Tailgate"), part_of("Trunk"));
    assert_eq!(part_of("Wheel_FL"), None);
}

#[test]
fn the_shader_finds_the_rows_from_the_closing_row() {
    set_on(true);
    let bones = reserve(vec![[0.0; 4]; 6]);
    set_on(false);
    let closing = bones[bones.len() - 1];
    assert_eq!(closing, [6.0, 0.0, crate::cockpit::MAGIC, 6.0]);
    assert_eq!(bones.len(), 6 + ROWS + 1);
    assert_eq!(first_row(), Some(6));
}

#[test]
fn a_struck_door_shuts_or_is_thrown_to_its_stop() {
    let part = || vec![(Part::new(&door("Door_FR", -0.88, 0.96), SIZE).unwrap(), State::default())];
    let mut car = Car { parts: part() };
    assert!(!car.hit(1, Vec3::X * 2.0), "a shut door is the body's");
    car.set(1, 0.6);
    // the right side's door: pushed toward the middle of the car it shuts
    assert!(car.hit(1, Vec3::X * 2.0));
    let events = run(&mut car.parts[0].1, Motion::Swing { mass_kg: 25.0 }, 1.0);
    assert!(matches!(events[..], [Event::Latched(_)]), "{events:?}");
    car.set(1, 0.6);
    let opening = car.parts[0].0.hand_at(0.62) - car.parts[0].0.hand_at(0.6);
    assert!(car.hit(1, opening.normalize() * 3.0));
    run(&mut car.parts[0].1, Motion::Swing { mass_kg: 25.0 }, 1.5);
    assert_eq!(car.parts[0].1.t, 1.0);
}

#[test]
fn a_hard_hit_takes_a_door_off_and_it_comes_to_lie_on_the_road() {
    let mut store = Store::default();
    let mut car = Car { parts: vec![(Part::new(&door("Door_FR", -0.88, 0.96), SIZE).unwrap(), State::default())] };
    let at = Vec3::new(-0.9, 0.8, 0.2);
    assert_eq!(car.strike(at, 0.3, 10_000.0), None);
    assert_eq!(car.strike(at, 0.3, 30_000.0), Some((1, Damage::Loose)));
    car.parts[0].1.command(false, 0.0);
    run(&mut car.parts[0].1, Motion::Swing { mass_kg: 25.0 }, 1.0);
    assert_ne!(car.parts[0].1.phase, Phase::Latched, "a loose door does not latch");
    assert_eq!(car.strike(at, 0.3, 120_000.0), Some((1, Damage::Off)));
    store.cars.insert(0, car);
    for _ in 0..600 {
        store.fall(1.0 / 60.0, 1.0, |_| Some((DVec3::ZERO, DQuat::IDENTITY, DVec3::Z * 4.0)));
    }
    let f = store.fallen[0];
    assert!(f.resting && f.at.y < 0.15 && f.at.x < -1.0, "{f:?}");
    assert!(store.boxes(0).is_empty());
    assert!(!store.rows(&[(0, 0)], None).1.is_empty(), "still drawn");
}

#[test]
fn doors_shut_themselves_when_the_car_drives_off() {
    let mut car = Car { parts: vec![(Part::new(&door("Door_RL", 0.88, -0.2), SIZE).unwrap(), State::default())] };
    car.set(2, 1.0);
    car.drive_off();
    run(&mut car.parts[0].1, Motion::Swing { mass_kg: 25.0 }, 2.0);
    assert_eq!(car.parts[0].1.phase, Phase::Latched);
}

#[test]
fn an_open_door_is_shut_from_where_it_was_opened() {
    let mut car = Car { parts: vec![(Part::new(&door("Door_RL", 0.88, -0.2), SIZE).unwrap(), State::default())] };
    let mark = car.parts[0].0.hand + Vec3::X * STAND_M;
    assert_eq!(car.pick(mark), Some((0, true)));
    car.set(2, 1.0);
    assert_eq!(car.pick(mark), Some((0, false)));
}

#[test]
fn at_the_drivers_door_mark_f_is_left_to_getting_in() {
    let car = Car { parts: [door("Door_FL", 0.88, 0.96), door("Door_RL", 0.88, -0.1)].iter()
        .filter_map(|o| Some((Part::new(o, SIZE)?, State::default()))).collect() };
    let front = car.parts[0].0.hand;
    let rear = car.parts[1].0.hand;
    assert_eq!(car.pick(front + Vec3::new(0.57, -0.86, -0.29)), None, "beside the front handle");
    assert_eq!(car.pick(rear + Vec3::new(0.52, -0.86, 0.0)), Some((1, true)));
}
