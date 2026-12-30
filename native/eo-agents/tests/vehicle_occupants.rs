use eo_agents::{GpuAgent, feed::{Feeder, Ground}, library::{CookOptions, Library, PeopleSource},
    occupants::{CABIN_CLIP, MAX_NPC_DRIVERS, Posture}, pose_edit::joint, rig};
use eo_sim::{output::{AVATAR_DEFAULT, AgentBuffer, AgentInstance, CarAccessPhase, FLAG_PARKED, ID_NONE,
    KIND_SEDAN, KIND_WALKER_BASE, NpcRichState, VehicleBodyHint, VehicleRichState}, world::Frame};
use glam::Vec3;
use std::{sync::{Arc, OnceLock}, time::Instant};

fn library() -> Option<Arc<Library>> {
    static LIB: OnceLock<Option<Arc<Library>>> = OnceLock::new();
    LIB.get_or_init(|| {
        let source = PeopleSource::MetaHuman;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = Library::load_opts(&repo, Some(&repo.join("native/cache")), &source,
            CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() }).unwrap();
        let mut lib = if let Some(root) = eo_data::external::METAHUMAN_ACTOR.root().filter(|p| p.join("cast.json").is_file()) {
            crate::hero_rig::attach_actor(lib, &root)
        } else {
            let mut lib = lib;
            lib.meta.player_model = eo_agents::game_people::motion_fixture(&mut lib).unwrap();
            lib
        };
        let crowd = eo_data::external::Set { env: "EO_METAHUMAN_CROWD", dir: "metahuman-crowd" };
        if let Some(root) = crowd.root().filter(|p| p.join("cast.json").is_file()) {
            lib = lib.with_local_crowd(&root, eo_agents::PortraitHair::Source, false, Some(42)).unwrap();
        } else {
            let slot = lib.meta.people_models.len();
            eo_agents::game_people::motion_fixture(&mut lib).unwrap();
            lib.meta.resident_slots = Some(vec![slot]);
        }
        assert!(lib.meta.resident_count() > 0);
        assert!(lib.meta.vehicle_poses && !lib.meta.people_models.is_empty(), "{:?}", lib.meta.people_fallback);
        Some(Arc::new(lib))
    }).clone()
}

fn person<'a>(lib: &Library, instances: &'a [GpuAgent]) -> &'a GpuAgent {
    let people: Vec<_> = instances.iter().filter(|a| lib.meta.people_models.contains(&a.model)).collect();
    assert_eq!(people.len(), 1);
    people[0]
}

#[test]
fn the_same_resident_walks_reaches_and_sits_in_the_authored_seat() {
    let Some(lib) = library() else { return };
    let mut f = Feeder::new(lib.clone(), Ground::Flat, None, 44).unwrap();
    f.driver_eye = Some(Vec3::new(3., 1., 1.));
    f.separate = true;
    let mut frame = Frame { regions: vec![AgentBuffer {
        vehicles: vec![AgentInstance { id: 47, kind: KIND_SEDAN, ..Default::default() }],
        walkers: vec![AgentInstance { id: 104, kind: KIND_WALKER_BASE, pos: [1.6, 0., 0.], ..Default::default() }],
        vehicle_rich: vec![VehicleRichState { vehicle_id: 47, owner_citizen_id: 3, driver_avatar_override: 1, body_hint: VehicleBodyHint::Sedan, ..Default::default() }],
        npc_rich: vec![NpcRichState { citizen_id: 3, walker_id: 104, vehicle_id: 47, avatar_override: 1, car_access: CarAccessPhase::ApproachCar, ..Default::default() }],
        ..Default::default() }], ..Default::default() };
    let mut out = Vec::new();
    f.build(&frame, &mut out);
    let walking = *person(&lib, &out);
    let rich = &mut frame.regions[0].npc_rich[0];
    rich.car_access = CarAccessPhase::EnterCar;
    rich.car_access_progress = 0.39;
    out.clear();
    f.build(&frame, &mut out);
    let reaching = *person(&lib, &out);
    assert_eq!(walking.model, reaching.model);
    assert!(reaching.clip == 3 && reaching.clip_phase != walking.clip_phase && reaching.pos[0] < walking.pos[0]);
    frame.regions[0].walkers.clear();
    frame.regions[0].vehicle_rich[0].seated_driver_citizen_id = 3;
    out.clear();
    f.build(&frame, &mut out);
    let driver = person(&lib, &out);
    assert_eq!(driver.model, walking.model);
    assert_eq!(driver.scale, walking.scale);
    assert_eq!(driver.clip, CABIN_CLIP);
    let car = &out[0];
    let seat = Vec3::from(car.pos) + Vec3::from(lib.meta.driver_cabins[&car.model].seat) * car.scale;
    let hips = rig::joint_at(&lib, driver, joint("Bip01 Pelvis")).unwrap();
    let head = rig::joint_at(&lib, driver, joint("Bip01 Head")).unwrap();
    let hand = rig::joint_at(&lib, driver, joint("Bip01 R Hand")).unwrap();
    assert!(hips.distance(seat + Vec3::Y * eo_agents::occupants::CAR_HIP_M * driver.scale + Vec3::from(lib.meta.seat_slides[&car.model]) * car.scale) < 0.01, "{hips:?} {seat:?}");
    assert!(head.y > hips.y + 0.45 && hand.z > hips.z + 0.28, "{head:?} {hand:?}");
    frame.regions[0].vehicle_rich[0].seated_driver_citizen_id = ID_NONE;
    out.clear();
    f.build(&frame, &mut out);
    assert_eq!(out.len(), 1, "an empty resident car only draws the body");
    for name in ["sedan", "compactHatch", "deliveryVan", "cityBus"] {
        let m = lib.model(name).unwrap();
        // a bus has no hinged door beside its driver: its leaves are walked (vehicle-walk.json)
        assert!(lib.meta.driver_cabins[&m].seat[1] > 0.2 && (name == "cityBus" || lib.models[m as usize].driver_door[3] != 0.0), "{name}");
    }
    let mut body = walking;
    assert!((Posture::Helm { fishing: false }).apply(&lib, &mut body));
    let h = rig::joint_at(&lib, &body, joint("Bip01 Head")).unwrap();
    assert!(h.y - body.pos[1] > 1.35);
}

#[test]
fn every_driver_fits_below_the_sedan_roof_and_above_the_floor() {
    let Some(lib) = library() else { return };
    let car = GpuAgent { model: lib.model("sedan").unwrap(), rot: glam::Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
    // the roof lining of this very car, straight above each head
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let file = repo.join("public").join(lib.meta.vehicle_lods["sedan"][0].url.trim_start_matches('/'));
    let shape = eo_agents::vehicle_rig::Model::read(&std::fs::read(file).unwrap()).unwrap();
    // the driver's seat as the game draws it, drawn up to the wheel
    let slide = eo_agents::seat_slide::of(&shape);
    let mut shape = shape;
    for i in 0..shape.prims.len() {
        if eo_agents::seat_slide::of_seat(&shape, shape.prims[i].node) {
            for p in &mut shape.prims[i].positions { *p += slide; }
        }
    }
    let above = |from: Vec3| shape.prims.iter().flat_map(|p| p.indices.chunks_exact(3).map(move |t| (p.node, [0, 1, 2].map(|i| p.positions[t[i] as usize]))))
        .filter_map(|(node, [a, b, c])| {
            // where the upright line through `from` meets the triangle
            let (u, v) = (b - a, c - a);
            let det = u.x * v.z - u.z * v.x;
            if det.abs() < 1e-9 { return None; }
            let (dx, dz) = (from.x - a.x, from.z - a.z);
            let (s, t) = ((dx * v.z - dz * v.x) / det, (u.x * dz - u.z * dx) / det);
            (s >= 0.0 && t >= 0.0 && s + t <= 1.0).then(|| a.y + s * u.y + t * v.y).filter(|&y| y > from.y).map(|y| (y, node))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0)).map_or((f32::INFINITY, "nothing"), |(y, node)| (y, shape.nodes[node].name.as_str()));
    for &model in &lib.meta.people_models {
        let body = eo_agents::occupants::seated(&lib, &car, model, 1.04).unwrap();
        let head = rig::head(&lib, &body).unwrap().crown;
        // from inside the head, so that nothing of the seat or wheel below it counts
        let (lining, part) = above(Vec3::new(head.x, head.y - 0.08, head.z));
        let ankle = rig::joint_at(&lib, &body, joint("Bip01 R Foot")).unwrap();
        eprintln!("model {model}: crown {head:?}, lining {lining:.3} ({part}), ankle {ankle:?}");
        // under the lining, not through it (the tallest body clears the new sedan's by 9 mm)
        assert!(head.y < lining && ankle.y >= 0.25 && ankle.z >= 0.42, "model {model}, crown {:.3}, {part} at {lining:.3}, right ankle {ankle:?}", head.y);
    }
}

#[test]
fn pilots_reach_all_three_rendered_boat_wheels() {
    let Some(lib) = library() else { return };
    for &model in &lib.meta.people_models {
        let mut person = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        for (pose, centre, side, up) in [
            (Posture::Helm { fishing: false }, Vec3::new(-0.04, 0.845, 0.590), 0.145, 0.085),
            (Posture::Helm { fishing: true }, Vec3::new(0.0, 1.015, 0.537), 0.145, 0.085),
            (Posture::TakeCockpit(1.0), Vec3::new(0.0, 0.842, 0.540), 0.34, 0.35),
        ] {
            assert!(pose.apply(&lib, &mut person));
            for (sign, hand) in [(1.0, "Bip01 L Hand"), (-1.0, "Bip01 R Hand")] {
                let actual = rig::joint_at(&lib, &person, joint(hand)).unwrap();
                let grip = centre + Vec3::new(sign * side, up, -0.065);
                assert!(actual.distance(grip) < 0.035, "{model} {hand} {pose:?}: {actual:?} needs {grip:?}");
            }
        }
    }
}

#[test]
fn steering_moves_both_driver_hands_around_the_wheel() {
    let Some(lib) = library() else { return };
    let model = lib.meta.player_model;
    let mut car = GpuAgent { model: lib.model("sedan").unwrap(), rot: glam::Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
    let poses = [-0.34, 0.0, 0.34].map(|angle| {
        car.steer = angle;
        eo_agents::occupants::seated(&lib, &car, model, 1.0).unwrap()
    });
    for (hand, sign) in [("Bip01 L Hand", 1.0), ("Bip01 R Hand", -1.0)] {
        let [left, straight, right] = poses.map(|p| rig::joint_at(&lib, &p, joint(hand)).unwrap());
        assert!(sign * (left.y - straight.y) > 0.065 && sign * (straight.y - right.y) > 0.065,
                "{hand}: {left:?}, {straight:?}, {right:?}");
    }
}

#[test]
fn traffic_uses_eight_nearby_drivers_with_no_extra_walker_bodies() {
    let Some(lib) = library() else { return };
    let mut f = Feeder::new(lib, Ground::Flat, None, 44).unwrap();
    let mut frame = Frame { regions: vec![AgentBuffer::default()], ..Default::default() };
    for id in 0..200 {
        frame.regions[0].vehicles.push(AgentInstance { id, kind: KIND_SEDAN, pos: [id as f32 * 2.0, 0., 0.],
            flags: if id == 0 { FLAG_PARKED } else { 0 }, ..Default::default() });
        frame.regions[0].vehicle_rich.push(VehicleRichState { vehicle_id: id, seated_driver_citizen_id: if id == 0 { ID_NONE } else { id },
            body_hint: VehicleBodyHint::Sedan, driver_avatar_override: AVATAR_DEFAULT, ..Default::default() });
    }
    let mut out = vec![];
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..402 {
        let on = i % 2;
        frame.time += 0.05;
        f.driver_eye = (on == 1).then_some(Vec3::ZERO);
        out.clear();
        let start = Instant::now();
        f.build(&frame, &mut out);
        if i > 1 { times[on].push(start.elapsed().as_secs_f64() * 1000.0); }
        assert_eq!(out.len(), 200 + on * MAX_NPC_DRIVERS);
        assert!(f.walker_slots.is_empty());
        assert!(out[200..].iter().all(|d| d.pos[0] > 2.0 && d.pos[0] < 17.0));
    }
    for (i, times) in times.iter_mut().enumerate() {
        times.sort_by(f64::total_cmp);
        eprintln!("200-car feed, occupants {i}, 200 samples: median {:.4} ms, p95 {:.4} ms", times[100], times[189]);
    }
    f.driver_eye = Some(Vec3::Y * 100.);
    out.clear();
    f.build(&frame, &mut out);
    assert_eq!(out.len(), 200);
    // (`--all-drivers`) every driven car within the reach: ids 1..=45 of cars 2 m apart to 90 m
    let wide = eo_agents::AGENT_CABIN_WIDE;
    assert!(out.iter().all(|a| a.clip != CABIN_CLIP));
    f.driver_eye = Some(Vec3::ZERO);
    f.driver_far = Some(90.0);
    let mut all = Vec::new();
    for _ in 0..200 {
        frame.time += 0.05;
        out.clear();
        let start = Instant::now();
        f.build(&frame, &mut out);
        all.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    all.sort_by(f64::total_cmp);
    eprintln!("200-car feed, all drivers to 90 m, 200 samples: median {:.4} ms, p95 {:.4} ms", all[100], all[189]);
    assert_eq!(out.len(), 245);
    assert!(out[200..].iter().all(|d| d.clip == CABIN_CLIP && d.flags & wide != 0 && d.pos[0] <= 91.0));
    // (`--parked-occupants`) the parked car too
    f.parked_occupants = true;
    out.clear();
    f.build(&frame, &mut out);
    assert_eq!(out.len(), 246);
}

#[test]
fn every_body_type_seats_a_driver_and_a_parked_one_when_asked() {
    let Some(lib) = library() else { return };
    let models = &lib.meta.vehicle_models;
    assert!(models.len() > 15, "{:?}", models.keys().collect::<Vec<_>>());
    for (name, &model) in models {
        assert!(lib.meta.driver_cabins.contains_key(&model), "{name} has no driver seat");
        let car = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
        // the seat where it is drawn for its driver (seat_slide.rs)
        let seat = Vec3::from(lib.meta.driver_cabins[&model].seat) + Vec3::from(lib.meta.seat_slides.get(&model).copied().unwrap_or_default());
        let body = eo_agents::feed::parked_occupant(&lib, &car, 7).unwrap_or_else(|| panic!("{name} seats nobody"));
        assert_eq!(body.clip, CABIN_CLIP);
        let hips = rig::joint_at(&lib, &body, joint("Bip01 Pelvis")).unwrap();
        let hand = rig::joint_at(&lib, &body, joint("Bip01 R Hand")).unwrap();
        let crown = rig::head(&lib, &body).unwrap().crown.y;
        let top = lib.vehicle_chassis_bounds(model).unwrap().1.y;
        eprintln!("{name}: seat {seat:?}, crown {crown:.3}, body top {top:.3}");
        assert!(hips.distance(seat) < 0.2 && hand.z > hips.z + 0.2 && seat.x > 0.0, "{name}: hips {hips:?}, hand {hand:?}, seat {seat:?}");
    }
}

#[test]
fn the_exterior_pull_meets_the_handle_before_the_inside_foot_crosses_the_sill() {
    use eo_agents::occupants::{HANDLE_SETBACK, HANDLE_STANDOFF, door_fraction};
    let Some(lib) = library() else { return };
    let mut worst_gap = 0.0_f32;
    for name in ["sedan", "compactHatch", "deliveryVan"] {
        let model = lib.model(name).unwrap();
        let cabin = &lib.meta.driver_cabins[&model];
        let handle = Vec3::from(cabin.handle.expect("driver door has an authored handle"));
        let seat = Vec3::from(cabin.seat);
        let station = Vec3::new(handle.x + HANDLE_STANDOFF, 0.0, handle.z - HANDLE_SETBACK);
        let m = &lib.models[model as usize];
        let hinge = Vec3::from_slice(&m.driver_door[..3]);
        let axis = Vec3::from(lib.meshes[m.meshes[0] as usize].pad.map(f32::from_bits));
        let pose = |phase| {
            let (at, yaw) = eo_agents::occupants::entry_path(station, seat, 1.0, 1.0, phase);
            let mut person = GpuAgent { model: lib.meta.player_model, pos: at.to_array(),
                rot: glam::Quat::from_rotation_y(yaw).to_array(), scale: 1.0, ..Default::default() };
            assert!(Posture::car_entry(phase, seat.y).apply(&lib, &mut person));
            person
        };
        for phase in [0.08, 0.10, 0.13, 0.16] {
            let person = pose(phase);
            let wrist = rig::joint_at(&lib, &person, joint("Bip01 L Hand")).unwrap();
            let knuckle = rig::joint_at(&lib, &person, joint("Bip01 L Finger2")).unwrap();
            let mark = hinge + glam::Quat::from_axis_angle(axis, m.driver_door[3] * door_fraction(phase)) * (handle - hinge);
            let gap = wrist.lerp(knuckle, 0.65).distance(mark);
            assert!(gap < 0.06, "{name}, phase {phase:.2}: palm is {gap:.3} m from its latch");
            worst_gap = worst_gap.max(gap);
        }
        // the legs come in last: the leading one is over the sill, the other still outside
        for phase in [0.30, 0.45, 0.58, 0.66, 0.74, 0.86] {
            let person = pose(phase);
            let at = |n| rig::joint_at(&lib, &person, joint(n)).unwrap();
            eprintln!("FEET {name} {phase:.2}: root {:?} hips {:?} R toe {:?} knee {:?} L toe {:?} knee {:?}", Vec3::from(person.pos),
                at("Bip01 Pelvis"), at("Bip01 R Toe0"), at("Bip01 R Calf"), at("Bip01 L Toe0"), at("Bip01 L Calf"));
        }
        let crossing = pose(0.66);
        let lead = rig::joint_at(&lib, &crossing, joint("Bip01 R Toe0")).unwrap();
        let support = rig::joint_at(&lib, &crossing, joint("Bip01 L Toe0")).unwrap();
        assert!(lead.y > support.y + 0.09 && lead.x < support.x - 0.12, "{name}: feet at {lead:?}, {support:?}");
    }
    eprintln!("Largest measured opening palm gap: {worst_gap:.3} m");
}

#[test]
fn reaching_the_helm_has_no_one_frame_jump_to_the_wheel() {
    let Some(lib) = library() else { return };
    for &model in &lib.meta.people_models {
        for fishing in [false, true] {
            let mut p = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
            let hand = joint("Bip01 R Hand");
            Posture::Entry(0.0).apply(&lib, &mut p);
            let mut last = rig::joint_at(&lib, &p, hand).unwrap();
            for tick in 0..=24 {
                assert!((Posture::TakeHelm { fishing, progress: tick as f32 / 24.0 }).apply(&lib, &mut p));
                let next = rig::joint_at(&lib, &p, hand).unwrap();
                assert!(next.distance(last) < 0.09, "model {model}, tick {tick}: {last:?} -> {next:?}");
                last = next;
            }
            (Posture::Helm { fishing }).apply(&lib, &mut p);
            assert!(last.distance(rig::joint_at(&lib, &p, hand).unwrap()) < 0.001);
        }
    }
}

#[test]
fn climbing_onto_the_personal_watercraft_joins_the_saddle_clip() {
    let Some(lib) = library() else { return };
    for &model in &lib.meta.people_models {
        let mut person = GpuAgent { model, rot: glam::Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
        for (from, to) in [(Posture::Climb(1.0), Posture::TakeSaddle(0.0)), (Posture::TakeSaddle(1.0), Posture::Saddle)] {
            for name in ["Bip01 L Hand", "Bip01 R Hand", "Bip01 L Toe0", "Bip01 R Toe0"] {
                assert!(from.apply(&lib, &mut person));
                let a = rig::joint_at(&lib, &person, joint(name)).unwrap();
                assert!(to.apply(&lib, &mut person));
                let b = rig::joint_at(&lib, &person, joint(name)).unwrap();
                assert!(a.distance(b) < 0.005, "model {model} {name} {from:?} -> {to:?}: {a:?}, {b:?}");
            }
        }
    }
}

/// The cabin lights a person by how far in they are: nothing at the mark, all of it on the seat,
/// never back out on the way, and never 1, which would start a walk's blend (`GpuAgent::steer`).
#[test]
fn the_cabin_takes_a_person_in_by_degrees() {
    use eo_agents::occupants::Posture;
    let share: Vec<f32> = (0..=100).map(|i| Posture::car_entry(i as f32 / 100.0, 0.5).within()).collect();
    assert_eq!(share[0], 0.0);
    assert!(share[100] > 0.99 && share.iter().all(|s| *s < 1.0));
    assert!(share.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] < 0.05), "{share:?}");
    assert_eq!(Posture::Steering(0.3).within(), 0.0);
}
