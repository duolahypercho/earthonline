use super::*;
use eo_props::Model;
use eo_render::props::PropRegion;
use glam::DQuat;

const HOME: Key = (0, 0);
const ID: u32 = 28;

fn group() -> [GpuPropInstance; 3] {
    let post = GpuPropInstance {
        model: Model::SignPost as u32,
        pos: [2., 1., 3.],
        scale: [1.; 3],
        ..Default::default()
    };
    // Another post only a few centimetres away has the same model and yaw.
    [
        GpuPropInstance {
            pos: [2.05, 1., 3.],
            ..post
        },
        post,
        GpuPropInstance {
            model: Model::SignPlate as u32,
            pos: [2., 3., 3.],
            ..post
        },
    ]
}

fn trace(g: GpuPropInstance) -> RtPropInstance {
    RtPropInstance {
        orientation: Default::default(),
        pos: g.pos,
        scale: g.scale,
        model: g.model,
        yaw: g.yaw,
        variant: g.variant,
        color: [1.; 3],
    }
}

fn resident(at: u32) -> Slot {
    let cooked = group();
    Slot::Resident {
        at,
        n: 3,
        lamps: vec![],
        signs: vec![],
        parked: Default::default(),
        counts: HashMap::new(),
        wire_at: 0,
        wire_n: 0,
        light_at: 0,
        light_n: 0,
        extra: HashMap::new(),
        bounds: PropRegion::from_instances(&cooked),
        wire_bounds: None,
        rt_props: cooked.map(trace).to_vec(),
        rt_fig: None,
        wind: None,
        fall: Default::default(),
    }
}

fn body() -> LoosePose {
    LoosePose {
        id: ID,
        key: HOME,
        index: 9,
        home: DVec3::new(2., 1., 3.),
        home_yaw: 0.,
        at: DVec3::new(520., 1., 3.),
        turn: DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
    }
}

fn parts(k: Key, i: u32) -> Option<Vec<(u32, GpuPropInstance)>> {
    (k == HOME && i == 9).then(|| vec![(1, group()[1]), (2, group()[2])])
}

#[test]
fn breakaway_moving_piece_retains_its_exact_source_across_tile_edges() {
    let mut moving = MovingSources {
        enabled: true,
        ..Default::default()
    };
    let bodies = [body()];
    let mut slots = HashMap::from([(HOME, resident(100))]);
    let mut owner = LooseProps::default();
    let mut writes = Vec::new();
    let mut wanted = HashSet::new();
    let eye = bodies[0].at.as_vec3();
    // The home tile's far edge is past the drop radius. Physics still
    // owns this post because the body is beside the player.
    assert!(eye.x - eo_street::STREET_TILE_M as f32 > DROP_M);
    moving.begin(eye, 1);
    moving.retain_sources(eye, &bodies, &slots, &mut wanted, parts);
    assert_eq!(wanted, HashSet::from([HOME]));
    assert_eq!(moving.retained, 1);
    assert!(owner.follow(&mut slots, &bodies, parts, |_| false, &mut writes));
    assert_eq!(writes.iter().map(|w| w.0).collect::<Vec<_>>(), [101, 102]);
    assert_eq!(writes[0].1.pos, eye.to_array());
    assert_eq!(writes[1].1.pos, [520., 1., 5.]);
    let Slot::Resident {
        rt_props,
        bounds: Some(bounds),
        ..
    } = &slots[&HOME]
    else {
        panic!()
    };
    assert_eq!(rt_props[0], trace(group()[0]));
    assert!(bounds.max[0] >= eye.x && bounds.max[2] >= 5.);
    let report = moving.coverage(true, &owner, &slots);
    assert_eq!(report["resident_bodies"], 1);
    assert_eq!(report["resident_parts"], 2);
    assert_eq!(report["tilted_excluded"], 2);
    assert_eq!(report["sample"][0]["source"], 9);
    assert_eq!(report["sample"][0]["part"], 1);
    assert_eq!(report["sample"][1]["slot"], 102);
    assert_eq!(report["additional_source_tiles"], 1);
    assert_eq!(moving.coverage(false, &owner, &slots)["resident_parts"], 0);

    // Re-entering the static window must not create a second source.
    moving.begin(eye, 1);
    moving.retain_sources(eye, &bodies, &slots, &mut wanted, parts);
    assert_eq!(moving.retained, 0);
    assert_eq!(wanted.len(), 1);
    writes.clear();
    assert!(!owner.follow(&mut slots, &bodies, parts, |_| false, &mut writes));
    assert!(writes.is_empty());
    assert_eq!(owner.0.len(), 1);

    // Residency uses the ordinary two distance edges. After eviction the
    // prior tag cannot bind an unfinished upload even at the same address.
    let demand = |distance: f32, slots: &HashMap<Key, Slot>| {
        let mut wanted = HashSet::new();
        MovingSources::default().retain_sources(
            eye + Vec3::X * distance,
            &bodies,
            slots,
            &mut wanted,
            parts,
        );
        wanted.contains(&HOME)
    };
    assert!(demand(DROP_M, &slots));
    assert!(!demand(DROP_M + 1., &slots));
    slots.remove(&HOME);
    owner.forget(HOME);
    assert!(!demand(LOAD_M + 1., &slots));
    assert!(demand(LOAD_M, &slots));
    slots.insert(HOME, resident(100));
    assert!(!owner.follow(&mut slots, &bodies, parts, |_| true, &mut writes));
    assert!(writes.is_empty());
    assert_eq!(moving.coverage(true, &owner, &slots)["unbound_bodies"], 1);
    assert!(owner.follow(&mut slots, &bodies, parts, |_| false, &mut writes));
    assert_eq!(writes.iter().map(|w| w.0).collect::<Vec<_>>(), [101, 102]);
    writes.clear();
    assert!(owner.follow(&mut slots, &[], parts, |_| false, &mut writes));
    assert_eq!(writes, [(101, group()[1]), (102, group()[2])]);
    assert!(owner.0.is_empty());
    let Slot::Resident { rt_props, .. } = &slots[&HOME] else {
        panic!()
    };
    assert_eq!(rt_props.as_slice(), &group().map(trace));
}

#[test]
fn breakaway_moving_piece_uses_registered_rigid_rays_across_tile_edges() {
    use eo_render::rt_scene::RtPropOrientation;
    let tree = GpuPropInstance { model: Model::Tree as u32, ..group()[0] };
    let (trees, _) = super::super::tile_rt_instances(&[tree], HOME, 0, 0, None);
    assert_eq!(trees[0].orientation, RtPropOrientation::YawOnly);
    let source = |at| {
        let mut slot = resident(at);
        let Slot::Resident { rt_props, .. } = &mut slot else { unreachable!() };
        *rt_props = super::super::tile_rt_instances(&group(), HOME, 0, at, None).0;
        assert_eq!(rt_props.len(), 3);
        assert!(rt_props.iter().all(|r| r.orientation == RtPropOrientation::Rigid));
        slot
    };
    let rows = |slots: &HashMap<Key, Slot>| {
        let Slot::Resident { rt_props, .. } = &slots[&HOME] else { unreachable!() };
        rt_props.clone()
    };
    let mut slots = HashMap::from([(HOME, source(100))]);
    let cooked = rows(&slots);
    let mut owner = LooseProps::default();
    let mut moving = MovingSources { enabled: true, ..Default::default() };
    let mut writes = Vec::new();
    let mut piece = body();
    moving.begin(piece.at.as_vec3(), 1);
    for (at, turn) in [
        (100, piece.turn),
        (100, DQuat::from_rotation_z(-1.2)),
        (500, DQuat::from_rotation_z(-1.2)),
    ] {
        piece.turn = turn;
        if at == 500 {
            owner.forget(HOME);
            slots.insert(HOME, source(at));
            assert!(!owner.follow(&mut slots, std::slice::from_ref(&piece), parts, |_| true, &mut writes));
            assert_eq!(rows(&slots), cooked);
        }
        assert!(owner.follow(&mut slots, std::slice::from_ref(&piece), parts, |_| false, &mut writes));
        let traced = rows(&slots);
        assert_eq!(traced[0], cooked[0]);
        assert_eq!(writes.len(), 2);
        for (index, (address, gpu)) in writes.iter().enumerate() {
            let row = &traced[index + 1];
            assert_eq!(*address, at + index as u32 + 1);
            assert_eq!((row.pos, row.yaw, row.model), (gpu.pos, gpu.yaw, gpu.model));
            assert_eq!(row.orientation, RtPropOrientation::Loose(gpu.pad));
            let m = row.transform();
            let tip = Vec3::from_array([0, 4, 8].map(|i| m[i + 1] + m[i + 3]));
            let want = Vec3::from(gpu.pos) + (turn * DVec3::Y).as_vec3();
            assert!(tip.distance(want) < 1e-4, "{tip:?} vs {want:?}");
        }
        let report = moving.coverage(true, &owner, &slots);
        assert_eq!(report["trace_candidates"], 2);
        assert_eq!(report["tilted_excluded"], 0);
        assert_eq!(report["sample"][0]["trace"], "rigid_candidate");
        writes.clear();
        assert!(!owner.follow(&mut slots, std::slice::from_ref(&piece), parts, |_| false, &mut writes));
        assert!(writes.is_empty());
    }
    assert!(owner.follow(&mut slots, &[], parts, |_| false, &mut writes));
    assert_eq!(rows(&slots), cooked);
}

#[test]
fn breakaway_moving_piece_rejects_another_registration_and_duplicate_slots() {
    let mut moving = MovingSources::default();
    let mut wanted = HashSet::new();
    let mut slots = HashMap::from([(HOME, resident(5))]);
    let mut owner = LooseProps::default();
    let mut writes = Vec::new();
    for invalid in [
        vec![(0, group()[0])],
        vec![(1, group()[1]), (1, group()[2])],
    ] {
        let stale = |_k, _i| Some(invalid.clone());
        moving.retain_sources(body().at.as_vec3(), &[body()], &slots, &mut wanted, stale);
        assert!(wanted.is_empty());
        assert!(!owner.follow(&mut slots, &[body()], stale, |_| false, &mut writes));
        assert!(writes.is_empty());
    }
    let same = trace(group()[1]);
    assert!(trace_source(&[same, same], &group()[1]).is_none());
    let mut other = body();
    other.id += 1;
    assert!(owner.follow(&mut slots, &[body(), other], parts, |_| false, &mut writes));
    assert_eq!(writes.len(), 2);
    assert_eq!(owner.0.len(), 1);
    // A newly registered source can reuse a body ID but not its old slot.
    let mut other = body();
    other.index += 1;
    writes.clear();
    assert!(owner.follow(&mut slots, &[other], parts, |_| false, &mut writes));
    assert_eq!(writes, [(6, group()[1]), (7, group()[2])]);
    assert!(owner.0.is_empty());
}

#[test]
fn breakaway_sign_anchors_match_between_modes_and_follow_carried_plate() {
    let mut tile = resident(100);
    let Slot::Resident { signs, .. } = &mut tile else {
        unreachable!()
    };
    signs.push(
        crate::props::ReadableSign::from_instance(2, &group()[2], &["towAway".into()]).unwrap(),
    );
    let mut slots = HashMap::from([(HOME, tile)]);
    let mut owner = LooseProps::default();
    let registered = |k, i| {
        if k == HOME && i == 0 {
            parts(k, 9)
        } else {
            None
        }
    };
    let near = Vec3::new(0., 0., 0.);
    let active = owner.sign_anchors(near, &slots, true, registered);
    let off = owner.sign_anchors(near, &slots, false, |_, _| panic!("inactive physics"));
    assert_eq!(active.len(), 1);
    assert_eq!(off.len(), 1);
    assert_eq!(active[0]["at"], off[0]["at"]);
    assert_eq!(active[0]["part"], off[0]["part"]);
    assert_eq!(active[0]["post"]["source"], 0);
    assert_eq!(active[0]["post"]["slot"], 101);
    assert_eq!(active[0]["slot"], 102);
    assert_eq!(active[0]["detached"], false);
    assert_eq!(active[0]["post"]["plate_model"], Model::SignPlate as u32);
    assert!(off[0]["post"].is_null());
    let stale = owner.sign_anchors(near, &slots, true, |_, i| {
        let mut stale = registered(HOME, i)?;
        stale[1].1.pos[0] += 0.1;
        Some(stale)
    });
    assert!(stale[0]["post"].is_null());
    let mut hit = body();
    hit.index = 0;
    let mut writes = Vec::new();
    assert!(owner.follow(&mut slots, &[hit], registered, |_| false, &mut writes));
    assert_eq!(
        owner.sign_anchors(near, &slots, true, registered)[0]["detached"],
        true
    );
    assert!(!owner.detached(HOME, 0));
    assert!(owner.follow(&mut slots, &[], registered, |_| false, &mut writes));
    assert_eq!(owner.sign_anchors(near, &slots, true, registered), active);
}
