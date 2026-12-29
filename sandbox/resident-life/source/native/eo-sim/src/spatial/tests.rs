use super::*;
use crate::property::{Access, Document, Node, Principal, SCHEMA, Tag};

const OWNER: Actor = Actor {
    resident: 7,
    household: 4,
};
const VISITOR: Actor = Actor {
    resident: 12,
    household: 8,
};
const DOOR: u64 = 81;
const OTHER: u64 = 82;
const BOX: u64 = 93;
const DT: f64 = 1. / 60.;
const CRUISE: f64 = 1.3;
const RADIUS: f64 = 0.36;

fn room(building: &str, level: i16) -> Vec<Node> {
    let root = Address::building(building);
    let floor = Address {
        level: Some(level),
        ..root.clone()
    };
    let room = Address {
        room: Some("main".into()),
        ..floor.clone()
    };
    [root, floor, room]
        .into_iter()
        .map(|at| Node {
            at,
            name: "observed".into(),
            kind: "space".into(),
            asset: None,
            plan: Some("measured".into()),
            possible: vec![Action::Enter],
        })
        .collect()
}

struct Trial {
    registry: Registry,
    survey: Arc<Survey>,
    goal: Destination,
}

impl Trial {
    fn walker(&self, actor: Actor, start: u32) -> Result<Navigator> {
        Navigator::begin(
            self.survey.clone(),
            &self.registry,
            actor,
            self.goal.clone(),
            start,
            Locomotion {
                pos: self.survey.mesh.point(start),
                yaw: 0.,
                speed: 0.,
                gait: 0.,
            },
        )
    }
}

fn trial(
    mesh: Mesh,
    landing: u32,
    frontage: u32,
    cues: Vec<Cue>,
    solids: Vec<Occluder>,
    affected: Vec<(u32, u32, u64)>,
) -> Trial {
    let scope = Scope {
        map: "trial".into(),
        world: 3,
        seed: 99,
    };
    let mut nodes = room("public", 0);
    nodes.extend(room("private", 1));
    let mut rule = Tag::new(&nodes[4]);
    rule.access = Access::Private;
    rule.residents.push(Principal::Resident(OWNER.resident));
    let spaces: Vec<_> = [2, 5]
        .into_iter()
        .map(|i| Space {
            address: nodes[i].at.clone(),
            source: nodes[i].witness(),
        })
        .collect();
    let goal = Destination {
        target: spaces[0].clone(),
        action: Action::Enter,
        entrance: DOOR,
        landing,
        frontage,
        face: mesh.point(landing),
    };
    let doc = Document {
        version: SCHEMA,
        scope: scope.clone(),
        tags: vec![rule],
    };
    let registry = Registry::compile(doc, &scope, nodes, &[OWNER, VISITOR]).unwrap();
    let mut survey = Survey::new(
        scope,
        11,
        mesh,
        spaces,
        cues,
        solids.clone(),
        Solids::new(solids).unwrap(),
        affected,
        RADIUS,
        1.72,
    )
    .unwrap();
    survey.bind_entrance(DOOR, "public").unwrap();
    Trial {
        registry,
        survey: Arc::new(survey),
        goal,
    }
}

fn entrance(id: u64, x: f64, z: f64) -> Cue {
    Cue {
        id,
        kind: Kind::Entrance,
        at: [x, 1.6, z],
    }
}

fn wall(id: u64, z: f64, half: f64, height: f64) -> Occluder {
    Occluder {
        id,
        ring: vec![[-half, z], [half, z]],
        y: [0., height],
    }
}

fn straight(slope: f64, private: bool) -> Trial {
    let points: Vec<_> = (0..=6).map(|i| [0., i as f64 * slope, i as f64]).collect();
    let mut zones = vec![0; 7];
    zones[6] = 1;
    if private {
        zones[3] = 2;
    }
    trial(
        Mesh::new(points, zones, (0..6).map(|i| [i, i + 1]).collect()).unwrap(),
        6,
        2,
        vec![entrance(DOOR, 0., 5.)],
        vec![],
        vec![],
    )
}

fn tick(
    trial: &Trial,
    walker: &mut Navigator,
    free: impl FnMut(Point, Point, f64) -> bool,
) -> Locomotion {
    let old = walker.state();
    let now = walker
        .tick(
            &trial.registry,
            trial.survey.revision,
            DT,
            CRUISE,
            128,
            free,
        )
        .unwrap();
    let stride = diff(old.pos, now.pos).hypot(old.pos[1] - now.pos[1]);
    assert!(
        stride <= CRUISE * DT + 1e-8,
        "teleport {:?} -> {:?}",
        old.pos,
        now.pos
    );
    assert!(
        trial
            .survey
            .solids
            .clear(old.pos, now.pos, RADIUS, trial.survey.standing)
    );
    assert!(now.speed.is_finite() && now.speed >= 0.);
    if stride == 0. {
        assert_eq!(now.speed, 0.);
        assert_eq!(now.gait, old.gait);
    }
    now
}

#[test]
fn a_visible_wrong_door_cannot_replace_the_occluded_destination() {
    let mut scene = straight(0., false);
    let screen = wall(100, 3., 1.5, 2.4);
    let survey = Arc::get_mut(&mut scene.survey).unwrap();
    let mut cues = survey.cues.to_vec();
    cues.push(entrance(OTHER, -0.6, 1.));
    survey.cues = cues.into();
    survey.bind_entrance(OTHER, "private").unwrap();
    assert!(survey.bind_entrance(OTHER, "public").is_err());
    let mut sight = survey.sight.to_vec();
    sight.push(screen.clone());
    survey.sight = sight.into();
    survey.vision_index = Arc::new(super::perception::VisionIndex::new(&survey.cues, &survey.sight));
    survey.solids = Solids::new(vec![screen]).unwrap();
    let mut walker = scene.walker(OWNER, 0).unwrap();
    tick(&scene, &mut walker, |_, _, _| true);
    assert!(walker.visible().iter().any(|cue| cue.id == OTHER));
    assert!(!walker.visible().iter().any(|cue| cue.id == DOOR));
    for _ in 0..600 {
        let pose = tick(&scene, &mut walker, |_, _, _| true);
        assert!(!walker.located());
        assert!(pose.pos[2] <= 2. + 1e-8);
        assert_eq!(walker.zone(), 0);
        if walker.phase() == Phase::Unreachable {
            break;
        }
    }
    assert_eq!(walker.phase(), Phase::Unreachable);
    assert_eq!(walker.state().speed, 0.);
    assert!(walker.seen().iter().any(|cue| cue.id == OTHER));
}

#[test]
fn private_floor_wrong_household_and_a_replaced_revision_fail_closed() {
    let scene = straight(0., true);
    let impostor = Actor {
        resident: OWNER.resident,
        household: VISITOR.household,
    };
    assert!(scene.walker(impostor, 0).is_err());
    assert!(scene.walker(VISITOR, 3).is_err());
    let mut visitor = scene.walker(VISITOR, 0).unwrap();
    for _ in 0..20 {
        tick(&scene, &mut visitor, |_, _, _| true);
        if visitor.phase() == Phase::Unreachable {
            break;
        }
    }
    assert_eq!(visitor.phase(), Phase::Unreachable);
    assert_eq!(visitor.state().pos, scene.survey.mesh.point(0));
    let scene = straight(0., false);
    let mut owner = scene.walker(OWNER, 0).unwrap();
    for _ in 0..30 {
        tick(&scene, &mut owner, |_, _, _| true);
    }
    let before = owner.state();
    assert!(before.speed > 0.);
    let blocked = owner
        .tick(
            &scene.registry,
            scene.survey.revision + 1,
            DT,
            CRUISE,
            128,
            |_, _, _| panic!("stale survey reached the movement callback"),
        )
        .unwrap();
    assert_eq!(owner.phase(), Phase::Denied);
    assert_eq!(owner.events(), &[Change::Denied]);
    assert_eq!(blocked.pos, before.pos);
    assert_eq!(blocked.gait, before.gait);
    assert_eq!(blocked.speed, 0.);
}

fn corridor(obstacle: bool, kind: Kind) -> Trial {
    let mut points: Vec<_> = (0..=9).map(|z| [0., 0., z as f64]).collect();
    points.extend((5..=8).map(|z| [1., 0., z as f64]));
    let mut zones = vec![0; points.len()];
    zones[9] = 1;
    let mut arcs: Vec<_> = (0..9).map(|i| [i, i + 1]).collect();
    arcs.extend([[5, 10], [10, 11], [11, 12], [12, 13], [13, 8]]);
    let mut cues = vec![entrance(DOOR, 0., 8.5)];
    let mut solids = Vec::new();
    let mut affected = Vec::new();
    if obstacle {
        cues.push(Cue {
            id: BOX,
            kind,
            at: [0., 1.2, 7.],
        });
        solids.push(wall(BOX, 7., 0.15, 1.2));
        affected.extend([(6, 7, BOX), (7, 8, BOX)]);
    }
    trial(
        Mesh::new(points, zones, arcs).unwrap(),
        9,
        4,
        cues,
        solids,
        affected,
    )
}

#[test]
fn delayed_sighting_changes_the_route_only_after_the_obstacle_is_visible() {
    // This is a stationary furniture box. The independent obstacle probe
    // below detects the same object earlier at its longer, 9 m range.
    let clear = corridor(false, Kind::Furnishing);
    let blocked = corridor(true, Kind::Furnishing);
    let mut direct = clear.walker(OWNER, 0).unwrap();
    let mut detour = blocked.walker(OWNER, 0).unwrap();
    let mut noticed = false;
    let mut avoided = false;
    let mut widest: f64 = 0.;
    for _ in 0..1200 {
        let a = tick(&clear, &mut direct, |_, _, _| true);
        let b = tick(&blocked, &mut detour, |_, _, _| true);
        assert_eq!(a.pos[0], 0.);
        if detour.events().contains(&Change::Noticed(BOX)) {
            assert!(!noticed && b.pos[2] > 0.9);
            assert!(detour.visible().iter().any(|c| c.id == BOX));
            noticed = true;
        }
        if detour.events().contains(&Change::Avoid(BOX)) {
            assert!(noticed);
            avoided = true;
        }
        if !noticed {
            assert_eq!(direct.remaining(), detour.remaining());
            assert_eq!(a.pos, b.pos);
        }
        widest = widest.max(b.pos[0]);
        if detour.phase() == Phase::Arrived {
            break;
        }
    }
    assert!(noticed && avoided && widest >= 0.99);
    assert_eq!(direct.phase(), Phase::Arrived);
    assert_eq!(detour.phase(), Phase::Arrived);
    assert_eq!(detour.state().pos, direct.state().pos);
    assert_eq!(detour.zone(), 1);
    assert_eq!(detour.state().speed, 0.);
}

#[test]
fn an_obstacle_within_nine_metres_is_noticed_on_the_first_sample() {
    let scene = corridor(true, Kind::Obstacle);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    tick(&scene, &mut walker, |_, _, _| true);
    assert!(walker.events().contains(&Change::Noticed(BOX)));
    assert!(walker.visible().iter().any(|c| c.id == BOX));
    for _ in 0..1200 {
        tick(&scene, &mut walker, |_, _, _| true);
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(walker.phase(), Phase::Arrived);
}

#[test]
fn a_person_crossing_the_approach_causes_one_yield_and_one_resume() {
    let scene = straight(0., false);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    let in_way = Solids::new(vec![wall(23, 2., 0.25, 1.8)]).unwrap();
    let clear = Solids::new(vec![Occluder {
        id: 23,
        ring: vec![[1.7, 2.], [2.2, 2.]],
        y: [0., 1.8],
    }])
    .unwrap();
    let mut waits = 0;
    let mut yields = 0;
    let mut resumes = 0;
    for _ in 0..800 {
        let human = if waits < 30 { &in_way } else { &clear };
        let before = walker.state();
        let now = tick(&scene, &mut walker, |a, b, r| human.clear(a, b, r, 1.72));
        yields += usize::from(walker.events().contains(&Change::Yield));
        resumes += usize::from(walker.events().contains(&Change::Resume));
        if walker.phase() == Phase::Waiting {
            waits += 1;
            assert_eq!(now.speed, 0.);
            assert_eq!(before.pos, now.pos);
            assert_eq!(before.gait, now.gait);
        }
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!((waits, yields, resumes), (30, 1, 1));
    assert_eq!(walker.phase(), Phase::Arrived);
    assert_eq!(walker.state().pos, scene.survey.mesh.point(6));
}

#[test]
fn an_incline_spends_actual_three_dimensional_distance() {
    let scene = straight(0.25, false);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    for _ in 0..800 {
        let pose = tick(&scene, &mut walker, |_, _, _| true);
        assert!((pose.pos[1] - 0.25 * pose.pos[2]).abs() < 1e-8);
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(walker.phase(), Phase::Arrived);
    assert_eq!(walker.state().pos, [0., 1.5, 6.]);
    assert_eq!(walker.state().speed, 0.);
}

#[test]
fn a_ninety_tick_crossing_expires_without_closing_the_only_route() {
    let scene = straight(0., false);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    let crossing = Solids::new(vec![wall(23, 0.5, 0.2, 1.8)]).unwrap();
    let start = walker.state();
    for i in 0..90 {
        let pose = tick(&scene, &mut walker, |a, b, r| crossing.clear(a, b, r, 1.72));
        assert_eq!(walker.phase(), Phase::Waiting);
        assert_eq!(pose.pos, start.pos);
        assert_eq!(pose.gait, start.gait);
        assert_eq!(pose.speed, 0.);
        assert_eq!(walker.events().contains(&Change::Yield), i == 0);
    }
    assert!(walker.blocked.is_empty());
    assert_eq!(walker.pedestrian.map(|(edge, _)| edge), Some((0, 1)));
    let mut resumed = 0;
    for _ in 0..800 {
        let before = walker.state();
        let pose = tick(&scene, &mut walker, |_, _, _| true);
        if walker.events().contains(&Change::Resume) {
            resumed += 1;
            assert_eq!(before.speed, 0.);
            assert!(pose.speed > 0. && pose.speed <= 2.35 * DT + 1e-8);
        }
        assert_ne!(walker.phase(), Phase::Unreachable);
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(resumed, 1);
    assert!(walker.pedestrian.is_none());
    assert_eq!(walker.phase(), Phase::Arrived);
    assert_eq!(walker.state().pos, scene.survey.mesh.point(6));
}

#[test]
fn a_person_on_the_next_edge_leaves_the_approach_to_a_detour_available() {
    let scene = corridor(false, Kind::Obstacle);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    let crossing = Solids::new(vec![wall(23, 5.5, 0.12, 1.8)]).unwrap();
    let mut blocked = None;
    let mut widest = 0_f64;
    let mut yields = 0;
    let mut resumes = 0;
    for _ in 0..1600 {
        let before = walker.state();
        let pose = tick(&scene, &mut walker, |a, b, r| crossing.clear(a, b, r, 1.72));
        assert!(crossing.clear(before.pos, pose.pos, RADIUS, 1.72));
        widest = widest.max(pose.pos[0]);
        if let Some((edge, _)) = walker.pedestrian {
            blocked = Some(edge);
            assert!(walker.blocked.is_empty());
        }
        if walker.events().contains(&Change::Yield) {
            yields += 1;
            assert!(before.speed <= 4.5 * DT + 1e-8);
        }
        if walker.events().contains(&Change::Resume) {
            resumes += 1;
            assert!(pose.speed <= 2.35 * DT + 1e-8);
        }
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(blocked, Some((5, 6)));
    assert!(walker.pedestrian.is_none());
    assert_eq!((yields, resumes), (1, 1));
    assert!(widest >= 0.99);
    assert_eq!(walker.phase(), Phase::Arrived);
    assert_eq!(walker.state().pos, scene.survey.mesh.point(9));
}

#[test]
fn a_busy_one_way_edge_cannot_force_a_reverse_or_a_terminal_failure() {
    let scene = straight(0., false);
    let mut walker = scene.walker(OWNER, 0).unwrap();
    let crossing = Solids::new(vec![wall(23, 2., 0.25, 1.8)]).unwrap();
    let mut waits = 0;
    for _ in 0..1000 {
        let before = walker.state();
        let pose = tick(&scene, &mut walker, |a, b, r| {
            waits >= 120 || crossing.clear(a, b, r, 1.72)
        });
        assert!(pose.pos[2] >= before.pos[2]);
        if walker.phase() == Phase::Waiting {
            waits += 1;
            assert!((1. ..2.).contains(&pose.pos[2]));
            assert!(walker.blocked.is_empty());
        }
        assert_ne!(walker.phase(), Phase::Unreachable);
        if walker.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(waits, 120);
    assert_eq!(walker.phase(), Phase::Arrived);
}

#[test]
fn parcel_address_is_a_search_start_and_an_unseen_door_needs_a_corner() {
    // A public address on the south edge, one door on the east edge. No
    // visible opening, teleported occupant, or waypoints are supplied.
    let mut points: Vec<Point> = (1..=11).map(|x| [x as f64, 0., -1.]).collect();
    for z in 0..=5 {
        points.push([11., 0., z as f64]);
    }
    points.extend([[10., 0., 5.], [9., 0., 5.]]);
    let last = points.len() as u32 - 1;
    let arcs = (0..last).flat_map(|i| [[i, i + 1], [i + 1, i]]).collect();
    let zones = (0..=last).map(|i| u32::from(i >= last - 1)).collect();
    let mesh = Mesh::new(points, zones, arcs).unwrap();
    let wall = Occluder {
        id: 731,
        ring: vec![[0., 0.], [10., 0.]],
        y: [0., 3.],
    };
    let mut scene = trial(
        mesh,
        last,
        0,
        vec![entrance(DOOR, 10., 5.)],
        vec![wall],
        vec![],
    );
    let ring = [[0., 0.], [10., 0.], [10., 10.], [0., 10.]];
    let s = Arc::get_mut(&mut scene.survey).unwrap();
    assert!(s.index_frontage(DOOR, &ring, [100., 400.]).is_err());
    let pin = s.index_frontage(DOOR, &ring, [1., 0.]).unwrap();
    assert_eq!(pin, 0);
    assert!(s.public_faces(DOOR).len() > 1);
    assert!(
        s.public_faces(DOOR)
            .iter()
            .all(|f| s.mesh.zone(f.node) == 0)
    );
    let mut traveler = scene.walker(OWNER, 0).unwrap();
    let mut searched = 0;
    let mut saw = false;
    for _ in 0..1800 {
        let p = tick(&scene, &mut traveler, |_, _, _| true);
        for e in traveler.events() {
            match e {
                Change::Located(id) => {
                    assert_eq!(*id, DOOR);
                    assert!(p.pos[0] > 9.9);
                    saw = true;
                }
                Change::Inspect(_) => searched += 1,
                Change::Enter(_) => assert!(saw),
                _ => (),
            }
        }
        if traveler.phase() == Phase::Arrived {
            break;
        }
    }
    assert!(saw && searched > 0);
    assert_eq!(traveler.phase(), Phase::Arrived);
}

#[test]
fn overlapping_fixtures_do_not_hide_each_others_blocked_edges() {
    let shapes = Solids::new(vec![
        wall(56, 2., 0.6, 2.),
        wall(55, 2., 0.42, 2.),
        wall(55, 2., 0.42, 2.),
    ])
    .unwrap();
    assert_eq!(
        shapes.hits([0., 0., 1.], [0., 0., 3.], 0.34, 1.84),
        vec![55, 56]
    );
}

#[test]
fn changing_focus_mid_stride_does_not_freeze_a_clear_runway() {
    let scene = straight(0., false);
    let mut n = scene.walker(OWNER, 0).unwrap();
    for _ in 0..55 {
        tick(&scene, &mut n, |_, _, _| true);
    }
    let before = n.state();
    assert!(before.speed > 1.2);
    n.forget_path();
    for _ in 0..6 {
        let current = n.state();
        let next = n
            .tick(
                &scene.registry,
                scene.survey.revision,
                DT,
                CRUISE,
                1,
                |_, _, _| true,
            )
            .unwrap();
        assert!(next.pos[2] > current.pos[2] && next.speed >= current.speed - 4.5 * DT - 1e-7);
        assert!(next.gait > current.gait);
    }
    for _ in 0..560 {
        tick(&scene, &mut n, |_, _, _| true);
        if n.phase() == Phase::Arrived {
            break;
        }
    }
    assert_eq!(n.phase(), Phase::Arrived);
    assert_eq!(n.state().pos, scene.survey.mesh.point(6));
}

#[test]
fn a_closed_leaf_is_neither_a_pedestrian_nor_a_reason_to_shuffle() {
    let scene = straight(0., false);
    let mut n = scene.walker(OWNER, 0).unwrap();
    for _ in 0..180 {
        n.wait_for_leaf();
        assert_eq!(n.phase(), Phase::Waiting);
    }
    assert_eq!(
        n.events().iter().filter(|e| **e == Change::Yield).count(),
        1
    );
    assert!(n.pedestrian.is_none() && n.waiting_on.is_none());
}
