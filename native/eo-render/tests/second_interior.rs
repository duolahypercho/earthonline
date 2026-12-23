//! A second interior as test data only (eo-kit `tests/fixtures/second_interior.json`), in a
//! building unlike the first: one storey, a level entry, no garage, no stair. No GPU.

use eo_kit::doors::FrontDoor;
use eo_kit::elevation::{PartArgs, Plan, Storey};
use eo_kit::frame::{Basis, FrameOptions, P2, footprint_frame};
use eo_kit::house_plans::HousePlan;
use eo_kit::pipeline::Planned;
use eo_render::enterable::{Interior, add_plan_exits, exit_wall};
use eo_render::enterable_plans::fit_template;

const FLOOR: f64 = 10.0;

const FIXTURE: &str = include_str!("../../eo-kit/tests/fixtures/second_interior.json");

fn leaked(json: &str) -> &'static HousePlan {
    let plan: HousePlan = serde_json::from_str(json).expect("fixture parses");
    plan.check().expect("valid");
    Box::leak(Box::new(plan))
}

fn shop() -> &'static HousePlan {
    leaked(FIXTURE)
}

fn lot(width: f64) -> [[f64; 2]; 4] {
    [[0.0, 0.0], [width, 0.0], [width, -7.1], [0.0, -7.1]]
}

/// A shell on `lot(width)` with its front door at `door_s`, a shop window and a back wall,
/// `storeys` storeys of 3.2 m.
fn shell(width: f64, door_s: f64, window_s: f64, storeys: usize) -> (Planned, FrontDoor) {
    let front = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
    let rear = Basis { origin: [width, -7.1], u: [-1.0, 0.0], n: [0.0, -1.0] };
    let mut plan = Plan::empty();
    plan.base_y = FLOOR;
    plan.storeys = (0..storeys)
        .map(|k| {
            let y0 = 3.2 * k as f64;
            Storey { index: k, height: 3.2, y0, y1: y0 + 3.2, use_: "upper".into(), extra: eo_kit::js::J::Null }
        })
        .collect();
    plan.add_box(&front, PartArgs::new("glass", "glass", window_s - 0.8, window_s + 0.8, FLOOR + 0.4, FLOOR + 2.4, -0.02, 0.0));
    plan.add_box(&rear, PartArgs::new("wall", "wall", 0.0, width, FLOOR, FLOOR + 3.2, -0.3, 0.0));
    let points: Vec<P2> = lot(width).iter().map(|p| P2::new(p[0], p[1])).collect();
    let planned = Planned {
        classified: eo_kit::classify::Classified::default(),
        frame: footprint_frame(&points, 0, &FrameOptions::default()).expect("frame"),
        front: eo_kit::street::FrontChoice { index: 0, source: "street", distance: Some(4.0), occluded: Some(false) },
        street_returns: vec![],
        spec: eo_kit::js::J::Null,
        plan,
        stripped: vec![],
    };
    let door = FrontDoor {
        aperture: "front".into(),
        edge: Some(0),
        basis: front,
        s0: door_s - 0.45,
        s1: door_s + 0.45,
        y0: FLOOR + 0.02,
        y1: FLOOR + 2.1,
        w0: -0.22,
        w1: -0.18,
        hinge_s: door_s - 0.45,
        hinge_w: -0.2,
        recess_s0: door_s - 0.5,
        recess_s1: door_s + 0.5,
        steps: vec![],
    };
    (planned, door)
}

/// A 5.4 m shell for the plan as drawn, or mirrored.
fn suitable(mirror: bool) -> (Planned, FrontDoor) {
    if mirror { shell(5.4, 1.6, 3.8, 1) } else { shell(5.4, 3.8, 1.6, 1) }
}

/// Whether one of the interior's walls covers plan point (x, y) at `up` above the floor.
fn walled(inner: &Interior, x: f64, y: f64, up: f64) -> bool {
    let q = inner.plan_pose.as_ref().expect("pose").to_world(0, [x, y, up]);
    inner.walls.iter().any(|b| {
        let (dx, dz) = (q[0] - b.basis.origin[0], q[2] - b.basis.origin[1]);
        let (s, w) = (dx * b.basis.u[0] + dz * b.basis.u[1], dx * b.basis.n[0] + dz * b.basis.n[1]);
        b.s0 < s && b.s1 > s && b.w0 < w && b.w1 > w && b.y0 < q[1] && b.y1 > q[1]
    })
}

#[test]
fn the_shop_fits_plain_and_mirrored_at_its_drafted_size() {
    let hp = shop();
    for mirror in [false, true] {
        let (planned, door) = suitable(mirror);
        let inner = fit_template(hp, &planned, &door, FLOOR, &lot(5.4), 1).expect("fits");
        assert_eq!(inner.template, Some("fixture-corner-shop"));
        assert_eq!(inner.plan_pose.as_ref().map(|p| p.mirror), Some(mirror));
        assert!(inner.garage_opening.is_none() && inner.steps.is_empty() && inner.flights.is_empty());
        let room = inner.rooms.iter().find(|r| r.id == "sales").expect("room");
        assert!((room.rect[1] - room.rect[0] - 4.6).abs() < 1e-9 && (room.rect[3] - room.rect[2] - 6.6).abs() < 1e-9);
        assert_eq!((inner.doors.len(), inner.panes.len()), (1, 1));
    }
}

#[test]
fn a_shell_too_narrow_is_refused_by_a_named_rule() {
    let (planned, door) = shell(4.6, 3.4, 1.2, 1);
    let why = fit_template(shop(), &planned, &door, FLOOR, &lot(4.6), 1).expect_err("too narrow");
    assert!(why.contains("clear_width"), "{why}");
}

#[test]
fn a_shop_goes_under_flats_only_when_its_plan_says_so() {
    let (planned, door) = shell(5.4, 3.8, 1.6, 2);
    let why = fit_template(shop(), &planned, &door, FLOOR, &lot(5.4), 1).expect_err("two storeys");
    assert!(why.contains("storeys"), "{why}");

    let mut json: serde_json::Value = serde_json::from_str(FIXTURE).expect("json");
    json["needs"]["storeys_above"] = true.into();
    let under = leaked(&json.to_string());
    let inner = fit_template(under, &planned, &door, FLOOR, &lot(5.4), 1).expect("fits under flats");
    assert_eq!(inner.template, Some("fixture-corner-shop"));
    assert_eq!(inner.rooms.iter().filter(|r| r.id == "sales").count(), 1);
}

#[test]
fn its_items_and_lamp_are_placed_by_the_pose() {
    let hp = shop();
    for (mirror, x) in [(false, [1.4, 1.4, 2.7]), (true, [4.0, 4.0, 2.7])] {
        let (planned, door) = suitable(mirror);
        let inner = fit_template(hp, &planned, &door, FLOOR, &lot(5.4), 1).expect("fits");
        let pose = inner.plan_pose.expect("pose");
        for (p, x) in hp.placements.iter().zip(x) {
            let got = pose.to_world(p.level, p.frame().shift);
            let want = [x, FLOOR + p.at[2], -p.at[1]];
            assert!((0..3).all(|i| (got[i] - want[i]).abs() < 1e-9), "{mirror} {}: {got:?}", p.id);
        }
        let lamp = &hp.lamps[0];
        let at = pose.to_world(lamp.level, lamp.at);
        assert!((at[1] - (FLOOR + 2.45)).abs() < 1e-9 && (at[2] + 3.0).abs() < 1e-9, "{at:?}");
    }
}

#[test]
fn walls_open_at_the_window_and_at_the_way_out_the_back() {
    let hp = shop();
    for mirror in [false, true] {
        let (planned, door) = suitable(mirror);
        let mut inner = fit_template(hp, &planned, &door, FLOOR, &lot(5.4), 1).expect("fits");
        // under the window a wall, through it none
        assert!(walled(&inner, 1.4, 0.1, 0.2) && !walled(&inner, 1.4, 0.1, 1.2));
        assert!(walled(&inner, 1.5, 6.9, 1.0), "the back wall stands before the exit is cut");
        let misses = add_plan_exits(hp, &mut inner, &planned.plan, &lot(5.4), &|_, _| FLOOR);
        assert!(misses.is_empty(), "{misses:?}");
        assert!(!walled(&inner, 1.5, 6.9, 1.0), "the doorway is open");
        assert_eq!(inner.exits.len(), 1);
        let way = &inner.exits[0];
        assert_eq!((way.part.as_str(), way.y0), ("back-door", FLOOR));
        assert!(way.steps.is_empty() && way.guards.is_empty(), "a level way out needs no stair");
        // collision leaves the doorway open too
        let mut barrier = vec![];
        let ring = lot(5.4);
        exit_wall(&mut barrier, ring[2], ring[3], FLOOR - 0.3, FLOOR + 3.2, &inner.exits);
        let (cx, _) = way.basis.at(0.0, 0.0);
        assert!(!barrier.iter().any(|t| {
            let span = |i: usize| t.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[i]), a.1.max(p[i])));
            let ((x0, x1), (y0, y1)) = (span(0), span(1));
            x0 < cx && x1 > cx && y0 < FLOOR + 1.0 && y1 > FLOOR + 1.0
        }));
    }
}
