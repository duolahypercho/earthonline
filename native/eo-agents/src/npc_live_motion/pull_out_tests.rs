//! The rules of the pull-out, measured every 60 Hz frame on a low car, a tall
//! van and both sides of each.
use super::*;

const DT: f32 = 1.0 / 60.0;

fn cars() -> Vec<DoorSpec> {
    // handle, hinge and cushion of the sedan and deliveryVan models.
    let low = DoorSpec {
        side: 1.0,
        hinge: Vec3::new(0.920, 0.843, 0.988),
        handle: Vec3::new(0.918, 0.888, 0.060),
        seat: Vec3::new(0.37, 0.46, 0.04),
        roof_y: 1.45,
        half_width: 0.92,
        open_rad: 1.10,
    };
    let high = DoorSpec {
        hinge: Vec3::new(1.006, 0.979, 1.624),
        handle: Vec3::new(1.00, 1.205, 0.804),
        seat: Vec3::new(0.46, 0.98, 0.517),
        roof_y: 2.30,
        half_width: 1.01,
        ..low
    };
    let mirrored = |d: DoorSpec| {
        let m = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        DoorSpec { side: -1.0, hinge: m(d.hinge), handle: m(d.handle), seat: m(d.seat), ..d }
    };
    vec![low, high, mirrored(low), mirrored(high)]
}

const ALL: [Resist; 5] = [Resist::GiveUp, Resist::HoldOn, Resist::FightBack, Resist::Locked, Resist::DrivesOff];

/// Every scripted take: each car, each reaction, and cancels at several seconds.
fn takes() -> Vec<(String, PullOut)> {
    let mut out = Vec::new();
    for (i, car) in cars().into_iter().enumerate() {
        for resist in ALL {
            out.push((format!("car {i} {resist:?}"), PullOut::new(car, resist)));
            for c in [0.4, 1.2, 1.7, 2.6, 3.3] {
                let mut take = PullOut::new(car, resist);
                take.cancel(c);
                out.push((format!("car {i} {resist:?} cancel {c}"), take));
            }
        }
    }
    out
}

fn frames(take: &PullOut) -> Vec<(f32, Scene)> {
    let n = (take.end_s() / DT).ceil() as usize + 6;
    (0..=n).map(|i| (i as f32 * DT, take.at(i as f32 * DT))).collect()
}

fn points(b: &Body) -> [Vec3; 6] {
    [b.pelvis, b.head, b.hands[0], b.hands[1], b.feet[0], b.feet[1]]
}

#[test]
fn pull_out_moves_no_part_faster_than_a_person() {
    let mut worst = (0.0f32, String::new());
    for (name, take) in takes() {
        for w in frames(&take).windows(2) {
            for (who, a, b) in [("player", &w[0].1.player, &w[1].1.player), ("driver", &w[0].1.driver, &w[1].1.driver)] {
                for (part, (p, q)) in points(a).iter().zip(points(b)).enumerate() {
                    let d = p.distance(q);
                    if d > worst.0 {
                        worst = (d, format!("{name} {who} part {part} at {:.3} s", w[1].0));
                    }
                }
            }
            assert!((w[1].1.door - w[0].1.door).abs() < 0.09, "{name} door jumps at {}", w[1].0);
        }
    }
    println!("fastest part {:.1} cm per frame ({})", worst.0 * 100.0, worst.1);
    assert!(worst.0 < 0.12, "{:.3} m in one frame, {}", worst.0, worst.1);
}

#[test]
fn pull_out_planted_feet_do_not_slide() {
    let mut worst = 0.0f32;
    for (name, take) in takes() {
        let all = frames(&take);
        for who in 0..2 {
            for side in 0..2 {
                // Total drift over each stretch the sole is on the ground.
                let mut planted: Option<Vec3> = None;
                for (t, s) in &all {
                    let p = [&s.player, &s.driver][who].feet[side];
                    if p.y > 0.004 {
                        planted = None;
                        continue;
                    }
                    let first = *planted.get_or_insert(p);
                    let slid = (p - first).with_y(0.0).length();
                    worst = worst.max(slid);
                    assert!(slid < 0.02, "{name} person {who} foot {side} slid {slid} at {t}");
                }
            }
        }
    }
    println!("planted foot drift {:.2} cm", worst * 100.0);
}

#[test]
fn pull_out_hands_stay_on_what_they_hold_and_within_an_arm() {
    let (mut off, mut long, mut where_long) = (0.0f32, 0.0f32, String::new());
    for (name, take) in takes() {
        for (t, s) in frames(&take) {
            for (who, b) in [("player", &s.player), ("driver", &s.driver)] {
                for hand in 0..2 {
                    let Some(target) = b.holds[hand] else { continue };
                    off = off.max(b.hands[hand].distance(target));
                    let reach = b.shoulder(hand).distance(target);
                    if reach > long {
                        (long, where_long) = (reach, format!("{name} {who} hand {hand} at {t:.2} s"));
                    }
                }
            }
        }
    }
    println!("hand off its hold {:.2} cm, longest reach {long:.2} m ({where_long})", off * 100.0);
    assert!(off < 0.03);
    assert!(long < ARM_M, "reach {long} m, {where_long}");
}

/// Closest distance between two segments, by sampling.
fn apart(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> f32 {
    let mut best = f32::MAX;
    for i in 0..=12 {
        for j in 0..=12 {
            best = best.min(a.0.lerp(a.1, i as f32 / 12.0).distance(b.0.lerp(b.1, j as f32 / 12.0)));
        }
    }
    best
}

#[test]
fn pull_out_bodies_pass_through_nothing() {
    let mut faults = Vec::new();
    for (name, take) in takes() {
        let d = take.door;
        for (t, s) in frames(&take) {
            let spine = |b: &Body| (b.pelvis, b.head);
            let gap = apart(spine(&s.player), spine(&s.driver));
            if gap < 2.0 * BODY_RADIUS_M - 0.02 {
                faults.push(format!("{name} {t:.2}: bodies {gap:.2} m apart"));
            }
            // The door leaf, hinge to just past the handle, at its angle.
            let edge = d.hinge + (d.handle - d.hinge) * 1.12;
            let leaf = (d.hinge.with_y(0.9), take.on_door(edge.with_y(0.9), s.door));
            for (who, b) in [("player", &s.player), ("driver", &s.driver)] {
                for k in 0..=10 {
                    let p = b.pelvis.lerp(b.head, k as f32 / 10.0);
                    let x = p.x * d.side;
                    // Height of the leaf: sill to window frame.
                    if p.y > 0.3 && p.y < d.roof_y && apart((p.with_y(0.9), p.with_y(0.9)), leaf) < 0.09 {
                        faults.push(format!("{name} {t:.2}: {who} in the door leaf {p:?} door {:.2}", s.door));
                    }
                    if x < d.half_width - 0.06 && p.y + 0.08 > d.roof_y {
                        faults.push(format!("{name} {t:.2}: {who} through the roof {p:?}"));
                    }
                    // Across the side of the car only through the open doorway.
                    if (x - d.half_width).abs() < 0.08 {
                        // The doorway reaches from the hinge back to behind the seat or handle.
                        let inside = p.z < d.hinge.z && p.z > d.handle.z.min(d.seat.z) - 0.25;
                        if !inside || s.door < 0.55 || p.y > d.roof_y {
                            faults.push(format!("{name} {t:.2}: {who} through the side {p:?} door {:.2}", s.door));
                        }
                    }
                }
                let seat = d.seat;
                if (b.pelvis.x - seat.x).abs() < 0.2 && (b.pelvis.z - seat.z).abs() < 0.2 && b.pelvis.y < seat.y - 0.04 {
                    faults.push(format!("{name} {t:.2}: {who} through the seat"));
                }
            }
        }
    }
    let shown: Vec<_> = faults.iter().step_by((faults.len() / 25).max(1)).collect();
    assert!(faults.is_empty(), "{} faults:\n{shown:#?}", faults.len());
}

#[test]
fn pull_out_runs_every_stage_in_order_and_cancels_cleanly() {
    let car = cars()[0];
    let order = |resist| {
        let mut seen = Vec::new();
        for (_, s) in frames(&PullOut::new(car, resist)) {
            if seen.last() != Some(&s.stage) {
                seen.push(s.stage);
            }
        }
        seen
    };
    use Stage::*;
    assert_eq!(order(Resist::GiveUp), [Open, Grab, Pull, Stumble, Enter, Done]);
    assert_eq!(order(Resist::HoldOn), [Open, Grab, Struggle, Pull, Stumble, Enter, Done]);
    assert_eq!(order(Resist::Locked), [Open, Grab, Aborted]);
    // Early cancel: the door shuts and the driver never left.
    let mut early = PullOut::new(car, Resist::HoldOn);
    early.cancel(1.7);
    let end = early.at(early.end_s());
    assert_eq!(end.stage, Aborted);
    assert_eq!((end.door, end.driver_entry), (0.0, 1.0));
    // Late cancel: the driver is out, the player is still on foot.
    let mut late = PullOut::new(car, Resist::GiveUp);
    late.cancel(2.0);
    let end = late.at(late.end_s());
    assert_eq!(end.stage, Done);
    assert!(end.driver_entry.abs() < 1e-5, "{}", end.driver_entry);
    assert!(end.player.pelvis.x > car.half_width && end.door > 0.9);
    // The whole run: player seated behind a shut door, driver on the road.
    let take = PullOut::new(car, Resist::GiveUp);
    let end = take.at(take.end_s());
    assert!(end.door == 0.0 && end.player_entry == 1.0);
    assert!(end.player.pelvis.distance(car.seat + Vec3::Y * crate::occupants::CAR_HIP_M) < 0.02);
    assert!(end.driver.pelvis.with_y(0.0).distance(take.landing()) < 0.05);
}

#[test]
fn pull_out_hands_really_take_hold() {
    for (i, car) in cars().into_iter().enumerate() {
        for resist in [Resist::GiveUp, Resist::HoldOn, Resist::FightBack] {
            let take = PullOut::new(car, resist);
            // From the first haul until the driver is past saving, both hands.
            let start = frames(&take).into_iter().find(|(_, s)| s.stage == Stage::Pull).unwrap().0;
            for (t, s) in frames(&take) {
                if t >= start && t <= start + 0.24 {
                    assert!(s.player.holds.iter().all(Option::is_some), "car {i} {resist:?}: a hand is off the driver at {t:.2}: {:?}", s.player.holds);
                }
            }
        }
    }
}

/// The arms take the cabin's light while they hold a driver who sits in it: not at the handle,
/// nor once that driver stands on the road.
#[test]
fn pull_out_arms_are_in_the_car_only_while_the_driver_is() {
    for car in cars() {
        let take = PullOut::new(car, Resist::HoldOn);
        let mut most = 0.0f32;
        for (t, s) in frames(&take) {
            let share = reaching_in(&s.player.aim, Posture::Entry(s.driver_entry).within());
            assert!((0.0..1.0).contains(&share), "{share} at {t:.2}: from 1 up it would be a walk's blend");
            if s.driver_entry < 0.3 || s.player.aim.iter().flatten().all(|(a, _)| matches!(a, Aim::Point(_))) {
                assert_eq!(share, 0.0, "at {t:.2}");
            }
            most = most.max(share);
        }
        assert!(most > 0.9, "{most}");
    }
}

/// What the game draws: the two roots must not jump either.
#[test]
fn pull_out_drawn_roots_are_continuous() {
    let mut worst = (0.0f32, String::new());
    for (name, take) in takes() {
        for w in frames(&take).windows(2) {
            let (a, b) = (take.roots(&w[0].1), take.roots(&w[1].1));
            for who in 0..2 {
                let d = a[who].distance(b[who]);
                if d > worst.0 {
                    worst = (d, format!("{name} person {who} at {:.3}", w[1].0));
                }
            }
        }
    }
    println!("fastest root {:.1} cm per frame ({})", worst.0 * 100.0, worst.1);
    assert!(worst.0 < 0.12, "{worst:?}");
}

#[test]
fn pull_out_a_car_driving_off_is_let_go_first_and_drags_nobody() {
    let take = PullOut::new(cars()[0], Resist::DrivesOff);
    let still = take.at(0.69).player.pelvis;
    for (t, s) in frames(&take) {
        if take.car_ahead_m(t) > 0.0 {
            assert!(s.player.holds.iter().all(Option::is_none), "still holding at {t}");
            assert!(s.player.pelvis.distance(still) < 0.05, "carried along at {t}");
        }
    }
    assert!(take.car_ahead_m(take.end_s()) > 1.0);
}

#[test]
fn pull_out_cancel_works_until_the_first_foot_is_on_the_road() {
    for resist in [Resist::GiveUp, Resist::HoldOn, Resist::FightBack] {
        let take = PullOut::new(cars()[0], resist);
        let mut early = take;
        early.cancel(take.commit_s() - DT);
        assert_eq!(early.at(early.end_s()).stage, Stage::Aborted);
        assert!(take.at(take.commit_s() - 0.05).driver.feet.iter().all(|f| f.y > 0.0), "{resist:?}: a foot is down");
    }
}

#[test]
fn pull_out_picks_a_clear_landing_and_keeps_its_rules_there() {
    let car = cars()[0];
    let usual = PullOut::new(car, Resist::GiveUp).landing();
    let mut blocked = PullOut::new(car, Resist::GiveUp);
    assert!(blocked.choose_landing(|_, _| false).is_none());
    // Something behind: each later choice is taken in turn, all without a jump.
    for skip in 1..6 {
        let tried = std::cell::Cell::new(0);
        let mut take = PullOut::new(car, Resist::GiveUp);
        let spot = take.choose_landing(|_, _| {
            tried.set(tried.get() + 1);
            tried.get() > skip
        })
        .unwrap();
        assert!(spot.distance(usual) > 0.2);
        for w in frames(&take).windows(2) {
            for (part, (p, q)) in points(&w[0].1.driver).iter().zip(points(&w[1].1.driver)).enumerate() {
                assert!(p.distance(q) < 0.12, "spot {skip} at {}: driver part {part} moved {} m", w[1].0, p.distance(q));
            }
            let gap = apart((w[1].1.player.pelvis, w[1].1.player.head), (w[1].1.driver.pelvis, w[1].1.driver.head));
            assert!(gap > 2.0 * BODY_RADIUS_M - 0.02, "spot {skip} at {}: bodies {gap} m apart", w[1].0);
        }
        assert!(take.at(take.end_s()).driver.pelvis.with_y(0.0).distance(spot) < 0.05);
    }
}

/// The knee stays down until the player steps in: seen in the game as a leg
/// held in the air through the whole pull.
#[test]
fn pull_out_the_player_stands_on_both_feet_while_pulling() {
    for resist in [Resist::GiveUp, Resist::HoldOn] {
        for (t, s) in frames(&PullOut::new(cars()[0], resist)) {
            if s.stage != Stage::Enter && s.stage != Stage::Done {
                assert!(s.player_entry <= 0.2, "{resist:?} at {t}: {}", s.player_entry);
            }
        }
    }
}

/// Door to driver out as quick as the reference feels, the grip in a quarter of
/// a second, and the driver coming out off balance.
#[test]
fn pull_out_is_quick_and_the_driver_is_off_balance() {
    let all = frames(&PullOut::new(cars()[0], Resist::GiveUp));
    let first = |f: &dyn Fn(&Scene) -> bool| all.iter().find(|(_, s)| f(s)).unwrap().0;
    let door = first(&|s| s.door > 0.02);
    let grip = first(&|s| s.player.aim.iter().any(|a| matches!(a, Some((Aim::Arm, _)))));
    let held = first(&|s| s.player.aim.iter().any(|a| matches!(a, Some((Aim::Arm, w)) if *w >= 1.0)));
    let out = first(&|s| s.stage == Stage::Stumble);
    let free = PullOut::new(cars()[0], Resist::GiveUp).driver_free_s();
    // the fastest the driver's hips travel, and how far their head leads them
    let speed = all.windows(2).map(|w| w[0].1.driver.pelvis.distance(w[1].1.driver.pelvis) / DT).fold(0.0, f32::max);
    let lean = all.iter().filter(|(_, s)| s.stage == Stage::Stumble)
        .map(|(_, s)| (s.driver.head - s.driver.pelvis).with_y(0.0).length()).fold(0.0, f32::max);
    println!("door {door:.2} grip {grip:.2}..{held:.2} out {out:.2} free {free:.2}; hips {speed:.2} m/s, lean {lean:.2} m");
    assert!(held - grip <= 0.27, "grip takes {}", held - grip);
    assert!((1.0..=2.0).contains(&(out - door)), "door to out {}", out - door);
    assert!(speed > 1.2 && lean > 0.3, "{speed} {lean}");
}
