use super::*;

#[test]
fn light_by_cause_follows_the_last_switch() {
    assert!(!requested(["eo-app"].into_iter()));
    assert!(requested(["--no-light-by-cause", "--light-by-cause"].into_iter()));
    assert!(!requested(["--light-by-cause", "--no-light-by-cause"].into_iter()));
}

#[test]
fn light_by_cause_stamps_boxes_their_sun_shadows_and_everything() {
    let has = |cubes: &[u32], p: Vec3, kind: u32| cubes[cube((p / CUBE_M).floor().as_ivec3().to_array())] >> kind & 1 == 1;
    // the sun to +x, half a right angle up: a 2 m body shades 2 m toward -x
    let sun = Vec3::new(1.0, 1.0, 0.0).normalize();
    let (cubes, all) = stamps(&[(MOVER, Vec3::new(8.5, 0.0, 0.5), Vec3::new(9.5, 2.0, 1.5)), (LAMP, Vec3::splat(-41.0), Vec3::splat(-40.5))], sun);
    assert_eq!(all, 0);
    assert!(has(&cubes, Vec3::new(9.0, 1.0, 1.0), MOVER) && has(&cubes, Vec3::new(7.0, 1.0, 1.0), SHADOW));
    assert!(!has(&cubes, Vec3::new(13.0, 1.0, 1.0), SHADOW) && has(&cubes, Vec3::splat(-40.7), LAMP));
    assert!(!has(&cubes, Vec3::new(9.0, 1.0, 1.0), LAMP));
    // no sun, no shadow
    assert!(stamps(&[(MOVER, Vec3::ZERO, Vec3::ONE)], Vec3::NEG_Y).0.iter().all(|&c| c >> SHADOW & 1 == 0));
    // a box too large, or no box at all, touches everything of its kind
    let (_, all) = stamps(&[(LAMP, Vec3::splat(-200.0), Vec3::splat(200.0)), (STATIC, Vec3::splat(f32::NAN), Vec3::ONE)], sun);
    assert_eq!(all, 1 << LAMP | 1 << STATIC);
}

#[test]
fn light_by_cause_reports_stamped_and_not_by_kind() {
    let r = report(1, 3, &[100, 40, 30, 0, 0, 20, 0, 0]);
    assert_eq!((r["refreshes"].as_u64(), r["in_a_stamped_cube"].as_u64(), r["in_none"].as_u64()), (Some(100), Some(40), Some(60)));
    assert_eq!(r["by_cause"]["lamp_write"], serde_json::json!({ "stamped": 30, "not": 70 }));
    assert_eq!(r["by_cause"]["mover"]["stamped"], 20);
}
