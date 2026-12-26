//! A second interior as test data only (`fixtures/second_interior.json`): a one-room ground
//! floor shop with a level entry. It goes through the same plan functions as any other plan.

use eo_kit::house_plans::{HousePlan, all, asked_plans, candidates, fixed_in_play};

fn shop() -> HousePlan {
    serde_json::from_str(include_str!("fixtures/second_interior.json")).expect("fixture parses")
}

#[test]
fn a_second_interior_parses_and_validates_from_data_alone() {
    let _still = crate::settings_still();
    let plan = shop();
    plan.check().expect("valid");
    assert_eq!((plan.storeys, plan.levels.len(), plan.fixed), (1, 1, true));
    assert_eq!((plan.placements.len(), plan.lamps.len(), plan.parts.len()), (3, 1, 1));
    assert_eq!(plan.lamps[0].belongs_to, "pendant");
    assert_eq!(plan.needs.as_ref().expect("needs").exits[0].part.as_deref(), Some("back-door"));
}

#[test]
fn a_test_fixture_is_never_offered_in_the_game() {
    let _still = crate::settings_still();
    let plan = shop();
    assert!(all().iter().all(|p| p.id != plan.id));
    let plans = [plan];
    assert!(fixed_in_play(&plans, None).is_empty());
    assert!(candidates(&plans, "fixture-shop", 1, 5.0, 7.0, 1).is_empty());
    assert_eq!(fixed_in_play(&plans, Some("fixture-corner-shop")).len(), 1);
    assert_eq!(asked_plans(&plans, "fixture-corner-shop", 1).len(), 1);
}

#[test]
fn its_hinged_door_moves_by_the_shared_motion() {
    let _still = crate::settings_still();
    let plan = shop();
    let part = &plan.parts[0];
    // the leaf's free end swings from along the back wall to 0.8 m into the room
    for (amount, want) in [(0.0, [1.9, 7.0, 1.0]), (1.0, [1.1, 6.2, 1.0])] {
        let got = part.transforms(amount)[0].apply(part.handle);
        assert!((0..3).all(|i| (got[i] - want[i]).abs() < 1e-9), "{amount}: {got:?}");
    }
}
