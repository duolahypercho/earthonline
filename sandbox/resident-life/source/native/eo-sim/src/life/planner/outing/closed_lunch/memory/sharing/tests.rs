use super::*;
use eo_data::places::PlaceIndex;

fn fixture() -> (LifeSim, Record) {
    let (mut life, _) = dining::tests::town();
    for place in [42, 43] {
        let vid = life
            .venues
            .by_building(&life.places.get(place).unwrap().building_id)
            .unwrap();
        let v = life.venues.get_mut(vid).unwrap();
        v.counter = None;
        v.cafe = None;
    }
    let schedule = life.citizens[0].schedule.clone();
    for c in &mut life.citizens[..2] {
        c.work_place = 41;
        c.profile.age_group = AgeGroup::Adult;
        c.schedule = schedule.clone();
    }
    let c = &mut life.citizens[0];
    c.pos = [44., 14.];
    let row = Record::new(&life, &life.citizens[0], 42, 3, 12.1).unwrap();
    (life, row)
}

#[test]
fn only_a_real_return_and_unambiguous_first_restaurant_are_tellable() {
    let (mut life, mut row) = fixture();
    let account =
        |life: &LifeSim, r: &Record| r.tellable(life, &life.citizens[0], &life.citizens[1], 3);
    assert!(account(&life, &row).is_none());
    assert!(row.redirect(&life, 43));
    assert!(row.arrive(43));
    assert!(row.return_to_work());
    assert_eq!(account(&life, &row), Some((42, "right", true)));
    assert!(
        row.tellable(&life, &life.citizens[0], &life.citizens[1], 4)
            .is_none()
    );
    assert!(
        row.tellable(&life, &life.citizens[0], &life.citizens[0], 3)
            .is_none()
    );
    let mut places = life.places.all().to_vec();
    places[43].door.pos = [44., 16.];
    life.places = Arc::new(PlaceIndex::from_places(places.clone()));
    assert!(account(&life, &row).is_none());
    places[43].door.pos = [35., 16.];
    life.places = Arc::new(PlaceIndex::from_places(places.clone()));
    assert!(account(&life, &row).is_none());
    places[43].door.pos = [56., 16.];
    places[41].door.normal = [0., -1.];
    places[42].door.normal = [0., -1.];
    life.places = Arc::new(PlaceIndex::from_places(places));
    assert_eq!(account(&life, &row), Some((42, "left", true)));
    life.citizens[1].work_place = 0;
    assert!(account(&life, &row).is_none());
}

#[test]
fn one_private_disclosure_has_a_single_next_day_scope_and_validates_on_restore() {
    let (life, mut row) = fixture();
    assert!(row.return_to_work());
    let (a, b) = (&life.citizens[0], &life.citizens[1]);
    let ids = [a.id, b.id];
    assert!(row.tellable(&life, a, b, 3).is_some());
    assert!(!row.heard(&life, a, b, 3, 0));
    assert!(!row.heard(&life, a, b, 3, 1)); // no utterance was emitted
    let legacy = serde_json::to_value(&row).unwrap();
    assert!(legacy.get("heard").is_none());
    let old: Record = serde_json::from_value(legacy).unwrap();
    assert!(recall(&[old], b.id, 4, 42).is_none());
    // Exercise the storage boundary independently of the dialogue owner.
    assert!(row.record_listener(&life, a, b, 3, 7));
    assert!(!row.record_listener(&life, a, b, 3, 8));
    let saved = serde_json::to_value(&row).unwrap();
    let rows = [serde_json::from_value::<Record>(saved.clone()).unwrap()];
    validate(&life, &ids, &rows).unwrap();
    assert!(recall(&rows, a.id, 4, 42).unwrap().contains("you found"));
    assert!(
        recall(&rows, b.id, 4, 42)
            .unwrap()
            .contains("coworker told you")
    );
    assert!(recall(&rows, b.id, 3, 42).is_none());
    assert!(recall(&rows, b.id, 5, 42).is_none());
    assert!(recall(&rows, b.id, 4, 43).is_none());
    assert!(recall(&rows, life.citizens[2].id, 4, 42).is_none());
    assert!(validate(&life, &[a.id], &rows).is_err());
    for (key, bad) in [
        ("/heard/id", json!(a.id)),
        ("/heard/walker", json!(u32::MAX)),
        ("/heard/household", json!(u32::MAX)),
        ("/heard/day", json!(4)),
        ("/heard/utterance", json!(0)),
        ("/heard/side", json!("left")),
        ("/heard/home/door", json!([1., 2.])),
        ("/returned", json!(false)),
    ] {
        let mut damaged = saved.clone();
        *damaged.pointer_mut(key).unwrap() = bad;
        let row: Record = serde_json::from_value(damaged).unwrap();
        assert!(validate(&life, &ids, &[row]).is_err(), "{key}");
    }
}

#[test]
fn a_coworker_can_share_only_a_verified_opposite_meal_with_the_original_diner() {
    let (mut life, mut row) = fixture();
    let mut places = life.places.all().to_vec();
    places[43].door.pos = [8., 16.];
    life.places = Arc::new(PlaceIndex::from_places(places));
    assert!(row.return_to_work());
    let (a, b) = (&life.citizens[0], &life.citizens[1]);
    let ids = [a.id, b.id];
    let mut meal = dining::MealExperience {
        cid: b.id,
        day: 3,
        place: 43,
        building: life.places.get(43).unwrap().building_id.clone(),
        completed: false,
    };
    let private = |r: &Record, m: &dining::MealExperience| {
        r.opposite_meal(&life, std::slice::from_ref(m), a, b, 3, 42)
    };
    assert!(private(&row, &meal).is_none());
    meal.completed = true;
    assert_eq!(private(&row, &meal), Some((43, "left")));
    for bad in [
        dining::MealExperience {
            day: 4,
            ..meal.clone()
        },
        dining::MealExperience {
            cid: a.id,
            ..meal.clone()
        },
        dining::MealExperience {
            place: 42,
            ..meal.clone()
        },
        dining::MealExperience {
            building: "moved".into(),
            ..meal.clone()
        },
    ] {
        assert!(private(&row, &bad).is_none());
    }
    let meals = [meal];
    let answer =
        |r: &mut Record, orig, reply| r.record_answer(&life, &meals, a, b, 3, 42, orig, 43, reply);
    assert!(!answer(&mut row, 7, 8));
    assert!(row.record_listener(&life, a, b, 3, 7));
    assert!(recall(std::slice::from_ref(&row), a.id, 4, 43).is_none());
    assert!(!answer(&mut row, 5, 8));
    assert!(!answer(&mut row, 7, 7));
    assert!(answer(&mut row, 7, 8));
    assert!(!answer(&mut row, 7, 9));
    let saved = serde_json::to_value(&row).unwrap();
    let restored: Record = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(restored, row);
    let rows = [restored];
    validate(&life, &ids, &rows).unwrap();
    assert!(matches!(
        observation(&rows, a.id, 4, 43),
        Some((_, Observation::HeardMeal, 1, false))
    ));
    assert!(recall(&rows, b.id, 4, 43).is_none());
    assert!(recall(&rows, a.id, 5, 43).is_none());
    let mut older = row.clone();
    older.day = 1;
    older.heard = None;
    older.alternative = Address::get(&life, 43);
    older.visited = true;
    let both = [older, row.clone()];
    validate(&life, &ids, &both).unwrap();
    let e = recollect(&both, a.id, 4, 43).unwrap();
    assert_eq!(e.facts.len(), 2);
    assert_eq!(e.facts[0].kind, Observation::HeardMeal);
    assert_eq!(
        (e.facts[0].speaker, e.facts[0].utterance),
        (Some(b.id), Some(8))
    );
    assert_eq!(e.facts[1].kind, Observation::BackupVisit);
    assert_eq!(e.facts[1].speaker, None);
    assert!(e.text.contains("coworker told you") && e.text.contains("3 day(s) ago"));
    let old = recollect(&both, a.id, 5, 43).unwrap();
    assert_eq!(old.facts.len(), 1);
    assert!(old.facts[0].speaker.is_none());
    let e = recollect(&both, b.id, 4, 42).unwrap();
    assert_eq!(
        (e.facts[0].speaker, e.facts[0].utterance),
        (Some(a.id), Some(7))
    );
    assert!(row.answer_supported(&meals));
    assert!(!row.answer_supported(&[]));
    let mut bad = saved;
    bad["heard"]["answer"]["utterance"] = json!(7);
    assert!(validate(&life, &ids, &[serde_json::from_value(bad).unwrap()]).is_err());
    row.forget_answer(b.id, 2);
    assert!(!row.answer_supported(&[]));
    row.forget_answer(b.id, 3);
    assert!(row.answer_supported(&[]));
    assert!(recall(std::slice::from_ref(&row), a.id, 4, 43).is_none());
    assert!(recall(&[row], b.id, 4, 42).is_some());
}
